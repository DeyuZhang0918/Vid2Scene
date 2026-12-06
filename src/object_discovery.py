import json
import re

import numpy as np


CATEGORY_GRANULARITY_GUIDANCE = (
    "Use the most general useful category: chair covers office chair, table covers desk, "
    "and bag covers backpack."
)


# Room-structure categories are intentionally excluded from the object
# registry: doors, windows, wall panels, trim, etc. are part of the room shell
# and will be reconstructed by a dedicated room-structure stage later.  The
# LLM prompt asks for this too, but this deterministic filter guarantees that
# a stray suggestion (or a synonym) never reaches SAM3/SAM3D/Stage 3.5.
_STRUCTURAL_CATEGORY_PATTERNS = (
    re.compile(r"\b(door|doors|doorframe|doorframes|window|windows|windowframe|windowframes)\b"),
    re.compile(r"\b(baseboard|baseboards|molding|moldings|moulding|mouldings|trim|trims|casing|casings|ledge|ledges|handrail|handrails|railing|railings)\b"),
    re.compile(r"^wall\s+(panel|panels|section|sections|segment|segments|surface|surfaces)$"),
    re.compile(r"^(wall|walls|floor|floors|ceiling|ceilings|partition|partitions|pillar|pillars|column|columns|stair|stairs|stairway|staircase|arch|archway|archways)$"),
)


def normalize_category(category):
    """Lowercase and collapse whitespace/punctuation into single spaces."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(category).strip().lower()).split())


def is_structural_category(category):
    """True for room-shell categories that must not become independent assets."""
    normalized = normalize_category(category)
    if not normalized:
        return False
    return any(pattern.search(normalized) for pattern in _STRUCTURAL_CATEGORY_PATTERNS)


def select_spatial_coverage_frames(extrinsics, num_frames=20):
    frame_count = len(extrinsics)
    if frame_count <= num_frames:
        return list(range(frame_count))
    centers = np.einsum(
        "sji,sj->si",
        extrinsics[:, :3, :3],
        -extrinsics[:, :3, 3],
    )
    directions = extrinsics[:, 2, :3]
    center_scale = np.linalg.norm(np.ptp(centers, axis=0))
    if center_scale > 1e-8:
        normalized_centers = (centers - centers.mean(axis=0)) / center_scale
    else:
        normalized_centers = np.zeros_like(centers)
    features = np.concatenate([normalized_centers, directions * 0.25], axis=1)
    selected = [0]
    while len(selected) < num_frames:
        distances = np.linalg.norm(features[:, None, :] - features[selected][None, :, :], axis=2)
        nearest_distances = distances.min(axis=1)
        nearest_distances[selected] = -np.inf
        selected.append(int(np.argmax(nearest_distances)))
    return sorted(selected)


def discover_categories(images, extrinsics, client, num_frames=20):
    selected_frames = select_spatial_coverage_frames(extrinsics, num_frames)
    registry = []
    registry_keys = set()
    system_prompt = (
        "You build an open-vocabulary category registry for compositional indoor 3D asset generation. "
        "Include only complete objects that should become independent 3D assets: movable furniture and objects, "
        "plus wall-mounted movable objects such as boards and paintings. "
        "Exclude room structure and its fixed parts entirely: walls, floors, ceilings, doors, door frames/casings, "
        "windows, window frames/casings, wall panels, partitions, baseboards, moldings, wood trim, ledges, handrails, "
        "and railings. A dedicated room-structure stage will handle doors and windows later, so never report them here. "
        "Exclude floor coverings (carpets/rugs), small fixtures (outlets, switches, handles, sticky notes), "
        "and object parts (drawers, chair backs, chair wheels, furniture legs, cabinet doors, door handles). "
        "If only a part is visible, return nothing for that object; if the complete parent object is visible, "
        f"use the parent category instead. {CATEGORY_GRANULARITY_GUIDANCE} "
        "Do not add a more specific subcategory when an existing "
        "registry category already covers the object. Do not report colors, materials, attributes, or counts. "
        "Avoid generic labels such as board, furniture, decoration, or fixture; use segmentation-friendly "
        "names such as whiteboard, corkboard, or bulletin board when those objects are visible."
    )
    for frame_id in selected_frames:
        user_prompt = f"""Current category registry:
{json.dumps(registry, ensure_ascii=False)}

Inspect the image. Report only complete, independently useful 3D asset categories that are semantically novel relative to the registry.
Before adding a category, verify that it is not room structure (door, window, wall, floor, ceiling, door/window frame, casing, wall panel, baseboard, molding, trim, ledge, handrail, railing), not an architectural surface, not a floor covering, not a small fixture, and not part of a larger object.
Treat synonyms, parent/subcategory names, and singular/plural variants as the same category. Do not repeat an existing category or add a more specific subtype.
Use short, common English noun phrases that can be passed directly to SAM3 as text prompts.
If there is no novel complete-object category, return an empty list.
Output format: {{"new_categories": ["category"]}}."""
        result = client.complete_json(
            system_prompt,
            user_prompt,
            images=[images[frame_id]],
            max_tokens=1024, task="discovery",
        )
        new_categories = result.get("new_categories", [])
        if not isinstance(new_categories, list):
            raise ValueError(f"Unexpected category discovery response for frame {frame_id}: {result}")
        accepted = []
        for category in new_categories:
            if not isinstance(category, str):
                continue
            category = " ".join(category.strip().lower().split())
            key = category.casefold()
            if not category or len(category) > 80 or key in registry_keys:
                continue
            if is_structural_category(category):
                print(f"[Object discovery] frame={frame_id}, skipped room-structure category: {category}")
                continue
            registry.append(category)
            registry_keys.add(key)
            accepted.append(category)
        print(f"[Object discovery] frame={frame_id}, new={accepted}, registry_size={len(registry)}")
    if not registry:
        raise RuntimeError("DeepSeek did not discover any object categories")
    return registry, selected_frames
