"""Replace complete SAM3D door/window meshes with procedural wall assets."""

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh

from src.replacement.front_view import SeedreamFrontView
from src.replacement.instance_replacer import process_procedural_asset
from src.replacement.sand3d_asset import (
    bake_into_sam3d,
    bake_parts,
    load_glb_parts,
    merge_parts,
    normalize_parts,
    parts_bounds,
    parts_size,
)


def _mask_for_frame(track, frame_id):
    for record in track:
        if int(record["frame_id"]) == int(frame_id):
            return np.asarray(record["mask"]).astype(bool)
    raise KeyError(f"No structure mask for frame {frame_id}")


def _box_part(name, extents, center, color, alpha=1.0, roughness=0.7):
    mesh = trimesh.creation.box(
        extents=np.asarray(extents, dtype=np.float64),
        transform=trimesh.transformations.translation_matrix(center),
    )
    material = trimesh.visual.material.PBRMaterial(
        name=f"{name}_material",
        baseColorFactor=[*color, float(alpha)],
        alphaMode="BLEND" if alpha < 1.0 else "OPAQUE",
        metallicFactor=0.0,
        roughnessFactor=float(roughness),
        doubleSided=alpha < 1.0,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return {
        "name": name,
        "mesh": mesh,
        "color_srgb": [int(round(channel * 255)) for channel in color],
    }


def create_fallback_structure(category, target):
    """Create a closed canonical assembly at the complete SAM3D local size."""
    width = float(target["width"])
    depth = float(target["depth"])
    height = float(target["height"])
    frame = min(width * 0.07, height * 0.06, 0.08)
    frame = max(frame, min(width, height) * 0.025)
    if width <= 2.2 * frame or height <= 2.2 * frame:
        raise ValueError("Structure is too small for a framed fallback")
    parts = [
        _box_part("outer_frame_left", [frame, depth, height],
                  [-width * 0.5 + frame * 0.5, 0, height * 0.5], [0.64, 0.62, 0.57]),
        _box_part("outer_frame_right", [frame, depth, height],
                  [width * 0.5 - frame * 0.5, 0, height * 0.5], [0.64, 0.62, 0.57]),
        _box_part("outer_frame_top", [width - 2 * frame, depth, frame],
                  [0, 0, height - frame * 0.5], [0.64, 0.62, 0.57]),
        _box_part("outer_frame_bottom", [width - 2 * frame, depth, frame],
                  [0, 0, frame * 0.5], [0.64, 0.62, 0.57]),
    ]
    inner_width = width - 2 * frame
    inner_height = height - 2 * frame
    if category == "door":
        parts.append(_box_part(
            "door_leaf", [inner_width, depth * 0.55, inner_height],
            [0, 0, height * 0.5], [0.42, 0.25, 0.12], roughness=0.6,
        ))
        parts.append(_box_part(
            "handle", [max(width * 0.025, 0.015), depth * 0.25, max(height * 0.025, 0.04)],
            [inner_width * 0.32, -depth * 0.38, height * 0.48],
            [0.55, 0.48, 0.28], roughness=0.3,
        ))
    else:
        parts.append(_box_part(
            "glass", [inner_width, max(depth * 0.10, 0.002), inner_height],
            [0, 0, height * 0.5], [0.65, 0.82, 0.90], alpha=0.25, roughness=0.08,
        ))
        mullion = max(frame * 0.45, 0.01)
        parts.append(_box_part(
            "mullion_vertical", [mullion, depth * 0.75, inner_height],
            [0, 0, height * 0.5], [0.64, 0.62, 0.57],
        ))
        parts.append(_box_part(
            "mullion_horizontal", [inner_width, depth * 0.75, mullion],
            [0, 0, height * 0.5], [0.64, 0.62, 0.57],
        ))
    return parts


def _alpha_from_material(material):
    if material is None:
        return None
    factor = getattr(material, "baseColorFactor", None)
    if factor is None:
        factor = getattr(material, "diffuse", None)
    if factor is not None:
        values = np.asarray(factor, dtype=np.float64).reshape(-1)
        if len(values) >= 4:
            alpha = float(values[3])
            return alpha / 255.0 if alpha > 1.0 else alpha
    for key in ("transmissionFactor", "transmission_weight", "transmission"):
        value = getattr(material, key, None)
        if value is not None and float(value) > 0:
            return 0.0
    return None


def audit_structure_materials(parts, category):
    glass_parts = []
    for part in parts:
        name = part["name"].lower()
        is_glass = any(token in name for token in ("glass", "glazing", "pane"))
        visual = getattr(part["mesh"], "visual", None)
        material = getattr(visual, "material", None)
        alpha = _alpha_from_material(material)
        if alpha is None and hasattr(visual, "vertex_colors"):
            colors = np.asarray(visual.vertex_colors)
            if colors.ndim == 2 and colors.shape[1] == 4 and len(colors):
                alpha = float(colors[:, 3].mean()) / (255.0 if colors[:, 3].max() > 1.0 else 1.0)
        if is_glass or (alpha is not None and alpha < 0.98):
            glass_parts.append({
                "name": part["name"],
                "alpha": alpha,
                "transparent": alpha is not None and alpha < 0.98,
            })
    transparent = any(item["transparent"] for item in glass_parts)
    return {
        "category": category,
        "glass_parts": glass_parts,
        "transparent": transparent,
        "ok": category != "window" or transparent,
    }


def run_structure_replacements(instances, vggt_results, output_path, config,
                               door_depth=0.08, window_depth=0.06, *, fitted_room_views=None):
    """Bake generated parts into each complete SAM3D local frame, keeping its wall T."""
    output_root = Path(output_path).resolve() / "structures"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "enabled": True,
        "coordinate_system": "sam3d_local_to_wall_constrained_world",
        "size_source": "complete_sam3d_mesh",
        "instances": {},
    }
    if not instances:
        manifest["summary"] = {"total": 0, "replaced": 0, "fallback": 0}
        (output_root / "structure_manifest.json").write_text(json.dumps(manifest, indent=2))
        return {}, manifest

    front_generator = SeedreamFrontView(
        size=config.image_size,
        watermark=config.image_watermark,
        max_attempts=3,
        timeout=300,
        candidate_count=config.front_view_candidates,
    )
    started = time.time()
    records = {}
    fitted_room_views = fitted_room_views or {}
    colors = vggt_results["colors"]
    with ThreadPoolExecutor(max_workers=max(1, config.model_workers)) as pool:
        futures = {}
        for instance in instances:
            target = dict(instance["target"])
            fallback_depth = door_depth if instance["category"] == "door" else window_depth
            if not np.isfinite(target["depth"]) or target["depth"] <= 1e-8:
                target["depth"] = float(fallback_depth)
            frame_id = instance["best_frame_id"]
            mask = _mask_for_frame(instance["mask_track"], frame_id)
            future = pool.submit(
                process_procedural_asset,
                instance["structure_id"], instance["category"], target,
                colors[frame_id], mask, str(output_root), front_generator, config,
                False, fitted_room_view=fitted_room_views.get(frame_id),
            )
            futures[future] = instance["structure_id"]
        for future in as_completed(futures):
            structure_id = futures[future]
            try:
                records[structure_id] = future.result()
            except Exception:
                records[structure_id] = {
                    "status": "failed", "reason": traceback.format_exc(limit=3)
                }
            print(
                f"[Room structures] asset {structure_id}: "
                f"{records[structure_id].get('status')}", flush=True,
            )

    placed_by_id = {}
    for instance in instances:
        structure_id = instance["structure_id"]
        record = records.get(structure_id, {"status": "failed", "reason": "missing asset record"})
        target = dict(instance["target"])
        entry = {
            "structure_id": structure_id,
            "category": instance["category"],
            "index": instance["index"],
            "node_prefix": f"structure_{instance['category']}_{instance['index']}",
            "target": target,
            "pose_refinement": instance["pose_refinement"],
            "timings": record.get("timings") or {},
        }
        for key in ("front_view", "reference", "attempts", "object_images", "accepted"):
            if key in record:
                entry[key] = record[key]
        parts = None
        status = "fallback"
        fallback_reason = record.get("reason", "asset generation failed")
        if record.get("status") == "asset_ready":
            try:
                glb_path = record["accepted"]["artifacts"]["glb_path"]
                parts = load_glb_parts(glb_path, preserve_materials=True)
                audit = audit_structure_materials(parts, instance["category"])
                if not audit["ok"]:
                    raise ValueError("Window asset has no independently transparent glass part")
                status = "replaced"
                fallback_reason = None
                entry["source_glb"] = glb_path
            except Exception:
                parts = None
                fallback_reason = traceback.format_exc(limit=3)
        if parts is None:
            parts = create_fallback_structure(instance["category"], target)
        normalize_parts(parts)
        matrix, baked = bake_into_sam3d(
            parts, parts_size(parts), target["local_extents"], target["local_bounds"], 0.0
        )
        material_audit = audit_structure_materials(baked, instance["category"])
        transform = np.asarray(instance["T"], dtype=np.float64)
        placed = bake_parts(baked, transform)
        lower, upper = parts_bounds(placed)
        instance["original_mesh"] = merge_parts(baked)
        instance["parts"] = baked
        instance["asset_status"] = status
        instance["canonical_to_world"] = (transform @ matrix).tolist()
        instance["world_bounds"] = np.stack([lower, upper]).tolist()
        instance["material_audit"] = material_audit
        placed_by_id[structure_id] = placed
        entry.update({
            "status": status,
            "fallback_reason": fallback_reason,
            "parts": [part["name"] for part in placed],
            "material_audit": material_audit,
            "canonical_to_world": instance["canonical_to_world"],
            "world_bounds": instance["world_bounds"],
        })
        manifest["instances"][structure_id] = entry

    manifest["summary"] = {
        "total": len(instances),
        "replaced": sum(item["status"] == "replaced" for item in manifest["instances"].values()),
        "fallback": sum(item["status"] == "fallback" for item in manifest["instances"].values()),
        "seconds": round(time.time() - started, 2),
    }
    (output_root / "structure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    return placed_by_id, manifest
