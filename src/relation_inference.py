import json
import os
import re

import cv2
import numpy as np

from src.relation_utils import make_instance_id, normalize_relationship
from src.scene_structure_graph import component_id


SUPPORTED_RELATIONSHIPS = [
    "supported_by_floor",
    "attached_to_wall",
    "embedded_in_wall",
    "supported_by_other_objects",
    "attached_to_other_objects",
    "hanging_from_ceiling",
    "none",
    "unknown",
]


def _mask_by_frame(instance_masks):
    return {record["frame_id"]: record["mask"] for record in instance_masks}


def _annotated_image(image, visible_instances, target_id):
    annotated = image.copy()
    for instance in visible_instances:
        mask = instance["mask"]
        coordinates = cv2.findNonZero(mask.astype(np.uint8))
        if coordinates is None:
            continue
        x, y, width, height = cv2.boundingRect(coordinates)
        is_target = instance["instance_id"] == target_id
        color = (255, 0, 0) if is_target else (255, 255, 255)
        thickness = 4 if is_target else 2
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, thickness)
        label = instance["instance_id"]
        text_y = max(18, y - 6)
        cv2.putText(annotated, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(annotated, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return annotated


def _confidence(value):
    try:
        return float(np.clip(float(value), 0.0, 1.0))
    except (TypeError, ValueError):
        return 0.0


def _visible_asset_catalog(visible_instances, replacement_assets, *, include_paths):
    catalog = []
    component_ids = {}
    for instance in visible_instances:
        instance_id = instance["instance_id"]
        item = {"instance_id": instance_id, "category": instance["category"]}
        asset = replacement_assets.get(instance_id) or {}
        if asset.get("status") == "replaced":
            names = [name for name in asset.get("parts") or [] if isinstance(name, str) and name.strip()]
            item["part_names"] = names
            component_ids[instance_id] = {component_id(instance_id, name) for name in names}
            if include_paths:
                paths = asset.get("replace_paths") or {}
                for key in ("program", "catalog"):
                    if paths.get(key):
                        item[f"{key}_path"] = paths[key]
        catalog.append(item)
    return catalog, component_ids


def _validated_component(value, owner_id, component_ids):
    if isinstance(value, str) and value in component_ids.get(owner_id, ()):
        return value
    return None


def infer_instance_relationships(
    deduplicated_all_masks,
    all_optimal_frame_ids,
    categories_and_relations,
    colors,
    client,
    output_path,
    *,
    replacement_assets=None,
):
    instances = []
    for category, category_masks in deduplicated_all_masks.items():
        for instance_index, (instance_masks, optimal_frame_id) in enumerate(zip(
            category_masks,
            all_optimal_frame_ids[category],
        )):
            instances.append({
                "instance_id": make_instance_id(category, instance_index),
                "category": category,
                "masks": _mask_by_frame(instance_masks),
                "optimal_frame_id": optimal_frame_id,
            })
    backend = getattr(client, "backend", "deepseek")
    replacement_assets = replacement_assets or {}
    known_ids = {instance["instance_id"] for instance in instances}
    relationships = {}
    output_directory = os.path.join(output_path, "relations")
    os.makedirs(output_directory, exist_ok=True)
    system_prompt = (
        "You infer physical support and attachment relationships for compositional indoor 3D reconstruction. "
        "Identify the target's load-bearing base, feet, or attachment and what they connect to. "
        "Use visible contact and spatial layout rather than object category alone. "
        "The red bounding box marks the target instance; white boxes mark other instances. "
        "Use supported_by_other_objects only when the target's bottom clearly rests on another object's top surface. "
        "Merely touching, leaning against, being inside, or being near another object does not count. "
        "Never use an object as support merely because it is large, and never infer support between fragments "
        "of one larger object. Avoid same-category support unless two complete objects are unambiguously stacked. "
        "A chair on a carpet is supported_by_floor, not supported_by_other_objects. "
        "Use attached_to_other_objects when the target hangs from another object's hook, rail, handle or similar component. "
        "For additional verified-looking contacts, propose touching or leans_against separately from the primary relation. "
        "Return unknown rather than guessing when contact or the supporting instance is unclear."
    )
    for target in instances:
        instance_id = target["instance_id"]
        manual_relationship = normalize_relationship(categories_and_relations.get(target["category"]))
        if manual_relationship is not None and manual_relationship not in {"supported_by_other_objects", "attached_to_other_objects"}:
            relationships[instance_id] = {
                "instance_id": instance_id,
                "relationship": manual_relationship,
                "support_instance_id": None,
                "confidence": 1.0,
                "source": "manual",
            }
            continue
        frame_id = target["optimal_frame_id"]
        visible_instances = []
        for instance in instances:
            mask = instance["masks"].get(frame_id)
            if mask is not None and mask.sum() >= 50:
                visible_instances.append({
                    "instance_id": instance["instance_id"],
                    "category": instance["category"],
                    "mask": mask,
                })
        annotated = _annotated_image(colors[frame_id], visible_instances, instance_id)
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", instance_id)
        cv2.imwrite(
            os.path.join(output_directory, f"{safe_id}.jpg"),
            cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
        )
        visible_descriptions, component_ids = _visible_asset_catalog(
            visible_instances, replacement_assets, include_paths=backend == "codex",
        )
        user_prompt = f"""Determine the physical relationship of target {instance_id} ({target['category']}) in this annotated image.
Visible instances and exported sand3d parts: {json.dumps(visible_descriptions, ensure_ascii=False, separators=(',', ':'))}
For a component ID, concatenate the owning instance_id, "/" and one of that instance's exact part_names. Preserve the spelling, including suffixes. If no listed part clearly fits the captured contact, return null for the component and keep the object-level relation when it is clear. When program_path or catalog_path is given, use it to clarify what a listed part represents.
Use support_instance_id and support_component_id only for support or attachment to another object.
Choose exactly one relationship from: {json.dumps(SUPPORTED_RELATIONSHIPS)}.
- supported_by_floor: the target rests directly on the floor or on a carpet/rug. Look for the base or feet at floor level. If the contact is partly occluded, use this label only when the surrounding geometry resolves which surface carries the target.
- supported_by_other_objects: the target's bottom clearly rests on another complete object's top surface. Set support_instance_id to that object's ID and support_component_id to the listed part carrying the target if clear. Do not choose the same category or a fragment of the target itself.
- attached_to_other_objects: the target hangs from another complete object's hook, rail, handle or similar component. Set support_instance_id to the owning object's ID and support_component_id to the listed attachment part if clear. Do not use this for an ordinary bottom support.
- attached_to_wall: the target is mounted on a wall.
- embedded_in_wall: the target is structurally set into a wall, such as a door or window.
- hanging_from_ceiling: the target hangs directly from the ceiling.
For secondary_contacts, propose up to three clearly visible extra contacts in this frame. Use touching for an additional visible contact and leans_against for clear lateral bracing while the object rests on its primary support. Each item has type, target_instance_id, target_component_id (nullable), and reason. Omit the primary contact from this list.
- unknown: use when the supporting surface cannot be identified. For example, if the image cuts off a plant's pot base and the remaining context permits both floor and raised-surface support, return unknown with null support_instance_id and support_component_id. The label potted plant and the absence of a nearby detected support are insufficient evidence of floor contact.
- none: use only when visible evidence establishes that none of the listed support or attachment relationships applies. Use unknown for missing evidence.
Output format: {{"instance_id": "{instance_id}", "relationship": "...", "support_instance_id": null, "support_component_id": null, "confidence": 0.0, "secondary_contacts": []}}."""
        result = client.complete_json(
            system_prompt,
            user_prompt,
            images=[annotated],
            max_tokens=1024, task="relation",
        )
        relationship = normalize_relationship(result.get("relationship"))
        if manual_relationship in {"supported_by_other_objects", "attached_to_other_objects"}:
            relationship = manual_relationship
        support_id = result.get("support_instance_id")
        object_relationship = relationship in {"supported_by_other_objects", "attached_to_other_objects"}
        if (not object_relationship or not isinstance(support_id, str)
                or support_id not in known_ids or support_id == instance_id):
            support_id = None
        if object_relationship and support_id is None:
            relationship = "unknown"
        support_component = _validated_component(
            result.get("support_component_id"), support_id, component_ids,
        )
        visible_ids = {item["instance_id"] for item in visible_instances}
        contacts = result.get("secondary_contacts")
        contacts = [
            {"type": item["type"], "target_instance_id": item["target_instance_id"],
             "target_component_id": _validated_component(
                 item.get("target_component_id"), item["target_instance_id"], component_ids,
             ),
             "evidence": {"source": "relation_inference", "frame_id": frame_id,
                          "reason": item["reason"]}}
            for item in (contacts if isinstance(contacts, list) else [])
            if isinstance(item, dict) and item.get("type") in ("touching", "leans_against")
            and isinstance(item.get("target_instance_id"), str)
            and item["target_instance_id"] in visible_ids - {instance_id}
            and isinstance(item.get("reason"), str) and item["reason"].strip()
        ][:3]
        relationships[instance_id] = {
            "instance_id": instance_id,
            "relationship": relationship,
            "support_instance_id": support_id,
            "proposed_support_component_id": support_component,
            "confidence": _confidence(result.get("confidence")),
            "source": backend if manual_relationship is None else f"manual+{backend}_target",
            "secondary_contacts": contacts,
        }
        if relationship == "attached_to_other_objects" and support_component:
            relationships[instance_id]["support_component_id"] = support_component
        print(f"[Relations] {relationships[instance_id]}")
    with open(os.path.join(output_path, "instance_relationships.json"), "w") as file:
        json.dump(relationships, file, indent=2, ensure_ascii=False)
    return relationships
