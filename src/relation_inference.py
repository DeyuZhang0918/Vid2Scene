import json
import os
import re

import cv2
import numpy as np

from src.relation_utils import make_instance_id, normalize_relationship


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


def infer_instance_relationships(
    deduplicated_all_masks,
    all_optimal_frame_ids,
    categories_and_relations,
    colors,
    client,
    output_path,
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
    known_ids = {instance["instance_id"] for instance in instances}
    relationships = {}
    output_directory = os.path.join(output_path, "relations")
    os.makedirs(output_directory, exist_ok=True)
    system_prompt = (
        "You infer physical support and attachment relationships for compositional indoor 3D reconstruction. "
        "Use visible contact and spatial layout rather than object category alone. "
        "The red bounding box marks the target instance; white boxes mark other instances. "
        "Use supported_by_other_objects only when the target's bottom clearly rests on another object's top surface. "
        "Merely touching, leaning against, being inside, or being near another object does not count. "
        "Never use an object as support merely because it is large, and never infer support between fragments "
        "of one larger object. Avoid same-category support unless two complete objects are unambiguously stacked. "
        "A chair on a carpet is supported_by_floor, not supported_by_other_objects. "
        "Use attached_to_other_objects when the target hangs from another object's hook, rail, handle or similar component. "
        "Support and attachment are the only final scene-graph edge types; when visible, provide a short part-name hint. "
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
        visible_descriptions = [
            {"instance_id": instance["instance_id"], "category": instance["category"]}
            for instance in visible_instances
        ]
        user_prompt = f"""Determine the physical relationship of target {instance_id} ({target['category']}) in this annotated image.
Visible instances: {json.dumps(visible_descriptions, ensure_ascii=False)}
Choose exactly one relationship from: {json.dumps(SUPPORTED_RELATIONSHIPS)}.
- supported_by_floor: the target rests directly on the floor or on a carpet/rug.
- supported_by_other_objects: the target's bottom clearly rests on another complete object's top surface; set support_instance_id to that object's ID and optionally support_part_hint to the visible supporting component (for example shelf, seat_cushion or tabletop). Do not choose the same category or a fragment of the target itself.
- attached_to_other_objects: the target hangs from another complete object's hook, rail, handle or similar component; set support_instance_id to the owning object's ID and attachment_part_hint to the component when visible. Do not use this for an ordinary bottom support.
- attached_to_wall: the target is mounted on a wall.
- embedded_in_wall: the target is structurally set into a wall, such as a door or window.
- hanging_from_ceiling: the target hangs directly from the ceiling.
Use none for a freestanding object not directly supported by the floor, and unknown when uncertain.
Output format: {{"instance_id": "{instance_id}", "relationship": "...", "support_instance_id": null, "support_part_hint": null, "attachment_part_hint": null, "confidence": 0.0}}."""
        result = client.complete_json(
            system_prompt,
            user_prompt,
            images=[annotated],
            max_tokens=1024,
        )
        relationship = normalize_relationship(result.get("relationship"))
        if manual_relationship in {"supported_by_other_objects", "attached_to_other_objects"}:
            relationship = manual_relationship
        support_id = result.get("support_instance_id")
        if support_id not in known_ids or support_id == instance_id:
            support_id = None
        if relationship in {"supported_by_other_objects", "attached_to_other_objects"} and support_id is None:
            relationship = "unknown"
        relationships[instance_id] = {
            "instance_id": instance_id,
            "relationship": relationship,
            "support_instance_id": support_id,
            "support_part_hint": result.get("support_part_hint") if isinstance(result.get("support_part_hint"), str) else None,
            "attachment_part_hint": result.get("attachment_part_hint") if isinstance(result.get("attachment_part_hint"), str) else None,
            "confidence": _confidence(result.get("confidence")),
            "source": "deepseek" if manual_relationship is None else "manual+deepseek_target",
        }
        print(f"[Relations] {relationships[instance_id]}")
    with open(os.path.join(output_path, "instance_relationships.json"), "w") as file:
        json.dump(relationships, file, indent=2, ensure_ascii=False)
    return relationships
