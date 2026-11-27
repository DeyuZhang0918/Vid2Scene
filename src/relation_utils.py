import re


_RELATION_ALIASES = {
    "supported_by_floor": "supported_by_floor",
    "on_floor": "supported_by_floor",
    "attached_to_wall": "attached_to_wall",
    "on_wall": "attached_to_wall",
    "embedded_in_wall": "embedded_in_wall",
    "in_wall": "embedded_in_wall",
    "supported_by_other_objects": "supported_by_other_objects",
    "supported_by_object": "supported_by_other_objects",
    "supported_by_another_object": "supported_by_other_objects",
    "attached_to_other_objects": "attached_to_other_objects",
    "attached_to_object": "attached_to_other_objects",
    "hanging_from_other_objects": "attached_to_other_objects",
    "hanging_from_object": "attached_to_other_objects",
    "hanging_from_ceiling": "hanging_from_ceiling",
    "attached_to_ceiling": "hanging_from_ceiling",
    "none": "none",
    "unknown": "unknown",
}


def normalize_relationship(relationship):
    if relationship is None:
        return None
    normalized = re.sub(r"[^a-z0-9]+", "_", str(relationship).strip().lower()).strip("_")
    return _RELATION_ALIASES.get(normalized, normalized)


def make_instance_id(category, instance_index):
    return f"{category}:{instance_index}"
