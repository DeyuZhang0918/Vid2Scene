"""Validated, bounded placement/room/size operations proposed by a Planner."""

from pathlib import Path

import numpy as np


DIMENSION_KEYS = ("width", "depth", "height")


def _physics_for(assessment):
    value = assessment.get("physics")
    return value if isinstance(value, dict) else {}


def placement_operation(scene_dir, state, assessment, decision, source_report):
    """Return one bounded operation; ``None`` means an explicit no-change decision."""
    if not isinstance(decision, dict):
        raise ValueError("Placement decision must be a JSON object")
    instance_id = assessment["instance_id"]
    record = state["objects"][instance_id]
    action = decision.get("action")
    if action == "none":
        return None
    evidence = decision.get("evidence") or []
    rationale = decision.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Placement decision needs an evidence-based rationale")
    if action == "axis_permutation":
        if record.get("category", "").strip().lower() not in {"pillow", "cushion", "throw pillow", "throw cushion"}:
            raise ValueError("Axis permutation is restricted to pillows/cushions")
        previous = (record.get("asset") or {}).get("target") or {}
        if not all(key in previous for key in DIMENSION_KEYS):
            raise ValueError("Axis permutation needs a complete current target")
        old = np.array([float(previous[key]) for key in DIMENSION_KEYS])
        if not np.isfinite(old).all() or np.any(old <= 0.02) or abs(old[1] - old[2]) <= 1e-6:
            raise ValueError("Axis permutation needs distinct, positive depth and height")
        corrected = dict(previous)
        corrected["depth"] = float(previous["height"])
        corrected["height"] = float(previous["depth"])
        return {
            "op": "set_asset_axis_permutation", "instance_id": instance_id,
            "target": corrected, "reason": rationale, "evidence": evidence,
        }
    if action == "structure":
        if record.get("kind") != "structure" or not record.get("asset"):
            raise ValueError("Only editable door/window assets accept structure geometry correction")
        structure = record.get("structure") or {}
        wall_id = structure.get("wall_id")
        if wall_id not in {"x_min", "x_max", "y_min", "y_max"}:
            raise ValueError("Structure correction needs a frozen wall assignment")
        axis = 0 if wall_id.startswith("x_") else 1
        tangent = 1 - axis
        bounds = np.asarray(record["world_bounds"], dtype=np.float64)
        old_width = float(bounds[1, tangent] - bounds[0, tangent])
        old_height = float(bounds[1, 2] - bounds[0, 2])
        opening = decision.get("opening") or {}
        if not isinstance(opening, dict):
            raise ValueError("Structure opening correction must be an object")
        width = float(opening.get("world_width") or old_width)
        height = float(opening.get("world_height") or old_height)
        center = float(opening.get("center_u") or bounds[:, tangent].mean())
        bottom = float(opening.get("bottom_z") or bounds[0, 2])
        top = float(opening.get("top_z") or (bottom + height))
        height = top - bottom
        if not np.isfinite([width, height, center, bottom, top]).all() or width <= 0 or height <= 0:
            raise ValueError("Structure opening dimensions must be finite and positive")
        occluded_completion = decision.get("allow_occluded_completion") is True
        if occluded_completion and (
            record.get("category") != "window"
            or opening.get("top_z") is None
            or len({str(Path(path).resolve()) for path in evidence}) < 2
        ):
            raise ValueError("Large occluded-window completion needs explicit bounds and two distinct real views")
        if not 0.5 <= width / old_width <= 1.5:
            raise ValueError("Structure width correction exceeds the 0.50..1.50 bound")
        height_limit = 3.0 if occluded_completion else 1.5
        if not 0.6 <= height / old_height <= height_limit:
            raise ValueError(f"Structure height correction exceeds the 0.60..{height_limit:.1f} bound")
        depth = decision.get("depth")
        if depth is not None:
            depth = float(depth)
            if not np.isfinite(depth) or not 0.04 <= depth <= (0.20 if record["category"] == "door" else 0.35):
                raise ValueError("Structure depth is outside the supported metric bounds")
        projection = float(decision.get("interior_projection", 0.04))
        if not np.isfinite(projection) or not 0.0 <= projection <= 0.12:
            raise ValueError("Structure interior projection must be in [0, 0.12] m")
        previous = record["asset"].get("target") or {}
        if not all(key in previous for key in DIMENSION_KEYS):
            raise ValueError("Structure correction needs the complete canonical target")
        target = dict(previous)
        target["width"] = float(previous["width"]) * width / old_width
        target["height"] = float(previous["height"]) * height / old_height
        if depth is not None:
            target["depth"] = depth
        operation = {
            "op": "set_structure_geometry", "instance_id": instance_id,
            "opening": {
                "world_width": width, "world_height": height,
                "center_u": center, "bottom_z": bottom, "top_z": top,
            },
            "depth": depth, "interior_projection": projection,
            "asset_target": target, "allow_occluded_completion": occluded_completion,
            "reason": rationale, "evidence": evidence,
            "source": "reviewed_multiview_complete_structure_geometry",
        }
        return operation
    if action == "transform":
        if record.get("kind") == "structure":
            raise ValueError("Doors/windows use the structure action, not free transforms")
        translation = np.asarray(decision.get("translation") or [0, 0, 0], dtype=np.float64)
        yaw = float(decision.get("yaw_degrees") or 0.0)
        if translation.shape != (3,) or not np.isfinite(translation).all() or not np.isfinite(yaw):
            raise ValueError("Transform decision contains non-finite values")
        if np.linalg.norm(translation) <= 1e-8 and abs(yaw) <= 1e-8:
            raise ValueError("Empty transform is not a repair")
        if np.linalg.norm(translation[:2]) > 0.5 or abs(translation[2]) > 0.15 or abs(yaw) > 30:
            raise ValueError("Transform decision exceeds per-revision limits")
        relationship = (record.get("support") or {}).get("relationship")
        if relationship in {"on_floor", "supported_by_other_objects"} and abs(translation[2]) > 1e-9:
            raise ValueError("Floor/supported objects require tool-controlled Z placement")
        return {
            "op": "update_transform", "instance_id": instance_id,
            "translation": translation.tolist(), "yaw_degrees": yaw,
            "reason": rationale, "evidence": evidence,
        }
    if action == "resize":
        if record.get("kind") != "furniture" or not record.get("asset"):
            raise ValueError("Only editable furniture assets accept general size correction")
        target = decision.get("target") or {}
        previous = record["asset"].get("target") or {}
        if not all(key in target and key in previous for key in DIMENSION_KEYS):
            raise ValueError("Resize decision needs complete absolute canonical dimensions")
        old = np.array([float(previous[key]) for key in DIMENSION_KEYS])
        new = np.array([float(target[key]) for key in DIMENSION_KEYS])
        if not np.isfinite(new).all() or np.any(new <= 0.02) or np.any(old <= 1e-9):
            raise ValueError("Resize dimensions must be finite and positive")
        if np.any(new / old < 0.70) or np.any(new / old > 1.30):
            raise ValueError("Resize decision exceeds 0.70..1.30 per-axis bounds")
        corrected = dict(previous)
        corrected.update({key: float(target[key]) for key in DIMENSION_KEYS})
        return {
            "op": "set_asset_dimensions", "instance_id": instance_id,
            "target": corrected, "reason": rationale, "evidence": evidence,
        }
    if action == "room":
        side = decision.get("wall_side")
        if not side:
            witnesses = _physics_for(assessment).get("witnesses") or []
            side = next((item.get("boundary") for item in witnesses if item.get("boundary") in {
                "x_min", "x_max", "y_min", "y_max",
            }), None)
        if side not in {"x_min", "x_max", "y_min", "y_max"}:
            raise ValueError("Room repair needs one dominant AABB wall side")
        source = (source_report.get("sides") or {}).get(side) or {}
        if source.get("source") != "floor_fallback":
            raise ValueError(f"SAM-supported wall {side} cannot be moved solely because an object intersects it")
        bounds = np.asarray((state.get("room") or {}).get("floor_xy_bounds"), dtype=np.float64)
        object_bounds = np.asarray(record.get("world_bounds"), dtype=np.float64)
        if bounds.shape != (2, 2) or object_bounds.shape != (2, 3):
            raise ValueError("Room repair needs valid room/object world bounds")
        required = bounds.copy()
        axis = 0 if side.startswith("x_") else 1
        if side.endswith("min"):
            required[0, axis] = min(required[0, axis], float(object_bounds[0, axis]) - 0.05)
        else:
            required[1, axis] = max(required[1, axis], float(object_bounds[1, axis]) + 0.05)
        if np.allclose(required, bounds):
            raise ValueError("Requested room side does not require an outward correction")
        attached = [
            object_id for object_id, item in state["objects"].items()
            if (item.get("structure") or {}).get("wall_id") == side
        ]
        if attached and decision.get("move_attached_structures") is not True:
            raise ValueError(f"Planner must explicitly relocate attached structures while preserving projection: {attached}")
        return {
            "op": "repair_fallback_room_bounds", "instance_id": instance_id,
            "fallback_sides": [side], "required_bounds": required.tolist(),
            "move_attached_structures": bool(attached),
            "clearance": 0.01, "reason": rationale, "evidence": evidence,
        }
    raise ValueError(f"Unsupported placement action: {action}")
