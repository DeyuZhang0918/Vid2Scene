"""Validated placement, room, and size operations proposed by a Planner."""

import math
from pathlib import Path

import numpy as np

from src.room_structure_generation import room_wall_specs


DIMENSION_KEYS = ("width", "depth", "height")
ROTATION_KEYS = ("roll_degrees", "pitch_degrees", "yaw_degrees")
FLOOR_RELATIONSHIPS = {"on_floor", "supported_by_floor"}
UNRESOLVED_RELATIONSHIPS = {None, "none", "unknown"}
FLOOR_SUPPORT_TOLERANCE_M = 0.035


def floor_support_gap(state, record):
    """Return the signed gap above the exported floor for a metric furniture instance."""
    floor = ((state.get("room") or {}).get("nodes") or {}).get("floor") or {}
    floor_bounds = np.asarray(floor.get("world_bounds"), dtype=np.float64)
    bounds = np.asarray(record.get("world_bounds"), dtype=np.float64)
    if (
        state.get("length_unit") not in {"meter", "metre", "m"}
        or record.get("kind") != "furniture"
        or floor_bounds.shape != (2, 3)
        or bounds.shape != (2, 3)
        or not np.isfinite(floor_bounds).all()
        or not np.isfinite(bounds).all()
    ):
        return None
    return float(bounds[0, 2] - floor_bounds[1, 2])


def validate_floor_support_operation(scene_dir, state, record, operation):
    gap = floor_support_gap(state, record)
    relationship = (record.get("support") or {}).get("relationship")
    if relationship not in UNRESOLVED_RELATIONSHIPS | FLOOR_RELATIONSHIPS:
        raise ValueError("Floor support repair requires an unresolved or existing floor relation")
    if gap is None:
        raise ValueError("Floor support repair needs an exported metric floor")
    if relationship in FLOOR_RELATIONSHIPS and abs(gap) <= FLOOR_SUPPORT_TOLERANCE_M:
        raise ValueError("Existing floor support is already seated")
    evidence = operation.get("evidence")
    color_dir = (Path(scene_dir) / "color").resolve()
    frames = {
        Path(path).resolve() for path in evidence
        if isinstance(path, str) and Path(path).is_file()
        and Path(path).resolve().parent == color_dir and Path(path).stem.isdecimal()
        and Path(path).suffix.lower() in {".jpg", ".jpeg", ".png"}
    } if isinstance(evidence, list) else set()
    reason = operation.get("reason")
    if not isinstance(reason, str) or not reason.strip() or not frames:
        raise ValueError("Floor support repair must cite a captured color frame and a rationale")


def transform_parameters(operation):
    """Parse XYZ translation and world X, Y, Z rotation angles in degrees."""
    delta = operation.get("translation")
    translation = np.asarray([0, 0, 0] if delta is None else delta, dtype=np.float64)
    angles = [float(value) if (value := operation.get(key)) is not None else 0.0 for key in ROTATION_KEYS]
    if translation.shape != (3,) or not np.isfinite(translation).all() or not np.isfinite(angles).all():
        raise ValueError("Transform values must be finite")
    return translation, [math.remainder(angle, 360.0) for angle in angles]


def _physics_for(assessment):
    value = assessment.get("physics")
    return value if isinstance(value, dict) else {}


def placement_operation(scene_dir, state, assessment, decision, source_report):
    """Return one validated operation or None for an explicit no-change decision."""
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
    if action == "floor_support":
        operation = {
            "op": "set_floor_support", "instance_id": instance_id,
            "reason": rationale, "evidence": evidence,
        }
        validate_floor_support_operation(scene_dir, state, record, operation)
        return operation
    if action == "axis_permutation":
        if record.get("category", "").strip().lower() not in {"pillow", "cushion", "throw pillow", "throw cushion"}:
            raise ValueError("Axis permutation is restricted to pillows/cushions")
        previous = (record.get("asset") or {}).get("target") or {}
        if not all(key in previous for key in DIMENSION_KEYS):
            raise ValueError("Axis permutation needs a complete current target")
        old = np.array([float(previous[key]) for key in DIMENSION_KEYS])
        if not np.isfinite(old).all() or np.any(old <= 0) or abs(old[1] - old[2]) <= 1e-6:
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
        wall = room_wall_specs(state["room"]).get(wall_id)
        if wall is None:
            raise ValueError("Structure correction needs a frozen wall assignment")
        axis = wall["axis"]
        tangent = 1 - axis
        bounds = np.asarray(record["world_bounds"], dtype=np.float64)
        old_width = float(bounds[1, tangent] - bounds[0, tangent])
        old_height = float(bounds[1, 2] - bounds[0, 2])
        opening = decision.get("opening") or {}
        if not isinstance(opening, dict):
            raise ValueError("Structure opening correction must be an object")
        width = float(opening["world_width"] if opening.get("world_width") is not None else old_width)
        height = float(opening["world_height"] if opening.get("world_height") is not None else old_height)
        center = float(opening["center_u"] if opening.get("center_u") is not None else bounds[:, tangent].mean())
        bottom = float(opening["bottom_z"] if opening.get("bottom_z") is not None else bounds[0, 2])
        top = float(opening["top_z"] if opening.get("top_z") is not None else bottom + height)
        height = top - bottom
        if not np.isfinite([width, height, center, bottom, top]).all() or width <= 0 or height <= 0:
            raise ValueError("Structure opening dimensions must be finite and positive")
        if center - width * 0.5 < wall["span"][0] - 1e-6 or center + width * 0.5 > wall["span"][1] + 1e-6:
            raise ValueError("Corrected opening lies outside its wall segment")
        occluded_completion = decision.get("allow_occluded_completion") is True
        if occluded_completion and (
            record.get("category") != "window"
            or opening.get("top_z") is None
            or len({str(Path(path).resolve()) for path in evidence}) < 2
        ):
            raise ValueError("Occluded-window completion needs explicit bounds and two distinct real views")
        depth = decision.get("depth")
        if depth is not None:
            depth = float(depth)
            if not np.isfinite(depth) or depth <= 0:
                raise ValueError("Structure depth must be finite and positive")
        projection = float(decision.get("interior_projection", 0.04))
        if not np.isfinite(projection) or projection < 0.0:
            raise ValueError("Structure interior projection must be finite and nonnegative")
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
        translation, angles = transform_parameters(decision)
        if not (np.any(translation) or any(angles)):
            raise ValueError("Empty transform is not a repair")
        return {
            "op": "update_transform", "instance_id": instance_id,
            "translation": translation.tolist(), **dict(zip(ROTATION_KEYS, angles)),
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
        if not np.isfinite([old, new]).all() or np.any(new <= 0) or np.any(old <= 0):
            raise ValueError("Resize dimensions must be finite and positive")
        corrected = dict(previous)
        corrected.update({key: float(target[key]) for key in DIMENSION_KEYS})
        return {
            "op": "set_asset_dimensions", "instance_id": instance_id,
            "target": corrected, "reason": rationale, "evidence": evidence,
        }
    if action == "room":
        if (state.get("room") or {}).get("footprint_xy"):
            raise ValueError("AABB side repair cannot modify a fitted room perimeter")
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
