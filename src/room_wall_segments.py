"""Finite Z-up wall faces for semantic binding in rectangular and polygonal rooms."""

import re

import numpy as np


WALL_SIDES = ("x_min", "x_max", "y_min", "y_max")
WALL_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def wall_node_id(wall_id):
    if not isinstance(wall_id, str) or not WALL_ID.fullmatch(wall_id):
        raise ValueError(f"Invalid wall segment ID: {wall_id!r}")
    return f"room/wall_{wall_id}"


def wall_segments(room):
    """Return the explicit segments or derive finite segments for legacy rooms."""
    room = room or {}
    if "wall_segments" in room:
        return {segment["id"]: segment for segment in room["wall_segments"]}
    bounds = np.asarray(room.get("floor_xy_bounds"), dtype=float)
    result = {}
    for index, wall_id in enumerate(WALL_SIDES):
        axis = 0 if index < 2 else 1
        side = index % 2
        segment = {"id": wall_id, "nodes": [
            name for name in (room.get("nodes") or {})
            if name == f"wall_{index}" or name.startswith(f"wall_{index}_piece_")
        ]}
        if bounds.shape == (2, 2) and np.isfinite(bounds).all() and np.all(bounds[1] > bounds[0]):
            endpoints = bounds.copy()
            endpoints[:, axis] = bounds[side, axis]
            normal = np.eye(2)[axis] * (1 - 2 * side)
            segment.update(start=endpoints[0].tolist(), end=endpoints[1].tolist(), inward=normal.tolist())
        result[wall_id] = segment
    return result


def layout_wall_segments(layout, mesh_names):
    """Validate an offline layout against the actual exported wall nodes."""
    mesh_names = set(mesh_names)
    records = layout["walls"]
    segments, seen_nodes = {}, set()
    for record in records:
        wall_id = record["id"]
        wall_node_id(wall_id)
        start, end, inward = (np.asarray(record[key], dtype=float) for key in ("start", "end", "inward"))
        if not all(value.shape == (2,) and np.isfinite(value).all() for value in (start, end, inward)):
            raise ValueError(f"{wall_id}: invalid wall geometry")
        delta = end - start
        if not np.isclose(np.linalg.norm(inward), 1.) or np.linalg.norm(delta) < 1e-6 or abs(delta @ inward) > 1e-6:
            raise ValueError(f"{wall_id}: invalid tangent or inward normal")
        nodes = record["nodes"]
        if wall_id in segments or not nodes or set(nodes) & seen_nodes or not set(nodes) <= mesh_names:
            raise ValueError(f"{wall_id}: duplicate segment or invalid GLB wall nodes")
        seen_nodes.update(nodes)
        segments[wall_id] = {**record, "start": start.tolist(), "end": end.tolist(), "inward": inward.tolist()}
    if not segments:
        raise ValueError("Room layout has no wall segments")
    return list(segments.values())


def _binding_score(segment, bounds, explicit_layout):
    start, end, normal = (np.asarray(segment[key]) for key in ("start", "end", "inward"))
    center = bounds.mean(axis=0)
    tangent = (end - start) / np.linalg.norm(end - start)
    relative = center - start
    length = np.linalg.norm(end - start)
    along = relative @ tangent
    closest = start + np.clip(along, 0., length) * tangent
    half_extent = (bounds[1] - bounds[0]) / 2
    if not explicit_layout:
        return float(np.linalg.norm(center - closest))
    # Compare the projected object's back face to this wall and penalize
    # centers beyond the segment. This disambiguates short return faces.
    gap = abs(relative @ normal - half_extent @ np.abs(normal))
    outside = max(-along, along - length, 0.)
    return float(np.hypot(gap, outside))


def bind_wall_segment(record, room, *, legacy=False):
    """Resolve an explicit segment, a preserved opening, or a finite mesh-based target."""
    room = room or {}
    support = record.get("support") or {}
    structure = record.get("structure") or {}
    explicit_layout = "wall_segments" in room and not legacy
    segments = wall_segments(room if not legacy else {"floor_xy_bounds": room.get("floor_xy_bounds")})
    assigned = structure.get("wall_id") or support.get("wall_id")
    if explicit_layout and record.get("kind") == "structure":
        matches = [wall_id for wall_id, segment in segments.items()
                   if any(item.get("structure_id") == record.get("instance_id") for item in segment.get("openings") or [])]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return None
    if assigned in segments:
        return assigned
    if explicit_layout and support.get("wall_binding_status") == "unresolved":
        return None
    if assigned and (not explicit_layout or assigned not in WALL_SIDES):
        return None
    bounds = np.asarray(record.get("world_bounds"), dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        return None
    if legacy:
        center = bounds[:, :2].mean(axis=0)
        return min(
            ((abs(float((center - segment["start"]) @ np.asarray(segment["inward"]))), wall_id)
             for wall_id, segment in segments.items() if "start" in segment),
            default=(0., None),
        )[1]
    choices = [(_binding_score(segment, bounds[:, :2], explicit_layout), wall_id)
               for wall_id, segment in segments.items() if "start" in segment]
    return min(choices, default=(0., None))[1]
