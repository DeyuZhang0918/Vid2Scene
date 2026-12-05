"""Sampling-based mesh/room diagnostics with explicit open-mesh limitations.

AABBs are only a broad phase. Closed collision proxies use signed distances;
open meshes use nearest-surface distances plus ray parity and are never treated
as exact solids. The internal scene is Z-up and calibrated in metres.
"""

from dataclasses import asdict, dataclass
import hashlib
import itertools

import numpy as np
import trimesh

from src.physical_contacts import proximity_query_batches
from src.room_structure_generation import room_wall_specs


PHYSICS_SCHEMA_VERSION = 2


@dataclass
class PhysicsConfig:
    surface_spacing: float = 0.025
    max_surface_samples: int = 5000
    max_vertex_samples: int = 1500
    contact_tolerance: float = 0.012
    significant_penetration: float = 0.03
    significant_contact_area: float = 0.001
    room_tolerance: float = 0.02
    room_significant_violation: float = 0.04
    support_contact_height: float = 0.035
    max_witnesses: int = 5


def _collision_proxy(mesh):
    proxy = mesh.copy()
    proxy.remove_infinite_values()
    if len(proxy.vertices) == 0 or len(proxy.faces) == 0:
        return proxy
    proxy.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=6)
    proxy.remove_unreferenced_vertices()
    return proxy


def _seed(label):
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "little")


def _sampling_mesh(mesh):
    """Order vertices and triangles by their geometry before drawing seeded samples."""
    vertices = np.asarray(mesh.vertices)
    # Use a 0.1 mm grid for ordering to absorb GLB round-off. Sample the original coordinates.
    rounded = np.round(vertices, decimals=4)
    order = np.lexsort((*vertices[:, ::-1].T, *rounded[:, ::-1].T))
    vertices = vertices[order]
    # Coincident corners on different parts must have the same rank.
    unique = np.r_[True, np.any(vertices[1:] != vertices[:-1], axis=1)]
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.cumsum(unique) - 1
    # Normalize each triangle's corner order as well as the order across triangles.
    # This mesh is for sampling only. The signed-distance queries retain the original winding.
    faces = np.sort(rank[mesh.faces], axis=1)
    faces = faces[np.lexsort(faces[:, ::-1].T)]
    return trimesh.Trimesh(vertices=vertices[unique], faces=faces, process=False)


def _samples(mesh, label, config, include_vertices=False):
    count = int(np.clip(
        np.ceil(float(mesh.area) / max(config.surface_spacing ** 2, 1e-9)),
        256, config.max_surface_samples,
    ))
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=_seed(label))
    if include_vertices and len(mesh.vertices):
        vertices = np.asarray(mesh.vertices)
        stride = max(1, int(np.ceil(len(vertices) / config.max_vertex_samples)))
        points = np.vstack([points, vertices[::stride]])
    return np.asarray(points, dtype=np.float64), float(mesh.area) / count


def _point_segment_distance(points, segments):
    distance = np.full(len(points), np.inf)
    for start, end in segments:
        vector = end - start
        length2 = float(np.dot(vector, vector))
        if length2 <= 1e-16:
            candidate = np.linalg.norm(points - start, axis=1)
        else:
            fraction = np.clip(np.sum((points - start) * vector, axis=1) / length2, 0.0, 1.0)
            candidate = np.linalg.norm(points - (start + fraction[:, None] * vector), axis=1)
        distance = np.minimum(distance, candidate)
    return distance


def _inside_polygon(points, polygon):
    polygon = np.asarray(polygon, dtype=np.float64)
    inside = np.zeros(len(points), dtype=bool)
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        crosses = (start[1] > points[:, 1]) != (end[1] > points[:, 1])
        if abs(end[1] - start[1]) <= 1e-15:
            continue
        x_intersection = (end[0] - start[0]) * (points[:, 1] - start[1]) / (end[1] - start[1]) + start[0]
        inside ^= crosses & (points[:, 0] < x_intersection)
    return inside


def _selected_support_surface(record):
    support = record.get("support") or {}
    placement = support.get("placement") or {}
    selected_id = support.get("support_surface_id") or placement.get("assigned_surface_id")
    candidates = []
    if isinstance(placement.get("surface"), dict):
        candidates.append(placement["surface"])
    candidates.extend(placement.get("candidates") or [])
    selected = placement.get("selected_surface")
    if isinstance(selected, dict):
        candidates.append(selected)
    for surface in candidates:
        if surface.get("id") == selected_id and surface.get("footprint") is not None:
            return surface
    return None


def _support_contact_mask(points, target_record, config):
    surface = _selected_support_surface(target_record)
    if surface is None:
        return np.zeros(len(points), dtype=bool)
    polygon = np.asarray(surface["footprint"], dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
        return np.zeros(len(points), dtype=bool)
    plane_z = float(surface.get("z_use", surface.get("z", 0.0)))
    xy = points[:, :2]
    edges = [(polygon[index], polygon[(index + 1) % len(polygon)]) for index in range(len(polygon))]
    near_xy = _inside_polygon(xy, polygon) | (
        _point_segment_distance(xy, edges) <= config.contact_tolerance
    )
    return near_xy & (np.abs(points[:, 2] - plane_z) <= config.support_contact_height)


def _part_depth(part, points, closed):
    depths = []
    for batch in proximity_query_batches(part, points):
        if closed:
            depth = trimesh.proximity.signed_distance(part, batch)
        else:
            _, distance, _ = trimesh.proximity.closest_point(part, batch)
            depth = np.where(part.contains(batch), distance, -distance)
        depths.append(depth)
    return np.concatenate(depths)


def _depth_in_parts(points, parts):
    """Maximum penetration depth, with queries limited to each part's bounds."""
    best = np.full(len(points), -np.inf)
    methods = []
    reliable = True
    limitations = []
    for part in parts:
        try:
            closed = part.is_watertight and part.is_winding_consistent and len(part.faces) > 0
            lower, upper = part.bounds
            inside_bounds = np.all((points >= lower) & (points <= upper), axis=1)
            if inside_bounds.any():
                depth = _part_depth(part, points[inside_bounds], closed)
                best[inside_bounds] = np.maximum(best[inside_bounds], depth)
            methods.append("sdf" if closed else "nearest_surface_ray_parity_open_mesh")
            if not closed:
                reliable = False
                limitations.append("Open/inconsistent proxy: inside and depth use estimated ray parity.")
        except Exception as error:
            limitations.append(f"Distance query failed: {error!r}")
            reliable = False
    if not methods:
        return best, "unavailable", False, limitations
    method = "sdf" if methods and all(value == "sdf" for value in methods) else "hybrid_open_mesh_estimate"
    return best, method, reliable, limitations


def _witnesses(points, depths, maximum):
    if len(points) == 0:
        return []
    count = min(maximum, len(points))
    indices = np.argsort(depths)[-count:][::-1]
    return [
        {"point": points[index].round(6).tolist(), "depth": round(float(depths[index]), 6)}
        for index in indices
    ]


def _geometry(instance_id, record, actual_nodes, config):
    parts = []
    for part_record in record.get("parts") or []:
        node = actual_nodes.get(part_record.get("source_node"))
        if node is None or node.get("mesh") is None:
            continue
        proxy = _collision_proxy(node["mesh"])
        if len(proxy.faces) and np.isfinite(proxy.area) and proxy.area > 1e-12:
            parts.append(proxy)
    if not parts:
        raise ValueError(f"No nonempty world mesh for {instance_id}")
    mesh = _sampling_mesh(trimesh.util.concatenate(parts))
    points, weight = _samples(mesh, instance_id, config)
    room_points, _ = _samples(mesh, instance_id + ":room", config, include_vertices=True)
    return {
        "parts": parts, "bounds": mesh.bounds, "points": points,
        "point_area": weight, "room_points": room_points, "area": float(mesh.area),
    }


def _pair_check(first_id, first, second_id, second, records, config):
    lower = np.maximum(first["bounds"][0], second["bounds"][0])
    upper = np.minimum(first["bounds"][1], second["bounds"][1])
    if np.any(upper <= lower + config.contact_tolerance):
        return None
    directional = []
    all_limitations = []
    methods = set()
    reliable = True
    supported_target = None
    if (records[first_id].get("support") or {}).get("support_instance_id") == second_id:
        supported_target = first_id
    elif (records[second_id].get("support") or {}).get("support_instance_id") == first_id:
        supported_target = second_id
    for source_id, source, target_id, target in (
        (first_id, first, second_id, second),
        (second_id, second, first_id, first),
    ):
        points = source["points"]
        depths, method, direction_reliable, limitations = _depth_in_parts(points, target["parts"])
        methods.add(method)
        reliable = reliable and direction_reliable
        all_limitations.extend(limitations)
        valid = np.isfinite(depths)
        penetrating = valid & (depths > config.contact_tolerance)
        if supported_target is not None:
            exempt = _support_contact_mask(points, records[supported_target], config)
            penetrating &= ~exempt
        indices = np.where(penetrating)[0]
        if len(indices):
            directional.append({
                "source": source_id, "target": target_id,
                "max_depth": float(np.max(depths[indices])),
                "penetrating_surface_area": float(len(indices) * source["point_area"]),
                "penetrating_samples": int(len(indices)),
                "witnesses": _witnesses(points[indices], depths[indices], config.max_witnesses),
            })
    result = {
        "first": first_id, "second": second_id,
        "method": sorted(methods), "closed_mesh_sdf": reliable,
        "sample_counts": {first_id: len(first["points"]), second_id: len(second["points"])},
        "directions": directional, "limitations": sorted(set(all_limitations)),
        "status": "no_surface_penetration_detected",
    }
    if not directional:
        if not reliable:
            result["status"] = "no_penetration_detected_with_open_mesh_limitations"
        return result
    result["max_depth"] = max(item["max_depth"] for item in directional)
    result["penetrating_surface_area"] = sum(item["penetrating_surface_area"] for item in directional)
    result["witnesses"] = [witness for item in directional for witness in item["witnesses"]][:config.max_witnesses]
    significant = (
        result["max_depth"] >= config.significant_penetration
        and result["penetrating_surface_area"] >= config.significant_contact_area
    )
    result["status"] = (
        "interpenetration" if significant and reliable
        else "possible_interpenetration" if significant
        else "contact_or_minor_overlap"
    )
    return result


def _room_check(instance_id, record, geometry, room, config):
    bounds = np.asarray(room.get("floor_xy_bounds"), dtype=np.float64)
    height = float(room.get("height") or 0.0)
    if bounds.shape != (2, 2) or height <= 0:
        raise ValueError("Metric AABB room bounds and height are required")
    points = geometry["room_points"]
    depth = np.zeros(len(points))
    labels = np.full(len(points), "", dtype=object)
    boundary_depths = {}
    layout = room.get("footprint_xy")
    if layout:
        outside = ~_inside_polygon(points[:, :2], layout)
        distance = np.full(len(points), np.inf)
        for segment in room["wall_segments"]:
            endpoints = np.asarray([segment["start"], segment["end"]])
            near = _point_segment_distance(points[:, :2], [endpoints])
            update = outside & (near < distance)
            distance[update] = near[update]
            labels[update] = segment["id"]
        depth[outside] = distance[outside]
    else:
        for axis, name in ((0, "x"), (1, "y")):
            for side, values in (("min", bounds[0, axis] - points[:, axis]), ("max", points[:, axis] - bounds[1, axis])):
                boundary_depths[f"{name}_{side}"] = values
                update = values > depth
                depth[update] = values[update]
                labels[update] = f"{name}_{side}"
    structure = record.get("structure") or {}
    wall_id = structure.get("wall_id")
    wall = room_wall_specs(room).get(wall_id) if record.get("kind") == "structure" else None
    if wall is not None:
        thickness = float(room.get("wall_thickness") or 0.0)
        projection = (structure.get("projection_correction") or {}).get("interior_projection", 0.15)
        normal = (points - wall["origin"]) @ wall["inward"]
        tangent = points[:, 1 - wall["axis"]]
        allowed = ((normal >= -thickness - config.room_tolerance)
                   & (normal <= float(projection) + config.room_tolerance)
                   & (tangent >= wall["span"][0] - config.room_tolerance)
                   & (tangent <= wall["span"][1] + config.room_tolerance))
        depth[(labels == wall_id) & allowed] = 0.0
        if wall_id in boundary_depths:
            boundary_depths[wall_id] = np.where(allowed, 0.0, boundary_depths[wall_id])
    if layout:
        boundary_depths.update({str(label): depth[labels == label] for label in np.unique(labels) if label})
    for side, values in (("floor", -points[:, 2]), ("ceiling", points[:, 2] - height)):
        boundary_depths[side] = values
        update = values > depth
        depth[update] = values[update]
        labels[update] = side
    indices = np.where(depth > config.room_tolerance)[0]
    if not len(indices):
        return None
    significant = float(np.max(depth[indices])) >= config.room_significant_violation
    return {
        "code": "physics_room_violation", "instance_id": instance_id,
        "other_instance_id": None, "max_depth": float(np.max(depth[indices])),
        "boundary_depths": {side: float(values.max()) for side, values in boundary_depths.items()
                            if len(values) and values.max() > config.room_tolerance},
        "penetrating_surface_area": None,
        "severity": "error" if significant else "warning",
        "blocking": bool(significant), "method": "world_surface_and_vertex_samples",
        "sample_count": len(points), "closed_mesh_sdf": None,
        "witnesses": [
            {"point": points[index].round(6).tolist(), "depth": round(float(depth[index]), 6),
             "boundary": str(labels[index])}
            for index in indices[np.argsort(depth[indices])[-config.max_witnesses:][::-1]]
        ],
        "limitations": ["Room boundary estimates require captured evidence for geometry or object corrections."],
    }


def analyze_scene_physics(state, actual_nodes, config=None):
    """Analyze actual Z-up world meshes; returned content is JSON serializable."""
    config = config or PhysicsConfig()
    report = {
        "schema_version": PHYSICS_SCHEMA_VERSION, "coordinate_system": "internal_z_up",
        "length_unit": state.get("length_unit"), "config": asdict(config),
        "status": "completed", "objects": {}, "pair_checks": [], "issues": [],
        "limitations": [], "failures": [],
    }
    if state.get("length_unit") not in {"meter", "metre", "m"}:
        report["status"] = "skipped_requires_metric_scale"
        report["limitations"].append("Metric collision thresholds require an applied metric-scale calibration.")
        return report
    geometry = {}
    room = state.get("room") or {}
    for instance_id, record in (state.get("objects") or {}).items():
        try:
            geometry[instance_id] = _geometry(instance_id, record, actual_nodes, config)
            report["objects"][instance_id] = {
                "parts": len(geometry[instance_id]["parts"]),
                "closed_parts": sum(part.is_watertight and part.is_winding_consistent for part in geometry[instance_id]["parts"]),
                "surface_samples": len(geometry[instance_id]["points"]),
                "room_samples": len(geometry[instance_id]["room_points"]),
            }
            issue = _room_check(instance_id, record, geometry[instance_id], room, config)
            if issue:
                report["issues"].append(issue)
        except Exception as error:
            report["failures"].append({"instance_id": instance_id, "error": repr(error)})
    broad_phase_candidates = 0
    for first_id, second_id in itertools.combinations(geometry, 2):
        first, second = geometry[first_id], geometry[second_id]
        if np.any(
            np.minimum(first["bounds"][1], second["bounds"][1])
            <= np.maximum(first["bounds"][0], second["bounds"][0]) + config.contact_tolerance
        ):
            continue
        broad_phase_candidates += 1
        try:
            pair = _pair_check(
                first_id, first, second_id, second, state["objects"], config,
            )
            if pair is None:
                continue
            report["pair_checks"].append(pair)
            if pair["status"] in {"interpenetration", "possible_interpenetration"}:
                report["issues"].append({
                    "code": "physics_object_interpenetration",
                    "instance_id": first_id, "other_instance_id": second_id,
                    "max_depth": pair["max_depth"],
                    "penetrating_surface_area": pair["penetrating_surface_area"],
                    "severity": "error" if pair["status"] == "interpenetration" else "warning",
                    "blocking": pair["status"] == "interpenetration",
                    "method": pair["method"], "sample_count": pair["sample_counts"],
                    "closed_mesh_sdf": pair["closed_mesh_sdf"],
                    "witnesses": pair["witnesses"], "limitations": pair["limitations"],
                })
        except Exception as error:
            report["failures"].append({"instance_id": first_id, "other_instance_id": second_id, "error": repr(error)})
    report["summary"] = {
        "objects": len(geometry), "broad_phase_candidates": broad_phase_candidates,
        "pairs_finely_checked": len(report["pair_checks"]),
        "high_confidence_violations": sum(issue["blocking"] for issue in report["issues"]),
        "estimated_or_minor_violations": sum(not issue["blocking"] for issue in report["issues"]),
        "query_failures": len(report["failures"]),
    }
    if report["failures"]:
        report["status"] = "completed_with_query_failures"
    elif any(not item["closed_mesh_sdf"] for item in report["pair_checks"]):
        report["status"] = "completed_with_open_mesh_estimates"
    return report


def physics_issue_key(issue):
    ids = tuple(sorted(value for value in (issue.get("instance_id"), issue.get("other_instance_id")) if value))
    return issue.get("code"), ids


def _boundary_depths(issue):
    if "boundary_depths" in issue:
        return issue["boundary_depths"]
    depths = {}
    for witness in issue.get("witnesses") or []:
        side = witness.get("boundary")
        if side:
            depths[side] = max(depths.get(side, 0.0), float(witness["depth"]))
    return depths


def compare_physics(current, parent):
    """Compare the same pair/boundary with the parent, including residual violations."""
    previous = {physics_issue_key(issue): issue for issue in (parent or {}).get("issues") or []}
    latest = {physics_issue_key(issue): issue for issue in (current or {}).get("issues") or []}
    comparisons = []
    for key in dict.fromkeys([*latest, *previous]):
        old, new = previous.get(key), latest.get(key)
        depth_before = float((old or {}).get("max_depth") or 0.0)
        depth_after = float((new or {}).get("max_depth") or 0.0)
        area_before = (old or {}).get("penetrating_surface_area")
        area_after = (new or {}).get("penetrating_surface_area")
        depth_delta = depth_after - depth_before
        area_delta = area_after - area_before if area_before is not None and area_after is not None else 0.0
        area_tolerance = max(0.01, 0.15 * (area_before or 0.0))
        before_boundaries = _boundary_depths(old or {})
        after_boundaries = _boundary_depths(new or {})
        worse_boundaries = sorted(
            side for side, depth in after_boundaries.items()
            if depth >= PhysicsConfig.room_significant_violation
            and depth > before_boundaries.get(side, 0.0) + 0.01
        ) if before_boundaries else []
        if new is None:
            status = "resolved"
        elif new.get("blocking") and (
            not (old or {}).get("blocking") or depth_delta > 0.01
            or area_delta > area_tolerance or worse_boundaries
        ):
            status = "blocking_regression"
        elif old is None or (old.get("blocking") and new.get("closed_mesh_sdf") is False):
            status = "estimate_requires_review"
        elif depth_delta < -0.01 or (area_delta < -area_tolerance and depth_delta <= 0.01):
            status = "improved"
        else:
            status = "inherited"
        comparisons.append({
            "status": status, "before": old, "after": new, "depth_delta": depth_delta,
            "penetrating_area_delta": area_delta if area_before is not None and area_after is not None else None,
            "worse_boundaries": worse_boundaries,
        })
    return comparisons


def physics_regressions(current, parent, comparisons=None):
    """Only new/worse high-confidence issues block; inherited issues stay visible."""
    if comparisons is None:
        comparisons = compare_physics(current, parent)
    regressions = [
        {**change["after"], "worse_boundaries": change["worse_boundaries"]}
        for change in comparisons if change["status"] == "blocking_regression"
    ]
    for failure in (current or {}).get("failures") or []:
        regressions.append({**failure, "code": "physics_query_failed", "blocking": True})
    return regressions
