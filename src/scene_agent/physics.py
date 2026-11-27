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


def _depth_in_parts(points, parts):
    """Maximum depth in any disjoint solid part; positive means inside."""
    best = np.full(len(points), -np.inf)
    methods = []
    reliable = True
    limitations = []
    for part in parts:
        try:
            if part.is_watertight and part.is_winding_consistent and len(part.faces):
                depth = trimesh.proximity.signed_distance(part, points)
                methods.append("sdf")
            else:
                _, distance, _ = trimesh.proximity.closest_point(part, points)
                inside = part.contains(points)
                depth = np.where(inside, distance, -distance)
                methods.append("nearest_surface_ray_parity_open_mesh")
                reliable = False
                limitations.append("Open/inconsistent proxy: inside and depth use estimated ray parity.")
            best = np.maximum(best, np.asarray(depth, dtype=np.float64))
        except Exception as error:
            limitations.append(f"Distance query failed: {error!r}")
            reliable = False
    if not np.isfinite(best).any():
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
    mesh = trimesh.util.concatenate(parts)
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
    for axis, name in ((0, "x"), (1, "y")):
        for side, values in (("min", bounds[0, axis] - points[:, axis]), ("max", points[:, axis] - bounds[1, axis])):
            update = values > depth
            depth[update] = values[update]
            labels[update] = f"{name}_{side}"
    for side, values in (("floor", -points[:, 2]), ("ceiling", points[:, 2] - height)):
        update = values > depth
        depth[update] = values[update]
        labels[update] = side
    structure = record.get("structure") or {}
    wall_id = structure.get("wall_id")
    if record.get("kind") == "structure" and wall_id in {"x_min", "x_max", "y_min", "y_max"}:
        axis = 0 if wall_id.startswith("x_") else 1
        side = "min" if wall_id.endswith("min") else "max"
        wall_position = bounds[0 if side == "min" else 1, axis]
        thickness = float(room.get("wall_thickness") or 0.0)
        projection = (structure.get("projection_correction") or {}).get("interior_projection", 0.15)
        if side == "min":
            allowed = (points[:, axis] >= wall_position - thickness - config.room_tolerance) & (
                points[:, axis] <= wall_position + float(projection) + config.room_tolerance
            )
        else:
            allowed = (points[:, axis] <= wall_position + thickness + config.room_tolerance) & (
                points[:, axis] >= wall_position - float(projection) - config.room_tolerance
            )
        normal_label = f"{'x' if axis == 0 else 'y'}_{side}"
        depth[(labels == normal_label) & allowed] = 0.0
    indices = np.where(depth > config.room_tolerance)[0]
    if not len(indices):
        return None
    significant = float(np.max(depth[indices])) >= config.room_significant_violation
    return {
        "code": "physics_room_violation", "instance_id": instance_id,
        "other_instance_id": None, "max_depth": float(np.max(depth[indices])),
        "penetrating_surface_area": None,
        "severity": "error" if significant else "warning",
        "blocking": bool(significant), "method": "world_surface_and_vertex_samples",
        "sample_count": len(points), "closed_mesh_sdf": None,
        "witnesses": [
            {"point": points[index].round(6).tolist(), "depth": round(float(depth[index]), 6),
             "boundary": str(labels[index])}
            for index in indices[np.argsort(depth[indices])[-config.max_witnesses:][::-1]]
        ],
        "limitations": ["AABB room estimates may be wrong; a violation alone does not choose wall/size/transform repair."],
    }


def analyze_scene_physics(state, actual_nodes, config=None):
    """Analyze actual Z-up world meshes; returned content is JSON serializable."""
    config = config or PhysicsConfig()
    report = {
        "schema_version": 1, "coordinate_system": "internal_z_up",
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
    return issue.get("code"), issue.get("instance_id"), issue.get("other_instance_id")


def physics_regressions(current, parent):
    """Only new/worse high-confidence issues block; inherited issues stay visible."""
    previous = {
        physics_issue_key(issue): issue for issue in (parent or {}).get("issues") or []
    }
    regressions = []
    for issue in (current or {}).get("issues") or []:
        if not issue.get("blocking"):
            continue
        old = previous.get(physics_issue_key(issue))
        if old is None or float(issue.get("max_depth") or 0.0) > float(old.get("max_depth") or 0.0) + 0.01:
            regressions.append(issue)
    for failure in (current or {}).get("failures") or []:
        regressions.append({**failure, "code": "physics_query_failed", "blocking": True})
    return regressions
