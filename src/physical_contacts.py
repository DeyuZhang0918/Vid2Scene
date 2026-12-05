"""Verify secondary contact constraints against the exported room and object meshes."""

import re

import numpy as np
import trimesh

from src.room_wall_segments import bind_wall_segment, wall_node_id, wall_segments
from src.scene_structure_graph import SECONDARY_TYPES, component_id, surface_part


def proximity_query_batches(mesh, points):
    """Limit the triangle candidates held by each trimesh proximity or ray query."""
    batch_size = max(1, min(256, 4_000_000 // max(1, len(mesh.faces))))
    for offset in range(0, len(points), batch_size):
        yield points[offset:offset + batch_size]


def _endpoint_nodes(state):
    room = state.get("room") or {}
    results = {"floor": ["floor"], "room/ceiling": ["ceiling"]}
    owners = {}
    for wall_id, segment in wall_segments(room).items():
        results[wall_node_id(wall_id)] = segment.get("nodes") or []
    for instance_id, record in (state.get("objects") or {}).items():
        parts = record.get("parts") or []
        results[instance_id] = [part["source_node"] for part in parts]
        owners[instance_id] = instance_id
        for part in parts:
            if part.get("name"):
                endpoint = component_id(instance_id, part["name"])
                results[endpoint] = [part["source_node"]]
                owners[endpoint] = instance_id
    return results, owners


def _contact_samples(mesh, target, tolerance):
    lo, hi = target.bounds + np.array([[-tolerance], [tolerance]])
    centers = mesh.triangles_center
    face_bounds = mesh.triangles
    nearby = np.all((face_bounds.max(axis=1) >= lo) & (face_bounds.min(axis=1) <= hi), axis=1)
    faces = np.flatnonzero(nearby & (mesh.area_faces > 1e-12))
    if not len(faces):
        return np.empty((0, 3)), np.empty((0,), dtype=int)
    if len(faces) > 128:
        faces = faces[np.linspace(0, len(faces) - 1, 128, dtype=int)]
    rng = np.random.default_rng(27)
    chosen = rng.choice(faces, 640, p=mesh.area_faces[faces] / mesh.area_faces[faces].sum())
    barycentric = rng.dirichlet([1., 1., 1.], len(chosen))
    sampled = np.einsum("ij,ijk->ik", barycentric, mesh.triangles[chosen])
    points = np.concatenate((sampled, centers[faces]))
    face_ids = np.concatenate((chosen, faces))
    keep = np.all((points >= lo) & (points <= hi), axis=1)
    return points[keep], face_ids[keep]


def _measure_pair(source, target, tolerance, leaning):
    if np.any(np.maximum(source.bounds[0], target.bounds[0]) - np.minimum(source.bounds[1], target.bounds[1]) > tolerance):
        return None
    points, faces = _contact_samples(source, target, tolerance)
    if len(points) < 3:
        return None
    queries = [trimesh.proximity.closest_point(target, batch)
               for batch in proximity_query_batches(target, points)]
    nearest, distances, triangles = (np.concatenate(values) for values in zip(*queries))
    normals = target.face_normals[triangles]
    facing = np.einsum("ij,ij->i", source.face_normals[faces], normals) < -.5
    gap = np.einsum("ij,ij->i", points - nearest, normals)
    hit = facing & (distances <= tolerance) & (gap >= -.5 * tolerance)
    if leaning:
        z_min, z_max = source.bounds[:, 2]
        hit &= (np.abs(normals[:, 2]) <= .35) & (points[:, 2] > z_min + .1 * (z_max - z_min))
    if np.count_nonzero(hit) < 3:
        return None
    # Measure penetration against the actual watertight part when possible.
    # For open mesh surfaces, signed plane residuals describe only the patch.
    if target.is_watertight:
        penetration = float(max(0., max(
            trimesh.proximity.signed_distance(target, batch).max()
            for batch in proximity_query_batches(target, points)
        )))
        depth_method = "watertight_signed_distance"
    else:
        projection_separation = np.percentile(gap[facing & (distances <= 2 * tolerance)], 10)
        penetration = float(max(0., -projection_separation))
        depth_method = "local_surface_residual"
    if penetration > tolerance:
        return None
    return {
        "gap": float(np.median(distances[hit])),
        "sampled_penetration": penetration,
        "depth_method": depth_method,
        "contact_samples": int(hit.sum()),
        "point": np.median(nearest[hit], axis=0).tolist(),
    }


def contact_target_parts(record, hint):
    parts = record.get("parts") or []
    if not hint:
        return parts
    key = re.sub(r"[^a-z0-9]", "", str(hint).lower())
    exact = [part for part in parts if re.sub(r"[^a-z0-9]", "", part["name"].lower()) == key]
    if exact or key not in {"back", "backrest", "sofaback", "sofabackrest"}:
        return exact
    return [part for part in parts if re.search(
        r"(?:^|[^a-z])back(?:rest|[^a-z]+(?:panel|cushion|pad|pillow))(?:$|[^a-z])",
        part["name"].lower(),
    )]


def assess_secondary_contacts(state, meshes, contacts):
    """Return verified and rejected contacts, leaving edge identity and intent intact."""
    endpoints, owners = _endpoint_nodes(state)
    objects = state.get("objects") or {}
    room_height = float((state.get("room") or {}).get("height") or 2.5)
    tolerance = .015 if state.get("length_unit") == "meter" else .006 * room_height
    accepted, issues = [], []
    seen = set()
    for edge in contacts:
        source, target, kind = (edge.get(key) for key in ("source", "target", "type"))
        enforcement = edge.get("enforcement")
        evidence = edge.get("evidence")
        issue = {"source": source, "target": target, "type": kind, "enforcement": enforcement,
                 "evidence": evidence}
        hint = edge.get("target_part_hint")
        if hint:
            issue["target_part_hint"] = hint
        site = frozenset((source, target)) if isinstance(source, str) and isinstance(target, str) else None
        if (not site or source not in owners or target not in endpoints or source == target
                or owners[source] == owners.get(target) or kind not in SECONDARY_TYPES
                or enforcement not in {"observed", "required"}
                or not isinstance(evidence, dict) or not evidence.get("source")
                or (enforcement == "required" and (
                    not isinstance(evidence.get("reason"), str) or not evidence["reason"].strip()
                ))):
            issues.append({**issue, "reason": "invalid_contact_or_missing_evidence"})
            continue
        if site in seen:
            issues.append({**issue, "reason": "duplicate_contact"})
            continue
        seen.add(site)
        owner = objects[owners[source]]
        support = owner.get("support") or {}
        relationship = support.get("relationship")
        on_floor = relationship in {"supported_by_floor", "on_floor"}
        parent_id = support.get("support_instance_id")
        object_support = relationship == "supported_by_other_objects" and parent_id in objects
        if kind == "leans_against" and not (on_floor or object_support):
            issues.append({**issue, "reason": "lean_requires_primary_support"})
            continue
        primary = support.get("support_component_id")
        if object_support and not primary:
            part = support.get("support_surface_part") or surface_part(support.get("support_surface_id"))
            primary = component_id(parent_id, part) if part else parent_id
        if on_floor:
            primary = "floor"
        if relationship in {"attached_to_wall", "embedded_in_wall"} or owner.get("kind") == "structure":
            wall_id = bind_wall_segment(owner, state.get("room"))
            primary = wall_node_id(wall_id) if wall_id else primary
        if target == primary:
            issues.append({**issue, "reason": "contact_already_in_primary_support"})
            continue
        primary_nodes = set(endpoints.get(primary) or [])
        target_parts = {
            part["source_node"]: part["name"]
            for part in contact_target_parts(objects[target], hint)
        } if hint and target in objects else {}
        if hint and target in objects and not target_parts:
            issues.append({**issue, "reason": "contact_target_part_unresolved"})
            continue
        best = None
        try:
            for name_a in endpoints[source]:
                for name_b in target_parts or endpoints[target]:
                    if name_a not in meshes or name_b not in meshes or name_b in primary_nodes:
                        continue
                    result = _measure_pair(meshes[name_a], meshes[name_b], tolerance, kind == "leans_against")
                    if result is not None and (best is None or result["contact_samples"] > best["contact_samples"]):
                        best = {**result, "mesh_nodes": [name_a, name_b]}
        except (ImportError, RuntimeError, ValueError) as error:
            issues.append({**issue, "reason": "geometry_check_unavailable", "detail": str(error)})
            continue
        if best is None:
            issues.append({**issue, "reason": "contact_geometry_not_supported"})
            continue
        if target_parts:
            issue["target"] = component_id(target, target_parts[best["mesh_nodes"][1]])
            issue.pop("target_part_hint")
        accepted.append({**issue, "resolution": "verified", "geometry": {**best, "tolerance": tolerance}})
    return accepted, issues


def world_meshes(scene):
    """Load world-space triangle meshes from an exported Y-up trimesh scene."""
    from src.replacement.sand3d_asset import GLB_TO_ZUP
    results = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        results[str(node)] = scene.geometry[geometry].copy().apply_transform(GLB_TO_ZUP @ transform)
    return results
