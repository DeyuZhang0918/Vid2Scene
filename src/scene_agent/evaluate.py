"""Deterministic geometry, provenance and captured-view regression checks."""

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from src.replacement.sand3d_asset import GLB_TO_ZUP, merge_parts
from src.physical_contacts import assess_secondary_contacts
from src.room_layout import _outside_distance
from src.room_structure_generation import room_wall_specs
from src.scene_agent.placement import FLOOR_RELATIONSHIPS, FLOOR_SUPPORT_TOLERANCE_M
from src.scene_agent.revisions import SceneRevisionStore, _load_parts, _object_info
from src.scene_agent.state import file_sha256, read_json, referenced_path, secondary_contact_candidates
from src.support_surfaces import bottom_footprint, extract_surfaces, polygon_overlap_area
from src.scene_agent.physics import PHYSICS_SCHEMA_VERSION, analyze_scene_physics, compare_physics, physics_regressions


def _error(errors, code, instance_id, detail):
    errors.append({"code": code, "instance_id": instance_id, "detail": detail})


def _actual_nodes(glb_path):
    scene = trimesh.load(glb_path, force="scene", process=False)
    result = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        matrix = GLB_TO_ZUP @ np.asarray(transform, dtype=np.float64)
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(matrix)
        result[str(node)] = {
            "bounds": np.stack([mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)]),
            "matrix": matrix,
            "mesh": mesh,
        }
    return scene, result


def _frame_for_object(scene_dir, record):
    metadata_path = referenced_path(scene_dir, (record.get("evidence") or {}).get("review_metadata"))
    metadata = read_json(metadata_path, {}) if metadata_path else {}
    if metadata.get("optimal_frame_id") is not None:
        return int(metadata["optimal_frame_id"])
    structure = record.get("structure") or {}
    if structure.get("best_frame_id") is not None:
        return int(structure["best_frame_id"])
    return None


def selected_evidence_frames(scene_dir, state, instance_ids=None, limit=6):
    ids = instance_ids or list(state["objects"])
    ranked = []
    for instance_id in ids:
        record = state["objects"].get(instance_id)
        if not record:
            continue
        frame_id = _frame_for_object(scene_dir, record)
        if frame_id is not None:
            ranked.append((instance_id, frame_id))
    frames = []
    owners = {}
    for instance_id, frame_id in ranked:
        if frame_id not in owners:
            owners[frame_id] = []
            frames.append(frame_id)
        owners[frame_id].append(instance_id)
    frames = frames[:max(1, int(limit))]
    return [{"frame_id": frame_id, "instance_ids": owners[frame_id]} for frame_id in frames]


def _mask_path(scene_dir, record):
    images = (record.get("evidence") or {}).get("images") or {}
    reference = images.get("sam3_mask")
    if reference:
        return referenced_path(scene_dir, reference)
    safe = record["instance_id"].replace(":", "_").replace(" ", "_")
    root = "structures" if record["kind"] == "structure" else "replacements"
    return scene_dir / root / safe / "sam3_mask.png"


def _mask_iou(scene_dir, record, frame_id, device):
    mask_path = _mask_path(scene_dir, record)
    if mask_path is None or not mask_path.is_file() or frame_id is None:
        return None
    info = _object_info(scene_dir, record)
    delta = np.asarray(record.get("world_delta") or np.eye(4), dtype=np.float64)
    mesh = merge_parts(info["parts"])
    from src.visual_spatial_alignment import render_object
    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    extrinsic = np.loadtxt(scene_dir / "extrinsics" / f"{frame_id}.txt")
    intrinsic = np.loadtxt(scene_dir / "intrinsics" / f"{frame_id}.txt")
    rendered = render_object(
        mesh, delta @ info["T"], extrinsic, intrinsic, mask.shape,
        device=device, raster_bin_size=0,
    )["mask"]
    union = np.logical_or(mask, rendered).sum()
    iou = float(np.logical_and(mask, rendered).sum() / union) if union else 0.0
    return {
        "frame_id": int(frame_id),
        "iou": iou,
        "real_pixels": int(mask.sum()),
        "rendered_pixels": int(rendered.sum()),
        "note": "Object-only mask; occlusion and incomplete SAM3 evidence limit absolute interpretation.",
    }


def _support_check_info(scene_dir, record, actual_nodes):
    if record.get("asset") and record.get("canonical_to_world") is not None:
        info = _object_info(scene_dir, record)
        delta = np.asarray(record.get("world_delta") or np.eye(4), dtype=np.float64)
        info["T"] = delta @ info["T"]
        return info
    meshes = [actual_nodes[part["source_node"]]["mesh"] for part in record["parts"]]
    if not meshes:
        raise ValueError(f"{record['instance_id']} has no exported support geometry")
    mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    return {"original_mesh": mesh, "T": np.eye(4)}


def _support_checks(scene_dir, state, actual_nodes, errors):
    support_of = (state.get("support_graph") or {}).get("effective_support_of") or {}
    cache = {}
    for target_id, support_id in support_of.items():
        if target_id not in state["objects"] or support_id not in state["objects"]:
            _error(errors, "missing_support_object", target_id, support_id)
            continue
        try:
            if support_id not in cache:
                support_info = _support_check_info(scene_dir, state["objects"][support_id], actual_nodes)
                cache[support_id] = extract_surfaces(support_info)
            surfaces = cache[support_id]
            target = bottom_footprint(_support_check_info(scene_dir, state["objects"][target_id], actual_nodes))
        except Exception as error:
            _error(errors, "support_geometry_unavailable", target_id, repr(error))
            continue
        if not surfaces:
            _error(errors, "support_surface_lost", support_id, f"No upward surfaces for {target_id}")
            continue
        alternatives = []
        for surface in surfaces:
            overlap = polygon_overlap_area(
                np.asarray(target["footprint"], dtype=np.float64),
                np.asarray(surface["footprint"], dtype=np.float64),
            ) / max(float(target["area"]), 1e-9)
            gap = float(target["z_min"] - surface["z_use"])
            alternatives.append((abs(gap), -overlap, surface, gap, overlap))
        contact = [item for item in alternatives if item[0] <= 0.035]
        if contact:
            selected = max(contact, key=lambda item: (item[4], -item[0]))
        else:
            selected = min(alternatives, key=lambda item: (item[0], item[1]))
        _, _, surface, gap, overlap = selected
        state["objects"][target_id]["support"]["measured_support"] = {
            "surface_id": surface["id"], "gap": gap, "overlap_ratio": float(overlap),
        }
        if abs(gap) > 0.035:
            _error(errors, "support_vertical_gap", target_id, f"gap={gap:.5f} m on {surface['id']}")
        if overlap < 0.01:
            _error(errors, "support_footprint_overlap", target_id, f"overlap={overlap:.5f}")


def _structure_checks(scene_dir, state, record, errors, warnings):
    instance_id = record["instance_id"]
    structure = record.get("structure") or {}
    wall_id = structure.get("wall_id")
    bounds = np.asarray(record["world_bounds"], dtype=np.float64)
    room_bounds = np.asarray(state["room"].get("floor_xy_bounds"), dtype=np.float64)
    height = float(state["room"].get("height") or 0.0)
    if room_bounds.shape != (2, 2) or height <= 0:
        _error(errors, "room_contract_missing", instance_id, "Frozen room XY bounds/height are required")
        return
    wall = room_wall_specs(state["room"]).get(wall_id)
    if wall is None:
        _error(errors, "wall_assignment_missing", instance_id, str(wall_id))
        return
    axis = wall["axis"]
    tangent = 1 - axis
    if bounds[0, tangent] < wall["span"][0] - 0.01 or bounds[1, tangent] > wall["span"][1] + 0.01:
        _error(errors, "structure_outside_wall_span", instance_id, bounds[:, tangent].tolist())
    if bounds[0, 2] < -0.01 or bounds[1, 2] > height + 0.01:
        _error(errors, "structure_outside_wall_height", instance_id, bounds[:, 2].tolist())
    if record["category"] == "door" and abs(bounds[0, 2]) > 0.01:
        _error(errors, "door_not_on_floor", instance_id, float(bounds[0, 2]))
    if record["category"] == "window" and bounds[0, 2] <= 0.0:
        _error(errors, "window_missing_sill_height", instance_id, float(bounds[0, 2]))
    wall_position = wall["position"]
    if not bounds[0, axis] - 0.01 <= wall_position <= bounds[1, axis] + 0.01:
        _error(errors, "structure_not_embedded_in_wall", instance_id, {
            "wall_position": float(wall_position), "normal_bounds": bounds[:, axis].tolist(),
        })
    depth = float(bounds[1, axis] - bounds[0, axis])
    correction = structure.get("depth_correction") or {}
    if correction.get("depth") is not None:
        expected_depth = float(correction["depth"])
        if abs(depth - expected_depth) > 0.015:
            _error(errors, "structure_depth_correction_mismatch", instance_id, {
                "expected_world_depth": expected_depth, "actual_world_depth": depth,
            })
    projection_record = structure.get("projection_correction") or {}
    if wall["inward"][axis] > 0:
        interior_projection = float(bounds[1, axis] - wall_position)
    else:
        interior_projection = float(wall_position - bounds[0, axis])
    if projection_record.get("interior_projection") is not None:
        expected_projection = float(projection_record["interior_projection"])
        if abs(interior_projection - expected_projection) > 0.015:
            _error(errors, "structure_projection_mismatch", instance_id, {
                "expected_interior_projection": expected_projection,
                "actual_interior_projection": interior_projection,
            })
    opening_record = structure.get("opening_correction") or {}
    if opening_record:
        actual_opening = {
            "world_width": float(bounds[1, tangent] - bounds[0, tangent]),
            "center_u": float(bounds[:, tangent].mean()),
            "bottom_z": float(bounds[0, 2]),
            "top_z": float(bounds[1, 2]),
        }
        mismatch = {
            key: {"expected": float(opening_record[key]), "actual": value}
            for key, value in actual_opening.items()
            if key in opening_record and abs(float(opening_record[key]) - value) > 0.02
        }
        if mismatch:
            _error(errors, "structure_opening_mismatch", instance_id, mismatch)
    if record["category"] == "window" and depth > 0.35:
        warnings.append({
            "code": "excessive_window_depth", "instance_id": instance_id,
            "detail": f"Complete SAM3D depth is {depth:.3f} m; inspect jamb/exterior hallucination.",
        })
    parts = _load_parts(scene_dir, record)
    if parts is not None and record["category"] == "window":
        from src.replacement.structure_replacer import audit_structure_materials
        audit = audit_structure_materials(parts, "window")
        if not audit["ok"]:
            _error(errors, "window_glass_not_transparent", instance_id, audit)


def _room_camera_checks(scene_dir, state, actual_nodes, errors):
    room = state.get("room") or {}
    containment = room.get("camera_containment")
    footprint = room.get("footprint_xy")
    if not containment and not footprint:
        return None
    paths = sorted((scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem))
    if not paths:
        _error(errors, "room_camera_evidence_missing", None, "extrinsics")
        return None
    extrinsics = np.stack([np.loadtxt(path) for path in paths])
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    centers = -np.einsum("nij,nj->ni", np.transpose(rotation, (0, 2, 1)), translation)
    if footprint:
        outside = _outside_distance(centers, np.asarray(footprint, dtype=np.float64))
        tolerance = .005 * float(room["height"]) / 2.5 + 1e-7
        conflicts = [int(paths[index].stem) for index in np.flatnonzero(outside > tolerance)]
        if conflicts:
            _error(errors, "camera_outside_fitted_perimeter", None, conflicts)
        return {"camera_count": len(centers), "frames_outside_perimeter": conflicts,
                "max_outside_distance": float(outside.max())}
    bounds = np.asarray(state["room"].get("floor_xy_bounds"), dtype=np.float64)
    floor = actual_nodes.get("floor")
    if floor is None:
        _error(errors, "camera_repair_floor_missing", None, "floor")
    elif np.max(np.abs(floor["bounds"][:, :2] - bounds)) > 0.002:
        _error(errors, "camera_repair_floor_mismatch", None, {
            "expected_xy": bounds.tolist(), "actual_xy": floor["bounds"][:, :2].tolist(),
        })
    clearance = float(containment["clearance"])
    wall_indices = {"x_min": 0, "x_max": 1, "y_min": 2, "y_max": 3}
    checked_walls = {}
    for adjustment in containment.get("adjustments") or []:
        side = adjustment["side"]
        axis = int(adjustment["axis"])
        position = float(adjustment["position"])
        if abs(float(bounds[0 if side.endswith("min") else 1, axis]) - position) > 1e-8:
            _error(errors, "camera_repair_state_mismatch", None, adjustment)
        actual_clearance = (
            float(centers[:, axis].min() - position) if side.endswith("min")
            else float(position - centers[:, axis].max())
        )
        if actual_clearance < clearance - 1e-7:
            _error(errors, "camera_outside_repaired_fallback", None, {
                "side": side, "clearance": actual_clearance, "required": clearance,
            })
        prefix = f"wall_{wall_indices[side]}"
        pieces = [record for name, record in actual_nodes.items() if name.startswith(prefix)]
        if not pieces:
            _error(errors, "camera_repair_wall_missing", None, side)
            continue
        inner_positions = [
            float(record["bounds"][1 if side.endswith("min") else 0, axis])
            for record in pieces
        ]
        if max(abs(value - position) for value in inner_positions) > 0.002:
            _error(errors, "camera_repair_wall_mismatch", None, {
                "side": side, "expected": position, "actual": inner_positions,
            })
        checked_walls[side] = {
            "position": position, "camera_clearance": actual_clearance,
            "pieces": len(pieces),
        }
    return {
        "floor_xy_bounds": bounds.tolist(),
        "camera_count": len(centers),
        "clearance": clearance,
        "walls": checked_walls,
    }


def evaluate_state(scene_dir, state, glb_path, device="cuda", mask_iou=True):
    scene_dir = Path(scene_dir).resolve()
    errors = []
    warnings = []
    _, actual_nodes = _actual_nodes(glb_path)
    for instance_id, record in (state.get("removed_objects") or {}).items():
        remaining = sorted(set(record["node_names"]).intersection(actual_nodes))
        if remaining:
            _error(errors, "removed_object_mesh_present", instance_id, remaining)
    object_iou = {}
    floor = actual_nodes.get("floor")
    for instance_id, record in state["objects"].items():
        bounds = np.asarray(record.get("world_bounds"), dtype=np.float64)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            _error(errors, "invalid_world_bounds", instance_id, bounds.tolist())
            continue
        expected_nodes = {part["source_node"] for part in record.get("parts") or []}
        if record.get("asset"):
            prefix = f"{record['node_prefix']}_p"
            unexpected = sorted(
                name for name in actual_nodes
                if name.startswith(prefix) and name not in expected_nodes
            )
            if unexpected:
                _error(errors, "unexpected_glb_part", instance_id, {
                    "count": len(unexpected), "examples": unexpected[:12],
                })
        for part in record.get("parts") or []:
            node = part["source_node"]
            if node not in actual_nodes:
                _error(errors, "missing_glb_part", instance_id, node)
                continue
            difference = float(np.max(np.abs(actual_nodes[node]["bounds"] - np.asarray(part["world_bounds"]))))
            if difference > 0.002:
                _error(errors, "state_glb_bounds_mismatch", instance_id, f"{node}: {difference}")
        if record.get("asset"):
            hashes = record["asset"].get("sha256") or {}
            for key in ("glb", "program", "catalog"):
                path = referenced_path(scene_dir, record["asset"].get(key))
                if path is None or not path.is_file():
                    _error(errors, "missing_asset_provenance", instance_id, f"{key}: {path}")
                    continue
                expected_hash = hashes.get(key)
                if expected_hash and file_sha256(path) != expected_hash:
                    _error(errors, "asset_hash_mismatch", instance_id, f"{key}: {path}")
            texture = record["asset"].get("reference_texture") or {}
            texture_path = referenced_path(scene_dir, texture.get("image"))
            if texture.get("sha256") and (texture_path is None or not texture_path.is_file() or file_sha256(texture_path) != texture["sha256"]):
                _error(errors, "texture_hash_mismatch", instance_id, str(texture_path))
        relationship = (record.get("support") or {}).get("relationship")
        if relationship in FLOOR_RELATIONSHIPS:
            actual_parts = [actual_nodes[name] for name in expected_nodes if name in actual_nodes]
            if actual_parts:
                floor_top = float(floor["bounds"][1, 2]) if floor is not None else 0.0
                bottom = min(float(part["bounds"][0, 2]) for part in actual_parts)
                gap = bottom - floor_top
                if abs(gap) > FLOOR_SUPPORT_TOLERANCE_M:
                    _error(errors, "floor_support_gap", instance_id, gap)
                elif (record.get("support") or {}).get("support_placement_method") == "revision_floor_support":
                    if floor is None:
                        _error(errors, "floor_support_geometry_missing", instance_id, "missing floor node")
                    else:
                        contact_vertices = np.concatenate([
                            part["mesh"].vertices[part["mesh"].vertices[:, 2] <= bottom + 0.02]
                            for part in actual_parts if part["bounds"][0, 2] <= bottom + 0.02
                        ])
                        center = contact_vertices[:, :2].mean(axis=0)
                        if not floor["mesh"].ray.intersects_any([[*center, floor_top + 0.05]], [[0, 0, -1]])[0]:
                            _error(errors, "floor_support_footprint_outside", instance_id, center.tolist())
        if record["kind"] == "structure":
            try:
                _structure_checks(scene_dir, state, record, errors, warnings)
            except Exception as error:
                _error(errors, "structure_check_failed", instance_id, repr(error))
        if mask_iou:
            try:
                result = _mask_iou(scene_dir, record, _frame_for_object(scene_dir, record), device)
                if result is not None:
                    object_iou[instance_id] = result
            except Exception as error:
                warnings.append({"code": "mask_iou_unavailable", "instance_id": instance_id, "detail": repr(error)})
    _support_checks(scene_dir, state, actual_nodes, errors)
    contact_edges = secondary_contact_candidates(scene_dir, state)
    verified_contacts, contact_issues = assess_secondary_contacts(
        state, {name: item["mesh"] for name, item in actual_nodes.items()}, contact_edges,
    ) if contact_edges else ([], [])
    for issue in contact_issues:
        collection = errors if issue.get("enforcement") == "required" else warnings
        _error(collection, "secondary_contact_broken", issue.get("source"), issue)
    room_camera = _room_camera_checks(scene_dir, state, actual_nodes, errors)
    physics = analyze_scene_physics(state, actual_nodes)
    for issue in physics.get("issues") or []:
        record = {
            "code": issue["code"], "instance_id": issue["instance_id"],
            "other_instance_id": issue.get("other_instance_id"),
            "detail": {
                "max_depth": issue.get("max_depth"),
                "penetrating_surface_area": issue.get("penetrating_surface_area"),
                "method": issue.get("method"), "witnesses": issue.get("witnesses"),
                "limitations": issue.get("limitations"),
            },
            "physics": True,
        }
        (errors if issue.get("blocking") else warnings).append(record)
    if physics.get("status") == "completed_with_open_mesh_estimates":
        warnings.append({
            "code": "physics_open_mesh_estimates", "instance_id": None,
            "detail": "Some non-watertight proxies use ray-parity depth estimates; inspect pair limitations.",
        })
    from src.scene_structure_graph import build_scene_structure_graph, validate_scene_structure_graph
    structure_graph = state.get("scene_structure_graph")
    if structure_graph is None:
        structure_graph = build_scene_structure_graph(state)
        warnings.append({
            "code": "scene_structure_graph_missing_legacy", "instance_id": None,
            "detail": "Rebuilt the component graph from the current state for validation.",
        })
    structure_report = validate_scene_structure_graph(structure_graph, state)
    for detail in structure_report["errors"]:
        _error(errors, "scene_structure_graph_invalid", None, detail)
    for detail in structure_report["warnings"]:
        warnings.append({"code": "scene_structure_graph_warning", "instance_id": None, "detail": detail})
    return {
        "revision": state["revision"],
        "parent_revision": state.get("parent_revision"),
        "glb": str(Path(glb_path).resolve()),
        "errors": errors,
        "warnings": warnings,
        "object_mask_iou": object_iou,
        "room_camera_containment": room_camera,
        "physics": physics,
        "scene_structure_graph": structure_report,
        "secondary_contacts": {"verified": verified_contacts, "issues": contact_issues},
        "objects": len(state["objects"]),
        "parts": sum(len(record.get("parts") or []) for record in state["objects"].values()),
        "evidence_frames": selected_evidence_frames(scene_dir, state),
    }


def _record_key(record):
    return record["code"], record.get("instance_id"), record.get("other_instance_id")


def has_current_physics(validation):
    physics = (validation or {}).get("physics") or {}
    return physics.get("schema_version") == PHYSICS_SCHEMA_VERSION


def validate_revision(scene_dir, revision, device="cuda", mask_iou=True):
    store = SceneRevisionStore(scene_dir)
    state = read_json(store.revision_path(revision) / "scene_state.json")
    report = evaluate_state(store.scene_dir, state, store.glb_path(revision), device=device, mask_iou=mask_iou)
    parent_report = None
    if state.get("parent_revision"):
        parent_revision = state["parent_revision"]
        parent_path = store.revision_path(parent_revision) / "validation.json"
        parent_report = read_json(parent_path)
        if (
            not has_current_physics(parent_report)
            or (mask_iou and not parent_report.get("object_mask_iou"))
        ):
            parent_report = validate_revision(
                store.scene_dir, parent_revision, device=device, mask_iou=mask_iou,
            )
    patch = read_json(store.revision_path(revision) / "patch.json", {}) or {}
    changed = set(patch.get("changed_instances") or [])
    asset_revised = {
        operation["instance_id"] for operation in patch.get("operations") or []
        if operation.get("op") in {"add_object", "set_asset", "set_asset_dimensions", "set_asset_axis_permutation"}
    }
    geometry_revised = {
        operation["instance_id"] for operation in patch.get("operations") or []
        if operation.get("op") in {"set_structure_opening", "set_structure_geometry"}
    }
    room_revised = any(
        operation.get("op") == "repair_fallback_room_bounds"
        for operation in patch.get("operations") or []
    )
    physical_placement_review = set()
    for operation in patch.get("operations") or []:
        if operation.get("op") not in {"update_transform", "set_floor_support"} or not operation.get("reason"):
            continue
        evidence = operation.get("evidence") or []
        if not any(isinstance(path, str) and Path(path).is_file() for path in evidence):
            continue
        instance_id = operation.get("instance_id")
        if operation["op"] == "set_floor_support" or any(
            issue.get("blocking") and instance_id in {issue.get("instance_id"), issue.get("other_instance_id")}
            for issue in (parent_report or {}).get("physics", {}).get("issues") or []
        ):
            physical_placement_review.add(instance_id)
    visual_review_ids = (
        asset_revised | geometry_revised | physical_placement_review
        | set(patch.get("support_repairs") or {})
    )
    if room_revised:
        visual_review_ids |= changed
    old_errors = {_record_key(record) for record in (parent_report or {}).get("errors") or []}
    new_errors = [
        record for record in report["errors"]
        if not record.get("physics") and _record_key(record) not in old_errors
    ]
    changed_errors = [
        record for record in report["errors"]
        if record.get("instance_id") in changed and not record.get("physics")
    ]
    parent_physics = (parent_report or {}).get("physics")
    comparisons = compare_physics(report["physics"], parent_physics)
    blocking_physics = physics_regressions(report["physics"], parent_physics, comparisons)
    regressions = []
    for instance_id, current in report["object_mask_iou"].items():
        previous = ((parent_report or {}).get("object_mask_iou") or {}).get(instance_id)
        if previous and current["iou"] < previous["iou"] - 0.03:
            regressions.append({
                "instance_id": instance_id, "before": previous["iou"], "after": current["iou"],
            })
    report["changed_instances"] = sorted(changed)
    report["new_errors"] = new_errors
    report["changed_instance_errors"] = changed_errors
    report["physics_blocking_regressions"] = blocking_physics
    report["physics_comparisons"] = comparisons
    report["physics_placement_review"] = sorted(physical_placement_review)
    report["mask_iou_regressions"] = regressions
    report["mask_iou_review_required"] = [
        record for record in regressions if record["instance_id"] in visual_review_ids
    ]
    blocking_regressions = [
        record for record in regressions if record["instance_id"] not in visual_review_ids
    ]
    report["mask_iou_blocking_regressions"] = blocking_regressions
    report["ok"] = not new_errors and not changed_errors and not blocking_regressions and not blocking_physics
    if revision == "r000000":
        report["ok"] = not any(record["code"] in {"missing_glb_part", "unexpected_glb_part", "state_glb_bounds_mismatch", "invalid_world_bounds"} for record in report["errors"])
        report["ok"] = report["ok"] and not report["physics"].get("failures")
        if state["room"].get("footprint_xy"):
            report["ok"] &= not any(record["code"] in {"camera_outside_fitted_perimeter", "room_camera_evidence_missing"}
                                   for record in report["errors"])
    report["ok"] = report["ok"] and not any(
        issue.get("enforcement") == "required" for issue in report["secondary_contacts"]["issues"]
    )
    store.record_validation(revision, report)
    return report
