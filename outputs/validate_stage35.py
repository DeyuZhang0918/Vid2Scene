"""Validate Stage 3.5 replacement artifacts and Stage 5 support placement.

Usage:
    python outputs/validate_stage35.py outputs/new_batch_stage35/hallway
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


GLB_TO_ZUP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def validate_component_graph(scene_dir):
    from src.scene_structure_graph import build_scene_structure_graph, validate_scene_structure_graph

    state = read_json(scene_dir / 'scene_state.json')
    graph = read_json(scene_dir / 'scene_structure_graph.json')
    status = 'validated'
    if graph is None and state:
        graph = state.get('scene_structure_graph')
    if graph is None and state:
        graph = build_scene_structure_graph(state)
        status = 'rebuilt_legacy'
    if graph is None:
        return {'status': 'not_recorded', 'ok': True, 'errors': []}
    report = validate_scene_structure_graph(graph, state)
    report['status'] = status if report['ok'] else 'invalid'
    report['file'] = str(scene_dir / 'scene_structure_graph.json')
    report['summary'] = graph.get('summary')
    return report


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def scene_agent_view(scene_dir, room_structures, structure_manifest, wall_info):
    state = read_json(scene_dir / 'scene_state.json')
    if not state:
        return room_structures, structure_manifest, wall_info, None
    room_structures = json.loads(json.dumps(room_structures))
    structure_manifest = json.loads(json.dumps(structure_manifest))
    wall_info = json.loads(json.dumps(wall_info))
    if state.get('revision') != 'r000000':
        entries = structure_manifest.get('instances') or {}
        report_entries = room_structures.get('instances') or []
        if isinstance(report_entries, dict):
            report_entries = list(report_entries.values())
        by_id = {entry.get('structure_id'): entry for entry in report_entries}
        for instance_id, record in (state.get('objects') or {}).items():
            if record.get('kind') != 'structure' or instance_id not in entries:
                continue
            entry = entries[instance_id]
            entry['world_bounds'] = record['world_bounds']
            entry['canonical_to_world'] = record.get('canonical_to_world')
            entry['material_audit'] = record.get('material_audit', entry.get('material_audit'))
            entry['agent_revision'] = state['revision']
            if (record.get('asset') or {}).get('target'):
                entry['target'] = record['asset']['target']
            if instance_id in by_id:
                structure = record.get('structure') or {}
                for key in ('world_bounds',):
                    by_id[instance_id][key] = record[key]
                for key in ('rect', 'opening'):
                    if structure.get(key) is not None:
                        by_id[instance_id][key] = structure[key]
        if (state.get('room') or {}).get('wall_material_info'):
            wall_info = state['room']['wall_material_info']
    validation = read_json(scene_dir / 'scene_revisions' / state['revision'] / 'validation.json', {}) or {}
    agent_report = {
        'revision': state.get('revision'),
        'parent_revision': state.get('parent_revision'),
        'removed_object_ids': sorted(state.get('removed_objects') or {}),
        'validation_ok': validation.get('ok'),
        'errors': validation.get('errors') or [],
        'warnings': validation.get('warnings') or [],
        'room_camera_containment': (state.get('room') or {}).get('camera_containment'),
        'room_camera_validation': validation.get('room_camera_containment'),
        'physics': {
            'status': (validation.get('physics') or {}).get('status'),
            'summary': (validation.get('physics') or {}).get('summary'),
            'blocking_regressions': validation.get('physics_blocking_regressions') or [],
            'issues': (validation.get('physics') or {}).get('issues') or [],
            'failures': (validation.get('physics') or {}).get('failures') or [],
            'report': str(scene_dir / 'scene_revisions' / state['revision'] / 'physics_report.json'),
        },
        'note': 'Original Stage 3.5/5 JSON remains historical provenance; current room bounds/openings come from scene_state.json.',
    }
    return room_structures, structure_manifest, wall_info, agent_report


def instance_nodes_from_scene(scene):
    nodes = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(np.asarray(transform, dtype=np.float64))
        mesh.apply_transform(GLB_TO_ZUP)
        nodes[node] = (mesh.bounds[0], mesh.bounds[1], mesh)
    return nodes


def instance_bounds_from_glb(scene_path, manifest):
    scene = trimesh.load(scene_path, force="scene")
    nodes = instance_nodes_from_scene(scene)
    bounds = {}
    for instance_id, entry in (manifest.get("instances") or {}).items():
        category = entry.get("category")
        index = entry.get("index")
        if category is None or index is None:
            continue
        if entry.get("status") == "replaced":
            prefix = f"{category}_{index}_p"
            lower = np.full(3, np.inf)
            upper = np.full(3, -np.inf)
            count = 0
            for node, (lo, hi, _) in nodes.items():
                if node.startswith(prefix):
                    lower = np.minimum(lower, lo)
                    upper = np.maximum(upper, hi)
                    count += 1
            if count:
                bounds[instance_id] = {"lower": lower.tolist(), "upper": upper.tolist(),
                                       "parts": count, "replaced": True}
        else:
            node = f"{category}_{index}"
            if node in nodes:
                lo, hi, _ = nodes[node]
                bounds[instance_id] = {"lower": lo.tolist(), "upper": hi.tolist(),
                                       "parts": 1, "replaced": False}
    return bounds, scene


def _transparent_node(mesh):
    visual = getattr(mesh, 'visual', None)
    material = getattr(visual, 'material', None)
    factor = getattr(material, 'baseColorFactor', None)
    if factor is None:
        factor = getattr(material, 'diffuse', None)
    if factor is not None:
        values = np.asarray(factor, dtype=np.float64).reshape(-1)
        if len(values) >= 4:
            alpha = float(values[3])
            alpha = alpha / 255.0 if alpha > 1.0 else alpha
            return alpha < 0.98
    return False


def validate_room_structures(room_structures, structure_manifest, wall_info, nodes):
    enabled = bool(room_structures.get('enabled') or structure_manifest.get('enabled'))
    instances = room_structures.get('instances') or []
    entries = structure_manifest.get('instances') or {}
    errors = []
    if wall_info.get('footprint_xy'):
        footprint = np.asarray(wall_info['footprint_xy'], dtype=np.float64)
        next_points = np.roll(footprint, -1, axis=0)
        expected_area = abs(np.sum(footprint[:, 0] * next_points[:, 1] - footprint[:, 1] * next_points[:, 0])) / 2
        for name, elevation in (('floor', 0.0), ('ceiling', wall_info['height_m'])):
            if name not in nodes:
                errors.append(f'Missing polygonal shell {name}')
                continue
            mesh = nodes[name][2]
            faces = np.all(np.isclose(mesh.triangles[:, :, 2], elevation, atol=2e-4, rtol=0), axis=1)
            if not np.isclose(mesh.area_faces[faces].sum(), expected_area, rtol=1e-5, atol=1e-5):
                errors.append(f'Exported {name} cap area differs from the fitted footprint')
    if room_structures.get('error') or room_structures.get('asset_error'):
        errors.append(room_structures.get('error') or room_structures.get('asset_error'))
    ids = [item.get('structure_id') for item in instances]
    if len(ids) != len(set(ids)):
        errors.append('Duplicate structure IDs')
    if enabled and set(ids) != set(entries):
        errors.append(f'Structure report/manifest IDs differ: {sorted(ids)} versus {sorted(entries)}')
    bounds_records = {}
    transparent_records = {}
    for structure_id, entry in entries.items():
        prefix = f"{entry['node_prefix']}_p"
        matching = [(name, value) for name, value in nodes.items() if name.startswith(prefix)]
        if not matching:
            errors.append(f'{structure_id}: no exported parts')
            continue
        lower = np.full(3, np.inf)
        upper = np.full(3, -np.inf)
        transparent = False
        for name, (lo, hi, mesh) in matching:
            lower = np.minimum(lower, lo)
            upper = np.maximum(upper, hi)
            transparent = transparent or _transparent_node(mesh)
        actual = np.stack([lower, upper])
        expected = np.asarray(entry.get('world_bounds'), dtype=np.float64)
        if expected.shape != (2, 3) or not np.allclose(actual, expected, atol=2e-4):
            errors.append(f'{structure_id}: exported bounds differ from placement record')
        if entry['category'] == 'window' and not transparent:
            errors.append(f'{structure_id}: exported window has no transparent part')
        target_source = (entry.get('target') or {}).get('source', '')
        pose_method = (entry.get('pose_refinement') or {}).get('method', '')
        if target_source and target_source != 'sam3d_complete_mesh_local_bbox_and_wall_projection':
            errors.append(f'{structure_id}: unexpected size source {target_source}')
        if pose_method and pose_method != 'sam3d_complete_mesh_wall_constraint':
            errors.append(f'{structure_id}: unexpected pose method {pose_method}')
        if pose_method and entry['category'] == 'door' and abs(float(lower[2])) > 2e-4:
            errors.append(f'{structure_id}: door bottom is not on z=0')
        bounds_records[structure_id] = actual.tolist()
        transparent_records[structure_id] = transparent

    opening_count = 0
    wall_piece_count = 0
    overlap_warnings = []
    conflict_threshold = float((room_structures.get('config') or {}).get('conflict_iou_threshold', 0.05))
    for wall in (wall_info.get('walls') or []):
        axis = 0 if wall['axis'] == 'x' else 1
        other = 1 - axis
        full = np.asarray(wall['bounds'], dtype=np.float64)
        wall_span = wall.get('span', full[:, other])
        full_area = (wall_span[1] - wall_span[0]) * (full[1, 2] - full[0, 2])
        openings = wall.get('openings') or []
        opening_count += len(openings)
        for index, opening in enumerate(openings):
            horizontal = np.asarray(opening['horizontal_bounds'], dtype=np.float64)
            vertical = np.asarray(opening['vertical_bounds'], dtype=np.float64)
            if (
                horizontal[0] < wall_span[0] - 1e-6 or horizontal[1] > wall_span[1] + 1e-6
                or vertical[0] < -1e-6 or vertical[1] > full[1, 2] + 1e-6
            ):
                errors.append(f"{opening['structure_id']}: opening exceeds {wall['wall_id']}")
            area_a = (horizontal[1] - horizontal[0]) * (vertical[1] - vertical[0])
            for other_opening in openings[index + 1:]:
                other_h = np.asarray(other_opening['horizontal_bounds'])
                other_v = np.asarray(other_opening['vertical_bounds'])
                overlap = max(0.0, min(horizontal[1], other_h[1]) - max(horizontal[0], other_h[0])) * max(
                    0.0, min(vertical[1], other_v[1]) - max(vertical[0], other_v[0])
                )
                if overlap <= 1e-8:
                    continue
                area_b = (other_h[1] - other_h[0]) * (other_v[1] - other_v[0])
                iou = overlap / (area_a + area_b - overlap)
                containment = overlap / min(area_a, area_b)
                message = (
                    f"{wall['wall_id']}: {opening['structure_id']} / "
                    f"{other_opening['structure_id']} overlap IoU={iou:.4f}, containment={containment:.4f}"
                )
                if iou >= conflict_threshold or containment >= 0.80:
                    errors.append(message)
                else:
                    overlap_warnings.append(message)
        opening_area = 0.0
        if openings:
            horizontal_cuts = sorted({value for opening in openings for value in opening['horizontal_bounds']})
            vertical_cuts = sorted({value for opening in openings for value in opening['vertical_bounds']})
            for h0, h1 in zip(horizontal_cuts, horizontal_cuts[1:]):
                for z0, z1 in zip(vertical_cuts, vertical_cuts[1:]):
                    center_h = (h0 + h1) * 0.5
                    center_z = (z0 + z1) * 0.5
                    if any(
                        opening['horizontal_bounds'][0] < center_h < opening['horizontal_bounds'][1]
                        and opening['vertical_bounds'][0] < center_z < opening['vertical_bounds'][1]
                        for opening in openings
                    ):
                        opening_area += (h1 - h0) * (z1 - z0)
        piece_area = 0.0
        for piece in wall.get('pieces') or []:
            wall_piece_count += 1
            piece_bounds = np.asarray(piece['bounds'], dtype=np.float64)
            piece_span = piece.get('span', piece_bounds[:, other])
            piece_area += (piece_span[1] - piece_span[0]) * (
                piece_bounds[1, 2] - piece_bounds[0, 2]
            )
            if piece['name'] in nodes:
                lo, hi, _ = nodes[piece['name']]
                if not np.allclose(np.stack([lo, hi]), piece_bounds, atol=2e-4):
                    errors.append(f"{piece['name']}: exported wall-piece bounds differ")
            else:
                errors.append(f"{piece['name']}: missing exported wall piece")
            for opening in openings:
                overlap_u = max(0.0, min(piece_span[1], opening['horizontal_bounds'][1]) - max(
                    piece_span[0], opening['horizontal_bounds'][0]
                ))
                overlap_z = max(0.0, min(piece_bounds[1, 2], opening['vertical_bounds'][1]) - max(
                    piece_bounds[0, 2], opening['vertical_bounds'][0]
                ))
                if overlap_u * overlap_z > 1e-8:
                    errors.append(f"{piece['name']}: wall piece intrudes into {opening['structure_id']}")
        if wall.get('pieces') and not np.isclose(piece_area, full_area - opening_area, atol=1e-5):
            errors.append(f"{wall['wall_id']}: wall-minus-openings area mismatch")

    missing_images = []
    for structure_id, entry in entries.items():
        for key, value in (entry.get('object_images') or {}).items():
            paths = value if isinstance(value, list) else [value]
            for index, path in enumerate(paths):
                if isinstance(path, str) and path and not Path(path).is_file():
                    suffix = f'[{index}]' if isinstance(value, list) else ''
                    missing_images.append(f'{structure_id}:{key}{suffix}')
    if missing_images:
        errors.append(f'Missing {len(missing_images)} retained structure images')
    return {
        'enabled': enabled,
        'instances': len(instances),
        'asset_summary': structure_manifest.get('summary'),
        'wall_groups': len(wall_info.get('walls') or []),
        'wall_piece_count': wall_piece_count or len(wall_info.get('walls') or []),
        'opening_count': opening_count,
        'world_bounds': bounds_records,
        'transparent_parts': transparent_records,
        'missing_images': missing_images,
        'overlap_warnings': overlap_warnings,
        'errors': errors,
    }


def validate_instance_review(review, manifest, structure_manifest, relationships, nodes, removed_after_review=()):
    if not review:
        return {'status': 'not_recorded', 'errors': []}
    errors = []
    status = review.get('status')
    enabled = bool(review.get('enabled'))
    instances = review.get('instances') or {}
    summary = review.get('summary') or {}
    if enabled and (status != 'applied' or not review.get('ok')):
        errors.append(f"Instance review did not apply cleanly: {status}")
    if summary.get('total') not in (None, len(instances)) and status != 'failed':
        errors.append('Instance-review summary/candidate count mismatch')
    kept_by_kind = {'furniture': set(), 'structure': set()}
    for original_id, entry in instances.items():
        kind = entry.get('kind')
        if kind not in kept_by_kind:
            errors.append(f'{original_id}: unknown review kind')
            continue
        for key in ('evidence_sheet', 'metadata'):
            path = entry.get(key)
            if not path or not Path(path).is_file():
                errors.append(f'{original_id}: missing {key}')
        removed = bool(entry.get('removed'))
        final_id = entry.get('final_id')
        if removed:
            if final_id is not None:
                errors.append(f'{original_id}: rejected candidate has a final id')
            if not entry.get('evidence'):
                errors.append(f'{original_id}: rejection has no direct evidence')
        else:
            if not final_id:
                errors.append(f'{original_id}: retained candidate has no final id')
            else:
                kept_by_kind[kind].add(final_id)
        if original_id in (review.get('kept_id_mapping') or {}).get(kind, {}) \
                and removed:
            errors.append(f'{original_id}: rejected candidate occurs in kept-id mapping')
    if enabled and status == 'applied':
        actual_furniture = set((manifest.get('instances') or {}))
        if kept_by_kind['furniture'] != actual_furniture:
            errors.append(
                'Review/furniture final IDs differ: '
                f"{sorted(kept_by_kind['furniture'])} versus {sorted(actual_furniture)}"
            )
        if set(relationships) != actual_furniture:
            errors.append('Relationship IDs differ from reviewed furniture IDs')
        extra_structures = set((structure_manifest.get('instances') or {})) - kept_by_kind['structure']
        if extra_structures:
            errors.append(f'Rejected structures reached the asset manifest: {sorted(extra_structures)}')
        for final_id in actual_furniture:
            entry = manifest['instances'][final_id]
            prefix = f"{entry.get('category')}_{entry.get('index')}"
            has_parts = any(node.startswith(prefix + '_p') for node in nodes)
            if final_id in removed_after_review:
                if prefix in nodes or has_parts:
                    errors.append(f'{final_id}: removed furniture still has exported geometry')
            elif entry.get('status') == 'replaced' and not has_parts:
                errors.append(f'{final_id}: reviewed replacement has no exported parts')
            elif entry.get('status') != 'replaced' and prefix not in nodes:
                errors.append(f'{final_id}: reviewed fallback has no exported node')
    return {
        'status': status,
        'ok': not errors,
        'summary': summary,
        'removed_instance_ids': review.get('removed_instance_ids') or [],
        'removed_after_review': list(removed_after_review),
        'kept_id_mapping': review.get('kept_id_mapping') or {},
        'decisions': {
            key: {
                field: value.get(field) for field in (
                    'kind', 'category', 'decision', 'observation', 'reason',
                    'confidence', 'removed', 'final_id',
                )
            }
            for key, value in instances.items()
        },
        'validation_errors': review.get('validation_errors') or [],
        'errors': errors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    args = parser.parse_args()
    scene_dir = Path(args.scene_dir)
    manifest = read_json(scene_dir / "replacements" / "replacement_manifest.json", {}) or {}
    placements = read_json(scene_dir / "support_placements.json", {}) or {}
    graph = read_json(scene_dir / "support_graph.json", {}) or {}
    relationships = read_json(scene_dir / "instance_relationships.json", {}) or {}
    orientation = read_json(scene_dir / "orientation_metrics.json", {}) or {}
    image_index = read_json(
        scene_dir / "replacements" / "object_images_index.json", {}
    ) or {}
    mesh_dedup = read_json(scene_dir / "mesh_dedup_report.json", {}) or {}
    instance_review = read_json(scene_dir / "instance_review" / "review_report.json")
    room_bounds = read_json(scene_dir / "room_bounds_estimate.json", {}) or {}
    room_height = read_json(scene_dir / "room_height_estimate.json", {}) or {}
    room_structures = read_json(scene_dir / "room_structures.json", {}) or {}
    structure_dedup = read_json(scene_dir / "structure_dedup_report.json", {}) or {}
    structure_manifest = read_json(scene_dir / "structures" / "structure_manifest.json", {}) or {}
    wall_info = read_json(scene_dir / "wall_material.json", {}) or {}
    room_structures, structure_manifest, wall_info, agent_report = scene_agent_view(
        scene_dir, room_structures, structure_manifest, wall_info,
    )
    containment = (agent_report or {}).get('room_camera_containment')
    if containment:
        room_bounds = json.loads(json.dumps(room_bounds))
        room_bounds['pre_camera_containment_final_bounds'] = room_bounds.get('final_bounds')
        room_bounds['final_bounds'] = {
            'lo': containment['bounds'][0], 'hi': containment['bounds'][1],
        }
        for adjustment in containment.get('adjustments') or []:
            side = room_bounds.get('sides', {}).get(adjustment['side'])
            if side is not None:
                side['position'] = adjustment['position']
                side['camera_containment'] = adjustment
        room_bounds['camera_containment'] = containment
    final_glb = scene_dir / "final_scene.glb"

    report = {"scene_dir": str(scene_dir), "replacements": {}, "support": {}, "final_scene": {}}
    if agent_report is not None:
        report['scene_agents'] = agent_report
    entries = manifest.get("instances") or {}
    replaced = [value for value in entries.values() if value.get("status") == "replaced"]
    fallback = [value for value in entries.values() if value.get("status") != "replaced"]
    report["replacements"] = {
        "total": len(entries),
        "replaced": len(replaced),
        "fallback": len(fallback),
        "fallback_reasons": {key: value.get("fallback_reason", value.get("reason", ""))[:400]
                             for key, value in entries.items()
                             if value.get("status") != "replaced"},
        "parts_per_instance": {key: len(value.get("parts") or []) for key, value in entries.items()},
    }

    nodes = {}
    if final_glb.is_file():
        bounds, scene = instance_bounds_from_glb(final_glb, manifest)
        nodes = instance_nodes_from_scene(scene)
        report["final_scene"] = {
            "geometry_count": len(scene.geometry),
            "node_count": len(scene.graph.nodes),
            "instance_bounds": bounds,
        }

    surface_records = {key: value for key, value in placements.items()
                       if value.get("method") == "surface"}
    fallback_records = {key: value for key, value in placements.items()
                        if value.get("method") != "surface"}
    z_errors = []
    overlap_after = []
    for key, record in surface_records.items():
        placement = record.get("placement") or {}
        if placement.get("new_bottom_z") is not None and placement.get("surface_z") is not None:
            z_errors.append(abs(float(placement["new_bottom_z"]) - float(placement["surface_z"])))
        if placement.get("overlap_after") is not None:
            overlap_after.append(float(placement["overlap_after"]))
    report["support"] = {
        "graph_edges": sum(len(value) for value in (graph.get("edges") or {}).values()),
        "order": graph.get("order"),
        "broken_edges": graph.get("broken_edges"),
        "placement_methods": {
            key: sum(1 for value in placements.values() if value.get("method") == key)
            for key in {value.get("method") for value in placements.values()}
        },
        "surface_targets": sorted(surface_records),
        "fallback_targets": sorted(fallback_records),
        "max_abs_z_error_m": max(z_errors) if z_errors else None,
        "mean_overlap_after": float(np.mean(overlap_after)) if overlap_after else None,
        "placements": placements,
        "relationships_with_surface": {
            key: {"relationship": value.get("relationship"),
                  "support_surface_id": value.get("support_surface_id"),
                  "support_placement_method": value.get("support_placement_method")}
            for key, value in relationships.items()
            if value.get("relationship") == "supported_by_other_objects"
        },
    }
    # Orientation diagnostics written by Stage 5 (local up vs. world +Z).
    orientation_instances = orientation.get("instances") or {}
    up_tilts = {
        instance_id: float(metrics.get("up_tilt_deg", 180.0))
        for instance_id, metrics in orientation_instances.items()
    }
    wall_deviations = []
    surface_normal_tilts = []
    floor_bottoms = []
    for instance_id, metrics in orientation_instances.items():
        refinement = metrics.get("orientation_refinement") or {}
        if refinement.get("wall_plane_deviation_after_deg") is not None:
            wall_deviations.append(float(refinement["wall_plane_deviation_after_deg"]))
        if metrics.get("support_surface_normal_tilt_deg") is not None:
            surface_normal_tilts.append(float(metrics["support_surface_normal_tilt_deg"]))
        if metrics.get("relationship") == "supported_by_floor" and metrics.get("bottom_z_m") is not None:
            floor_bottoms.append(abs(float(metrics["bottom_z_m"])))
    report["orientation"] = {
        "summary": orientation.get("summary"),
        "max_up_tilt_deg": max(up_tilts.values()) if up_tilts else None,
        "instances_over_2deg": sorted(
            instance_id for instance_id, tilt in up_tilts.items() if tilt > 2.0
        ),
        "instances_over_5deg": sorted(
            instance_id for instance_id, tilt in up_tilts.items() if tilt > 5.0
        ),
        "wall_plane_deviation_max_deg": max(wall_deviations) if wall_deviations else None,
        "support_surface_normal_tilt_max_deg": (
            max(surface_normal_tilts) if surface_normal_tilts else None
        ),
        "floor_bottom_abs_max_m": max(floor_bottoms) if floor_bottoms else None,
        "per_instance": {
            instance_id: {
                key: metrics.get(key)
                for key in (
                    "relationship", "up_tilt_deg", "forward_elevation_deg",
                    "bottom_z_m", "support_surface_normal_tilt_deg",
                )
            }
            for instance_id, metrics in orientation_instances.items()
        },
    }

    # Retained SAM3 source/mask images and generated front views.
    expected_images = (
        "sam3_optimal_view", "sam3_mask", "sam3_mask_overlay",
        "sam3_crop_rgb", "sam3_cutout_white", "front_view",
    )
    missing_images = []
    image_instances = image_index.get("instances") or {}
    for instance_id, entry in image_instances.items():
        for key in expected_images:
            path = entry.get(key)
            if not path or not Path(path).is_file():
                missing_images.append(f"{instance_id}:{key}")
        for index, path in enumerate(entry.get("front_view_candidates") or []):
            if not path or not Path(path).is_file():
                missing_images.append(f"{instance_id}:front_view_candidates[{index}]")
        review_sheet = entry.get("review_sheet")
        if not review_sheet or not Path(review_sheet).is_file():
            missing_images.append(f"{instance_id}:review_sheet")
    report["object_images"] = {
        "index_instances": len(image_instances),
        "candidate_instances": sum(bool(entry.get("front_view_candidates")) for entry in image_instances.values()),
        "selected_candidates": {
            instance_id: ((entries.get(instance_id) or {}).get("front_view") or {}).get("selected_candidate_id")
            for instance_id, images in image_instances.items() if images.get("front_view_candidates")
        },
        "missing_count": len(missing_images),
        "missing": missing_images[:100],
        "examples": {
            instance_id: image_instances[instance_id]
            for instance_id in sorted(image_instances)[:2]
        },
    }

    report["mesh_dedup"] = {
        "enabled": mesh_dedup.get("enabled"),
        "instances_before": mesh_dedup.get("instances_before"),
        "instances_after": mesh_dedup.get("instances_after"),
        "merged_groups": mesh_dedup.get("merged_groups"),
        "removed_id_mapping": mesh_dedup.get("removed_id_mapping"),
        "pairs": [
            {
                "instance_a": pair.get("instance_a"),
                "instance_b": pair.get("instance_b"),
                "merge": pair.get("merge"),
                "reason": pair.get("reason"),
            }
            for pair in (mesh_dedup.get("pairs") or [])
        ],
    }

    report["room_bounds"] = {
        "mode": room_bounds.get("mode"),
        "final_bounds": room_bounds.get("final_bounds"),
        "fallback_bounds": room_bounds.get("fallback_bounds"),
        "n_accepted_sides": room_bounds.get("n_accepted_sides"),
        "n_observations": room_bounds.get("n_observations"),
        "warnings": room_bounds.get("warnings"),
        "sides": room_bounds.get("sides"),
    }

    height_errors = []
    wall_height = wall_info.get('height_m')
    if wall_height is None and wall_info.get('walls'):
        wall_height = wall_info['walls'][0].get('height_m')
    if room_height:
        source = room_height.get('source')
        height = room_height.get('height')
        if source not in {'ceiling_multi_view', 'default'}:
            height_errors.append(f'Unknown room-height source: {source}')
        if source == 'default' and not np.isclose(height, room_height.get('default_height')):
            height_errors.append('Default room height differs from its configured fallback')
        if wall_height is not None and not np.isclose(height, wall_height, atol=2e-5):
            height_errors.append('Wall height differs from room_height_estimate.json')
        if wall_info.get('height_source') and wall_info['height_source'] != source:
            height_errors.append('Wall height source differs from room_height_estimate.json')
    report['room_height'] = {
        'height': room_height.get('height', wall_height),
        'source': room_height.get('source', wall_info.get('height_source')),
        'fallback_reason': room_height.get('fallback_reason'),
        'absolute_scale_status': room_height.get('absolute_scale_status'),
        'errors': height_errors,
    }

    report["room_structures"] = validate_room_structures(
        room_structures, structure_manifest, wall_info, nodes
    )
    report['room_structures']['rejected_sam3d_poses'] = room_structures.get('rejected_sam3d_poses', [])
    report["structure_dedup"] = {
        "raw_track_counts": structure_dedup.get("raw_track_counts"),
        "localized_track_counts": structure_dedup.get("localized_track_counts"),
        "instances_after": structure_dedup.get("instances_after"),
        "merged_groups": structure_dedup.get("merged_groups"),
        "conflicts": structure_dedup.get("conflicts"),
        "source_to_structure": structure_dedup.get("source_to_structure"),
        "post_sam3d_mesh": structure_dedup.get("post_sam3d_mesh"),
        "post_instance_review_counts": structure_dedup.get("post_instance_review_counts"),
    }
    report['instance_review'] = validate_instance_review(
        instance_review, manifest, structure_manifest, relationships, nodes,
        removed_after_review=(agent_report or {}).get('removed_object_ids', ()),
    )

    metric_report = read_json(scene_dir / 'metric_scale' / 'metric_scale_report.json')
    metric_errors = []
    if metric_report is not None:
        if metric_report.get('status') != 'applied':
            metric_errors.append(f"Metric scale has not been applied: {metric_report.get('status')}")
        factor = metric_report.get('factor')
        if not isinstance(factor, (int, float)) or not np.isfinite(factor) or factor <= 0:
            metric_errors.append('Metric-scale factor is missing or invalid')
        if metric_report.get('selected_frame_id') is None:
            metric_errors.append('Metric-scale selected frame is missing')
        scale_validation = read_json(scene_dir / 'metric_scale' / 'scale_validation.json')
        if not scale_validation or not scale_validation.get('ok'):
            metric_errors.append('Actual scene/camera/depth scale validation is missing or failed')
        report['metric_scale'] = {
            'status': metric_report.get('status'),
            'factor': metric_report.get('factor'),
            'selected_frame_id': metric_report.get('selected_frame_id'),
            'room_size_m': metric_report.get('room_size_m'),
            'metric_room_height_m': metric_report.get('metric_room_height_m'),
            'source_scene_dir': metric_report.get('source_scene_dir'),
            'selected_quality_score': metric_report.get('selected_quality_score'),
            'validation': scale_validation,
            'errors': metric_errors,
        }

    report['scene_structure_graph'] = validate_component_graph(scene_dir)

    output = scene_dir / "stage35_validation.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    summary_keys = [
        "replacements", "support", "orientation", "object_images", "mesh_dedup",
        "instance_review", "room_bounds", "room_height", "room_structures", "structure_dedup",
        "scene_structure_graph",
    ]
    if metric_report is not None:
        summary_keys.append('metric_scale')
    if agent_report is not None:
        summary_keys.append('scene_agents')
    print(json.dumps({key: report[key] for key in summary_keys}, indent=2)[:9000])
    print("wrote", output)
    agent_errors = []
    if agent_report is not None and agent_report.get('validation_ok') is False:
        agent_errors.append(f"Scene-agent revision validation failed: {agent_report['revision']}")
    errors = (
        height_errors + report["room_structures"]["errors"] + metric_errors
        + report['instance_review']['errors'] + agent_errors
        + report['scene_structure_graph'].get('errors', [])
    )
    if errors:
        raise ValueError(f"Room validation failed: {errors}")


if __name__ == "__main__":
    main()
