"""Build an auditable, editable scene state from pipeline artifacts."""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

import numpy as np
import trimesh

from src.replacement.sand3d_asset import (
    GLB_TO_ZUP,
    bake_into_sam3d,
    load_glb_parts,
    normalize_parts,
    parts_size,
)


SCENE_STATE_SCHEMA = 1
ARTIFACT_ROOTS = ("replacements", "structures", "instance_review")


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    os.replace(temporary, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_id(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value))


def object_root_name(instance_id, stable_uuid=None):
    if stable_uuid is None:
        stable_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"vid2scene:{instance_id}")
    short_uuid = str(stable_uuid).replace("-", "")[:8]
    return f"object_{short_uuid}_{safe_id(instance_id)}"


def resolve_scene_artifact(scene_dir, value):
    if not value:
        return None
    scene_dir = Path(scene_dir).resolve()
    path = Path(value)
    if not path.is_absolute():
        candidate = scene_dir / path
        if candidate.exists():
            return candidate.resolve()
        return (Path(__file__).resolve().parents[2] / path).resolve()
    parts = path.parts
    for root in ARTIFACT_ROOTS:
        if root in parts:
            index = parts.index(root)
            candidate = scene_dir.joinpath(*parts[index:])
            if candidate.exists():
                return candidate.resolve()
    return path.resolve()


def scene_reference(scene_dir, path):
    if not path:
        return None
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(scene_dir).resolve()).as_posix()
    except ValueError:
        return str(path)


def referenced_path(scene_dir, reference):
    if not reference:
        return None
    path = Path(reference)
    return path.resolve() if path.is_absolute() else (Path(scene_dir) / path).resolve()


def artifact_record(scene_dir, path):
    resolved = resolve_scene_artifact(scene_dir, path)
    if resolved is None or not resolved.is_file():
        return None
    return {
        "path": scene_reference(scene_dir, resolved),
        "sha256": file_sha256(resolved),
        "bytes": resolved.stat().st_size,
    }


def _node_world(scene, node):
    transform, geometry_name = scene.graph[node]
    return GLB_TO_ZUP @ np.asarray(transform, dtype=np.float64), scene.geometry[geometry_name]


def _node_bounds(mesh, transform):
    vertices = trimesh.transform_points(mesh.vertices, transform)
    return np.stack([vertices.min(axis=0), vertices.max(axis=0)])


def _combine_bounds(records):
    lower = np.min([record["world_bounds"][0] for record in records], axis=0)
    upper = np.max([record["world_bounds"][1] for record in records], axis=0)
    return np.stack([lower, upper]).tolist()


def _matching_nodes(instance_id, category, index, node_prefix, world_nodes):
    furniture_prefix = f"{category}_{index}"
    prefixes = (node_prefix,) if node_prefix else (f"{furniture_prefix}_p",)
    result = {}
    for name, value in world_nodes.items():
        if node_prefix and name.startswith(node_prefix):
            result[name] = value
        elif not node_prefix and (name == furniture_prefix or name.startswith(f"{furniture_prefix}_p")):
            result[name] = value
    if not result:
        raise ValueError(f"No final GLB nodes found for {instance_id}; tried {prefixes}")
    return result


def _object_images(scene_dir, entry):
    images = entry.get("object_images") or {}
    result = {}
    for key, value in images.items():
        if isinstance(value, str) and resolve_scene_artifact(scene_dir, value):
            result[key] = scene_reference(scene_dir, resolve_scene_artifact(scene_dir, value))
        elif isinstance(value, list):
            paths = [
                scene_reference(scene_dir, resolve_scene_artifact(scene_dir, path))
                for path in value
                if isinstance(path, str) and resolve_scene_artifact(scene_dir, path)
            ]
            if paths:
                result[key] = paths
    return result


def _asset_paths(scene_dir, entry, kind):
    accepted = (entry.get("accepted") or {}).get("artifacts") or {}
    replace_paths = entry.get("replace_paths") or {}
    values = {
        "glb": entry.get("source_glb") or replace_paths.get("glb") or accepted.get("glb_path"),
        "program": replace_paths.get("program") or accepted.get("program_path"),
        "catalog": replace_paths.get("catalog") or accepted.get("catalog_path"),
        "summary": replace_paths.get("summary") or accepted.get("summary_path"),
    }
    result = {}
    for key, value in values.items():
        resolved = resolve_scene_artifact(scene_dir, value)
        if resolved is not None and resolved.is_file():
            result[key] = scene_reference(scene_dir, resolved)
    result["views"] = [
        scene_reference(scene_dir, resolve_scene_artifact(scene_dir, value))
        for value in accepted.get("views") or (replace_paths.get("views") or [])
        if resolve_scene_artifact(scene_dir, value)
    ]
    result["target"] = entry.get("target")
    result["preserve_materials"] = bool(entry.get("materials_preserved", kind == "structure"))
    result["sha256"] = {
        key: file_sha256(referenced_path(scene_dir, result[key]))
        for key in ("glb", "program", "catalog", "summary") if key in result
    }
    return result if "glb" in result and "program" in result else None


def _furniture_matrix(scene_dir, entry, orientation):
    asset = entry.get("_asset")
    if not asset or not entry.get("target") or not orientation.get("T"):
        return None
    glb = referenced_path(scene_dir, asset["glb"])
    parts = load_glb_parts(glb)
    normalize_parts(parts)
    yaw = float((entry.get("yaw_selection") or {}).get("chosen") or 0.0)
    matrix, _ = bake_into_sam3d(
        parts,
        parts_size(parts),
        entry["target"]["local_extents"],
        entry["target"]["local_bounds"],
        yaw,
    )
    return np.asarray(orientation["T"], dtype=np.float64) @ matrix


def _structure_details(entry):
    return {
        key: entry.get(key)
        for key in ("wall_id", "rect", "opening", "pose_refinement", "best_frame_id", "source_track_ids")
        if entry.get(key) is not None
    }


def _support_details(instance_id, relationships, placements):
    relationship = relationships.get(instance_id) or {}
    placement = placements.get(instance_id) or {}
    surface = placement.get("surface") or {}
    return {
        "relationship": relationship.get("relationship"),
        "support_instance_id": relationship.get("support_instance_id"),
        "support_surface_id": relationship.get("support_surface_id") or surface.get("id"),
        "support_surface_part": relationship.get("support_surface_part") or surface.get("part"),
        "support_component_id": relationship.get("support_component_id") or placement.get("support_component_id"),
        "support_part_hint": relationship.get("support_part_hint"),
        "attachment_part_hint": relationship.get("attachment_part_hint"),
        "support_placement_method": relationship.get("support_placement_method") or placement.get("method"),
        "confidence": relationship.get("confidence"),
        "placement": placement,
    }


def _make_object(scene_dir, instance_id, kind, category, index, entry, nodes,
                 structure_entry, orientation, relationships, placements):
    parts = []
    for name, (transform, mesh) in sorted(nodes.items()):
        match = re.match(r".*?_p(\d+)_(.*)$", name)
        parts.append({
            "name": match.group(2) if match else name,
            "source_node": name,
            "world_transform": transform.tolist(),
            "world_bounds": _node_bounds(mesh, transform).tolist(),
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
        })
    asset = _asset_paths(scene_dir, entry, kind)
    entry["_asset"] = asset
    matrix = None
    if kind == "structure":
        matrix = entry.get("canonical_to_world") or (structure_entry or {}).get("canonical_to_world")
    else:
        matrix = _furniture_matrix(scene_dir, entry, orientation.get(instance_id) or {})
    matrix_error = None
    actual_bounds = np.asarray(_combine_bounds(parts))
    if matrix is not None and asset:
        loaded = load_glb_parts(referenced_path(scene_dir, asset["glb"]))
        normalize_parts(loaded)
        predicted = _node_bounds(
            trimesh.util.concatenate([part["mesh"] for part in loaded]),
            np.asarray(matrix, dtype=np.float64),
        )
        matrix_error = float(np.max(np.abs(predicted - actual_bounds)))
        if matrix_error > 0.02:
            matrix = None
    evidence_metadata = None
    images = _object_images(scene_dir, entry)
    review_metadata = scene_dir / "instance_review" / "evidence" / safe_id(instance_id) / "metadata.json"
    if review_metadata.is_file():
        evidence_metadata = scene_reference(scene_dir, review_metadata)
    return {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"vid2scene:{instance_id}")),
        "instance_id": instance_id,
        "kind": kind,
        "category": category,
        "index": int(index),
        "node_prefix": entry.get("node_prefix") or f"{category}_{index}",
        "baseline_node_names": sorted(nodes),
        "status": entry.get("status"),
        "world_bounds": actual_bounds.tolist(),
        "canonical_to_world": np.asarray(matrix, dtype=np.float64).tolist() if matrix is not None else None,
        "canonical_to_world_bounds_error": matrix_error,
        "world_delta": np.eye(4).tolist(),
        "asset": asset,
        "parts": parts,
        "evidence": {
            "images": images,
            "review_metadata": evidence_metadata,
            "front_view": scene_reference(scene_dir, resolve_scene_artifact(scene_dir, (entry.get("front_view") or {}).get("path"))),
            "reference_crop": scene_reference(scene_dir, resolve_scene_artifact(scene_dir, (entry.get("reference") or {}).get("crop"))),
            "reference_cutout": scene_reference(scene_dir, resolve_scene_artifact(scene_dir, (entry.get("reference") or {}).get("cutout"))),
        },
        "structure": _structure_details(structure_entry or entry) if kind == "structure" else None,
        "support": _support_details(instance_id, relationships, placements),
    }


def build_scene_state(scene_dir):
    scene_dir = Path(scene_dir).resolve()
    scene = trimesh.load(scene_dir / "final_scene.glb", force="scene", process=False)
    world_nodes = {str(node): _node_world(scene, node) for node in scene.graph.nodes_geometry}
    replacement = read_json(scene_dir / "replacements" / "replacement_manifest.json", {"instances": {}})
    structures = read_json(scene_dir / "structures" / "structure_manifest.json", {"instances": {}})
    structure_report = read_json(scene_dir / "room_structures.json", {"instances": {}})
    orientations = read_json(scene_dir / "orientation_metrics.json", {"instances": {}})
    relationships = read_json(scene_dir / "instance_relationships.json", {})
    placements = read_json(scene_dir / "support_placements.json", {})
    support_graph = read_json(scene_dir / "support_graph.json", {})
    scale = read_json(scene_dir / "metric_scale" / "metric_scale_report.json", {}) or {}
    structure_entries = structure_report.get("instances") or {}
    if isinstance(structure_entries, list):
        structure_entries = {entry["structure_id"]: entry for entry in structure_entries}
    objects = {}
    claimed = set()
    for kind, manifest in (("furniture", replacement), ("structure", structures)):
        for instance_id, original_entry in (manifest.get("instances") or {}).items():
            entry = dict(original_entry)
            category = entry["category"]
            index = int(entry["index"])
            structure_entry = structure_entries.get(instance_id)
            nodes = _matching_nodes(instance_id, category, index, entry.get("node_prefix"), world_nodes)
            claimed.update(nodes)
            objects[instance_id] = _make_object(
                scene_dir, instance_id, kind, category, index, entry, nodes,
                structure_entry, orientations.get("instances") or {},
                relationships, placements,
            )
    room_nodes = {name: value for name, value in world_nodes.items() if name not in claimed}
    floor = read_json(scene_dir / "floor_material.json", {}) or {}
    wall = read_json(scene_dir / "wall_material.json", {}) or {}
    room = {
        "floor_xy_bounds": floor.get("xy_bounds") or wall.get("floor_xy_bounds"),
        "height": wall.get("height_m") or (read_json(scene_dir / "room_height_estimate.json", {}) or {}).get("height"),
        "floor_material": floor.get("material_directory"),
        "wall_material": wall.get("material_directory"),
        "floor_thickness": floor.get("thickness_m"),
        "floor_tile_size": floor.get("tile_size_m"),
        "wall_thickness": wall.get("thickness_m"),
        "wall_tile_size": wall.get("tile_size_m"),
        "height_source": wall.get("height_source"),
        "nodes": {
            name: {
                "world_transform": transform.tolist(),
                "world_bounds": _node_bounds(mesh, transform).tolist(),
            }
            for name, (transform, mesh) in room_nodes.items()
        },
    }
    state = {
        "schema_version": SCENE_STATE_SCHEMA,
        "scene_id": scene_dir.name,
        "revision": "r000000",
        "parent_revision": None,
        "coordinate_system": "internal_z_up",
        "export_coordinate_system": "glb_y_up",
        "length_unit": "meter" if scale.get("status") == "applied" else "reconstruction_unit",
        "metric_scale_factor": scale.get("factor") if scale.get("status") == "applied" else None,
        "source": {
            "pipeline_scene_dir": str(scene_dir),
            "original_glb_sha256": file_sha256(scene_dir / "final_scene.glb"),
        },
        "room": room,
        "objects": objects,
        "support_graph": support_graph,
        "provenance": {
            "replacement_manifest": "replacements/replacement_manifest.json",
            "structure_manifest": "structures/structure_manifest.json",
            "room_structures": "room_structures.json",
            "orientation_metrics": "orientation_metrics.json",
            "support_placements": "support_placements.json",
        },
        "history": [],
    }
    from src.scene_structure_graph import build_scene_structure_graph
    state["scene_structure_graph"] = build_scene_structure_graph(state)
    return state
