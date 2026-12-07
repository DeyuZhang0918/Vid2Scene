"""Transactional scene revisions, sand3d rebuilding and rollback."""

import copy
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from src.replacement.sand3d_asset import (
    GLB_TO_ZUP,
    load_glb_parts,
    normalize_parts,
    parts_bounds,
    parts_size,
)
from src.replacement.structure_replacer import audit_structure_materials
from src.physical_contacts import assess_secondary_contacts, world_meshes
from src.floor_generation import create_textured_floor
from src.room_layout import create_layout_shell
from src.room_structure import camera_centers_from_extrinsics, constrain_fallback_room_bounds
from src.room_structure_generation import room_wall_specs
from src.scene_agent.placement import transform_parameters, validate_floor_support_operation
from src.scene_agent.texturing import TEXTURE_CATEGORIES, apply_artwork_texture
from src.scene_structure_graph import (
    build_scene_structure_graph,
    component_id,
    write_scene_structure_graph,
)
from src.scene_agent.state import (
    build_scene_state,
    file_sha256,
    object_root_name,
    read_json,
    referenced_path,
    safe_id,
    scene_reference,
    secondary_contact_candidates,
    write_json_atomic,
)
from src.support_surfaces import (
    bottom_footprint,
    choose_surface,
    extract_surfaces,
    place_on_surface,
    scored_candidates,
)
from src.wall_generation import create_textured_walls


REPO_ROOT = Path(__file__).resolve().parents[2]


def _atomic_glb(scene, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".glb.tmp")
    with temporary.open("wb") as file:
        file.write(scene.export(file_type="glb"))
    os.replace(temporary, path)


def _load_parts(scene_dir, object_record, preserve_materials=None):
    asset = object_record.get("asset") or {}
    if not asset.get("glb"):
        return None
    preserve = asset.get("preserve_materials", False) if preserve_materials is None else preserve_materials
    parts = load_glb_parts(referenced_path(scene_dir, asset["glb"]), preserve_materials=preserve)
    normalize_parts(parts)
    return parts


def _object_info(scene_dir, object_record):
    parts = _load_parts(scene_dir, object_record, preserve_materials=False)
    if parts is None or object_record.get("canonical_to_world") is None:
        raise ValueError(f"{object_record['instance_id']} has no editable sand3d geometry")
    return {
        "parts": parts,
        "original_mesh": trimesh.util.concatenate([part["mesh"] for part in parts]),
        "T": np.asarray(object_record["canonical_to_world"], dtype=np.float64),
    }


def _bounds_from_parts(parts, matrix):
    vertices = np.concatenate([
        trimesh.transform_points(part["mesh"].vertices, matrix) for part in parts
    ])
    return np.stack([vertices.min(axis=0), vertices.max(axis=0)])


def _fallback_parts(baseline_scene, record):
    baseline_names = record.get("baseline_node_names") or []
    parts = record.get("parts") or []
    names = baseline_names if len(baseline_names) == len(parts) else [part["source_node"] for part in parts]
    for name, part in zip(names, parts):
        if name not in baseline_scene.graph:
            raise ValueError(f"{record['instance_id']}: missing fallback baseline node {name}")
        transform, geometry_name = baseline_scene.graph[name]
        matrix = GLB_TO_ZUP @ np.asarray(transform, dtype=np.float64)
        yield part, name, baseline_scene.geometry[geometry_name], matrix


def _structure_wall(room, wall_id):
    wall = room_wall_specs(room).get(wall_id)
    if wall is None:
        raise ValueError(f"Unknown frozen wall segment: {wall_id}")
    return wall


def _opening_for_object(object_record, bounds, room):
    structure = object_record.get("structure") or {}
    wall_id = structure.get("wall_id")
    wall = _structure_wall(room, wall_id)
    horizontal_axis = 1 - wall["axis"]
    opening = {
        "structure_id": object_record["instance_id"],
        "wall_id": wall_id,
        "horizontal_bounds": bounds[:, horizontal_axis].tolist(),
        "vertical_bounds": bounds[:, 2].tolist(),
        "size_source": "revisioned_complete_sand3d_world_bounds",
    }
    structure["opening"] = opening
    if room.get("wall_segments"):
        local_span = sorted(value * wall["tangent"][horizontal_axis] for value in opening["horizontal_bounds"])
        structure["rect"] = [*local_span, *opening["vertical_bounds"]]
    else:
        structure["rect"] = [*opening["horizontal_bounds"], *opening["vertical_bounds"]]
    pose = structure.get("pose_refinement")
    if pose:
        normal_axis = 1 - horizontal_axis
        pose["embedded_depth"] = float(bounds[1, normal_axis] - bounds[0, normal_axis])
        pose["window_bottom_z"] = float(bounds[0, 2]) if object_record["category"] == "window" else None
        pose["door_bottom_z"] = float(bounds[0, 2]) if object_record["category"] == "door" else None
    return opening


def _add_root(scene, object_record):
    root = object_root_name(object_record["instance_id"], object_record.get("uuid"))
    scene.graph.update(frame_from="world", frame_to=root, matrix=np.eye(4))
    return root


def _material_directory(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def rebuild_scene(scene_dir, state, baseline_scene, output_path):
    scene_dir = Path(scene_dir).resolve()
    scene = trimesh.Scene()
    claimed = {
        name for record in (state.get("removed_objects") or {}).values()
        for name in record["node_names"]
    }
    for record in state["objects"].values():
        claimed.update(record.get("baseline_node_names") or [])
        claimed.update(part["source_node"] for part in record.get("parts") or [])
    room = state["room"]
    polygon_layout = bool(room.get("footprint_xy"))
    floor_mesh = None
    regenerate_floor = not polygon_layout and bool(
        (state.get("room") or {}).get("floor_bounds_dirty")
        or (state.get("room") or {}).get("camera_containment")
    )
    for node in baseline_scene.graph.nodes_geometry:
        name = str(node)
        if name in claimed or name.startswith("wall_") or (name == "floor" and regenerate_floor):
            continue
        transform, geometry_name = baseline_scene.graph[node]
        matrix = GLB_TO_ZUP @ np.asarray(transform, dtype=np.float64)
        mesh = baseline_scene.geometry[geometry_name].copy()
        scene.add_geometry(mesh, geom_name=name, node_name=name, transform=matrix)
        if name == "floor":
            floor_mesh = mesh.copy()
            floor_mesh.apply_transform(matrix)
    openings = []
    for instance_id, record in state["objects"].items():
        root = _add_root(scene, record)
        matrix = np.asarray(record.get("world_delta") or np.eye(4), dtype=np.float64)
        parts = _load_parts(scene_dir, record)
        new_part_records = []
        if parts is not None and record.get("canonical_to_world") is not None:
            target = (record.get("asset") or {}).get("target")
            if target:
                achieved = parts_size(parts)
                expected = np.array([target["width"], target["depth"], target["height"]])
                if np.any(np.abs(achieved - expected) / np.maximum(expected, 1e-9) > 0.10):
                    raise ValueError(f"{instance_id}: rebuilt sand3d bbox differs from its target")
            if record["kind"] == "structure":
                audit = audit_structure_materials(parts, record["category"])
                if not audit["ok"]:
                    raise ValueError(f"{instance_id}: window has no transparent glass part")
                record["material_audit"] = audit
            world_matrix = matrix @ np.asarray(record["canonical_to_world"], dtype=np.float64)
            world_bounds = _bounds_from_parts(parts, world_matrix)
            for part_index, part in enumerate(parts):
                name = f"{record['node_prefix']}_p{part_index}_{safe_id(part['name'])}"
                scene.add_geometry(
                    part["mesh"], geom_name=name, node_name=name,
                    parent_node_name=root, transform=world_matrix,
                )
                new_part_records.append({
                    "name": part["name"],
                    "source_node": name,
                    "world_transform": world_matrix.tolist(),
                    "world_bounds": _bounds_from_parts([part], world_matrix).tolist(),
                    "vertices": int(len(part["mesh"].vertices)),
                    "triangles": int(len(part["mesh"].faces)),
                })
        else:
            world_vertices = []
            for part, new_name, source_mesh, old_matrix in _fallback_parts(baseline_scene, record):
                mesh = source_mesh.copy()
                new_matrix = matrix @ old_matrix
                scene.add_geometry(
                    mesh, geom_name=new_name, node_name=new_name,
                    parent_node_name=root, transform=new_matrix,
                )
                world = trimesh.transform_points(mesh.vertices, new_matrix)
                world_vertices.append(world)
                updated = dict(part)
                updated["source_node"] = new_name
                updated["world_transform"] = new_matrix.tolist()
                updated["world_bounds"] = np.stack([world.min(axis=0), world.max(axis=0)]).tolist()
                new_part_records.append(updated)
            world_bounds = np.stack([
                np.concatenate(world_vertices).min(axis=0),
                np.concatenate(world_vertices).max(axis=0),
            ])
        record["parts"] = new_part_records
        record["world_bounds"] = world_bounds.tolist()
        if record["kind"] == "structure":
            openings.append(_opening_for_object(record, world_bounds, room))
    if regenerate_floor:
        material = state["room"].get("floor_material")
        if not material:
            raise ValueError("Cannot rebuild a camera-constrained floor without its material")
        empty_cloud = trimesh.Trimesh(vertices=np.empty((0, 3), dtype=np.float64), process=False)
        floor_mesh, floor_info = create_textured_floor(
            empty_cloud, scene.bounds, _material_directory(material),
            thickness=state["room"]["floor_thickness"],
            tile_size=state["room"]["floor_tile_size"],
            xy_bounds=state["room"]["floor_xy_bounds"],
        )
        previous_info = state["room"].get("floor_material_info") or read_json(
            scene_dir / "floor_material.json", {},
        )
        floor_info["floor_point_count"] = previous_info.get("floor_point_count", 0)
        floor_info["material_directory"] = previous_info.get("material_directory", floor_info["material_directory"])
        floor_info["xy_bounds_source"] = "camera_constrained_fallback"
        floor_info["metric_scale_factor"] = previous_info.get("metric_scale_factor")
        floor_info["length_unit"] = state.get("length_unit")
        floor_info["exported_coordinate_system"] = "glb_y_up"
        scene.add_geometry(floor_mesh, geom_name="floor", node_name="floor", transform=np.eye(4))
        state["room"]["floor_material_info"] = floor_info
        state["room"].setdefault("nodes", {})["floor"] = {
            "world_transform": np.eye(4).tolist(),
            "world_bounds": floor_mesh.bounds.tolist(),
        }
        state["room"].pop("floor_bounds_dirty", None)
    if polygon_layout:
        if floor_mesh is None:
            raise ValueError("Cannot rebuild a room layout without its baseline floor")
        obsolete = [scene.graph[name][1] for name in ("floor", "ceiling") if name in scene.graph.nodes_geometry]
        scene.delete_geometry(obsolete)
        shell, info = create_layout_shell(
            {"footprint_xy": room["footprint_xy"], "walls": room["wall_segments"]}, room["height"],
            room.get("height_source"), {"thickness_m": room["floor_thickness"], "tile_size_m": room["floor_tile_size"]},
            floor_mesh.visual.material, _material_directory(room["wall_material"]),
            room["wall_thickness"], room["wall_tile_size"], openings,
        )
        room_nodes = {name: data for name, data in room["nodes"].items() if not name.startswith("wall_")}
        for name, mesh in shell.items():
            scene.add_geometry(mesh, geom_name=name, node_name=name)
            room_nodes[name] = {"world_transform": np.eye(4).tolist(), "world_bounds": mesh.bounds.tolist()}
        room.update(nodes=room_nodes, wall_segments=info["walls"], wall_openings=info["openings"], wall_material_info=info)
    elif room.get("wall_material"):
        if floor_mesh is None:
            raise ValueError("Cannot rebuild walls without the floor mesh")
        walls, info = create_textured_walls(
            floor_mesh,
            scene.bounds,
            _material_directory(state["room"]["wall_material"]),
            thickness=state["room"]["wall_thickness"],
            tile_size=state["room"]["wall_tile_size"],
            height=state["room"]["height"],
            height_source=state["room"].get("height_source") or "frozen_room_height",
            openings=openings,
        )
        room_nodes = state["room"].setdefault("nodes", {})
        for name in list(room_nodes):
            if name.startswith("wall_"):
                room_nodes.pop(name)
        for wall in walls:
            name = wall.metadata["name"]
            scene.add_geometry(wall, geom_name=name, node_name=name)
            room_nodes[name] = {
                "world_transform": np.eye(4).tolist(),
                "world_bounds": wall.bounds.tolist(),
            }
        state["room"]["wall_openings"] = info["openings"]
        state["room"]["wall_material_info"] = info
    scene.apply_transform(GLB_TO_ZUP.T)
    _atomic_glb(scene, output_path)
    fit_folder = scene_dir / "room_material_fit"
    if room.get("wall_material_info") and (fit_folder / "selected_materials.json").is_file():
        from src.room_material_stage import apply_shell_fit, load_shell_fit

        apply_shell_fit(output_path, room["wall_material_info"], load_shell_fit(fit_folder),
                        applied_metric_scale=state.get("metric_scale_factor") or 1.)
    return scene


def _support_info(scene_dir, record, baseline_scene):
    delta = np.asarray(record.get("world_delta") or np.eye(4), dtype=np.float64)
    if record.get("asset") and record.get("canonical_to_world") is not None:
        info = _object_info(scene_dir, record)
        info["T"] = delta @ info["T"]
        return info, "canonical_to_world", delta
    meshes = [mesh.copy().apply_transform(matrix) for _, _, mesh, matrix in _fallback_parts(baseline_scene, record)]
    if not meshes:
        raise ValueError(f"{record['instance_id']}: no fallback mesh for support repair")
    mesh = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    return {"original_mesh": mesh, "T": delta}, "world_delta", np.eye(4)


def repair_support_chain(scene_dir, state, changed_ids, baseline_scene):
    changed_ids = set(changed_ids)
    graph = state.get("support_graph") or {}
    support_of = graph.get("effective_support_of") or {}
    order = graph.get("order") or list(state["objects"])
    repaired = {}
    affected = set(changed_ids)
    for instance_id in sorted(changed_ids & state["objects"].keys()):
        record = state["objects"][instance_id]
        support = record.get("support") or {}
        if support.get("support_placement_method") != "revision_floor_support":
            continue
        floor_matrix, floor_geometry = baseline_scene.graph["floor"]
        floor_top = _bounds_from_parts(
            [{"mesh": baseline_scene.geometry[floor_geometry]}], GLB_TO_ZUP @ floor_matrix,
        )[1, 2]
        info, transform_key, parent = _support_info(scene_dir, record, baseline_scene)
        bottom = bottom_footprint(info)["z_min"]
        dz = float(floor_top - bottom)
        if abs(dz) <= 1e-6 and support.get("placement"):
            continue
        matrix = info["T"].copy()
        matrix[2, 3] += dz
        record[transform_key] = np.linalg.solve(parent, matrix).tolist()
        support["placement"] = {
            "method": "revision_floor_support", "floor_z": float(floor_top),
            "previous_bottom_z": bottom, "translation": [0.0, 0.0, dz],
        }
        repaired[instance_id] = support["placement"]
    for target_id in order:
        support_id = support_of.get(target_id)
        if not support_id or target_id not in state["objects"] or support_id not in state["objects"]:
            continue
        if target_id not in affected and support_id not in affected:
            continue
        record = state["objects"][target_id]
        support, _, _ = _support_info(scene_dir, state["objects"][support_id], baseline_scene)
        target, transform_key, parent_transform = _support_info(scene_dir, record, baseline_scene)
        previous_matrix = target["T"]
        footprint = bottom_footprint(target)
        surfaces = extract_surfaces(support)
        candidates = scored_candidates(footprint, surfaces, max_height_above=np.inf)
        if not candidates:
            raise ValueError(f"{support_id}: revision lost every usable upward support surface")
        assigned = (record.get("support") or {}).get("support_surface_id")
        selected = choose_surface(candidates, assigned_id=assigned, assigned_max_height_above=np.inf)
        if selected is None:
            raise ValueError(f"{support_id}: no valid support surface for {target_id}")
        target, placement = place_on_surface(target, selected, max_xy_shift=np.inf)
        new_matrix = target["T"]
        if assigned == selected["id"] and np.allclose(previous_matrix, new_matrix, atol=1e-5, rtol=0):
            continue
        record[transform_key] = np.linalg.solve(parent_transform, new_matrix).tolist()
        record.setdefault("support", {})["support_surface_id"] = selected["id"]
        record["support"]["support_surface_part"] = selected["part"]
        record["support"]["support_component_id"] = component_id(support_id, selected["part"])
        record["support"]["placement"] = {
            "method": "revision_surface_repair",
            "surface": selected,
            "placement": placement,
        }
        repaired[target_id] = record["support"]["placement"]
        affected.add(target_id)
    return repaired


class RevisionOperationError(ValueError):
    def __init__(self, operation, error):
        self.instance_id = operation.get("instance_id")
        super().__init__(f"{self.instance_id} [{operation.get('op')}]: {error}")


class SceneRevisionStore:
    def __init__(self, scene_dir):
        self.scene_dir = Path(scene_dir).resolve()
        self.root = self.scene_dir / "scene_revisions"
        self.state_path = self.scene_dir / "scene_state.json"

    def initialize(self):
        if self.state_path.is_file():
            state = read_json(self.state_path)
            changed = False
            for record in (state.get("objects") or {}).values():
                asset = record.get("asset") or {}
                if not asset or asset.get("sha256"):
                    continue
                hashes = {}
                for key in ("glb", "program", "catalog", "summary"):
                    path = referenced_path(self.scene_dir, asset.get(key))
                    if path is not None and path.is_file():
                        hashes[key] = file_sha256(path)
                asset["sha256"] = hashes
                changed = True
            graph = build_scene_structure_graph(state)
            if state.get("scene_structure_graph") != graph:
                state["scene_structure_graph"] = graph
                changed = True
            if changed:
                write_json_atomic(self.state_path, state)
            write_scene_structure_graph(self.scene_dir, graph)
            return state
        state = build_scene_state(self.scene_dir)
        baseline = self.root / "r000000"
        baseline.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.scene_dir / "final_scene.glb", baseline / "final_scene.glb")
        state["source"]["baseline_glb"] = "scene_revisions/r000000/final_scene.glb"
        write_json_atomic(baseline / "scene_state.json", state)
        write_json_atomic(baseline / "scene_structure_graph.json", state["scene_structure_graph"])
        write_json_atomic(baseline / "patch.json", {"operations": [], "status": "accepted", "base_revision": None})
        write_json_atomic(self.state_path, state)
        write_scene_structure_graph(self.scene_dir, state["scene_structure_graph"])
        return state

    def current(self):
        if not self.state_path.is_file():
            return self.initialize()
        return read_json(self.state_path)

    def revision_path(self, revision):
        return self.root / revision

    def glb_path(self, revision):
        return self.revision_path(revision) / "final_scene.glb"

    def next_revision(self):
        numbers = [int(path.name[1:]) for path in self.root.glob("r[0-9][0-9][0-9][0-9][0-9][0-9]") if path.is_dir()]
        return f"r{max(numbers, default=0) + 1:06d}"

    def create(self, patch):
        base = self.current()
        expected = patch.get("base_revision")
        if expected != base["revision"]:
            raise ValueError(f"Stale patch base {expected}; current revision is {base['revision']}")
        revision = self.next_revision()
        directory = self.revision_path(revision)
        directory.mkdir(parents=True, exist_ok=False)
        state = copy.deepcopy(base)
        baseline_state = read_json(self.root / "r000000" / "scene_state.json", {"objects": {}})
        for instance_id, record in state["objects"].items():
            if record.get("baseline_node_names"):
                continue
            baseline_record = (baseline_state.get("objects") or {}).get(instance_id) or {}
            record["baseline_node_names"] = [
                part["source_node"] for part in baseline_record.get("parts") or []
            ]
        state["revision"] = revision
        state["parent_revision"] = base["revision"]
        changed = set()
        try:
            for operation in patch.get("operations") or []:
                try:
                    changed.update(self._apply_operation(state, operation, directory))
                except (TypeError, ValueError, FileNotFoundError) as error:
                    raise RevisionOperationError(operation, error) from error
            baseline = trimesh.load(self.glb_path("r000000"), force="scene", process=False)
            repaired = repair_support_chain(self.scene_dir, state, changed, baseline)
            changed.update(repaired)
            scene = rebuild_scene(self.scene_dir, state, baseline, directory / "final_scene.glb")
            contacts = secondary_contact_candidates(self.scene_dir, state)
            if contacts:
                verified, issues = assess_secondary_contacts(state, world_meshes(scene), contacts)
                failed = {(item["source"], item["target"]) for item in issues}
                # Keep broken required edges for the revision validator. Optional
                # observations describe the new geometry and can drop out.
                state["secondary_contacts"] = verified + [
                    edge for edge in contacts if edge["enforcement"] == "required"
                    and (edge["source"], edge["target"]) in failed
                ]
                state["secondary_contact_issues"] = issues
            state["scene_structure_graph"] = build_scene_structure_graph(state)
            state.setdefault("history", []).append({
                "revision": revision,
                "parent": base["revision"],
                "operations": patch.get("operations") or [],
                "support_repairs": repaired,
            })
            write_json_atomic(directory / "scene_state.json", state)
            write_json_atomic(directory / "scene_structure_graph.json", state["scene_structure_graph"])
            record = dict(patch)
            record.update({
                "revision": revision,
                "status": "staged",
                "changed_instances": sorted(changed),
                "support_repairs": repaired,
                "glb_sha256": file_sha256(directory / "final_scene.glb"),
            })
            write_json_atomic(directory / "patch.json", record)
            return state
        except Exception:
            write_json_atomic(directory / "error.json", {"patch": patch, "status": "failed"})
            raise

    def _apply_operation(self, state, operation, directory):
        kind = operation.get("op")
        if kind == "add_object":
            instance_id = operation.get("instance_id")
            if (not isinstance(instance_id, str) or instance_id in state["objects"]
                    or instance_id in (state.get("removed_objects") or {})):
                raise ValueError(f"Added object needs a new instance id: {instance_id}")
            category, separator, index_text = instance_id.rpartition(":")
            if not separator or not category.strip() or not index_text.isdigit():
                raise ValueError(f"Added object id must be category:index: {instance_id}")
            source = operation.get("record")
            if not isinstance(source, dict):
                raise ValueError("add_object needs a complete source record")
            record = copy.deepcopy(source)
            if record.get("category") != category or int(record.get("index", -1)) != int(index_text):
                raise ValueError("Added object category/index do not match its instance id")
            if record.get("kind", "furniture") != "furniture":
                raise ValueError("add_object currently supports furniture/decor, not room structures")
            matrix = np.asarray(record.get("canonical_to_world"), dtype=np.float64)
            delta = np.asarray(record.get("world_delta") or np.eye(4), dtype=np.float64)
            if (
                matrix.shape != (4, 4) or delta.shape != (4, 4)
                or not np.isfinite(matrix).all() or not np.isfinite(delta).all()
                or abs(np.linalg.det(matrix[:3, :3])) <= 1e-12
                or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(delta[3], [0, 0, 0, 1], atol=1e-8)
            ):
                raise ValueError("add_object needs finite canonical/world transforms")
            support = record.get("support") or {}
            relationship = support.get("relationship")
            if relationship not in {"attached_to_wall", "supported_by_floor"}:
                raise ValueError("add_object needs an explicit wall attachment or floor support")
            if relationship == "attached_to_wall" and support.get("wall_id") not in room_wall_specs(state["room"]):
                raise ValueError("A wall-added object needs its frozen AABB wall assignment")
            target = (record.get("asset") or {}).get("target") or {}
            dimensions = np.array([target.get(key, 0.0) for key in ("width", "depth", "height")], dtype=np.float64)
            if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                raise ValueError("add_object needs positive canonical width/depth/height")
            evidence = record.get("evidence") or {}
            metadata = referenced_path(self.scene_dir, evidence.get("review_metadata"))
            mask = referenced_path(self.scene_dir, (evidence.get("images") or {}).get("sam3_mask"))
            if metadata is None or not metadata.is_file() or mask is None or not mask.is_file():
                raise ValueError("add_object needs retained review metadata and a real object mask")
            node_prefix = record.get("node_prefix") or f"{safe_id(category)}_{int(index_text)}"
            if any(item.get("node_prefix") == node_prefix for item in state["objects"].values()):
                raise ValueError(f"Duplicate node prefix: {node_prefix}")
            record.update({
                "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"vid2scene:{instance_id}")),
                "instance_id": instance_id,
                "kind": "furniture",
                "node_prefix": node_prefix,
                "baseline_node_names": [],
                "status": "agent_added",
                "structure": None,
                "parts": [],
                "canonical_to_world": matrix.tolist(),
                "world_delta": delta.tolist(),
            })
            state["objects"][instance_id] = record
            try:
                self._apply_operation(state, {**operation, "op": "set_asset"}, directory)
                parts = _load_parts(self.scene_dir, record)
                achieved = parts_size(parts)
                if np.any(np.abs(achieved - dimensions) / dimensions > 0.10):
                    raise ValueError("Added asset bbox differs from its declared target")
                record["world_bounds"] = _bounds_from_parts(parts, delta @ matrix).tolist()
                record["canonical_to_world_bounds_error"] = 0.0
                record["status"] = "agent_added"
            except Exception:
                state["objects"].pop(instance_id, None)
                raise
            return {instance_id}
        if kind == "repair_fallback_room_bounds":
            room = state.get("room") or {}
            if room.get("footprint_xy"):
                raise ValueError("AABB side repair cannot modify a fitted room perimeter")
            bounds = np.asarray(room.get("floor_xy_bounds"), dtype=np.float64)
            if bounds.shape != (2, 2):
                raise ValueError("Room repair requires finite XY bounds")
            source_report = read_json(self.scene_dir / "room_bounds_estimate.json", {}) or {}
            source_sides = source_report.get("sides") or {}
            fallback_sides = operation.get("fallback_sides") or [
                side for side, record in source_sides.items() if record.get("source") == "floor_fallback"
            ]
            for side in fallback_sides:
                if side not in {"x_min", "x_max", "y_min", "y_max"} or (
                    (source_sides.get(side) or {}).get("source") != "floor_fallback"
                ):
                    raise ValueError(f"Only original floor-fallback sides accept automatic room repair: {side}")
            extrinsic_paths = sorted(
                (self.scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem),
            )
            if not extrinsic_paths:
                raise ValueError("Room repair requires captured extrinsics")
            extrinsics = np.stack([np.loadtxt(path) for path in extrinsic_paths])
            centers = camera_centers_from_extrinsics(extrinsics)
            clearance = float(operation.get("clearance", 0.01))
            lo, hi, containment = constrain_fallback_room_bounds(
                bounds[0], bounds[1],
                {side: "floor_fallback" for side in fallback_sides},
                centers, clearance,
            )
            required = operation.get("required_bounds")
            if required is not None:
                required = np.asarray(required, dtype=np.float64)
                if required.shape != (2, 2) or not np.isfinite(required).all():
                    raise ValueError("Object containment requires finite [[x,y],[x,y]] bounds")
                for side in ("x_min", "x_max", "y_min", "y_max"):
                    axis = 0 if side.startswith("x_") else 1
                    is_min = side.endswith("min")
                    value = required[0 if is_min else 1, axis]
                    current = bounds[0 if is_min else 1, axis]
                    needs_expansion = value < current if is_min else value > current
                    if needs_expansion and side not in fallback_sides:
                        raise ValueError(f"Required expansion touches non-fallback wall: {side}")
                    if side in fallback_sides:
                        if is_min:
                            lo[axis] = min(lo[axis], value)
                        else:
                            hi[axis] = max(hi[axis], value)
            adjustments = {item["side"]: item for item in containment["adjustments"]}
            for side in fallback_sides:
                axis = 0 if side.startswith("x_") else 1
                is_min = side.endswith("min")
                old_position = float(bounds[0 if is_min else 1, axis])
                position = float(lo[axis] if is_min else hi[axis])
                if abs(position - old_position) <= 1e-8:
                    continue
                if side not in adjustments:
                    adjustments[side] = {"side": side, "axis": axis, "position": position}
                else:
                    adjustments[side]["position"] = position
                adjustments[side]["outward_delta"] = position - old_position
                adjustments[side]["object_containment"] = required is not None
            containment["adjustments"] = list(adjustments.values())
            if not containment["adjustments"]:
                raise ValueError("No fallback wall adjustment is required")
            expected = operation.get("expected_bounds")
            if expected is not None and not np.allclose(np.stack([lo, hi]), expected, atol=1e-8, rtol=0):
                raise ValueError("Computed room bounds differ from the reviewed patch")
            adjusted_sides = set(adjustments)
            attached = [
                instance_id for instance_id, record in state["objects"].items()
                if (record.get("structure") or {}).get("wall_id") in adjusted_sides
            ]
            if attached and operation.get("move_attached_structures") is not True:
                raise ValueError(f"Wall repair needs explicit attached-structure relocation: {attached}")
            changed = set()
            for instance_id in attached:
                record = state["objects"][instance_id]
                side = record["structure"]["wall_id"]
                axis = 0 if side.startswith("x_") else 1
                is_min = side.endswith("min")
                old_position = float(bounds[0 if is_min else 1, axis])
                new_position = float(lo[axis] if is_min else hi[axis])
                delta = np.eye(4)
                delta[axis, 3] = new_position - old_position
                record["world_delta"] = (
                    delta @ np.asarray(record.get("world_delta") or np.eye(4))
                ).tolist()
                record["structure"]["wall_repair"] = {
                    "wall_id": side, "old_position": old_position,
                    "new_position": new_position, "preserved_projection": True,
                }
                changed.add(instance_id)
            containment.update({
                "unit": state.get("length_unit"),
                "source_report": "room_bounds_estimate.json",
                "previous_bounds": bounds.tolist(),
                "bounds": np.stack([lo, hi]).tolist(),
                "moved_attached_structures": attached if operation.get("move_attached_structures") else [],
            })
            room["floor_xy_bounds"] = np.stack([lo, hi]).tolist()
            room["camera_containment"] = containment
            room["floor_material_info"] = read_json(self.scene_dir / "floor_material.json", {}) or {}
            room["floor_bounds_dirty"] = True
            return changed
        instance_id = operation.get("instance_id")
        if instance_id not in state["objects"]:
            raise ValueError(f"Unknown object in patch: {instance_id}")
        record = state["objects"][instance_id]
        if kind == "set_floor_support":
            validate_floor_support_operation(self.scene_dir, state, record, operation)
            previous = record.get("support") or {}
            record["support"] = {
                "relationship": "supported_by_floor", "support_surface_id": "floor/top#0",
                "support_placement_method": "revision_floor_support",
                "source": "reviewed_captured_views",
                "previous_relationship": previous.get("relationship"),
                "evidence": operation["evidence"], "reason": operation["reason"],
            }
            graph = state.get("support_graph") or {}
            support_id = (graph.get("effective_support_of") or {}).pop(instance_id, None)
            if support_id and instance_id in (graph.get("edges") or {}).get(support_id, []):
                graph["edges"][support_id].remove(instance_id)
                if not graph["edges"][support_id]:
                    del graph["edges"][support_id]
            return {instance_id}
        if kind == "remove_object":
            if record.get("kind") != "furniture":
                raise ValueError("remove_object only accepts furniture instances")
            graph = state.get("support_graph") or {}
            support_of = graph.get("effective_support_of") or {}
            dependents = {
                key for key, item in state["objects"].items()
                if (item.get("support") or {}).get("support_instance_id") == instance_id
                or support_of.get(key) == instance_id
            }
            if dependents:
                raise ValueError(f"{instance_id} still supports or attaches {sorted(dependents)}")
            def involves_removed(edge):
                return any((edge.get(key) or "").split("/", 1)[0] == instance_id for key in ("source", "target"))

            contacts = state.get("secondary_contacts") or []
            if any(edge.get("enforcement") == "required" and involves_removed(edge) for edge in contacts):
                raise ValueError(f"{instance_id} still belongs to a required contact")
            for key in ("secondary_contacts", "secondary_contact_issues"):
                if key in state:
                    state[key] = [edge for edge in state[key] or [] if not involves_removed(edge)]
            if graph:
                graph["effective_support_of"] = {key: value for key, value in support_of.items() if key != instance_id}
                graph["order"] = [key for key in graph.get("order", []) if key != instance_id]
                graph["edges"] = {
                    key: [child for child in children if child != instance_id]
                    for key, children in (graph.get("edges") or {}).items()
                    if key != instance_id and any(child != instance_id for child in children)
                }
                graph["broken_edges"] = [
                    edge for edge in graph.get("broken_edges", [])
                    if instance_id not in (edge.get("target"), edge.get("support"))
                ]
            state.setdefault("removed_objects", {})[instance_id] = {
                "node_names": sorted(set(record.get("baseline_node_names") or ())
                                     | {part["source_node"] for part in record.get("parts") or []}),
                "reason": operation.get("reason"),
            }
            del state["objects"][instance_id]
            return {instance_id}
        if kind == "update_transform":
            translation, angles = transform_parameters(operation)
            rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            center = np.asarray(record["world_bounds"], dtype=np.float64).mean(axis=0)
            delta = np.eye(4)
            delta[:3, :3] = rotation
            delta[:3, 3] = center + translation - rotation @ center
            record["world_delta"] = (delta @ np.asarray(record.get("world_delta") or np.eye(4))).tolist()
            return {instance_id}
        if kind == "set_asset_axis_permutation":
            category = record.get("category", "").strip().lower()
            if category not in {"pillow", "cushion", "throw pillow", "throw cushion"}:
                raise ValueError("Canonical depth/height permutation is restricted to pillows/cushions")
            previous = (record.get("asset") or {}).get("target") or {}
            if not all(key in previous for key in ("width", "depth", "height")):
                raise ValueError("Axis permutation needs a complete current target")
            target = copy.deepcopy(previous)
            target["depth"] = float(previous["height"])
            target["height"] = float(previous["depth"])
            supplied = operation.get("target")
            if supplied is not None and any(
                abs(float(supplied.get(key, target[key])) - float(target[key])) > 1e-8
                for key in ("width", "depth", "height")
            ):
                raise ValueError("Axis permutation cannot rescale or reorder dimensions differently")
            changed = self._apply_operation(state, {
                **operation, "op": "set_asset_dimensions", "target": target,
            }, directory)
            record["asset"]["dimension_correction"]["method"] = "canonical_depth_height_permutation"
            return changed
        if kind == "set_asset_dimensions":
            if record.get("kind") != "furniture" or not record.get("asset") or record.get("canonical_to_world") is None:
                raise ValueError("Size correction requires an editable sand3d furniture asset")
            target = operation.get("target") or {}
            previous = record["asset"].get("target") or {}
            keys = ("width", "depth", "height")
            if not all(key in target and key in previous for key in keys):
                raise ValueError("Size correction needs complete previous and requested targets")
            old = np.array([float(previous[key]) for key in keys], dtype=np.float64)
            new = np.array([float(target[key]) for key in keys], dtype=np.float64)
            if not np.isfinite([old, new]).all() or np.any(new <= 0) or np.any(old <= 0):
                raise ValueError("Requested asset dimensions must be finite and positive")
            ratio = new / old
            parts = _load_parts(self.scene_dir, record, preserve_materials=False)
            if parts is None:
                raise ValueError("Size correction requires canonical sand3d parts")
            # The paired set_asset supplies geometry already rebuilt to ``target``.
            # Scaling canonical_to_world by ratio here would apply the correction twice.
            matrix = np.asarray(record["canonical_to_world"], dtype=np.float64).copy()
            world_delta = np.asarray(record.get("world_delta") or np.eye(4), dtype=np.float64)
            old_bounds = np.asarray(record["world_bounds"], dtype=np.float64)
            anchor = np.array([
                old_bounds[:, 0].mean(), old_bounds[:, 1].mean(), old_bounds[0, 2],
            ])
            predicted = _bounds_from_parts(parts, world_delta @ matrix)
            predicted_anchor = np.array([
                predicted[:, 0].mean(), predicted[:, 1].mean(), predicted[0, 2],
            ])
            anchor_delta = np.eye(4)
            anchor_delta[:3, 3] = anchor - predicted_anchor
            record["canonical_to_world"] = matrix.tolist()
            record["world_delta"] = (anchor_delta @ world_delta).tolist()
            corrected_target = copy.deepcopy(previous)
            corrected_target.update(copy.deepcopy(target))
            record["asset"]["target"] = corrected_target
            record["asset"]["dimension_correction"] = {
                "previous": old.tolist(), "requested": new.tolist(), "ratio": ratio.tolist(),
                "reason": operation.get("reason") or "Evidence-guided size correction",
                "evidence": operation.get("evidence") or [],
                "anchor": "previous_world_xy_center_and_bottom_z",
                "canonical_transform_policy": "unchanged_for_target_sized_rebuilt_asset",
            }
            return {instance_id}
        if kind == "set_structure_geometry":
            opening = operation.get("opening")
            target = operation.get("asset_target")
            if not isinstance(opening, dict) or not isinstance(target, dict):
                raise ValueError("Structure geometry revision needs a reviewed opening and rebuilt-asset target")
            structure = record.get("structure") or {}
            wall_id = structure.get("wall_id")
            axis = _structure_wall(state["room"], wall_id)["axis"]
            tangent = 1 - axis
            bounds = np.asarray(record["world_bounds"], dtype=np.float64)
            previous_target = record["asset"]["target"]
            old_width = float(bounds[1, tangent] - bounds[0, tangent])
            old_height = float(bounds[1, 2] - bounds[0, 2])
            expected = {
                "width": float(previous_target["width"]) * float(opening.get("world_width") or old_width) / old_width,
                "depth": float(operation.get("depth") if operation.get("depth") is not None else previous_target["depth"]),
                "height": float(previous_target["height"]) * float(opening.get("world_height") or old_height) / old_height,
            }
            if any(
                key not in target or not np.isfinite(float(target[key]))
                or abs(float(target[key]) - expected[key]) > 1e-8
                for key in ("width", "depth", "height")
            ):
                raise ValueError("Structure asset target does not match its reviewed world opening")
            changed = self._apply_operation(state, {
                **operation, **opening, "op": "set_structure_opening",
                "asset_rebuilt_to_target": True,
            }, directory)
            if operation.get("depth") is not None:
                changed.update(self._apply_operation(state, {
                    **operation, "op": "set_structure_depth",
                }, directory))
            changed.update(self._apply_operation(state, {
                **operation, "op": "set_structure_projection",
            }, directory))
            record["asset"]["target"] = copy.deepcopy(target)
            evidence_frame_ids = list(record["structure"].get("evidence_frame_ids") or [])
            color_dir = (self.scene_dir / "color").resolve()
            for value in operation.get("evidence") or []:
                path = Path(value).resolve() if isinstance(value, str) else None
                if (
                    path is not None and path.parent == color_dir and path.stem.isdigit()
                    and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file()
                    and int(path.stem) not in evidence_frame_ids
                ):
                    evidence_frame_ids.append(int(path.stem))
            if evidence_frame_ids:
                record["structure"]["evidence_frame_ids"] = evidence_frame_ids
            record["structure"]["geometry_correction"] = {
                "asset_target": copy.deepcopy(target),
                "source": operation.get("source"),
                "evidence": operation.get("evidence") or [],
                "reason": operation.get("reason"),
                "occluded_completion": operation.get("allow_occluded_completion") is True,
            }
            return changed
        if kind == "set_structure_depth":
            if record["kind"] != "structure" or not record.get("asset"):
                raise ValueError("Only editable door/window assets accept depth correction")
            depth = float(operation.get("depth"))
            if not np.isfinite(depth) or depth <= 0:
                raise ValueError("Structure depth must be finite and positive")
            old = float(record["asset"]["target"]["depth"])
            if old <= 1e-9:
                raise ValueError("Original structure depth is degenerate")
            matrix = np.asarray(record["canonical_to_world"], dtype=np.float64)
            depth_scale = float(np.linalg.norm(matrix[:3, 1]))
            if depth_scale <= 1e-9:
                raise ValueError("Canonical-to-world structure depth axis is degenerate")
            previous_world_depth = depth_scale * old
            matrix[:3, 1] /= depth_scale
            record["canonical_to_world"] = matrix.tolist()
            record["asset"]["target"]["depth"] = depth
            wall_id = (record.get("structure") or {}).get("wall_id")
            axis = _structure_wall(state["room"], wall_id)["axis"]
            bounds = np.asarray(record["world_bounds"], dtype=np.float64).copy()
            center = float(bounds[:, axis].mean())
            bounds[:, axis] = [center - depth * 0.5, center + depth * 0.5]
            record["world_bounds"] = bounds.tolist()
            record.setdefault("structure", {})["depth_correction"] = {
                "previous_depth": old,
                "previous_world_depth": previous_world_depth,
                "depth": depth,
                "world_depth_contract": "absolute_metric_depth_after_correction",
                "reason": operation.get("reason") or "wall-asset depth is not directly observable",
            }
            return {instance_id}
        if kind == "set_structure_projection":
            if record["kind"] != "structure":
                raise ValueError("Only doors/windows accept wall-projection correction")
            projection = float(operation.get("interior_projection"))
            if not np.isfinite(projection) or projection < 0.0:
                raise ValueError("Interior projection must be finite and nonnegative")
            structure = record.get("structure") or {}
            wall_id = structure.get("wall_id")
            wall = _structure_wall(state["room"], wall_id)
            axis, inward, wall_position = wall["axis"], wall["inward"], wall["position"]
            sign = inward[axis]
            bounds = np.asarray(record["world_bounds"], dtype=np.float64)
            current = float(bounds[1, axis] - wall_position) if sign > 0 else float(wall_position - bounds[0, axis])
            depth = float(bounds[1, axis] - bounds[0, axis])
            if depth - projection < float(state["room"].get("wall_thickness") or 0.0):
                raise ValueError("Structure must extend through the wall, not only into the room")
            delta = np.eye(4)
            delta[:3, 3] = inward * (projection - current)
            record["world_delta"] = (delta @ np.asarray(record.get("world_delta") or np.eye(4))).tolist()
            structure["projection_correction"] = {
                "previous_interior_projection": current,
                "interior_projection": projection,
                "wall_id": wall_id,
            }
            record["structure"] = structure
            return {instance_id}
        if kind == "set_structure_opening":
            if record["kind"] != "structure":
                raise ValueError("Only doors/windows accept opening correction")
            structure = record.get("structure") or {}
            wall_id = structure.get("wall_id")
            wall = _structure_wall(state["room"], wall_id)
            axis = wall["axis"]
            tangent = 1 - axis
            bounds = np.asarray(record["world_bounds"], dtype=np.float64)
            previous = bounds.copy()
            old_width = float(bounds[1, tangent] - bounds[0, tangent])
            old_height = float(bounds[1, 2] - bounds[0, 2])
            old_center = float(bounds[:, tangent].mean())
            old_bottom = float(bounds[0, 2])
            width = float(operation["world_width"] if operation.get("world_width") is not None else old_width)
            center = float(operation["center_u"] if operation.get("center_u") is not None else old_center)
            bottom = float(operation["bottom_z"] if operation.get("bottom_z") is not None else old_bottom)
            if operation.get("top_z") is not None:
                top = float(operation["top_z"])
            elif operation.get("bottom_z") is not None:
                top = bottom + old_height
            else:
                top = float(bounds[1, 2])
            height = top - bottom
            if not np.isfinite([width, center, bottom, top, height]).all() or width <= 0 or height <= 0:
                raise ValueError("Opening dimensions must be finite and positive")
            room_height = float(state["room"]["height"])
            occluded_completion = operation.get("allow_occluded_completion") is True
            if occluded_completion:
                color_dir = (self.scene_dir / "color").resolve()
                evidence_frames = {
                    Path(value).resolve().stem for value in operation.get("evidence") or []
                    if isinstance(value, str) and Path(value).resolve().parent == color_dir
                    and Path(value).resolve().suffix.lower() in {".jpg", ".jpeg", ".png"}
                    and Path(value).resolve().is_file()
                }
                if (
                    record["category"] != "window" or operation.get("top_z") is None
                    or len(evidence_frames) < 2
                ):
                    raise ValueError("Occluded window completion requires explicit top_z and two captured frames")
            if record["category"] == "door":
                bottom = 0.0
                top = height
            if bottom < -1e-6 or top > room_height + 1e-6 or bottom >= top:
                raise ValueError("Corrected opening lies outside room height")
            if center - width * 0.5 < wall["span"][0] - 1e-6 or center + width * 0.5 > wall["span"][1] + 1e-6:
                raise ValueError("Corrected opening lies outside its wall span")
            if record["category"] == "window" and bottom <= 0.0:
                raise ValueError("A window must retain positive sill height")
            matrix = np.asarray(record["canonical_to_world"], dtype=np.float64)
            if operation.get("asset_rebuilt_to_target") is not True:
                matrix[:3, 0] *= width / old_width
                matrix[:3, 2] *= height / old_height
            record["canonical_to_world"] = matrix.tolist()
            translation = np.zeros(3)
            translation[tangent] = center - old_center
            translation[2] = bottom - old_bottom
            delta = np.eye(4)
            delta[:3, 3] = translation
            record["world_delta"] = (delta @ np.asarray(record.get("world_delta") or np.eye(4))).tolist()
            bounds[:, tangent] = [center - width * 0.5, center + width * 0.5]
            bounds[:, 2] = [bottom, top]
            record["world_bounds"] = bounds.tolist()
            structure["opening_correction"] = {
                "previous_world_bounds": previous.tolist(),
                "world_width": width,
                "center_u": center,
                "bottom_z": bottom,
                "top_z": top,
                "source": operation.get("source") or "multi_view_agent_estimate",
                "reason": operation.get("reason") or "Reconcile complete structure projection with multiple real frames",
                "canonical_transform_policy": (
                    "unchanged_width_height_for_target_sized_rebuilt_asset"
                    if operation.get("asset_rebuilt_to_target") is True
                    else "scale_width_height_for_existing_asset"
                ),
            }
            record["structure"] = structure
            return {instance_id}
        if kind == "set_asset":
            if not record.get("asset"):
                raise ValueError(f"{instance_id}: fallback-only objects need a sand3d source before replacement")
            asset = copy.deepcopy(record["asset"])
            asset_dir = directory / "assets" / safe_id(instance_id)
            asset_dir.mkdir(parents=True, exist_ok=True)
            workspace_root = (self.root / "_workspaces").resolve()
            copied = {}
            for key in ("glb", "program", "catalog", "summary"):
                value = operation.get(key)
                path = referenced_path(self.scene_dir, value)
                if path is None or not path.is_file():
                    raise FileNotFoundError(f"{instance_id}: missing {key}: {value}")
                try:
                    path.relative_to(workspace_root)
                except ValueError as error:
                    raise ValueError(f"Agent assets must be isolated under {workspace_root}") from error
                destination = asset_dir / path.name
                shutil.copy2(path, destination)
                copied[key] = destination
                asset[key] = scene_reference(self.scene_dir, destination)
            asset.pop("reference_texture", None)
            reference = operation.get("reference_texture")
            if reference:
                if record["category"].strip().lower() not in TEXTURE_CATEGORIES:
                    raise ValueError(f"Reference front textures are not enabled for {record['category']}")
                image_path = referenced_path(self.scene_dir, reference)
                if image_path is None or not image_path.is_file():
                    raise FileNotFoundError(f"Missing artwork reference image: {reference}")
                image_path.relative_to(workspace_root)
                cropped = asset_dir / "reference_front.png"
                textured = asset_dir / f"{copied['glb'].stem}_textured.glb"
                texture_record = apply_artwork_texture(copied["glb"], image_path, textured, cropped)
                copied["glb"] = textured
                asset["glb"] = scene_reference(self.scene_dir, textured)
                asset["reference_texture"] = {
                    "image": scene_reference(self.scene_dir, cropped),
                    "sha256": file_sha256(cropped),
                    "record": texture_record,
                }
            views = []
            for value in operation.get("views") or []:
                path = referenced_path(self.scene_dir, value)
                if path is None or not path.is_file():
                    continue
                path.relative_to(workspace_root)
                destination = asset_dir / path.name
                shutil.copy2(path, destination)
                views.append(scene_reference(self.scene_dir, destination))
            asset["views"] = views
            asset["preserve_materials"] = True
            asset["sha256"] = {key: file_sha256(path) for key, path in copied.items()}
            record["asset"] = asset
            record["status"] = "agent_revised"
            return {instance_id}
        raise ValueError(f"Unsupported scene operation: {kind}")

    def record_validation(self, revision, validation):
        write_json_atomic(self.revision_path(revision) / "validation.json", validation)
        if validation.get("physics") is not None:
            write_json_atomic(self.revision_path(revision) / "physics_report.json", validation["physics"])

    def accept(self, revision, validation=None):
        validation = validation or read_json(self.revision_path(revision) / "validation.json")
        if not validation or not validation.get("ok"):
            raise ValueError("A revision cannot be accepted before deterministic validation passes")
        directory = self.revision_path(revision)
        state = read_json(directory / "scene_state.json")
        current = self.current()
        if state.get("parent_revision") is not None and current["revision"] != state["parent_revision"]:
            raise ValueError(
                f"Stale revision {revision}: parent={state['parent_revision']}, current={current['revision']}"
            )
        staged = self.scene_dir / "final_scene.glb.agent.tmp"
        shutil.copy2(directory / "final_scene.glb", staged)
        os.replace(staged, self.scene_dir / "final_scene.glb")
        state["scene_structure_graph"] = build_scene_structure_graph(state)
        write_json_atomic(self.state_path, state)
        write_scene_structure_graph(self.scene_dir, state["scene_structure_graph"])
        patch_path = directory / "patch.json"
        patch = read_json(patch_path)
        patch["status"] = "accepted"
        patch["validation"] = validation
        write_json_atomic(patch_path, patch)
        return state

    def rollback(self, revision):
        state = read_json(self.revision_path(revision) / "scene_state.json")
        if not self.glb_path(revision).is_file():
            raise FileNotFoundError(f"Revision GLB is missing: {revision}")
        staged = self.scene_dir / "final_scene.glb.rollback.tmp"
        shutil.copy2(self.glb_path(revision), staged)
        os.replace(staged, self.scene_dir / "final_scene.glb")
        state.setdefault("history", []).append({"rollback_to": revision})
        state["scene_structure_graph"] = build_scene_structure_graph(state)
        write_json_atomic(self.state_path, state)
        write_scene_structure_graph(self.scene_dir, state["scene_structure_graph"])
        return state
