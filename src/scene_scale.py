"""Uniform world/camera scaling and explicit reconstruction-to-meter metadata updates."""

import hashlib
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import trimesh


GLB_TO_ZUP = np.array([
    [1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1],
], dtype=np.float64)


def scale_matrix(factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Metric-scale factor must be positive and finite")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] *= float(factor)
    return matrix


def scale_extrinsic(extrinsic, factor):
    """Scale only translation of an OpenCV world-to-camera matrix."""
    extrinsic = np.asarray(extrinsic, dtype=np.float64).copy()
    if extrinsic.shape != (4, 4):
        raise ValueError(f"Expected a 4 x 4 extrinsic, got {extrinsic.shape}")
    if not np.allclose(extrinsic[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("Extrinsic bottom row is not [0, 0, 0, 1]")
    extrinsic[:3, 3] *= float(factor)
    return extrinsic


def read_scale_report(scene_dir):
    path = Path(scene_dir) / "metric_scale" / "metric_scale_report.json"
    return json.loads(path.read_text()) if path.is_file() else None


def applied_scale(scene_dir):
    report = read_scale_report(scene_dir)
    if report and report.get("status") == "applied":
        factor = float(report["factor"])
        scale_matrix(factor)
        return factor
    return 1.0


def _multiply(value, factor):
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) * factor
    return (np.asarray(value, dtype=np.float64) * factor).tolist()


def _scale_tree(value, factor, linear_keys=frozenset(), area_keys=frozenset(),
                matrix_keys=frozenset(), skip_keys=frozenset({"config"})):
    if isinstance(value, list):
        return [_scale_tree(item, factor, linear_keys, area_keys, matrix_keys, skip_keys) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in skip_keys:
            result[key] = item
        elif key in linear_keys:
            result[key] = _multiply(item, factor)
        elif key in area_keys:
            result[key] = _multiply(item, factor ** 2)
        elif key in matrix_keys and item is not None:
            matrix = np.asarray(item, dtype=np.float64)
            if key == "transform":
                matrix = matrix.copy()
                matrix[:3, 3] *= factor
            else:
                matrix = scale_matrix(factor) @ matrix
            result[key] = matrix.tolist()
        else:
            result[key] = _scale_tree(item, factor, linear_keys, area_keys, matrix_keys, skip_keys)
    return result


def _transform_json(relative_path, data, factor):
    common_bounds = {"xy_bounds", "floor_xy_bounds", "bounds", "span", "horizontal_bounds", "vertical_bounds"}
    if relative_path == "room_height_estimate.json":
        linear = {"height", "default_height", "residual", "span", "camera_z_p90", "room_diagonal"}
    elif relative_path == "room_bounds_estimate.json":
        linear = {"position", "residual", "span", "z_extent", "weighted_mad", "prior_deviation"}
        for name in ("fallback_bounds", "floor_point_extent", "final_bounds"):
            if data.get(name):
                data[name] = {key: _multiply(value, factor) for key, value in data[name].items()}
    elif relative_path in {"floor_material.json", "wall_material.json"}:
        linear = common_bounds | {"top_z", "thickness_m", "tile_size_m", "height_m", "inner_plane_position", "bottom_z"}
        linear |= {"footprint_xy", "start", "end", "rect"}
    elif relative_path == "room_layout.json":
        linear = {"footprint_xy", "start", "end", "height", "width", "depth", "front_position", "bounds_xy",
                  "position", "span", "bounds_along_wall", "base_positions"}
    elif relative_path == "wall_candidates.json":
        linear = {"position", "span"}
    elif relative_path == "orientation_metrics.json":
        linear = {"scale", "floor_offset_m", "bottom_after_m", "bottom_z_m", "wall_position_m",
                  "wall_tangent_shift_m", "wall_snap_offset_m", "center_to_wall_m", "floor_correction_m"}
        return _scale_tree(data, factor, linear, matrix_keys={"T"})
    elif relative_path == "support_placements.json":
        linear = {
            "z", "z_max", "z_use", "height_gap", "footprint", "bbox_xy", "center_xy",
            "surface_z", "surface_footprint", "previous_bottom_z", "new_bottom_z",
            "translation", "sink", "xy_shift", "max_xy_shift",
        }
        area = {"area", "hull_area", "overlap_area"}
        return _scale_tree(data, factor, linear, area_keys=area)
    elif relative_path == "instance_relationships.json":
        linear = {"support_new_bottom_z", "wall_position_m", "wall_tangent_shift_m", "wall_snap_offset_m",
                  "center_to_wall_m", "floor_correction_m"}
    elif relative_path in {"room_structures.json", "structures/structure_manifest.json"}:
        linear = {
            "wall_height", "room_bounds", "rect", "full_wall_rect", "world_bounds",
            "horizontal_bounds", "vertical_bounds", "wall_tangent_shift", "window_bottom_shift",
            "door_bottom_z", "window_bottom_z", "embedded_depth", "wall_inner_plane_position",
            "start", "end", "ray_wall_distance", "sam3d_nearest_wall_distance",
        }
        return _scale_tree(data, factor, linear, matrix_keys={"canonical_to_world", "transform"})
    else:
        raise ValueError(f"No explicit metric-scale schema for {relative_path}")
    return _scale_tree(data, factor, linear)


def _remove_path(path):
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def write_metric_glb(original, target, factor):
    """Apply a root transform without re-encoding textures or local mesh data."""
    from src.room_material_glb import ShellGLB

    scale_matrix(factor)
    glb = ShellGLB(original)
    for scene in glb.doc["scenes"]:
        children = scene.get("nodes", [])
        if children:
            root = glb._add("nodes", {"scale": [float(factor)] * 3, "children": children})
            scene["nodes"] = [root]
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    glb.write(target)


def apply_metric_scale(scene_dir, factor, source_scene_dir=None):
    """Transactionally replace final metric artifacts, retaining original files."""
    scene_dir = Path(scene_dir).resolve()
    report_path = scene_dir / "metric_scale" / "metric_scale_report.json"
    existing = read_scale_report(scene_dir)
    if existing and existing.get("status") == "applied":
        if not np.isclose(existing["factor"], factor, rtol=1e-10, atol=1e-12):
            raise ValueError("Scene already has a different applied metric scale")
        return existing
    if existing and existing.get("status") != "estimated":
        raise ValueError(f"Scene is not ready for scaling: {existing and existing.get('status')}")
    matrix = scale_matrix(factor)
    work_dir = scene_dir / "metric_scale"
    staging = work_dir / "staged_scale"
    backup = work_dir / "pre_scale"
    if staging.exists():
        shutil.rmtree(staging)
    if backup.exists():
        raise FileExistsError(f"Unresolved scale backup exists: {backup}")
    staging.mkdir(parents=True)

    original_glb = scene_dir / "final_scene.glb"
    write_metric_glb(original_glb, staging / "final_scene.glb", factor)
    cloud = trimesh.load(scene_dir / "point_cloud.ply", process=False)
    cloud.apply_transform(matrix)
    cloud.export(staging / "point_cloud.ply", file_type="ply")

    source_depth_paths = sorted((scene_dir / "depth").glob("*.png"), key=lambda path: int(path.stem))
    source_extrinsic_paths = sorted((scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem))
    if not source_depth_paths or len(source_depth_paths) != len(source_extrinsic_paths):
        raise ValueError("Depth/extrinsic frame counts must match and be nonzero")
    (staging / "depth").mkdir()
    (staging / "extrinsics").mkdir()
    for path in source_depth_paths:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16:
            raise ValueError(f"Expected uint16 millimeter depth: {path}")
        scaled = np.asarray(depth, dtype=np.float64) * factor
        if scaled.max(initial=0) > np.iinfo(np.uint16).max:
            raise OverflowError(f"Metric depth exceeds uint16 millimeter range: {path}")
        if not cv2.imwrite(str(staging / "depth" / path.name), np.rint(scaled).astype(np.uint16)):
            raise IOError(f"Cannot write scaled depth for {path}")
    for path in source_extrinsic_paths:
        np.savetxt(staging / "extrinsics" / path.name, scale_extrinsic(np.loadtxt(path), factor))

    json_names = [
        "room_height_estimate.json", "room_bounds_estimate.json", "room_layout.json", "floor_material.json",
        "wall_material.json", "wall_candidates.json", "orientation_metrics.json",
        "support_placements.json", "instance_relationships.json", "room_structures.json",
        "structures/structure_manifest.json",
    ]
    for name in json_names:
        source = scene_dir / name
        if not source.is_file():
            continue
        data = json.loads(source.read_text())
        transformed = _transform_json(name, data, factor)
        if name not in {"support_placements.json", "instance_relationships.json"}:
            transformed["metric_scale_factor"] = factor
            transformed["length_unit"] = "meter"
        if name == "room_height_estimate.json":
            transformed["absolute_scale_status"] = "moge3_monocular_metric_estimate_not_measurement"
        if name == "structures/structure_manifest.json":
            transformed["local_target_unit"] = "sam3d_local_unchanged"
        if "config" in transformed:
            transformed["config_length_unit"] = "reconstruction_units_historical"
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(transformed, indent=2, ensure_ascii=False))

    relative_paths = [Path("final_scene.glb"), Path("point_cloud.ply"), Path("depth"), Path("extrinsics")]
    relative_paths += [Path(name) for name in json_names if (scene_dir / name).is_file()]
    for name in ("stage35_validation.json", "videos"):
        if (scene_dir / name).exists():
            relative_paths.append(Path(name))
    moved_to_backup = []
    installed = []
    try:
        for relative in relative_paths:
            original = scene_dir / relative
            saved = backup / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            original.rename(saved)
            moved_to_backup.append((original, saved))
        for relative in relative_paths:
            staged = staging / relative
            if not staged.exists():
                continue
            target = scene_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            _remove_path(target)
        for original, saved in reversed(moved_to_backup):
            if saved.exists():
                saved.rename(original)
        if backup.exists() and not any(backup.iterdir()):
            backup.rmdir()
        raise
    shutil.rmtree(staging, ignore_errors=True)
    report = dict(existing)
    report.update({
        "status": "applied",
        "factor": float(factor),
        "source_scene_dir": str(Path(source_scene_dir).resolve()) if source_scene_dir else str(scene_dir),
        "length_unit_after_scale": "meter",
        "pre_scale_backup": str(backup),
        "historical_cache_units": {
            "sam3d_results.pkl": "reconstruction_units",
            "alignment/history.json": "reconstruction_units",
            "deduplication reports and algorithm configs": "reconstruction_units",
            "instance_review/evidence metadata": "reconstruction_units",
        },
        "camera_transform": "R unchanged; t *= factor; K unchanged",
        "world_transform": "world *= factor; local asset coordinates and UVs unchanged",
        "applied_json_files": [name for name in json_names if (scene_dir / name).is_file()],
    })
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    temporary.replace(report_path)
    return report


def _world_meshes(scene):
    result = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name]
        vertices = trimesh.transform_points(mesh.vertices, transform)
        result[str(node)] = (mesh, vertices)
    return result


def _image_digest(image):
    if image is None:
        return None
    return {
        "size": list(image.size),
        "mode": image.mode,
        "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }


def _material_signature(mesh):
    visual = mesh.visual
    material = getattr(visual, "material", None)
    signature = {"kind": getattr(visual, "kind", None)}
    colors = getattr(visual, "vertex_colors", None)
    if colors is not None:
        signature["vertex_colors_sha256"] = hashlib.sha256(np.asarray(colors).tobytes()).hexdigest()
    if material is not None:
        for name in (
            "baseColorFactor", "metallicFactor", "roughnessFactor", "alphaMode",
            "alphaCutoff", "doubleSided", "emissiveFactor", "diffuse", "specular", "glossiness",
        ):
            value = getattr(material, name, None)
            if value is not None:
                signature[name] = np.asarray(value).tolist() if isinstance(value, (np.ndarray, list, tuple)) else value
        for name in (
            "baseColorTexture", "metallicRoughnessTexture", "normalTexture",
            "occlusionTexture", "emissiveTexture",
        ):
            signature[name] = _image_digest(getattr(material, name, None))
    return signature


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_metric_scale(source_scene_dir, scaled_scene_dir):
    """Compare actual GLB nodes, point cloud, all cameras/depth and projections."""
    source_scene_dir = Path(source_scene_dir).resolve()
    scaled_scene_dir = Path(scaled_scene_dir).resolve()
    if source_scene_dir == scaled_scene_dir:
        source_scene_dir = scaled_scene_dir / "metric_scale" / "pre_scale"
        if not source_scene_dir.is_dir():
            raise FileNotFoundError("In-place scale validation requires the pre_scale backup")
    report = read_scale_report(scaled_scene_dir)
    if not report or report.get("status") != "applied":
        raise ValueError("No applied metric-scale report")
    factor = float(report["factor"])
    errors = []
    source = trimesh.load(source_scene_dir / "final_scene.glb", force="scene", process=False)
    scaled = trimesh.load(scaled_scene_dir / "final_scene.glb", force="scene", process=False)
    source_meshes = _world_meshes(source)
    scaled_meshes = _world_meshes(scaled)
    if set(source_meshes) != set(scaled_meshes):
        errors.append("GLB node names differ")
    max_vertex_error = 0.0
    for name in set(source_meshes) & set(scaled_meshes):
        source_mesh, source_vertices = source_meshes[name]
        scaled_mesh, scaled_vertices = scaled_meshes[name]
        if source_vertices.shape != scaled_vertices.shape or not np.array_equal(source_mesh.faces, scaled_mesh.faces):
            errors.append(f"{name}: vertices/faces differ")
            continue
        error = float(np.max(np.abs(scaled_vertices - factor * source_vertices), initial=0))
        max_vertex_error = max(max_vertex_error, error)
        source_uv = getattr(source_mesh.visual, "uv", None)
        scaled_uv = getattr(scaled_mesh.visual, "uv", None)
        if (source_uv is None) != (scaled_uv is None):
            errors.append(f"{name}: UV presence differs")
        elif source_uv is not None and not np.allclose(source_uv, scaled_uv, atol=1e-6):
            errors.append(f"{name}: UV coordinates differ")
        if _material_signature(source_mesh) != _material_signature(scaled_mesh):
            errors.append(f"{name}: material, texture or vertex colors differ")
    source_cloud = trimesh.load(source_scene_dir / "point_cloud.ply", process=False)
    scaled_cloud = trimesh.load(scaled_scene_dir / "point_cloud.ply", process=False)
    cloud_error = float(np.max(np.abs(scaled_cloud.vertices - factor * source_cloud.vertices), initial=0))
    if not np.array_equal(source_cloud.colors, scaled_cloud.colors):
        errors.append("Point-cloud colors differ")
    if cloud_error > 1e-5 * max(factor, 1):
        errors.append(f"Point-cloud scale error {cloud_error}")

    source_extrinsics = sorted((source_scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem))
    scaled_extrinsics = sorted((scaled_scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem))
    source_depths = sorted((source_scene_dir / "depth").glob("*.png"), key=lambda path: int(path.stem))
    scaled_depths = sorted((scaled_scene_dir / "depth").glob("*.png"), key=lambda path: int(path.stem))
    if len(source_extrinsics) != len(scaled_extrinsics) or len(source_depths) != len(scaled_depths):
        errors.append("Scaled camera/depth frame counts differ")
    max_rotation_error = 0.0
    max_center_error = 0.0
    max_depth_error = 0.0
    max_projection_error = 0.0
    for source_path, scaled_path in zip(source_extrinsics, scaled_extrinsics):
        frame_id = int(source_path.stem)
        source_e = np.loadtxt(source_path)
        scaled_e = np.loadtxt(scaled_path)
        source_r = source_e[:3, :3]
        scaled_r = scaled_e[:3, :3]
        source_c = -source_r.T @ source_e[:3, 3]
        scaled_c = -scaled_r.T @ scaled_e[:3, 3]
        max_rotation_error = max(max_rotation_error, float(np.max(np.abs(source_r - scaled_r))))
        max_center_error = max(max_center_error, float(np.max(np.abs(scaled_c - factor * source_c))))
        intrinsic_root = source_scene_dir if (source_scene_dir / "intrinsics").is_dir() else scaled_scene_dir
        source_k = np.loadtxt(intrinsic_root / "intrinsics" / f"{frame_id}.txt")
        scaled_k = np.loadtxt(scaled_scene_dir / "intrinsics" / f"{frame_id}.txt")
        if not np.array_equal(source_k, scaled_k):
            errors.append(f"Frame {frame_id}: intrinsics changed")
        source_depth = cv2.imread(str(source_scene_dir / "depth" / f"{frame_id}.png"), cv2.IMREAD_UNCHANGED).astype(float)
        scaled_depth = cv2.imread(str(scaled_scene_dir / "depth" / f"{frame_id}.png"), cv2.IMREAD_UNCHANGED).astype(float)
        if source_depth.shape != scaled_depth.shape:
            errors.append(f"Frame {frame_id}: depth shape changed")
            continue
        max_depth_error = max(max_depth_error, float(np.max(np.abs(scaled_depth - factor * source_depth), initial=0)))
        height, width = source_depth.shape
        yy, xx = np.mgrid[0:height:max(height // 15, 1), 0:width:max(width // 15, 1)]
        depth = np.ones_like(xx, dtype=np.float64)  # Unit-depth rays avoid ill-conditioned near-plane pixels.
        camera = np.stack([
            (xx - source_k[0, 2]) / source_k[0, 0] * depth,
            (yy - source_k[1, 2]) / source_k[1, 1] * depth,
            depth,
        ], axis=-1).reshape(-1, 3)
        world = (camera - source_e[:3, 3]) @ source_r
        old_camera = world @ source_r.T + source_e[:3, 3]
        new_camera = (world * factor) @ scaled_r.T + scaled_e[:3, 3]
        valid = (depth.reshape(-1) > 0) & (old_camera[:, 2] > 1e-6) & (new_camera[:, 2] > 1e-6)
        if not np.any(valid):
            continue
        old_camera = old_camera[valid]
        new_camera = new_camera[valid]
        old_projection = old_camera[:, :2] / old_camera[:, 2:3]
        new_projection = new_camera[:, :2] / new_camera[:, 2:3]
        old_pixels = old_projection @ source_k[:2, :2].T + source_k[:2, 2]
        new_pixels = new_projection @ scaled_k[:2, :2].T + scaled_k[:2, 2]
        max_projection_error = max(max_projection_error, float(np.max(np.abs(new_pixels - old_pixels), initial=0)))
    if max_rotation_error > 1e-10 or max_center_error > 1e-7 * max(factor, 1):
        errors.append("Camera rotation/center scaling mismatch")
    if max_depth_error > 0.51:
        errors.append(f"Depth quantization exceeds one-half millimeter: {max_depth_error}")
    if max_projection_error > 1e-7:
        errors.append(f"Projection changed by {max_projection_error} pixels")
    if max_vertex_error > 1e-4 * max(factor, 1):
        errors.append(f"World mesh scale error {max_vertex_error}")
    result = {
        "source_scene_dir": str(source_scene_dir),
        "scaled_scene_dir": str(scaled_scene_dir),
        "factor": factor,
        "source_glb_sha256": _file_sha256(source_scene_dir / "final_scene.glb"),
        "scaled_glb_sha256": _file_sha256(scaled_scene_dir / "final_scene.glb"),
        "node_count": len(source_meshes),
        "point_count": int(len(source_cloud.vertices)),
        "frame_count": len(source_extrinsics),
        "max_world_vertex_error_m": max_vertex_error,
        "max_point_cloud_error_m": cloud_error,
        "max_camera_rotation_error": max_rotation_error,
        "max_camera_center_error_m": max_center_error,
        "max_depth_quantization_error_mm": max_depth_error,
        "max_projection_error_pixels": max_projection_error,
        "intrinsics_unchanged": True,
        "errors": errors,
        "ok": not errors,
    }
    path = scaled_scene_dir / "metric_scale" / "scale_validation.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(path)
    if errors:
        raise ValueError(f"Metric-scale validation failed: {errors}")
    return result
