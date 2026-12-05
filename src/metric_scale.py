"""Metric-scale estimation from corresponding VGGT and MoGe-3 room-surface points.

All input camera/depth files must still use reconstruction units. MoGe points
are metric and OpenCV camera-space; saved extrinsics are world-to-camera in the
room-aligned Z-up frame. The returned factor multiplies reconstruction units.
"""

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

from src.room_height import RoomHeightConfig, _horizontal_observation
from src.room_structure import RoomBoundsConfig, _fit_wall_observation


SHELL_NAMES = ("wall", "floor", "ceiling")


@dataclass(frozen=True)
class MetricScaleConfig:
    candidate_pool: int = 6
    max_inferences: int = 3
    mask_erosion_pixels: int = 5
    max_fit_points: int = 12000
    min_plane_points: int = 400
    min_plane_inlier_fraction: float = 0.50
    plane_ransac_iterations: int = 128
    plane_threshold_m: float = 0.03
    max_plane_residual_m: float = 0.035
    max_normal_angle_deg: float = 15.0
    max_scale_mad_fraction: float = 0.15
    max_intrinsic_relative_error: float = 0.025
    min_room_height_m: float = 1.8
    max_room_height_m: float = 5.0
    min_ceiling_camera_clearance_m: float = 0.20
    random_seed: int = 1729


def _read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _frame_paths(scene_dir, directory, suffix):
    return sorted((Path(scene_dir) / directory).glob(f"*{suffix}"), key=lambda path: int(path.stem))


def _frame_paths_by_id(scene_dir, directory, suffix):
    return {int(path.stem): path for path in _frame_paths(scene_dir, directory, suffix)}


def _image_quality(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clipped_fraction = float(np.mean((gray < 5) | (gray > 250)))
    return sharpness, clipped_fraction


def rank_scale_frames(scene_dir, limit=6):
    """Rank frames independently of their eventual metric-scale prediction."""
    scene_dir = Path(scene_dir)
    report = _read_json(scene_dir / "room_height_estimate.json", {})
    observations = report.get("valid_observations") or []
    image_paths = _frame_paths_by_id(scene_dir, "color", ".jpg")
    if not image_paths:
        raise ValueError(f"No color frames under {scene_dir}")
    candidates = []
    for observation in observations:
        frame_id = int(observation["frame_id"])
        if frame_id not in image_paths:
            continue
        sharpness, clipped = _image_quality(image_paths[frame_id])
        span = np.asarray(observation["span"], dtype=np.float64)
        score = (
            math.log1p(float(observation["inlier_count"]))
            * math.sqrt(max(float(np.prod(span)), 1e-12))
            * math.log1p(sharpness)
            * max(1.0 - clipped, 0.05)
        )
        candidates.append({
            "frame_id": frame_id,
            "preselection_score": float(score),
            "sharpness": sharpness,
            "clipped_fraction": clipped,
            "vggt_observation": observation,
        })
    if not candidates:
        ids = sorted(image_paths)
        selected = np.linspace(0, len(ids) - 1, min(max(limit, 4), len(ids))).astype(int)
        for index in selected:
            frame_id = ids[index]
            sharpness, clipped = _image_quality(image_paths[frame_id])
            candidates.append({
                "frame_id": frame_id,
                "preselection_score": math.log1p(sharpness) * max(1.0 - clipped, 0.05),
                "sharpness": sharpness,
                "clipped_fraction": clipped,
                "vggt_observation": None,
            })
    candidates.sort(key=lambda item: (-item["preselection_score"], item["frame_id"]))
    for candidate in candidates:
        extrinsic = np.loadtxt(scene_dir / "extrinsics" / f"{candidate['frame_id']}.txt")
        candidate["_camera_center"] = -extrinsic[:3, :3].T @ extrinsic[:3, 3]
        candidate["_camera_forward"] = extrinsic[2, :3] / max(np.linalg.norm(extrinsic[2, :3]), 1e-12)
    height = max(float(report.get("height", 1.0)), 1e-6)
    diverse = []
    for candidate in candidates:
        is_diverse = True
        for selected_candidate in diverse:
            displacement = np.linalg.norm(candidate["_camera_center"] - selected_candidate["_camera_center"])
            cosine = float(np.clip(candidate["_camera_forward"] @ selected_candidate["_camera_forward"], -1, 1))
            angle = math.degrees(math.acos(cosine))
            if displacement < 0.15 * height and angle < 10.0:
                is_diverse = False
                break
        if is_diverse:
            diverse.append(candidate)
        if len(diverse) >= limit:
            break
    selected_ids = {candidate["frame_id"] for candidate in diverse}
    diverse.extend(candidate for candidate in candidates if candidate["frame_id"] not in selected_ids)
    return diverse[:limit]


def save_shell_mask_cache(scene_dir, wall_masks, floor_masks, ceiling_masks):
    """Pack boolean SAM masks without object arrays or lossy image encoding."""
    arrays = {"format_version": np.asarray(1, dtype=np.int64)}
    for name, records in zip(SHELL_NAMES, (wall_masks, floor_masks, ceiling_masks)):
        packed = []
        frame_ids = []
        offsets = [0]
        shape = None
        for record in records:
            mask = np.asarray(record["mask"], dtype=bool)
            if mask.ndim != 2:
                raise ValueError(f"{name} mask must be H x W, got {mask.shape}")
            if shape is None:
                shape = mask.shape
            if mask.shape != shape:
                raise ValueError("All cached room-shell masks must have the same shape")
            bits = np.packbits(mask.reshape(-1))
            packed.append(bits)
            frame_ids.append(int(record["frame_id"]))
            offsets.append(offsets[-1] + len(bits))
        arrays[f"{name}_frame_ids"] = np.asarray(frame_ids, dtype=np.int64)
        arrays[f"{name}_offsets"] = np.asarray(offsets, dtype=np.int64)
        arrays[f"{name}_bits"] = np.concatenate(packed) if packed else np.empty(0, dtype=np.uint8)
        arrays[f"{name}_shape"] = np.asarray(shape or (0, 0), dtype=np.int64)
    path = Path(scene_dir) / "metric_scale" / "room_shell_masks.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return path


def load_shell_mask_cache(scene_dir):
    path = Path(scene_dir) / "metric_scale" / "room_shell_masks.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as arrays:
        if int(arrays["format_version"]) != 1:
            raise ValueError(f"Unsupported room-shell mask cache: {path}")
        result = {}
        for name in SHELL_NAMES:
            shape = tuple(int(value) for value in arrays[f"{name}_shape"])
            bits = arrays[f"{name}_bits"]
            offsets = arrays[f"{name}_offsets"]
            records = []
            for index, frame_id in enumerate(arrays[f"{name}_frame_ids"]):
                packed = bits[offsets[index]:offsets[index + 1]]
                mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)
                records.append({"frame_id": int(frame_id), "mask": mask})
            result[name] = records
        return result


def ensure_shell_masks(scene_dir, candidate_pool=6):
    """Reuse masks from a full run, or segment only shortlisted legacy frames."""
    scene_dir = Path(scene_dir)
    cache = load_shell_mask_cache(scene_dir)
    candidates = rank_scale_frames(scene_dir, limit=candidate_pool)
    needed = {item["frame_id"] for item in candidates}
    cached_ids = {item["frame_id"] for item in (cache or {}).get("ceiling", [])}
    if cache is not None and needed <= cached_ids:
        return cache, candidates
    ids = sorted(needed - cached_ids)
    images = []
    for frame_id in ids:
        path = scene_dir / "color" / f"{frame_id}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    from src.models import load_sam3_image_model, unload_model
    from src.object_segmentation import segment_room_shell

    model = load_sam3_image_model()
    try:
        walls, floors, ceilings = segment_room_shell(images, model, frame_ids=ids)
    finally:
        model = unload_model(model)
    if cache is not None:
        walls = list(cache["wall"]) + walls
        floors = list(cache["floor"]) + floors
        ceilings = list(cache["ceiling"]) + ceilings
    save_shell_mask_cache(scene_dir, walls, floors, ceilings)
    return {"wall": walls, "floor": floors, "ceiling": ceilings}, candidates


def run_moge_inference(scene_dir, candidates, checkpoint, python_executable,
                       output_dir=None, resolution_level=9, num_tokens=None,
                       refine_steps=3, fp16=True, reuse=True):
    scene_dir = Path(scene_dir).resolve()
    output_dir = Path(output_dir) if output_dir else scene_dir / "metric_scale" / "inference"
    output_dir.mkdir(parents=True, exist_ok=True)
    requests = []
    pending = []
    for candidate in candidates:
        frame_id = int(candidate["frame_id"])
        prediction = output_dir / f"frame_{frame_id}" / "prediction.npz"
        if reuse and prediction.is_file():
            continue
        image_path = scene_dir / "color" / f"{frame_id}.jpg"
        with Image.open(image_path) as image:
            width = image.width
        intrinsic = np.loadtxt(scene_dir / "intrinsics" / f"{frame_id}.txt")
        fov_x = math.degrees(2 * math.atan(width / (2 * float(intrinsic[0, 0]))))
        request = {"frame_id": frame_id, "image_path": str(image_path), "fov_x": fov_x}
        requests.append(request)
        pending.append(request)
    if pending:
        request_path = output_dir / "requests.json"
        _write_json(request_path, pending)
        script = Path(__file__).resolve().parents[1] / "outputs" / "infer_moge_metric.py"
        command = [
            str(Path(python_executable).absolute()), str(script),
            "--requests", str(request_path), "--checkpoint", str(checkpoint),
            "--output_dir", str(output_dir), "--resolution_level", str(resolution_level),
            "--refine_steps", str(refine_steps), "--fp16" if fp16 else "--no-fp16",
        ]
        if num_tokens is not None:
            command.extend(["--num_tokens", str(num_tokens)])
        environment = dict(os.environ)
        environment.pop("HF_HUB_OFFLINE", None)
        environment.pop("TRANSFORMERS_OFFLINE", None)
        environment["PYTHONUNBUFFERED"] = "1"
        for variable, candidates in {
            "CC": ("cc", "gcc", "x86_64-conda-linux-gnu-gcc"),
            "CXX": ("c++", "g++", "x86_64-conda-linux-gnu-g++"),
        }.items():
            if not environment.get(variable):
                compiler = next((path for name in candidates if (path := shutil.which(name))), None)
                if compiler:
                    environment[variable] = compiler
        print("[Metric scale] " + " ".join(command), flush=True)
        subprocess.run(
            command, cwd=Path(__file__).resolve().parents[1], env=environment, check=True,
        )
    return output_dir, requests


def _camera_geometry(scene_dir, frame_id):
    scene_dir = Path(scene_dir)
    image = cv2.imread(str(scene_dir / "color" / f"{frame_id}.jpg"))
    depth = cv2.imread(str(scene_dir / "depth" / f"{frame_id}.png"), cv2.IMREAD_UNCHANGED)
    if image is None or depth is None or depth.dtype != np.uint16:
        raise ValueError(f"Missing color/uint16 depth for frame {frame_id}")
    depth = depth.astype(np.float64) / 1000.0
    intrinsic = np.loadtxt(scene_dir / "intrinsics" / f"{frame_id}.txt")
    extrinsic = np.loadtxt(scene_dir / "extrinsics" / f"{frame_id}.txt")
    if depth.shape != image.shape[:2]:
        raise ValueError(f"Color/depth shape mismatch for frame {frame_id}")
    yy, xx = np.indices(depth.shape, dtype=np.float64)
    points = np.stack([
        (xx - intrinsic[0, 2]) / intrinsic[0, 0] * depth,
        (yy - intrinsic[1, 2]) / intrinsic[1, 1] * depth,
        depth,
    ], axis=-1)
    center = -extrinsic[:3, :3].T @ extrinsic[:3, 3]
    world = (points - extrinsic[:3, 3]) @ extrinsic[:3, :3]
    return image, depth, points, world, intrinsic, extrinsic, center


def _vggt_ceiling_observation(scene_dir, frame_id, mask, world, hint=None):
    bounds_report = _read_json(Path(scene_dir) / "room_bounds_estimate.json", {})
    if bounds_report.get("final_bounds"):
        bounds = bounds_report["final_bounds"]
        bounds = (bounds["lo"], bounds["hi"])
    else:
        floor = _read_json(Path(scene_dir) / "floor_material.json")
        bounds = floor["xy_bounds"]
    observation, _ = _horizontal_observation(
        world[mask], bounds, RoomHeightConfig()
    )
    if observation is None and hint is not None:
        observation = dict(hint)
    elif observation is not None and hint is not None:
        if abs(observation["height"] - hint["height"]) > max(0.05 * hint["height"], 0.01):
            return None
        observation["frame_id"] = frame_id
    return observation


def _fit_horizontal_plane(points, expected_normal, config, vertical=False):
    """Fit a horizontal plane, or an expected-normal vertical wall when requested."""
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < config.min_plane_points:
        return None, "insufficient_metric_plane_points"
    if vertical and expected_normal is None:
        raise ValueError("A vertical plane requires an expected inward wall normal")
    indices = np.linspace(0, len(points) - 1, min(len(points), config.max_fit_points)).astype(int)
    sampled = points[indices]
    rng = np.random.default_rng(config.random_seed)
    best = None
    for _ in range(config.plane_ransac_iterations):
        triangle = sampled[rng.choice(len(sampled), 3, replace=False)]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        norm = float(np.linalg.norm(normal))
        if norm < 1e-10:
            continue
        normal /= norm
        if vertical:
            if normal @ expected_normal < 0:
                normal = -normal
            if abs(normal[2]) > math.sin(math.radians(config.max_normal_angle_deg)):
                continue
        else:
            if normal[2] < 0:
                normal = -normal
            if normal[2] < math.cos(math.radians(config.max_normal_angle_deg)):
                continue
            if expected_normal is not None and normal @ expected_normal < 0:
                normal = -normal
        residual = np.abs((sampled - triangle[0]) @ normal)
        inliers = residual <= config.plane_threshold_m
        count = int(np.count_nonzero(inliers))
        if best is None or count > best[0]:
            best = (count, inliers)
    if best is None or best[0] < config.min_plane_points:
        return None, "no_oriented_metric_plane"
    inliers = best[1]
    for _ in range(3):
        selected = sampled[inliers]
        center = selected.mean(axis=0)
        covariance = (selected - center).T @ (selected - center)
        _, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        if vertical:
            if normal @ expected_normal < 0:
                normal = -normal
        elif normal[2] < 0:
            normal = -normal
        residual = np.abs((sampled - center) @ normal)
        inliers = residual <= config.plane_threshold_m
        if np.count_nonzero(inliers) < config.min_plane_points:
            return None, "metric_plane_collapsed"
    selected = sampled[inliers]
    full_inliers = np.zeros(len(points), dtype=bool)
    full_inliers[indices[inliers]] = True
    fraction = float(len(selected) / len(sampled))
    residual = float(np.median(np.abs((selected - center) @ normal)))
    if expected_normal is not None:
        reference_normal = expected_normal / max(np.linalg.norm(expected_normal), 1e-12)
        angle = math.degrees(math.acos(np.clip(abs(normal @ reference_normal), 0, 1)))
    else:
        angle = math.degrees(math.acos(np.clip(abs(normal[2]), 0, 1)))
    return {
        "center": center,
        "normal": normal,
        "inliers": full_inliers,
        "sampled": sampled,
        "point_count": int(len(selected)),
        "inlier_fraction": fraction,
        "median_residual_m": residual,
        "normal_angle_deg": angle,
        "span_xy_m": (np.percentile(selected[:, :2], 98, axis=0) - np.percentile(selected[:, :2], 2, axis=0)).tolist(),
        "height_in_old_world_coordinates": float(np.median(selected[:, 2])),
    }, None


def _auxiliary_surface_check(record, surface, bounds, vggt_world, vggt_camera,
                             moge_world, moge_camera, moge_mask, kernel, config):
    mask = np.asarray(record["mask"], dtype=bool)
    interior = (np.asarray(bounds[0]) + np.asarray(bounds[1])) / 2
    if surface == "floor":
        observation, _ = _horizontal_observation(vggt_world[mask], bounds, RoomHeightConfig())
        if observation is None:
            return {"surface": surface, "status": "rejected", "reason": "no_vggt_floor_plane"}
        expected_normal = np.asarray(observation["normal"], dtype=np.float64)
        residual = np.abs(vggt_world[..., 2] - observation["height"])
        tolerance = max(0.02 * abs(observation["height"]), 0.005)
        reference = {"height": observation["height"]}
        vertical = False
    else:
        observation = _fit_wall_observation(vggt_world[mask], interior, RoomBoundsConfig())
        if observation is None:
            return {"surface": surface, "status": "rejected", "reason": "no_vggt_wall_plane"}
        expected_normal = np.array([*observation["normal_xy"], 0.0], dtype=np.float64)
        axis = int(observation["axis"])
        residual = np.abs(vggt_world[..., axis] - observation["position"])
        tolerance = max(2 * observation["residual"], 0.02)
        reference = {"side": observation["side"], "position": observation["position"]}
        vertical = True
    eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    base = (
        eroded & moge_mask & np.isfinite(moge_camera).all(axis=-1)
        & (residual <= tolerance)
    )
    if np.count_nonzero(base) < config.min_plane_points:
        return {"surface": surface, "status": "rejected", "reason": "insufficient_plane_correspondences"}
    plane, reason = _fit_horizontal_plane(
        moge_world[base], expected_normal, config, vertical=vertical,
    )
    if plane is None:
        return {"surface": surface, "status": "rejected", "reason": reason}
    ratios = np.linalg.norm(moge_camera[base], axis=1) / np.maximum(
        np.linalg.norm(vggt_camera[base], axis=1), 1e-9,
    )
    ratios = ratios[plane["inliers"]]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) < config.min_plane_points:
        return {"surface": surface, "status": "rejected", "reason": "insufficient_scale_ratios"}
    scale = float(np.median(ratios))
    mad = float(1.4826 * np.median(np.abs(ratios - scale)) / max(scale, 1e-9))
    keep = np.abs(np.log(ratios / scale)) <= max(2.5 * mad, 0.12)
    ratios = ratios[keep]
    if len(ratios) < config.min_plane_points:
        return {"surface": surface, "status": "rejected", "reason": "scale_ratios_collapsed"}
    scale = float(np.median(ratios))
    mad = float(1.4826 * np.median(np.abs(ratios - scale)) / max(scale, 1e-9))
    return {
        "surface": surface,
        "status": "ok",
        "scale": scale,
        "scale_mad_fraction": mad,
        "pixel_support_count": int(len(ratios)),
        "plane_inlier_fraction": float(len(ratios) / min(np.count_nonzero(base), config.max_fit_points)),
        "moge_plane_residual_m": plane["median_residual_m"],
        "normal_angle_to_vggt_deg": plane["normal_angle_deg"],
        "vggt_reference": reference,
    }


def _fit_frame_scale(scene_dir, candidate, masks, inference_dir, config):
    scene_dir = Path(scene_dir)
    frame_id = int(candidate["frame_id"])
    result = {"frame_id": frame_id, "preselection_score": candidate["preselection_score"]}
    prediction_path = Path(inference_dir) / f"frame_{frame_id}" / "prediction.npz"
    if not prediction_path.is_file():
        return {**result, "accepted": False, "reason": "missing_moge_prediction"}
    image, vggt_depth, vggt_camera, vggt_world, intrinsic, extrinsic, camera_center = _camera_geometry(scene_dir, frame_id)
    with np.load(prediction_path, allow_pickle=False) as prediction:
        moge_camera = prediction["points"].astype(np.float64)
        moge_mask = prediction["mask"].astype(bool)
        moge_intrinsic = prediction["intrinsic"].astype(np.float64)
    if moge_camera.shape != vggt_camera.shape:
        return {**result, "accepted": False, "reason": "moge_vggt_shape_mismatch"}
    relative_intrinsic = np.abs(moge_intrinsic[:2, :2] - intrinsic[:2, :2]) / np.maximum(np.abs(intrinsic[:2, :2]), 1e-9)
    intrinsic_error = float(relative_intrinsic.max())
    result["intrinsic_relative_error"] = intrinsic_error
    result["moge_intrinsic"] = moge_intrinsic.tolist()
    result["vggt_intrinsic"] = intrinsic.tolist()
    result["fov_x_deg"] = math.degrees(2 * math.atan(image.shape[1] / (2 * intrinsic[0, 0])))
    if intrinsic_error > config.max_intrinsic_relative_error:
        return {**result, "accepted": False, "reason": "incompatible_moge_intrinsics"}
    frame_masks = [record for record in masks.get("ceiling", []) if int(record["frame_id"]) == frame_id]
    if not frame_masks:
        return {**result, "accepted": False, "reason": "no_ceiling_mask"}
    moge_world = (moge_camera - extrinsic[:3, 3]) @ extrinsic[:3, :3]
    hint = candidate.get("vggt_observation")
    kernel = np.ones((2 * config.mask_erosion_pixels + 1,) * 2, dtype=np.uint8)
    best = None
    mask_errors = []
    for record in frame_masks:
        mask = record["mask"].astype(bool)
        observation = _vggt_ceiling_observation(scene_dir, frame_id, mask, vggt_world, hint)
        if observation is None:
            mask_errors.append("vggt_ceiling_plane_mismatch")
            continue
        eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
        plane_tolerance = max(0.025 * observation["height"], 2.0 * observation.get("residual", 0.0), 0.003)
        base = (
            eroded & moge_mask & (vggt_depth > 0)
            & np.isfinite(moge_camera).all(axis=-1)
            & (np.abs(vggt_world[..., 2] - observation["height"]) <= plane_tolerance)
        )
        if np.count_nonzero(base) < config.min_plane_points:
            mask_errors.append("insufficient_corresponding_ceiling_points")
            continue
        points = moge_world[base]
        expected_normal = np.asarray(observation["normal"], dtype=np.float64)
        plane, reason = _fit_horizontal_plane(points, expected_normal, config)
        if plane is None:
            mask_errors.append(reason)
            continue
        vggt_ray_lengths = np.linalg.norm(vggt_camera[base], axis=1)
        moge_ray_lengths = np.linalg.norm(moge_camera[base], axis=1)
        ratios = moge_ray_lengths / np.maximum(vggt_ray_lengths, 1e-9)
        plane_inliers = plane["inliers"]
        ratios = ratios[plane_inliers]
        ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
        if len(ratios) < config.min_plane_points:
            mask_errors.append("insufficient_metric_plane_ratios")
            continue
        scale = float(np.median(ratios))
        mad = float(1.4826 * np.median(np.abs(ratios - scale)) / max(scale, 1e-9))
        trimmed = np.abs(np.log(ratios / scale)) <= max(2.5 * mad, 0.12)
        if np.count_nonzero(trimmed) < config.min_plane_points:
            mask_errors.append("scale_ratios_collapsed")
            continue
        ratios = ratios[trimmed]
        scale = float(np.median(ratios))
        mad = float(1.4826 * np.median(np.abs(ratios - scale)) / max(scale, 1e-9))
        height = scale * float(observation["height"])
        clearance = float(plane["center"][2] - camera_center[2])
        inlier_fraction = float(len(ratios) / min(np.count_nonzero(base), config.max_fit_points))
        support_fraction = float(len(ratios) / mask.size)
        sharpness_factor = min(max(candidate["sharpness"], 1.0), 200.0) ** 0.05
        quality = (
            min(1.0, support_fraction / 0.06)
            * inlier_fraction ** 2
            * math.exp(-mad / 0.08)
            * math.exp(-plane["median_residual_m"] / 0.03)
            * sharpness_factor
        )
        full_mask = np.zeros(mask.shape, dtype=bool)
        full_mask[base] = plane_inliers
        accepted = True
        reason = None
        if inlier_fraction < config.min_plane_inlier_fraction:
            accepted, reason = False, "low_metric_plane_inlier_fraction"
        elif plane["median_residual_m"] > config.max_plane_residual_m:
            accepted, reason = False, "metric_plane_residual_too_large"
        elif plane["normal_angle_deg"] > config.max_normal_angle_deg:
            accepted, reason = False, "metric_plane_not_horizontal"
        elif mad > config.max_scale_mad_fraction:
            accepted, reason = False, "inconsistent_scale_ratios"
        elif clearance < config.min_ceiling_camera_clearance_m:
            accepted, reason = False, "metric_ceiling_not_above_camera"
        elif not config.min_room_height_m <= height <= config.max_room_height_m:
            accepted, reason = False, "implausible_metric_room_height"
        fitted = {
            **result,
            "accepted": accepted,
            "reason": reason,
            "scale": scale,
            "scale_mad_fraction": mad,
            "scale_percentiles": np.percentile(ratios, [5, 25, 50, 75, 95]).tolist(),
            "vggt_ceiling_height": float(observation["height"]),
            "metric_ceiling_height_m": float(height),
            "metric_camera_ceiling_clearance_m": clearance,
            "pixel_support_count": int(len(ratios)),
            "common_mask_count": int(np.count_nonzero(base)),
            "plane_inlier_fraction": inlier_fraction,
            "support_fraction_of_image": support_fraction,
            "moge_plane": {key: value.tolist() if isinstance(value, np.ndarray) else value
                           for key, value in plane.items() if key not in {"inliers", "sampled"}},
            "quality_score": float(quality),
            "_inlier_mask": full_mask,
        }
        if best is None or (fitted["accepted"] and not best["accepted"]) or (
            fitted["accepted"] == best["accepted"]
            and fitted["quality_score"] > best["quality_score"]
        ):
            best = fitted
    if best is None:
        return {**result, "accepted": False, "reason": "no_usable_ceiling_mask", "mask_errors": mask_errors}
    best["auxiliary_surface_checks"] = []
    best["auxiliary_warnings"] = []
    if best["accepted"]:
        bounds_report = _read_json(scene_dir / "room_bounds_estimate.json", {})
        if bounds_report.get("final_bounds"):
            final = bounds_report["final_bounds"]
            bounds = (final["lo"], final["hi"])
        else:
            bounds = _read_json(scene_dir / "floor_material.json")["xy_bounds"]
        for surface in ("floor", "wall"):
            for record in masks.get(surface, []):
                if int(record["frame_id"]) != frame_id:
                    continue
                check = _auxiliary_surface_check(
                    record, surface, bounds, vggt_world, vggt_camera,
                    moge_world, moge_camera, moge_mask, kernel, config,
                )
                if check["status"] == "ok":
                    check["relative_disagreement_with_ceiling"] = check["scale"] / best["scale"] - 1.0
                    if abs(check["relative_disagreement_with_ceiling"]) > 0.25:
                        best["auxiliary_warnings"].append(
                            f"{surface}_scale_disagreement_above_25_percent"
                        )
                best["auxiliary_surface_checks"].append(check)
    return best


def _save_fit_preview(scene_dir, fit, output_dir):
    frame_id = int(fit["frame_id"])
    image = cv2.imread(str(Path(scene_dir) / "color" / f"{frame_id}.jpg"))
    mask = fit["_inlier_mask"]
    overlay = image.copy()
    overlay[mask] = (40, 220, 60)
    overlay = cv2.addWeighted(overlay, 0.45, image, 0.55, 0)
    label = (
        f"frame {frame_id} | scale {fit['scale']:.5f} | "
        f"ceiling {fit['metric_ceiling_height_m']:.3f} m | "
        f"plane MAD {100 * fit['scale_mad_fraction']:.2f}%"
    )
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 30), (0, 0, 0), thickness=-1)
    cv2.putText(overlay, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"ceiling_inliers_{frame_id}.jpg"
    cv2.imwrite(str(path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return path


def estimate_metric_scale(scene_dir, candidates, masks, inference_dir,
                          config=None, output_dir=None):
    """Choose one high-quality frame; never force a target height or average scales."""
    scene_dir = Path(scene_dir)
    config = config or MetricScaleConfig()
    output_dir = Path(output_dir) if output_dir else scene_dir / "metric_scale"
    fits = []
    for candidate in candidates:
        fit = _fit_frame_scale(scene_dir, candidate, masks, inference_dir, config)
        fits.append(fit)
        print(json.dumps({key: value for key, value in fit.items() if not key.startswith("_")}), flush=True)
    accepted = [fit for fit in fits if fit.get("accepted")]
    height_report = _read_json(scene_dir / "room_height_estimate.json", {})
    bounds_report = _read_json(scene_dir / "room_bounds_estimate.json", {})
    bounds = bounds_report.get("final_bounds")
    floor = _read_json(scene_dir / "floor_material.json", {})
    if floor.get("footprint_xy"):
        extent = np.ptp(np.asarray(floor["footprint_xy"], dtype=np.float64), axis=0)
    elif bounds:
        extent = np.asarray(bounds["hi"], dtype=float) - np.asarray(bounds["lo"], dtype=float)
    else:
        extent = np.asarray(floor["xy_bounds"][1]) - np.asarray(floor["xy_bounds"][0])
    report = {
        "status": "estimated" if accepted else "failed",
        "method": "single_frame_moge3_ceiling_correspondence",
        "factor": None,
        "length_unit_after_scale": "meter",
        "selected_frame_id": None,
        "source_scene_dir": str(scene_dir.resolve()),
        "vggt_room_height": height_report.get("height"),
        "metric_room_height_m": None,
        "room_size_reconstruction_units": [*extent.tolist(), float(height_report["height"])],
        "room_size_m": None,
        "selection_rule": "highest geometric quality; not proximity to a target height; no scale averaging",
        "config": asdict(config),
        "candidates": [],
        "warnings": ["MoGe-3 metric scale is a model estimate, not a physical measurement."],
    }
    for fit in fits:
        public = {key: value for key, value in fit.items() if not key.startswith("_")}
        report["candidates"].append(public)
        if fit.get("_inlier_mask") is not None:
            preview = _save_fit_preview(scene_dir, fit, output_dir)
            public["inlier_preview"] = str(preview)
    if accepted:
        selected = max(accepted, key=lambda fit: fit["quality_score"])
        factor = float(selected["scale"])
        report.update({
            "factor": factor,
            "selected_frame_id": int(selected["frame_id"]),
            "metric_room_height_m": factor * float(height_report["height"]),
            "room_size_m": (extent * factor).tolist() + [factor * float(height_report["height"])],
            "selected_quality_score": selected["quality_score"],
            "selected_auxiliary_surface_checks": selected.get("auxiliary_surface_checks", []),
        })
        report["warnings"].extend(selected.get("auxiliary_warnings", []))
    _write_json(output_dir / "metric_scale_report.json", report)
    return report
