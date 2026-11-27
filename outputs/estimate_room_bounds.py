#!/usr/bin/env python3
"""Offline evaluation of SAM-wall AABB room-bounds estimation.

Replays only the wall/floor parts needed for room-bounds estimation on an
already-completed scene: it reloads the saved RGB frames, depth, intrinsics and
(room-aligned) extrinsics, reconstructs the same depth-derived world points that
``vggt_predict`` produces, runs SAM3 image segmentation for ``single wall`` and
``floor``, and estimates the rectangle wall inner planes.  No VGGT/SAM3D/
replacement/alignment stages are rerun, so a full scene can be evaluated in a
couple of minutes on the GPU.

Usage:
    python outputs/estimate_room_bounds.py outputs/new_batch_stage35_v4/icl_living_room
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["LIDRA_SKIP_INIT"] = "true"

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import load_sam3_image_model, unload_model
from src.object_segmentation import segment_wall_and_floor
from src.room_structure import (
    RoomBoundsConfig,
    camera_centers_from_extrinsics,
    estimate_room_bounds,
    format_room_bounds_summary,
    render_room_bounds_preview,
)
from src.vggt_predict import unproject_depth_map_to_point_map


def _sorted_frame_paths(directory: Path, suffix: str):
    paths = list(directory.glob(f"*{suffix}"))
    return sorted(paths, key=lambda path: int(path.stem))


def load_scene_arrays(scene_dir: Path):
    color_paths = _sorted_frame_paths(scene_dir / "color", ".jpg")
    depth_paths = _sorted_frame_paths(scene_dir / "depth", ".png")
    intrinsic_paths = _sorted_frame_paths(scene_dir / "intrinsics", ".txt")
    extrinsic_paths = _sorted_frame_paths(scene_dir / "extrinsics", ".txt")
    if not (len(color_paths) == len(depth_paths) == len(intrinsic_paths) == len(extrinsic_paths)):
        raise ValueError("color/depth/intrinsics/extrinsics frame counts do not match")
    colors = np.stack([cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                       for path in color_paths], axis=0)
    depths = np.stack([cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
                       for path in depth_paths], axis=0)
    intrinsics = np.stack([np.loadtxt(path) for path in intrinsic_paths], axis=0)
    extrinsics = np.stack([np.loadtxt(path) for path in extrinsic_paths], axis=0)
    world_points = unproject_depth_map_to_point_map(depths[..., None], extrinsics, intrinsics)
    return colors, depths, intrinsics, extrinsics, world_points


def floor_points_from_masks(world_points, floor_masks):
    selected = []
    for record in floor_masks:
        points = world_points[int(record["frame_id"])][record["mask"]]
        valid = np.isfinite(points).all(axis=1) & (np.abs(points[:, 2]) < 0.1)
        if np.any(valid):
            selected.append(points[valid])
    if not selected:
        return np.empty((0, 3), dtype=np.float64)
    return np.concatenate(selected, axis=0)


def fallback_bounds_from_scene(scene_dir: Path, floor_points):
    floor_material = scene_dir / "floor_material.json"
    if floor_material.is_file():
        data = json.loads(floor_material.read_text())
        bounds = data.get("xy_bounds")
        if bounds is not None:
            lo, hi = np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64)
            return lo, hi, "floor_material.xy_bounds"
    if len(floor_points) < 3:
        raise ValueError("No floor bounds and not enough floor points for a fallback")
    lo = np.percentile(floor_points[:, :2], 2, axis=0) - 0.08
    hi = np.percentile(floor_points[:, :2], 98, axis=0) + 0.08
    return lo, hi, "floor_points_percentile_plus_margin"


def main():
    parser = argparse.ArgumentParser(description="Offline SAM-wall AABB room-bounds evaluation")
    parser.add_argument("scene_dirs", nargs="+")
    parser.add_argument("--output_dir", default=str(ROOT / "outputs" / "room_bounds_eval"))
    parser.add_argument("--max_frames", type=int, default=0,
                        help="Optional frame cap for a quick SAM3 evaluation (0 = all frames)")
    parser.add_argument("--floor_containment_tolerance", type=float, default=0.10)
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    sam3_image_model = load_sam3_image_model()
    config = RoomBoundsConfig(floor_containment_tolerance=args.floor_containment_tolerance)
    try:
        for scene in args.scene_dirs:
            scene_dir = Path(scene).resolve()
            colors, depths, intrinsics, extrinsics, world_points = load_scene_arrays(scene_dir)
            if args.max_frames:
                keep = min(args.max_frames, len(colors))
                colors = colors[:keep]
                world_points = world_points[:keep]
                depths = depths[:keep]
                intrinsics = intrinsics[:keep]
                extrinsics = extrinsics[:keep]
            print(f"[room-bounds] {scene_dir.name}: segmenting walls/floor on {len(colors)} frames")
            wall_masks, floor_masks = segment_wall_and_floor(colors, sam3_image_model)
            floor_points = floor_points_from_masks(world_points, floor_masks)
            fallback_lo, fallback_hi, fallback_source = fallback_bounds_from_scene(
                scene_dir, floor_points
            )
            camera_centers = camera_centers_from_extrinsics(extrinsics)
            lo, hi, report, debug = estimate_room_bounds(
                world_points,
                wall_masks,
                floor_points,
                fallback_bounds=(fallback_lo, fallback_hi),
                camera_centers=camera_centers,
                config=config,
            )
            report["scene_dir"] = str(scene_dir)
            report["fallback_source"] = fallback_source
            report["num_wall_masks"] = len(wall_masks)
            report["num_floor_masks"] = len(floor_masks)
            report["num_frames_evaluated"] = len(colors)
            scene_out = output_root / scene_dir.name
            scene_out.mkdir(parents=True, exist_ok=True)
            (scene_out / "room_bounds_estimate.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False)
            )
            render_room_bounds_preview(
                report, debug, str(scene_out / "room_bounds_estimate.png")
            )
            print(f"[room-bounds] {format_room_bounds_summary(report)}")
            print(f"[room-bounds] fallback: {fallback_lo.round(3).tolist()} "
                  f"to {fallback_hi.round(3).tolist()} ({fallback_source})")
            for side_key in ("x_min", "x_max", "y_min", "y_max"):
                info = report["sides"][side_key]
                print(f"  {side_key:6s} {info['position']:8.3f}  {info['source']:14s} "
                      f"obs={info['candidate_count']:3d} pts={info['point_count']:7d} "
                      f"mad={info['weighted_mad']}")
            for warning in report["warnings"]:
                print(f"  warning: {warning}")
            print(f"[room-bounds] wrote {scene_out}")
    finally:
        unload_model(sam3_image_model)


if __name__ == "__main__":
    main()
