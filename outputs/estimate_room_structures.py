#!/usr/bin/env python3
"""Replay SAM3D door/window placement from cached tracks and scene geometry."""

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

from src.models import load_sam3_video_model, unload_model
from src.room_structure_generation import (
    RoomStructureConfig,
    localize_room_structures,
    public_structure_record,
    render_room_structures_preview,
    save_room_structure_reports,
    segment_room_structures,
)
from src.structure_sam3d import (
    attach_structure_candidates,
    build_structure_generation_inputs,
    constrain_structure_assets,
    deduplicate_structure_assets,
)


def _sorted_paths(directory, suffix):
    return sorted(directory.glob(f"*{suffix}"), key=lambda path: int(path.stem))


def _bounds_and_height(scene_dir):
    room_path = scene_dir / "room_bounds_estimate.json"
    floor_path = scene_dir / "floor_material.json"
    wall_path = scene_dir / "wall_material.json"
    if room_path.is_file():
        final = json.loads(room_path.read_text())["final_bounds"]
        room_bounds = (np.asarray(final["lo"]), np.asarray(final["hi"]))
    elif floor_path.is_file():
        room_bounds = tuple(np.asarray(value) for value in json.loads(floor_path.read_text())["xy_bounds"])
    else:
        raise FileNotFoundError("Scene has neither frozen room bounds nor floor XY bounds")
    height_path = scene_dir / "room_height_estimate.json"
    if height_path.is_file():
        return room_bounds, float(json.loads(height_path.read_text())["height"])
    if not wall_path.is_file():
        raise FileNotFoundError(wall_path)
    walls = json.loads(wall_path.read_text()).get("walls") or []
    if not walls:
        raise ValueError("Scene has no wall height record")
    return room_bounds, float(walls[0]["height_m"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("--output_dir", required=True, help="Separate smoke-output directory")
    parser.add_argument("--reuse_tracks", action="store_true", help="Reuse this smoke directory's cached SAM3 tracks")
    parser.add_argument("--disable_mesh_dedup", action="store_true")
    args = parser.parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if scene_dir == output_dir:
        parser.error("--output_dir must differ from scene_dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    color_paths = _sorted_paths(scene_dir / "color", ".jpg")
    intrinsic_paths = _sorted_paths(scene_dir / "intrinsics", ".txt")
    extrinsic_paths = _sorted_paths(scene_dir / "extrinsics", ".txt")
    if not color_paths or not (len(color_paths) == len(intrinsic_paths) == len(extrinsic_paths)):
        raise ValueError("Color, intrinsic and extrinsic frame counts differ")
    intrinsics = np.stack([np.loadtxt(path) for path in intrinsic_paths])
    extrinsics = np.stack([np.loadtxt(path) for path in extrinsic_paths])
    room_bounds, wall_height = _bounds_and_height(scene_dir)
    layout_path = scene_dir / "wall_material.json"
    wall_material = json.loads(layout_path.read_text()) if layout_path.is_file() else {}
    wall_segments = None
    if wall_material.get("footprint_xy"):
        wall_segments = [{key: wall[key] for key in ("id", "source", "start", "end", "inward")}
                         for wall in wall_material["walls"]]
    from src.scene_scale import applied_scale
    geometry_scale = applied_scale(scene_dir)
    if geometry_scale != 1.0:
        extrinsics[:, :3, 3] /= geometry_scale
        room_bounds = tuple(np.asarray(bounds) / geometry_scale for bounds in room_bounds)
        wall_height /= geometry_scale
        if wall_segments is not None:
            wall_segments = [{**wall, **{key: (np.asarray(wall[key]) / geometry_scale).tolist()
                                         for key in ("start", "end")}} for wall in wall_segments]
        print(f"[Structure replay] Converted metric inputs to reconstruction units with scale={geometry_scale}")

    import pickle
    cache_path = output_dir / "raw_structure_tracks.pkl"
    if args.reuse_tracks and cache_path.is_file():
        with cache_path.open("rb") as file:
            raw_tracks = pickle.load(file)
        errors = {}
    else:
        predictor = load_sam3_video_model()
        try:
            response = predictor.handle_request(request={
                "type": "start_session", "resource_path": str(scene_dir / "color"),
            })
            raw_tracks, errors = segment_room_structures(predictor, response["session_id"])
        finally:
            predictor = unload_model(predictor)
        with cache_path.open("wb") as file:
            pickle.dump(raw_tracks, file, protocol=pickle.HIGHEST_PROTOCOL)
    candidates, report, dedup = localize_room_structures(
        raw_tracks, intrinsics, extrinsics, room_bounds, wall_height,
        config=RoomStructureConfig(), segmentation_errors=errors, wall_segments=wall_segments,
    )
    masks, frame_ids, groups, generation_map = build_structure_generation_inputs(candidates)
    if wall_segments is not None:
        saved_map = json.loads((scene_dir / "structure_generation_map.json").read_text())["instances"]
        def associations(records):
            return {(record["category"], record["generation_index"]): sorted(record["source_track_ids"])
                    for record in records}
        if associations(saved_map) != associations(generation_map):
            raise ValueError("Replayed wall-segment tracks do not match the original SAM3D inputs")
    (output_dir / "structure_generation_map.json").write_text(json.dumps({
        "size_source": "sam3d_complete_mesh", "instances": generation_map,
    }, indent=2))
    with (scene_dir / "sam3d_results.pkl").open("rb") as file:
        generated = pickle.load(file)
    structure_generated = {
        category: generated.pop(category, []) for category in groups
    }
    if sum(map(len, structure_generated.values())) != len(candidates):
        raise ValueError(
            "Cached SAM3D results do not contain the current unique structure tracks; "
            "run the new full pipeline before replaying SAM3D structures"
        )
    attach_structure_candidates(structure_generated, groups)
    structure_generated, masks, frame_ids, mesh_report = deduplicate_structure_assets(
        structure_generated, masks, frame_ids, enabled=not args.disable_mesh_dedup,
        wall_height=wall_height, wall_segments=wall_segments,
    )
    instances, rejected = constrain_structure_assets(structure_generated, wall_height, wall_segments)
    dedup["post_sam3d_mesh"] = mesh_report
    dedup["instances_after"] = {
        category: sum(instance["category"] == category for instance in instances)
        for category in groups
    }
    dedup["source_to_structure"] = {
        source: instance["structure_id"]
        for instance in instances for source in instance["source_track_ids"]
    }
    report["source_scene"] = str(scene_dir)
    report["method"] = "sam3d_complete_mesh_with_wall_constraints"
    report["rejected_sam3d_poses"] = rejected
    report["instances"] = []
    overlay_dir = output_dir / "best_mask_overlays"
    overlay_dir.mkdir(exist_ok=True)
    for instance in instances:
        frame_id = instance["best_frame_id"]
        image = cv2.imread(str(color_paths[frame_id]))
        mask = next(
            record["mask"] for record in instance["mask_track"]
            if int(record["frame_id"]) == frame_id
        ).astype(bool)
        overlay = image.copy()
        overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array([40, 40, 255])).astype(np.uint8)
        image = cv2.addWeighted(overlay, 0.65, image, 0.35, 0)
        points = cv2.findNonZero(mask.astype(np.uint8))
        if points is not None:
            x, y, width, height = cv2.boundingRect(points)
            cv2.rectangle(image, (x, y), (x + width, y + height), (255, 255, 255), 2)
        path = overlay_dir / f"{instance['structure_id'].replace(':', '_')}.jpg"
        cv2.imwrite(str(path), image)
        public = public_structure_record(instance)
        public["review_overlay"] = str(path)
        report["instances"].append(public)
    save_room_structure_reports(output_dir, report, dedup)
    render_room_structures_preview(report, output_dir / "room_structures_preview.png")
    print(json.dumps({
        "instances": [
            {key: value for key, value in instance.items() if key != "observations"}
            for instance in report["instances"]
        ],
        "rejected_sam3d_poses": rejected,
        "output_dir": str(output_dir),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
