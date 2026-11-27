"""Summarize the Stage 3.5 new-batch run: replacements, support placements, videos."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "new_batch_stage35"
SCENES = ["hallway", "icl_living_room"]


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def ffprobe(path):
    if not Path(path).is_file():
        return None
    executable = shutil.which("ffprobe") or str(Path(sys.executable).parent / "ffprobe")
    result = subprocess.run([
        executable, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,r_frame_rate,duration",
        "-of", "json", str(path),
    ], capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        stream = json.loads(result.stdout)["streams"][0]
    except (KeyError, IndexError, json.JSONDecodeError):
        return None
    stream["file_size_bytes"] = Path(path).stat().st_size
    return stream


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=str(OUTPUT_ROOT))
    args = parser.parse_args()
    output_root = Path(args.output_root)
    summary = {}
    batch = read_json(output_root / "batch_summary.json", {}) or {}
    for scene in SCENES:
        scene_dir = output_root / scene
        if not scene_dir.is_dir():
            continue
        manifest = read_json(scene_dir / "replacements" / "replacement_manifest.json", {}) or {}
        replacements = manifest.get("instances") or {}
        placements = read_json(scene_dir / "support_placements.json", {}) or {}
        validation = read_json(scene_dir / "stage35_validation.json", {}) or {}
        orientation = read_json(scene_dir / "orientation_metrics.json", {}) or {}
        image_index = read_json(
            scene_dir / "replacements" / "object_images_index.json", {}
        ) or {}
        relationships = read_json(scene_dir / "instance_relationships.json", {}) or {}
        mesh_dedup = read_json(scene_dir / "mesh_dedup_report.json", {}) or {}
        room_bounds = read_json(scene_dir / "room_bounds_estimate.json", {}) or {}
        timing = read_json(scene_dir / "pipeline_timing.json", {}) or {}
        batch_pipeline = ((batch.get(scene) or {}).get("steps") or {}).get("pipeline") or {}
        entry = {
            "pipeline_seconds": (timing.get("seconds") or batch_pipeline.get("seconds")),
            "room_bounds": {
                "mode": room_bounds.get("mode"),
                "final_bounds": room_bounds.get("final_bounds"),
                "fallback_bounds": room_bounds.get("fallback_bounds"),
                "n_accepted_sides": room_bounds.get("n_accepted_sides"),
                "warnings": room_bounds.get("warnings"),
            },
            "mesh_dedup": {
                "enabled": mesh_dedup.get("enabled"),
                "instances_before": mesh_dedup.get("instances_before"),
                "instances_after": mesh_dedup.get("instances_after"),
                "merged_groups": mesh_dedup.get("merged_groups"),
            },
            "replacement": {
                "total": len(replacements),
                "replaced": sum(1 for value in replacements.values() if value.get("status") == "replaced"),
                "fallback": sum(1 for value in replacements.values() if value.get("status") != "replaced"),
                "part_counts": {key: len(value.get("parts") or []) for key, value in replacements.items()},
            },
            "support": {
                "object_support_relationships": {
                    key: {"support": value.get("support_instance_id"),
                          "relationship": value.get("relationship")}
                    for key, value in relationships.items()
                    if value.get("relationship") == "supported_by_other_objects"
                },
                "placements": placements,
            },
            "validation": {
                "max_abs_z_error_m": (validation.get("support") or {}).get("max_abs_z_error_m"),
                "mean_overlap_after": (validation.get("support") or {}).get("mean_overlap_after"),
                "geometry_count": (validation.get("final_scene") or {}).get("geometry_count"),
                "orientation": (validation.get("orientation") or {}).get("summary"),
                "max_up_tilt_deg": (validation.get("orientation") or {}).get("max_up_tilt_deg"),
                "instances_over_2deg": (validation.get("orientation") or {}).get("instances_over_2deg"),
                "missing_object_images": (validation.get("object_images") or {}).get("missing_count"),
            },
            "orientation": orientation.get("summary"),
            "object_images": {
                "instances": len(image_index.get("instances") or {}),
                "index_path": str(scene_dir / "replacements" / "object_images_index.json"),
            },
            "videos": {
                "slow_orbit": ffprobe(scene_dir / "videos" / "slow_orbit.mp4"),
                "capture_trajectory": ffprobe(scene_dir / "videos" / "capture_trajectory.mp4"),
                "comparison_side_by_side": ffprobe(scene_dir / "videos" / "comparison_side_by_side.mp4"),
            },
            "first_frame_comparison": str(scene_dir / "videos" / "first_frame_comparison.jpg")
            if (scene_dir / "videos" / "first_frame_comparison.jpg").is_file() else None,
            "batch": batch.get(scene),
        }
        summary[scene] = entry
    output = output_root / "summary.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:8000])
    print("wrote", output)


if __name__ == "__main__":
    main()
