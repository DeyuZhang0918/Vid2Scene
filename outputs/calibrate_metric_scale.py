"""Resume a completed scene with MoGe-3 metric calibration, without rebuilding assets."""

import argparse
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metric_scale import (
    MetricScaleConfig,
    _read_json,
    _write_json,
    ensure_shell_masks,
    estimate_metric_scale,
    run_moge_inference,
)
from src.scene_scale import apply_metric_scale, validate_metric_scale


def _evidence_sheet(scene_dir, report):
    scene_dir = Path(scene_dir)
    frame_id = report["selected_frame_id"]
    paths = [
        (scene_dir / "color" / f"{frame_id}.jpg", f"Source frame {frame_id}"),
        (scene_dir / "metric_scale" / f"ceiling_inliers_{frame_id}.jpg", "Accepted ceiling correspondences"),
        (scene_dir / "metric_scale" / "inference" / f"frame_{frame_id}" / "depth.png", "MoGe-3 metric depth"),
        (scene_dir / "metric_scale" / "inference" / f"frame_{frame_id}" / "normal.png", "MoGe-3 normals"),
    ]
    width, height = 592, 448
    margin = 32
    canvas = Image.new("RGB", (2 * width, 2 * (height + margin) + 52), "white")
    draw = ImageDraw.Draw(canvas)
    title = (
        f"Global scale {report['factor']:.6f}; room W x L x H = "
        + " x ".join(f"{value:.3f}" for value in report["room_size_m"])
        + " m (MoGe-3 estimate)"
    )
    draw.text((8, 10), title, fill="black")
    for index, (path, label) in enumerate(paths):
        image = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        x = (index % 2) * width
        y = 52 + (index // 2) * (height + margin)
        canvas.paste(image, (x, y + margin))
        draw.text((x + 8, y + 8), label, fill="black")
    output = scene_dir / "metric_scale" / "scale_evidence.jpg"
    canvas.save(output, quality=93)
    return output


def calibrate_scene_scale(source_scene_dir, output_scene_dir=None, checkpoint=None,
                          moge_python=None, config=None, resolution_level=9,
                          num_tokens=None, refine_steps=3, fp16=True,
                          estimate_only=False):
    source = Path(source_scene_dir).resolve()
    destination = Path(output_scene_dir).resolve() if output_scene_dir else source
    if not (estimate_only and source == destination) and not (source / "final_scene.glb").is_file():
        raise FileNotFoundError(source / "final_scene.glb")
    source_report = _read_json(source / "metric_scale" / "metric_scale_report.json")
    if source_report and source_report.get("status") == "applied" and source != destination:
        raise ValueError("Source is already metric-scaled; use its original unscaled scene")
    config = config or MetricScaleConfig()
    if config.candidate_pool < config.max_inferences or config.max_inferences < 1:
        raise ValueError("Require candidate_pool >= max_inferences >= 1")
    if source != destination:
        if destination.is_relative_to(source):
            raise ValueError("Resume output must not be nested inside its source scene")
        marker = destination / "metric_scale" / "resume_source.json"
        if destination.exists() and any(destination.iterdir()):
            if not marker.is_file() or json.loads(marker.read_text()).get("source_scene_dir") != str(source):
                raise FileExistsError(f"Resume destination is nonempty and has no matching source marker: {destination}")
        else:
            if destination.exists():
                destination.rmdir()
            shutil.copytree(source, destination)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"source_scene_dir": str(source)}, indent=2))
    existing = _read_json(destination / "metric_scale" / "metric_scale_report.json")
    if existing and existing.get("status") == "applied":
        print(f"[Metric scale] Already applied: {destination}", flush=True)
        return existing

    masks, candidates = ensure_shell_masks(destination, config.candidate_pool)
    candidates = candidates[:config.max_inferences]
    checkpoint = checkpoint or ROOT / "models" / "MoGe3" / "moge-3-vitg" / "model.pt"
    moge_python = moge_python or ROOT / "MoGe" / ".venv" / "bin" / "python"
    inference_dir, requests = run_moge_inference(
        destination, candidates, checkpoint, moge_python,
        resolution_level=resolution_level, num_tokens=num_tokens,
        refine_steps=refine_steps, fp16=fp16, reuse=True,
    )
    report = estimate_metric_scale(destination, candidates, masks, inference_dir, config=config)
    report["source_scene_dir"] = str(source)
    report["inference_requests"] = requests
    inference_summary = _read_json(Path(inference_dir) / "inference_summary.json")
    if inference_summary:
        report["moge"] = {
            key: inference_summary.get(key) for key in (
                "model", "checkpoint", "checkpoint_sha256", "torch_version",
                "device", "gpu_name", "fp16", "resolution_level", "num_tokens", "refine_steps",
            )
        }
    _write_json(destination / "metric_scale" / "metric_scale_report.json", report)
    if report["status"] != "estimated":
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return report
    _evidence_sheet(destination, report)
    if estimate_only:
        return report
    applied = apply_metric_scale(destination, report["factor"], source_scene_dir=source)
    validation = validate_metric_scale(source, destination)
    applied["validation"] = {
        key: validation[key] for key in (
            "ok", "node_count", "point_count", "frame_count",
            "max_world_vertex_error_m", "max_point_cloud_error_m",
            "max_camera_rotation_error", "max_camera_center_error_m",
            "max_depth_quantization_error_mm", "max_projection_error_pixels",
        )
    }
    _write_json(destination / "metric_scale" / "metric_scale_report.json", applied)
    if (destination / "scene_state.json").is_file():
        backup = destination / "metric_scale" / "pre_scale" / "agent_state"
        backup.mkdir(parents=True, exist_ok=False)
        for name in ("scene_state.json", "scene_revisions"):
            path = destination / name
            if path.exists():
                path.rename(backup / name)
    from src.scene_agent.revisions import SceneRevisionStore
    SceneRevisionStore(destination).initialize()
    print(json.dumps({
        "scene_dir": str(destination),
        "factor": applied["factor"],
        "selected_frame_id": applied["selected_frame_id"],
        "room_size_m": applied["room_size_m"],
        "validation": applied["validation"],
    }, indent=2), flush=True)
    return applied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir", help="Completed unscaled scene directory")
    parser.add_argument("--output_dir", default=None, help="Separate resume directory; originals remain unchanged")
    parser.add_argument("--in-place", action="store_true", help="Explicitly scale scene_dir with a pre_scale backup")
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "MoGe3" / "moge-3-vitg" / "model.pt"))
    parser.add_argument("--moge_python", default=str(ROOT / "MoGe" / ".venv" / "bin" / "python"))
    parser.add_argument("--candidate_pool", type=int, default=6)
    parser.add_argument("--max_inferences", type=int, default=3)
    parser.add_argument("--resolution_level", type=int, default=9)
    parser.add_argument("--num_tokens", type=int, default=None)
    parser.add_argument("--refine_steps", type=int, default=3)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    if args.in_place == bool(args.output_dir):
        parser.error("Choose exactly one of --output_dir and --in-place")
    config = MetricScaleConfig(candidate_pool=args.candidate_pool, max_inferences=args.max_inferences)
    report = calibrate_scene_scale(
        args.scene_dir,
        output_scene_dir=None if args.in_place else args.output_dir,
        checkpoint=args.checkpoint,
        moge_python=args.moge_python,
        config=config,
        resolution_level=args.resolution_level,
        num_tokens=args.num_tokens,
        refine_steps=args.refine_steps,
        fp16=args.fp16,
        estimate_only=args.estimate_only,
    )
    return 0 if report["status"] in {"estimated", "applied"} and (args.estimate_only or report["status"] == "applied") else 2


if __name__ == "__main__":
    sys.exit(main())
