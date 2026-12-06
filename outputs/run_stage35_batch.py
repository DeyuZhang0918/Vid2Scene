"""Run the two new-batch scenes through the Stage 3.5 pipeline and render them.

This mirrors the previous final validation set:
  * run main.py with the textured-room configuration (200 frames),
  * Cycles slow-orbit video,
  * same-trajectory Cycles video and its synchronized input comparison,
  * Stage 3.5 artifact validation and a timing summary.

Examples:
    python outputs/run_stage35_batch.py --scene hallway
    python outputs/run_stage35_batch.py --scene icl_living_room --skip-pipeline
    python outputs/run_stage35_batch.py --scene all
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "new_batch_stage35"
SCENES = {
    "hallway": {
        "video": "inputs/new_batch/hallway.mp4",
        "fps": 5,
    },
    "icl_living_room": {
        "video": "inputs/new_batch/icl_living_room_kt0.mp4",
        "fps": 4,
    },
}


def run_logged(command, log_path, environment=None, timeout=10800, cwd=None):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[batch] {' '.join(str(part) for part in command)}")
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            command, cwd=str(cwd or ROOT), env=environment,
            stdout=log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return_code = -1
    print(f"[batch] exit={return_code} log={log_path}")
    return return_code


def pipeline_environment():
    env = dict(os.environ)
    conda_prefix = env.get("CONDA_PREFIX") or str(Path(sys.executable).resolve().parents[1])
    env["PATH"] = str(Path(conda_prefix) / "bin") + ":" + env.get("PATH", "")
    env["LIDRA_SKIP_INIT"] = "true"
    env["CONDA_PREFIX"] = conda_prefix
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["ARK_IMAGE_MODEL"] = "doubao-seedream-5.5"
    return env


def render_environment():
    env = pipeline_environment()
    env["LD_LIBRARY_PATH"] = str(Path(env["CONDA_PREFIX"]) / "lib")
    return env


def first_frame_comparison(scene_dir):
    real_path = scene_dir / "color" / "0.jpg"
    rendered_path = scene_dir / "videos" / "capture_trajectory_preview.png"
    if not real_path.is_file() or not rendered_path.is_file():
        return None
    real = Image.open(real_path).convert("RGB")
    rendered = Image.open(rendered_path).convert("RGB").resize(real.size, Image.LANCZOS)
    width, height = real.size
    canvas = Image.new("RGB", (width * 2, height + 30), "white")
    canvas.paste(real, (0, 30))
    canvas.paste(rendered, (width, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Captured video frame 0", fill="black")
    draw.text((width + 8, 8), "Reconstructed room, same camera pose", fill="black")
    output = scene_dir / "videos" / "first_frame_comparison.jpg"
    canvas.save(output, quality=92)
    return output


def scale_orbit_preview(source_dir, scene_dir):
    source_path = source_dir / "videos" / "slow_orbit_preview.png"
    scaled_path = scene_dir / "videos" / "slow_orbit_preview.png"
    if not source_path.is_file() or not scaled_path.is_file():
        return None
    report_path = scene_dir / "metric_scale" / "metric_scale_report.json"
    report = json.loads(report_path.read_text())
    width, height = 960, 720
    canvas = Image.new("RGB", (2 * width, height + 60), "white")
    canvas.paste(Image.open(source_path).convert("RGB").resize((width, height), Image.LANCZOS), (0, 60))
    canvas.paste(Image.open(scaled_path).convert("RGB").resize((width, height), Image.LANCZOS), (width, 60))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"Before: relative units; height {report['vggt_room_height']:.4f}", fill="black")
    draw.text((width + 8, 8), f"After: MoGe-3 scale {report['factor']:.6f}; height {report['metric_room_height_m']:.3f} m", fill="black")
    draw.text((8, 32), "Same relative orbit; world geometry and camera trajectory are both scaled.", fill="black")
    output = scene_dir / "videos" / "scale_orbit_comparison_preview.jpg"
    canvas.save(output, quality=93)
    return output


def validate_scene_videos(scene_dir, trajectory_fps, include_scale=False, include_agents=False):
    """Check encoded frame contracts and fully decode all deliverables."""
    expected = {
        "slow_orbit.mp4": {"frames": 120, "fps": 10, "width": 960, "height": 720},
        "capture_trajectory.mp4": {"frames": 200, "fps": trajectory_fps, "width": 888, "height": 672},
        "comparison_side_by_side.mp4": {"frames": 200, "fps": trajectory_fps, "width": 1776, "height": 704},
    }
    if include_agents:
        expected["agent_baseline_orbit.mp4"] = {"frames": 120, "fps": 10, "width": 960, "height": 720}
        expected["agent_orbit_comparison.mp4"] = {"frames": 120, "fps": 10, "width": 1920, "height": 720}
    if include_scale:
        expected["scale_orbit_comparison.mp4"] = {"frames": 120, "fps": 10, "width": 1920, "height": 720}
    report = {}
    for filename, contract in expected.items():
        path = scene_dir / "videos" / filename
        result = subprocess.run([
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ], check=True, capture_output=True, text=True)
        stream = json.loads(result.stdout)["streams"][0]
        actual = {
            "frames": int(stream["nb_read_frames"]),
            "fps": Fraction(stream["r_frame_rate"]),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
        }
        for key in ("frames", "width", "height"):
            if actual[key] != contract[key]:
                raise ValueError(f"{filename}: {key}={actual[key]}, expected {contract[key]}")
        if actual["fps"] != contract["fps"]:
            raise ValueError(f"{filename}: fps={actual['fps']}, expected {contract['fps']}")
        if stream["codec_name"] != "h264":
            raise ValueError(f"{filename}: codec={stream['codec_name']}, expected h264")
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        report[filename] = {
            "codec": stream["codec_name"],
            "frames": actual["frames"],
            "fps": str(actual["fps"]),
            "width": actual["width"],
            "height": actual["height"],
            "full_decode": True,
        }
    output = scene_dir / "videos" / "video_validation.json"
    output.write_text(json.dumps(report, indent=2))
    return report


def process_scene(name, args):
    config = SCENES[name]
    scene_dir = Path(args.output_root) / name
    scene_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    timings = {"scene": name, "input_video": config["video"], "steps": {}}
    started = time.time()
    source_scene_dir = Path(args.scale_from_root).resolve() / name if args.scale_from_root else None
    if source_scene_dir is not None:
        command = [
            python, "outputs/calibrate_metric_scale.py", str(source_scene_dir),
            "--output_dir", str(scene_dir),
            "--candidate_pool", str(max(6, args.scale_candidates)),
            "--max_inferences", str(args.scale_candidates),
        ]
        step_started = time.time()
        scale_log = Path(args.output_root) / f"{name}_metric_scale.log"
        code = run_logged(command, scale_log, pipeline_environment(), timeout=7200)
        timings["steps"]["metric_scale"] = {"exit": code, "seconds": round(time.time() - step_started, 1)}
        timings["source_scene_dir"] = str(source_scene_dir)
        if code != 0:
            timings["ok"] = False
            return timings
        scale_report = json.loads((scene_dir / "metric_scale" / "metric_scale_report.json").read_text())
        timings["metric_scale"] = {
            key: scale_report.get(key) for key in (
                "factor", "selected_frame_id", "metric_room_height_m", "room_size_m", "validation",
            )
        }
    elif not args.skip_pipeline:
        command = [
            python, "main.py",
            "--input_video", config["video"],
            "--output_path", str(scene_dir),
            "--max_frames", "200",
            "--discovery_frames", "20",
            "--alignment_radius", "2",
            "--alignment_iterations", "3",
            "--floor_material", "./materials/WoodFloor007_2K-PNG",
            "--wall_material", "./materials/Wallpaper001A_2K-PNG",
            "--default_room_height", "2.8",
            "--replacement_workers", "3",
            "--replacement_timeout", str(args.external_run_window or 1200),
            "--replacement_model_timeout", str(args.external_run_window or 1320),
            "--replacement_max_attempts", "3",
            "--dsh_reasoning_effort", "max",
            "--dsh_review_reasoning_effort", "high",
            "--dsh_support_reasoning_effort", "low",
            "--support_surface_backend", "dsh",
            "--alignment_rotation_mode", "yaw",
            "--agent_backend", args.agent_backend, "--codex_bin", args.codex_bin,
            "--room_layout_mode", args.room_layout_mode,
        ]
        if args.agent_optimize:
            command.append("--metric_scale")
        step_started = time.time()
        code = run_logged(command, scene_dir / "pipeline.log", pipeline_environment(), timeout=21600)
        timings["steps"]["pipeline"] = {"exit": code, "seconds": round(time.time() - step_started, 1)}
        if code != 0:
            timings["ok"] = False
            return timings
    if not (scene_dir / "final_scene.glb").is_file():
        timings["ok"] = False
        timings["error"] = "final_scene.glb missing"
        return timings
    if args.agent_optimize:
        scale_report = json.loads((scene_dir / "metric_scale" / "metric_scale_report.json").read_text()) \
            if (scene_dir / "metric_scale" / "metric_scale_report.json").is_file() else {}
        if scale_report.get("status") != "applied":
            timings["ok"] = False
            timings["error"] = "Scene agents require an applied metric-scale report"
            return timings
        agent_command = [
            python, "outputs/run_scene_agents.py", str(scene_dir),
            "--workers", str(args.agent_workers),
            "--max-rounds", str(args.agent_rounds),
            "--max-assets-per-round", str(args.agent_max_assets),
            "--routing", args.agent_routing,
            "--max-metered-tokens", str(args.agent_max_metered_tokens),
            "--max-handoffs", str(args.agent_max_handoffs),
            "--max-handoffs-per-object", str(args.agent_max_handoffs_per_object),
            "--model-timeout", str(args.external_run_window or 1320),
            "--agent_backend", args.agent_backend, "--codex_bin", args.codex_bin,
        ]
        if args.agent_max_calls is not None:
            agent_command.extend(["--max-agent-calls", str(args.agent_max_calls)])
        if args.external_run_window:
            agent_command.extend(["--no-work-caps", "--timeout", str(args.external_run_window)])
        agent_started = time.time()
        agent_code = run_logged(
            agent_command, scene_dir / "agent_optimization.log",
            pipeline_environment(), timeout=21600,
        )
        timings["steps"]["scene_agents"] = {
            "exit": agent_code, "seconds": round(time.time() - agent_started, 1),
        }
        if agent_code != 0:
            timings["ok"] = False
            return timings
        timings["agent_revision"] = json.loads((scene_dir / "scene_state.json").read_text())["revision"]

    videos = scene_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    orbit_started = time.time()
    orbit_code = run_logged([
        python, "outputs/render_cycles_orbit.py",
        str(scene_dir / "final_scene.glb"), str(videos / "slow_orbit.mp4"),
        "--n_frames", "120", "--fps", "10", "--width", "960", "--height", "720",
        "--samples", "64", "--device", "auto",
        "--preview", str(videos / "slow_orbit_preview.png"),
    ], videos / "orbit.log", render_environment(), timeout=7200)
    timings["steps"]["orbit"] = {"exit": orbit_code, "seconds": round(time.time() - orbit_started, 1)}

    include_agents = timings.get("agent_revision") not in (None, "r000000")
    if include_agents and orbit_code == 0:
        baseline_orbit_started = time.time()
        baseline_orbit_code = run_logged([
            python, "outputs/render_cycles_orbit.py",
            str(scene_dir / "scene_revisions" / "r000000" / "final_scene.glb"),
            str(videos / "agent_baseline_orbit.mp4"),
            "--n_frames", "120", "--fps", "10", "--width", "960", "--height", "720",
            "--samples", "64", "--device", "auto",
            "--preview", str(videos / "agent_baseline_orbit_preview.png"),
        ], videos / "agent_baseline_orbit.log", render_environment(), timeout=7200)
        timings["steps"]["agent_baseline_orbit"] = {
            "exit": baseline_orbit_code, "seconds": round(time.time() - baseline_orbit_started, 1),
        }
        agent_comparison_started = time.time()
        agent_comparison_code = run_logged([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(videos / "agent_baseline_orbit.mp4"),
            "-i", str(videos / "slow_orbit.mp4"),
            "-filter_complex", "hstack=inputs=2", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(videos / "agent_orbit_comparison.mp4"),
        ], videos / "agent_comparison.log", pipeline_environment(), timeout=1800)
        timings["steps"]["agent_comparison"] = {
            "exit": agent_comparison_code, "seconds": round(time.time() - agent_comparison_started, 1),
        }

    trajectory_started = time.time()
    trajectory_code = run_logged([
        python, "outputs/render_cycles_trajectory.py",
        str(scene_dir), str(videos / "capture_trajectory.mp4"),
        "--width", "888", "--height", "672", "--fps", str(config["fps"]),
        "--samples", "16", "--device", "auto",
        "--preview", str(videos / "capture_trajectory_preview.png"),
    ], videos / "trajectory.log", render_environment(), timeout=7200)
    timings["steps"]["trajectory"] = {"exit": trajectory_code, "seconds": round(time.time() - trajectory_started, 1)}

    comparison_started = time.time()
    comparison_code = run_logged([
        python, "outputs/make_trajectory_comparison.py",
        str(scene_dir), config["video"], str(videos / "comparison_side_by_side.mp4"),
        "--fps", str(config["fps"]),
        "--preview", str(videos / "comparison_side_by_side_preview.jpg"),
    ], videos / "comparison.log", pipeline_environment(), timeout=1800)
    timings["steps"]["comparison"] = {"exit": comparison_code, "seconds": round(time.time() - comparison_started, 1)}

    if source_scene_dir is not None:
        scale_comparison_started = time.time()
        scale_comparison_code = run_logged([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(source_scene_dir / "videos" / "slow_orbit.mp4"),
            "-i", str(videos / "slow_orbit.mp4"),
            "-filter_complex", "hstack=inputs=2", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(videos / "scale_orbit_comparison.mp4"),
        ], videos / "scale_comparison.log", pipeline_environment(), timeout=1800)
        timings["steps"]["scale_comparison"] = {
            "exit": scale_comparison_code, "seconds": round(time.time() - scale_comparison_started, 1),
        }
        timings["scale_comparison_preview"] = str(scale_orbit_preview(source_scene_dir, scene_dir))

    video_validation_started = time.time()
    try:
        timings["video_validation"] = validate_scene_videos(
            scene_dir, config["fps"], include_scale=source_scene_dir is not None,
            include_agents=include_agents,
        )
        video_validation_code = 0
        video_validation_error = None
    except Exception as error:
        video_validation_code = 1
        video_validation_error = repr(error)
        (videos / "video_validation.json").write_text(json.dumps({"error": video_validation_error}, indent=2))
    timings["steps"]["video_validation"] = {
        "exit": video_validation_code,
        "seconds": round(time.time() - video_validation_started, 1),
        "error": video_validation_error,
    }

    first = first_frame_comparison(scene_dir)
    timings["first_frame_comparison"] = str(first) if first else None

    validation_started = time.time()
    validation_code = run_logged([
        python, "outputs/validate_stage35.py", str(scene_dir),
    ], scene_dir / "validation.log", pipeline_environment(), timeout=1800)
    timings["steps"]["validation"] = {"exit": validation_code, "seconds": round(time.time() - validation_started, 1)}

    timings["total_seconds"] = round(time.time() - started, 1)
    timings["ok"] = all(step.get("exit") == 0 for step in timings["steps"].values())
    return timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="all", choices=["all", *SCENES])
    parser.add_argument("--skip-pipeline", action="store_true")
    parser.add_argument("--room_layout_mode", "--room-layout-mode", choices=("rectangular", "wall_step"), default="wall_step")
    parser.add_argument("--output_root", default=str(OUTPUT_ROOT),
                        help="Root directory for scene outputs (defaults to outputs/new_batch_stage35)")
    parser.add_argument("--scale-from-root", default=None,
                        help="Completed unscaled batch root; only run MoGe-3 calibration, rendering and comparison")
    parser.add_argument("--scale-candidates", type=int, default=3,
                        help="Maximum MoGe-3 frames to infer before choosing the best geometric fit")
    parser.add_argument("--agent-optimize", action="store_true",
                        help="Run revisioned scene agents after metric calibration and before final rendering")
    parser.add_argument("--agent-rounds", type=int, default=3)
    parser.add_argument("--agent-max-assets", type=int, default=6)
    parser.add_argument("--agent-workers", type=int, default=3)
    parser.add_argument("--agent-routing", choices=("fixed", "swarm"), default="fixed")
    parser.add_argument("--agent-max-calls", type=int, default=None)
    parser.add_argument("--agent-max-metered-tokens", type=int, default=0)
    parser.add_argument("--agent-max-handoffs", type=int, default=60)
    parser.add_argument("--agent-max-handoffs-per-object", type=int, default=4)
    parser.add_argument("--external-run-window", type=int, default=0, metavar="SECONDS",
                        help="When a parent watchdog limits this batch, disable Agent work caps "
                             "and allow individual modeling jobs the full window")
    parser.add_argument("--agent_backend", "--agent-backend", choices=["deepseek", "codex"], default="deepseek")
    parser.add_argument("--codex_bin", "--codex-bin", default="codex")
    args = parser.parse_args()
    if args.external_run_window < 0 or (args.external_run_window and not args.agent_optimize):
        parser.error("--external-run-window requires --agent-optimize and positive seconds")
    if args.scale_candidates < 1:
        parser.error("--scale-candidates must be positive")
    if args.agent_rounds < 0 or args.agent_max_assets < 1 or args.agent_workers < 1:
        parser.error("Agent rounds must be nonnegative; asset/worker counts must be positive")
    if ((args.agent_max_calls is not None and args.agent_max_calls < 1) or args.agent_max_metered_tokens < 0
            or args.agent_max_handoffs < 1 or args.agent_max_handoffs_per_object < 1):
        parser.error("Agent call/handoff limits must be positive and metered tokens nonnegative")
    names = list(SCENES) if args.scene == "all" else [args.scene]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "batch_summary.json"
    previous = {}
    if summary_path.is_file():
        try:
            previous = json.loads(summary_path.read_text())
        except json.JSONDecodeError:
            previous = {}
    results = {}
    for name in names:
        print(f"[batch] === {name} ===")
        result = process_scene(name, args)
        old_steps = ((previous.get(name) or {}).get("steps") or {})
        merged_steps = {**old_steps, **result.get("steps", {})}
        result["steps"] = merged_steps
        result["total_seconds"] = round(sum(step.get("seconds", 0) for step in merged_steps.values()), 1)
        results[name] = result
    previous.update(results)
    summary_path.write_text(json.dumps(previous, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False)[:4000])
    return 0 if all(result.get("ok") for result in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
