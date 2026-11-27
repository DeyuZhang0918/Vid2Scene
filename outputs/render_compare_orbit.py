"""Render two GLB scenes into separate and side-by-side slow orbit videos."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.visual_spatial_alignment import render_scene
from render_glb_orbit import camera_from_eye, simplify_scene_for_video


def ffmpeg_process(output_path, width, height, fps):
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        output_path,
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before_glb")
    parser.add_argument("after_glb")
    parser.add_argument("output_dir")
    parser.add_argument("--n_frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--preview_faces", type=int, default=500000)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meshes = []
    for path in [args.before_glb, args.after_glb]:
        scene = trimesh.load(path, force="scene")
        mesh = simplify_scene_for_video(scene, args.preview_faces)
        mesh.apply_transform(np.array([
            [1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
        ]))
        meshes.append(mesh)

    combined_bounds = np.stack([mesh.bounds for mesh in meshes])
    lo = combined_bounds[:, 0, :].min(axis=0)
    hi = combined_bounds[:, 1, :].max(axis=0)
    center = (lo + hi) / 2
    target = center.copy()
    target[2] = lo[2] + (hi[2] - lo[2]) * 0.45
    radius = float(np.linalg.norm(hi[:2] - lo[:2]) * 0.95)
    focal = 0.5 * args.width / np.tan(np.radians(60.0) / 2)
    intrinsic = np.array([
        [focal, 0, args.width / 2],
        [0, focal, args.height / 2],
        [0, 0, 1],
    ])
    print(f"shared radius={radius:.3f}; rendering {len(meshes)} scenes")

    outputs = [
        ffmpeg_process(output_dir / "before_slow_orbit.mp4", args.width, args.height, args.fps),
        ffmpeg_process(output_dir / "after_slow_orbit.mp4", args.width, args.height, args.fps),
        ffmpeg_process(output_dir / "compare_slow_orbit.mp4", args.width * 2, args.height, args.fps),
    ]
    started = time.monotonic()
    try:
        for frame_id in range(args.n_frames):
            theta = 2 * np.pi * frame_id / args.n_frames
            eye = target + np.array([
                radius * np.cos(theta),
                radius * np.sin(theta),
                0.45 * radius,
            ])
            extrinsic = camera_from_eye(eye, target)
            images = []
            for mesh in meshes:
                rendered = render_scene(
                    mesh, extrinsic, intrinsic,
                    image_size=(args.height, args.width), lighting=True,
                )
                images.append(rendered["image"])
            comparison = np.concatenate(images, axis=1)
            for process, image in zip(outputs, [*images, comparison]):
                process.stdin.write(image.tobytes())
            if frame_id == 0:
                canvas = Image.new("RGB", (args.width * 2, args.height + 36), "white")
                canvas.paste(Image.fromarray(images[0]), (0, 36))
                canvas.paste(Image.fromarray(images[1]), (args.width, 36))
                draw = ImageDraw.Draw(canvas)
                draw.text((12, 10), "Before: no stage 4", fill="black")
                draw.text((args.width + 12, 10), "After: with stage 4", fill="black")
                canvas.save(output_dir / "compare_slow_orbit_preview.jpg")
            if frame_id % 10 == 0:
                print(f"frame={frame_id}/{args.n_frames}, elapsed={time.monotonic() - started:.1f}s")
    finally:
        for process in outputs:
            process.stdin.close()
    return_codes = [process.wait() for process in outputs]
    if any(code != 0 for code in return_codes):
        raise RuntimeError(f"ffmpeg return codes: {return_codes}")
    print(f"wrote three videos to {output_dir}, elapsed={time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
