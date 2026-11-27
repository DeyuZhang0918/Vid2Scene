"""Render a GLB scene as a 360-degree orbit MP4 using the root PyTorch3D renderer."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.visual_spatial_alignment import render_scene


def simplify_scene_for_video(scene, max_faces):
    preview_scene = trimesh.Scene()
    nodes = scene.graph.nodes_geometry
    total_faces = sum(len(scene.geometry[scene.graph[node][1]].faces) for node in nodes)
    for node in nodes:
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        target_faces = max(1000, int(len(mesh.faces) / total_faces * max_faces))
        if (
            max_faces > 0
            and len(mesh.faces) > target_faces
            and node != "floor"
            and mesh.visual.kind != "texture"
        ):
            original_vertices = np.asarray(mesh.vertices)
            original_colors = np.asarray(mesh.visual.vertex_colors)[:, :3]
            open3d_mesh = o3d.geometry.TriangleMesh()
            open3d_mesh.vertices = o3d.utility.Vector3dVector(original_vertices)
            open3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces))
            reduced = open3d_mesh.simplify_quadric_decimation(target_faces)
            reduced_vertices = np.asarray(reduced.vertices)
            reduced_faces = np.asarray(reduced.triangles)
            _, nearest = cKDTree(original_vertices).query(reduced_vertices)
            mesh = trimesh.Trimesh(reduced_vertices, reduced_faces, process=False)
            mesh.visual.vertex_colors = np.c_[original_colors[nearest], np.full(len(nearest), 255)]
        preview_scene.add_geometry(mesh, node_name=node)
    return preview_scene


def camera_from_eye(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    rotation = np.stack([right, down, forward], axis=0)
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = -rotation @ eye
    return extrinsic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("glb")
    parser.add_argument("mp4")
    parser.add_argument("--n_frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--fov", type=float, default=60.0)
    parser.add_argument("--preview")
    parser.add_argument("--preview_faces", type=int, default=500000)
    args = parser.parse_args()

    scene = trimesh.load(args.glb, force="scene")
    preview_scene = simplify_scene_for_video(scene, args.preview_faces)
    y_up_to_z_up = np.array([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ])
    preview_scene.apply_transform(y_up_to_z_up)
    lo, hi = preview_scene.bounds
    center = (lo + hi) / 2
    target = center.copy()
    target[2] = lo[2] + (hi[2] - lo[2]) * 0.45
    radius = float(np.linalg.norm(hi[:2] - lo[:2]) * 0.95)
    focal = 0.5 * args.width / np.tan(np.radians(args.fov) / 2)
    intrinsic = np.array([
        [focal, 0, args.width / 2],
        [0, focal, args.height / 2],
        [0, 0, 1],
    ])
    face_count = sum(len(mesh.faces) for mesh in preview_scene.geometry.values())
    print(f"geometries={len(preview_scene.geometry)}, faces={face_count}, radius={radius:.3f}")

    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        args.mp4,
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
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
            rendered = render_scene(
                preview_scene,
                extrinsic,
                intrinsic,
                image_size=(args.height, args.width),
                lighting=True,
            )
            image = rendered["image"]
            if frame_id == 0 and args.preview:
                Image.fromarray(image).save(args.preview)
            process.stdin.write(image.tobytes())
            if frame_id % 10 == 0:
                print(f"frame={frame_id}/{args.n_frames}, elapsed={time.monotonic() - started:.1f}s")
    finally:
        process.stdin.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with code {return_code}")
    print(f"wrote {args.mp4}, elapsed={time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
