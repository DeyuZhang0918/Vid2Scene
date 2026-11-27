"""Render a colored point-cloud PLY as a 360-degree orbit MP4 (pure NumPy z-buffer splatting).

No OpenGL required; works headless. Usage:
    python outputs/render_ply_orbit.py <input.ply> <output.mp4> [--n_frames 120]
"""

import argparse
import subprocess
import tempfile

import numpy as np
from PIL import Image
from plyfile import PlyData


def render_frame(pts, colors, eye, target, up, W, H, fov_deg=60.0, splat=2):
    """Project points and z-buffer-splat them into an RGB image."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)

    rel = pts - eye
    z = rel @ forward
    valid = z > 1e-3
    rel, z = rel[valid], z[valid]
    colors = colors[valid]

    x_cam = rel @ right
    y_cam = rel @ true_up
    f = 0.5 * H / np.tan(np.radians(fov_deg) / 2.0)
    u = f * x_cam / z + 0.5 * W
    v = 0.5 * H - f * y_cam / z

    if splat > 1:
        offs = np.array([[dx, dy] for dy in range(splat) for dx in range(splat)])
        u = (u[:, None] + offs[:, 0][None, :]).ravel()
        v = (v[:, None] + offs[:, 1][None, :]).ravel()
        z = np.repeat(z, len(offs))
        colors = np.repeat(colors, len(offs), axis=0)

    inb = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    u, v, z, colors = u[inb], v[inb], z[inb], colors[inb]

    iu = u.astype(np.int32)
    iv = v.astype(np.int32)
    flat = (iv * W + iu).astype(np.int64)

    # nearest point per pixel: sort far -> near, first occurrence wins
    order = np.lexsort((-z, flat))
    flat_sorted = flat[order]
    keep = np.ones(len(flat_sorted), dtype=bool)
    keep[1:] = flat_sorted[1:] != flat_sorted[:-1]
    sel = order[keep]

    img = np.full((H, W, 3), 255, dtype=np.uint8)
    img[iv[sel], iu[sel]] = colors[sel]
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ply")
    parser.add_argument("mp4")
    parser.add_argument("--n_frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--voxel", type=float, default=0.015)
    parser.add_argument("--splat", type=int, default=2)
    args = parser.parse_args()

    data = PlyData.read(args.ply)["vertex"]
    pts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    colors = np.stack(
        [data["red"], data["green"], data["blue"]], axis=1
    ).astype(np.uint8)
    print(f"loaded {len(pts)} points")

    if args.voxel > 0:
        keys = np.floor(pts / args.voxel).astype(np.int64)
        _, idx = np.unique(keys @ np.array([1, 1 << 21, 1 << 42]), return_index=True)
        pts, colors = pts[idx], colors[idx]
        print(f"downsampled to {len(pts)} points (voxel={args.voxel})")

    finite = np.isfinite(pts).all(1)
    pts, colors = pts[finite], colors[finite]

    lo, hi = pts.min(0), pts.max(0)
    center = (lo + hi) / 2.0
    center[2] = float(np.median(pts[:, 2]))
    extent = hi - lo
    radius = float(np.linalg.norm(extent[:2])) * 0.9
    print(f"center={center.round(3)} extent={extent.round(2)} radius={radius:.2f}")

    up = np.array([0.0, 0.0, 1.0])
    tmp = tempfile.mkdtemp(prefix="plyorbit_")
    for i in range(args.n_frames):
        theta = 2.0 * np.pi * i / args.n_frames
        eye = center + np.array(
            [radius * np.cos(theta), radius * np.sin(theta),
             0.35 * radius]
        )
        img = render_frame(pts, colors, eye, center, up,
                           args.width, args.height, splat=args.splat)
        Image.fromarray(img).save(f"{tmp}/{i:05d}.png")
        if i % 30 == 0:
            print(f"frame {i}/{args.n_frames}")

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i",
         f"{tmp}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "18", args.mp4],
        check=True,
    )
    print(f"wrote {args.mp4}")


if __name__ == "__main__":
    main()
