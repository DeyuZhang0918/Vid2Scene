"""Run MoGe-3 in its isolated environment and save original-resolution metric maps."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from moge.model.v3 import MoGeModel


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _depth_preview(depth, mask):
    valid = mask & np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    low, high = np.percentile(depth[valid], [2, 98])
    normalized = np.clip((depth - low) / max(high - low, 1e-6), 0, 1)
    colored = cv2.applyColorMap((255 * (1 - normalized)).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[~valid] = 0
    return colored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True, help="JSON list of frame_id, image_path and fov_x")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution_level", type=int, default=9)
    parser.add_argument("--num_tokens", type=int, default=None)
    parser.add_argument("--refine_steps", type=int, default=3)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not 0 <= args.resolution_level <= 9:
        parser.error("--resolution_level must be in [0, 9]")
    if args.num_tokens is not None and args.num_tokens < 1200:
        parser.error("--num_tokens must be at least 1200")
    if args.refine_steps < 0:
        parser.error("--refine_steps must be nonnegative")

    checkpoint = Path(args.checkpoint).resolve()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requests = json.loads(Path(args.requests).read_text())
    if not requests:
        raise ValueError("At least one inference request is required")

    digest = hashlib.sha256()
    with checkpoint.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    device = torch.device(args.device)
    model = MoGeModel.from_pretrained(str(checkpoint)).to(device).eval()
    summary = {
        "model": "MoGe-3",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest.hexdigest(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "fp16": args.fp16,
        "resolution_level": args.resolution_level,
        "num_tokens": args.num_tokens,
        "refine_steps": args.refine_steps,
        "frames": [],
    }
    for request in requests:
        frame_id = int(request["frame_id"])
        image = np.asarray(Image.open(request["image_path"]).convert("RGB"))
        height, width = image.shape[:2]
        fov_x = float(request["fov_x"])
        if not 1.0 < fov_x < 179.0:
            raise ValueError(f"Invalid horizontal FOV for frame {frame_id}: {fov_x}")
        tensor = torch.from_numpy(image.copy()).to(device=device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1) / 255.0
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        output = model.infer(
            tensor,
            fov_x=fov_x,
            resolution_level=args.resolution_level,
            num_tokens=args.num_tokens,
            refine_steps=args.refine_steps,
            use_fp16=args.fp16,
        )
        result = {key: value.detach().float().cpu().numpy() for key, value in output.items()}
        points = result["points"]
        depth = result["depth"]
        mask = result["mask"].astype(bool)
        normal = result["normal"]
        normalized_intrinsic = result["intrinsics"]
        intrinsic = normalized_intrinsic.copy()
        intrinsic[0] *= width
        intrinsic[1] *= height
        if points.shape != (height, width, 3) or depth.shape != (height, width):
            raise ValueError(f"Unexpected MoGe output shapes for frame {frame_id}")
        valid = mask & np.isfinite(depth) & (depth > 0) & np.isfinite(points).all(axis=-1)
        if np.count_nonzero(valid) < 100:
            raise ValueError(f"MoGe returned too few valid points for frame {frame_id}")
        frame_dir = output_dir / f"frame_{frame_id}"
        frame_dir.mkdir(exist_ok=True)
        np.savez(
            frame_dir / "prediction.npz",
            points=points.astype(np.float32),
            depth=depth.astype(np.float32),
            mask=mask,
            normal=normal.astype(np.float32),
            intrinsic=intrinsic.astype(np.float64),
            normalized_intrinsic=normalized_intrinsic.astype(np.float64),
        )
        Image.fromarray(_depth_preview(depth, mask)).save(frame_dir / "depth.png")
        normal_preview = np.clip((normal * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
        normal_preview[~mask] = 0
        Image.fromarray(normal_preview).save(frame_dir / "normal.png")
        record = {
            "frame_id": frame_id,
            "image_path": str(Path(request["image_path"]).resolve()),
            "image_size": [width, height],
            "fov_x_deg": fov_x,
            "intrinsic": intrinsic.tolist(),
            "valid_fraction": float(valid.mean()),
            "depth_percentiles_m": np.percentile(depth[valid], [2, 25, 50, 75, 98]).tolist(),
            "seconds": round(time.monotonic() - started, 3),
            "peak_cuda_memory_mib": (
                round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                if device.type == "cuda" else None
            ),
            "prediction": str(frame_dir / "prediction.npz"),
        }
        _write_json(frame_dir / "inference.json", record)
        summary["frames"].append(record)
        print(json.dumps(record), flush=True)
        del tensor, output, result, points, depth, normal
    _write_json(output_dir / "inference_summary.json", summary)


if __name__ == "__main__":
    main()
