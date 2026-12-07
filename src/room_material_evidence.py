"""Rectify cached RGB-D evidence onto the current room shell in metric Z-up space."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.metric_scale import load_shell_mask_cache
from src.room_wall_segments import wall_segments


@dataclass
class Surface:
    name: str
    kind: str
    nodes: tuple
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray
    width: float
    height: float

    def grid(self, pixels_per_meter):
        cols, rows = np.maximum(8, np.ceil(np.array([self.width, self.height]) * pixels_per_meter)).astype(int)
        x, y = np.meshgrid((np.arange(cols) + .5) * self.width / cols,
                           (np.arange(rows) + .5) * self.height / rows)
        return (self.origin + x[..., None] * self.u + y[..., None] * self.v).astype(np.float32)


def shell_surfaces(room):
    lo, hi = np.asarray(room["floor_xy_bounds"], dtype=float)
    footprint = np.asarray(room.get("footprint_xy", [
        lo, [hi[0], lo[1]], hi, [lo[0], hi[1]],
    ]), dtype=np.float32)
    surfaces = [
        Surface(kind, kind, (kind,) if kind in room["nodes"] else (),
                np.array([lo[0], hi[1], z]), np.array([1, 0, 0]), np.array([0, -1, 0]),
                np.array([0, 0, nz]), hi[0] - lo[0], hi[1] - lo[1])
        for kind, z, nz in [("floor", 0., 1.), ("ceiling", float(room["height"]), -1.)]
    ]
    for name, wall in wall_segments(room).items():
        start, end = np.asarray(wall["start"]), np.asarray(wall["end"])
        length = np.linalg.norm(end - start)
        if not wall["nodes"] or length <= 0:
            raise ValueError(f"No finite GLB wall surface for {name}")
        surfaces.append(Surface(
            name, "wall", tuple(wall["nodes"]), np.r_[start, room["height"]],
            np.r_[(end - start) / length, 0.], np.array([0, 0, -1]),
            np.r_[wall["inward"], 0.], length, float(room["height"]),
        ))
    return surfaces, footprint


def _surface_grid(surface, footprint, ppm):
    grid = surface.grid(ppm)
    mask = np.ones(grid.shape[:2], dtype=bool)
    if surface.kind in {"floor", "ceiling"}:
        polygon = (footprint - surface.origin[:2]) * [1., -1.]
        polygon *= np.array(grid.shape[:2][::-1]) / [surface.width, surface.height]
        mask = np.zeros(grid.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
    return grid.reshape(-1, 3)[mask.ravel() != 0], mask != 0


def _observe(points, normal, rgb, depth, intrinsic, extrinsic, mask):
    """Return confident shell texels with angles and depth computed in the capture frame."""
    rotation, translation = extrinsic[:3, :3], extrinsic[:3, 3]
    camera = -rotation.T @ translation
    camera_points = points @ rotation.T + translation
    image_points = camera_points @ intrinsic.T
    xy = image_points[:, :2] / np.maximum(image_points[:, 2:], .001)
    h, w = depth.shape
    inside = ((camera_points[:, 2] > .10) & (xy[:, 0] >= 2) & (xy[:, 1] >= 2)
              & (xy[:, 0] < w - 3) & (xy[:, 1] < h - 3))
    ids = np.flatnonzero(inside)
    px = np.rint(xy[ids]).astype(int)
    x, y = px.T
    if mask is not None:
        selected = mask[y, x]
        ids, x, y = ids[selected], x[selected], y[selected]
    measured = depth[y, x]
    predicted = camera_points[ids, 2]
    # Scale the allowance with range. A stricter front depth bound rejects furniture.
    residual = measured - predicted
    tolerance = np.minimum(.24, .055 + .035 * predicted)
    visible = (measured > 0) & (residual >= -.75 * tolerance) & (residual <= tolerance)
    ids, x, y = ids[visible], x[visible], y[visible]
    distance = np.linalg.norm(camera - points[ids], axis=1)
    facing = ((camera - points[ids]) @ normal) / np.maximum(distance, .01)
    border = np.minimum.reduce([x, y, w - 1 - x, h - 1 - y])
    score = np.maximum(facing, 0) ** 2 * np.minimum(border / 24., 1.) / np.maximum(distance, .2)
    score *= np.exp(-.7 * (residual[visible] / tolerance[visible]) ** 2)
    valid = facing >= .16
    return ids[valid], rgb[y[valid], x[valid]], score[valid], x[valid], y[valid]


def _empty_sample(size):
    return {"score": np.zeros(size), "rgb": np.zeros((size, 3), np.uint8),
            "count": np.zeros(size, np.uint16)}


def _store_observations(sample, ids, rgb, scores):
    replace = scores > sample["score"][ids]
    sample["score"][ids[replace]] = scores[replace]
    sample["rgb"][ids[replace]] = rgb[replace]
    sample["count"][ids] += 1


def gather_evidence(scene_dir, surfaces, footprint, output, pixels_per_meter=80, *,
                    reserve_review=False, observe_trim=False, fitting_scale=1.):
    """Keep the optional visual review views separate from fit and final evaluation."""
    records = load_shell_mask_cache(scene_dir)
    if not records:
        raise ValueError(f"Missing cached SAM room masks in {scene_dir}")
    frames = defaultdict(dict)
    for kind, values in records.items():
        for item in values:
            frame = frames[item["frame_id"]]
            frame[kind] = frame[kind] | item["mask"] if kind in frame else item["mask"].copy()
    output.mkdir(parents=True, exist_ok=True)
    entries = {}
    kernel = np.ones((3, 3), np.uint8)
    splits = ("fit", "heldout", "review") if reserve_review else ("fit", "heldout")
    for surface in surfaces:
        points, footprint_mask = _surface_grid(surface, footprint, pixels_per_meter)
        entries[surface.name] = {
            "points": points, "valid_grid": footprint_mask,
            "splits": {name: _empty_sample(len(points)) for name in splits},
            "frames": {},
        }
        if observe_trim and surface.kind == "wall":
            entry = entries[surface.name]
            entry["trim_indices"] = np.flatnonzero(points[:, 2] <= 1.30)
            entry["splits"]["trim"] = _empty_sample(len(points))
    for frame, masks in sorted(frames.items()):
        frame_stem = str(frame)
        rgb = cv2.imread(str(scene_dir / "color" / (frame_stem + ".jpg")))
        raw_depth = cv2.imread(str(scene_dir / "depth" / (frame_stem + ".png")), cv2.IMREAD_UNCHANGED)
        if rgb is None or raw_depth is None or raw_depth.dtype != np.uint16 or raw_depth.shape != rgb.shape[:2]:
            raise ValueError(f"Missing or incompatible RGB/depth at frame {frame}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        depth = raw_depth.astype(np.float32) / 1000.
        depth *= fitting_scale
        intrinsic = np.loadtxt(scene_dir / "intrinsics" / (frame_stem + ".txt")).astype(np.float32)
        extrinsic = np.loadtxt(scene_dir / "extrinsics" / (frame_stem + ".txt")).astype(np.float32)
        extrinsic[:3, 3] *= fitting_scale
        masks = {kind: cv2.erode(mask.astype(np.uint8), kernel) != 0 for kind, mask in masks.items()}
        split = {2: "heldout", 1: "review" if reserve_review else "fit"}.get(frame % 5, "fit")
        screen = {}
        for surface in surfaces:
            if surface.kind not in masks:
                continue
            entry = entries[surface.name]
            sub = entry["splits"][split]
            ids, colors, scores, x, y = _observe(
                entry["points"], surface.normal, rgb, depth, intrinsic, extrinsic, masks[surface.kind],
            )
            _store_observations(sub, ids, colors, scores)
            # SAM wall masks often exclude the trim itself. Keep the depth-verified
            # lower-wall observations in their own channel for regional detection.
            if split == "fit" and "trim_indices" in entry:
                subset = entry["trim_indices"]
                trim_ids, pixels, weights, _, _ = _observe(
                    entry["points"][subset], surface.normal, rgb, depth, intrinsic, extrinsic, None,
                )
                _store_observations(entry["splits"]["trim"], subset[trim_ids], pixels, weights)
            if len(ids):
                entry["frames"][frame] = len(ids) / len(entry["points"])
            if split != "fit" and len(ids):
                layer = np.zeros(depth.shape, dtype=np.uint8)
                layer[y, x] = 1
                # Close small gaps from the ortho grid's sparse camera projection.
                layer = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, kernel)
                screen[surface.name] = layer
        if screen:
            np.savez_compressed(output / f"{split}_{frame:04d}.npz", **screen)

    for surface in surfaces:
        entry = entries[surface.name]
        for label, sub in entry.pop("splits").items():
            valid_grid = entry["valid_grid"]
            known = np.zeros(valid_grid.shape, dtype=bool)
            known[valid_grid] = sub["score"] > 0
            canvas = np.full((*valid_grid.shape, 3), 27, dtype=np.uint8)
            canvas[valid_grid] = sub["rgb"]
            canvas[~known] = 27
            counts = np.zeros(valid_grid.shape, dtype=np.uint16)
            counts[valid_grid] = sub["count"]
            entry[label] = (canvas, known, counts)
            cv2.imwrite(str(output / f"{surface.name}_{label}.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(output / f"{surface.name}_{label}_known.png"), known.astype(np.uint8) * 255)
        del entry["points"]
        entry.pop("trim_indices", None)
    return entries
