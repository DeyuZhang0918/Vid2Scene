"""Closed door/window localization on frozen room wall segments.

The module uses camera rays rather than door/window depth. Every accepted
observation is represented in a right-handed wall frame: local X follows the
wall, local Z points up, and canonical front -Y points into the room.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.room_wall_segments import wall_segments as room_wall_segments

STRUCTURE_CATEGORIES = ("door", "window")
WALL_ORDER = ("x_min", "x_max", "y_min", "y_max")


@dataclass(frozen=True)
class RoomStructureConfig:
    min_mask_area: int = 500
    min_track_observations: int = 3
    max_contour_points: int = 256
    min_ray_normal_component: float = 0.12
    min_valid_contour_fraction: float = 0.45
    containment_tolerance: float = 0.05
    rect_percentile: float = 2.0
    min_width: float = 0.04
    min_height: float = 0.08
    dedup_iou_threshold: float = 0.35
    dedup_containment_threshold: float = 0.65
    dedup_center_threshold: float = 0.35
    dedup_size_threshold: float = 0.50
    conflict_iou_threshold: float = 0.05
    max_opening_area_fraction: float = 0.90
    max_aspect_ratio: float = 8.0


def segment_room_structures(video_predictor, session_id, categories=STRUCTURE_CATEGORIES):
    """Collect explicit room-structure tracks without entering object discovery."""
    from src.object_segmentation import segment_and_track

    tracks = {}
    errors = {}
    for category in categories:
        try:
            tracks[category] = segment_and_track(category, video_predictor, session_id)
            count = sum(len(track) for track in tracks[category])
            print(
                f"[Room structures] {category}: {len(tracks[category])} raw tracks, "
                f"{count} mask observations",
                flush=True,
            )
        except Exception as error:
            tracks[category] = []
            errors[category] = repr(error)
            print(f"[Room structures] {category} segmentation failed: {error}", flush=True)
    return tracks, errors


def build_wall_specs(room_bounds, wall_height, wall_segments=None):
    """Build finite wall frames, preserving the legacy rectangular convention."""
    lo, hi = [np.asarray(value, dtype=np.float64) for value in room_bounds]
    if lo.shape != (2,) or hi.shape != (2,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError("Room bounds must contain two increasing 2D points")
    if wall_height is None or not np.isfinite(wall_height) or wall_height <= 0:
        raise ValueError("Wall height must be positive")
    segments = (room_wall_segments({"floor_xy_bounds": [lo, hi]}).values()
                if wall_segments is None else wall_segments)
    up = np.array([0.0, 0.0, 1.0])
    specs = {}
    for segment in segments:
        wall_id = segment["id"]
        inward = np.array([*segment["inward"], 0.0])
        axis = int(np.argmax(np.abs(inward)))
        position = float(segment["start"][axis])
        tangent = np.cross(-inward, up)
        tangent /= np.linalg.norm(tangent)
        local_y = -inward
        origin = np.zeros(3)
        origin[axis] = position
        other_axis = 1 - axis
        span = sorted((segment["start"][other_axis], segment["end"][other_axis]))
        u_values = [float(other * tangent[other_axis]) for other in span]
        specs[wall_id] = {
            "wall_id": wall_id,
            "axis": axis,
            "position": position,
            "origin": origin,
            "inward": inward,
            "tangent": tangent,
            "local_y": local_y,
            "u_bounds": np.array([min(u_values), max(u_values)]),
            "z_bounds": np.array([0.0, float(wall_height)]),
            "span": span,
            "finite_layout": wall_segments is not None,
        }
    return specs


def room_wall_specs(room):
    """Read the frozen geometry from a revisioned or legacy scene state."""
    bounds, height = room.get("floor_xy_bounds"), room.get("height")
    if bounds is None or height is None:
        return {}
    return build_wall_specs(bounds, height, room.get("wall_segments"))


def _mask_contour_pixels(mask, limit):
    contours, _ = cv2.findContours(
        (np.asarray(mask).astype(bool) * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        return np.empty((0, 2), dtype=np.float64)
    pixels = np.concatenate([contour.reshape(-1, 2) for contour in contours], axis=0)
    if len(pixels) > limit:
        indices = np.linspace(0, len(pixels) - 1, limit).astype(np.int64)
        pixels = pixels[indices]
    return pixels.astype(np.float64)


def _camera_rays(pixels, intrinsic, extrinsic):
    pixels_h = np.concatenate([pixels, np.ones((len(pixels), 1))], axis=1)
    camera_dirs = pixels_h @ np.linalg.inv(intrinsic).T
    rotation = extrinsic[:3, :3]
    translation = extrinsic[:3, 3]
    center = -rotation.T @ translation
    world_dirs = camera_dirs @ rotation
    world_dirs /= np.maximum(np.linalg.norm(world_dirs, axis=1, keepdims=True), 1e-12)
    return center, world_dirs


def _observe_mask(mask, frame_id, intrinsic, extrinsic, wall_specs, config):
    mask = np.asarray(mask).astype(bool)
    area = int(np.count_nonzero(mask))
    if area < config.min_mask_area:
        return None
    pixels = _mask_contour_pixels(mask, config.max_contour_points)
    if len(pixels) < 3:
        return None
    center, directions = _camera_rays(pixels, intrinsic, extrinsic)
    intersections = []
    finite_layout = any(spec.get("finite_layout") for spec in wall_specs.values())
    tolerance = config.containment_tolerance
    span_tolerance = 1e-6 if finite_layout else tolerance
    for wall_id, spec in wall_specs.items():
        normal = spec["inward"]
        denominator = directions @ normal
        plane_offset = float((spec["origin"] - center) @ normal)
        valid_denominator = np.abs(denominator) >= (1e-8 if finite_layout else config.min_ray_normal_component)
        distance = np.full(len(directions), np.nan)
        distance[valid_denominator] = (
            plane_offset / denominator[valid_denominator]
        )
        points = center + distance[:, None] * directions
        u = points @ spec["tangent"]
        z = points[:, 2]
        valid = (
            valid_denominator
            & np.isfinite(distance)
            & (distance > 1e-6)
            & np.isfinite(points).all(axis=1)
            & (u >= spec["u_bounds"][0] - span_tolerance)
            & (u <= spec["u_bounds"][1] + span_tolerance)
            & (z >= -tolerance)
            & (z <= spec["z_bounds"][1] + tolerance)
        )
        intersections.append((wall_id, valid, points, distance, denominator))
    if finite_layout:
        # Use the first hit on the room perimeter, including occluding returns.
        nearest = np.min([np.where(valid, distance, np.inf)
                          for _, valid, _, distance, _ in intersections], axis=0)
    candidates = []
    for wall_id, valid, points, distance, denominator in intersections:
        if finite_layout:
            valid &= (distance <= nearest + 1e-6) & (denominator <= -config.min_ray_normal_component)
        count = int(np.count_nonzero(valid))
        if count:
            candidates.append((count, float(np.median(np.abs(denominator[valid]))), wall_id, valid, points))
    if not candidates:
        return None
    count, view_cos, wall_id, valid, points = max(candidates, key=lambda item: (item[0], item[1]))
    if count < 3 or count / len(pixels) < config.min_valid_contour_fraction:
        return None
    spec = wall_specs[wall_id]
    selected = points[valid]
    u = selected @ spec["tangent"]
    z = selected[:, 2]
    percentile = config.rect_percentile
    u0, u1 = np.percentile(u, [percentile, 100.0 - percentile])
    z0, z1 = np.percentile(z, [percentile, 100.0 - percentile])
    u0, u1 = np.clip([u0, u1], spec["u_bounds"][0], spec["u_bounds"][1])
    z0, z1 = np.clip([z0, z1], 0.0, spec["z_bounds"][1])
    if u1 - u0 < config.min_width or z1 - z0 < config.min_height:
        return None
    clipped = bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )
    completeness = 0.35 if clipped else 1.0
    return {
        "frame_id": int(frame_id),
        "wall_id": wall_id,
        "rect": [float(u0), float(u1), float(z0), float(z1)],
        "mask_area": area,
        "view_cos": float(view_cos),
        "clipped": clipped,
        "quality": float(area * max(view_cos, 0.05) * completeness),
        "valid_contour_fraction": float(count / len(pixels)),
    }


def _weighted_median(values, weights):
    order = np.argsort(values)
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    index = int(np.searchsorted(cumulative, cumulative[-1] * 0.5))
    return float(values[order[min(index, len(values) - 1)]])


def _fuse_observations(observations):
    rectangles = np.asarray([item["rect"] for item in observations], dtype=np.float64)
    widths = rectangles[:, 1] - rectangles[:, 0]
    heights = rectangles[:, 3] - rectangles[:, 2]
    centers = np.stack(
        [(rectangles[:, 0] + rectangles[:, 1]) * 0.5,
         (rectangles[:, 2] + rectangles[:, 3]) * 0.5],
        axis=1,
    )
    median_center = np.median(centers, axis=0)
    median_size = np.maximum(np.median(np.stack([widths, heights], axis=1), axis=0), 1e-6)
    center_delta = np.linalg.norm(centers - median_center, axis=1) / max(median_size)
    size_delta = np.max(
        np.abs(np.stack([widths, heights], axis=1) - median_size) / median_size,
        axis=1,
    )
    inliers = (center_delta <= 0.5) & (size_delta <= 0.75)
    if np.count_nonzero(inliers) < min(2, len(observations)):
        inliers = np.ones(len(observations), dtype=bool)
    weights = np.asarray([
        max(item["view_cos"], 0.05) * (0.35 if item["clipped"] else 1.0)
        for item in observations
    ])
    rect = [
        _weighted_median(rectangles[inliers, axis], weights[inliers])
        for axis in range(4)
    ]
    return rect, [item["frame_id"] for item, keep in zip(observations, inliers) if keep]


def _rect_metrics(first, second):
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    intersection = max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[2], b[2])
    )
    area_a = max(0.0, a[1] - a[0]) * max(0.0, a[3] - a[2])
    area_b = max(0.0, b[1] - b[0]) * max(0.0, b[3] - b[2])
    union = area_a + area_b - intersection
    center_a = np.array([(a[0] + a[1]) * 0.5, (a[2] + a[3]) * 0.5])
    center_b = np.array([(b[0] + b[1]) * 0.5, (b[2] + b[3]) * 0.5])
    size_a = np.array([a[1] - a[0], a[3] - a[2]])
    size_b = np.array([b[1] - b[0], b[3] - b[2]])
    scale = max(float(np.mean(np.concatenate([size_a, size_b]))), 1e-6)
    return {
        "iou": float(intersection / union) if union > 0 else 0.0,
        "containment": float(intersection / min(area_a, area_b)) if min(area_a, area_b) > 0 else 0.0,
        "normalized_center_distance": float(np.linalg.norm(center_a - center_b) / scale),
        "relative_size_difference": float(
            np.max(np.abs(size_a - size_b) / np.maximum(np.maximum(size_a, size_b), 1e-6))
        ),
    }


def _should_merge(metrics, config):
    if metrics["iou"] >= config.dedup_iou_threshold:
        return True, "rectangle_iou"
    if (
        metrics["containment"] >= config.dedup_containment_threshold
        and metrics["normalized_center_distance"] <= config.dedup_center_threshold
        and metrics["relative_size_difference"] <= config.dedup_size_threshold
    ):
        return True, "containment_center_size"
    if (
        metrics["containment"] >= config.dedup_containment_threshold
        and metrics["normalized_center_distance"] <= 0.80
        and metrics["relative_size_difference"] <= 0.80
    ):
        return True, "containment_partial_track"
    if (
        metrics["normalized_center_distance"] <= 0.12
        and metrics["relative_size_difference"] <= 0.20
    ):
        return True, "center_size"
    return False, "distinct"


class _UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, first, second):
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root != second_root:
            self.parent[second_root] = first_root


def _merge_mask_tracks(tracks):
    merged = {}
    for track in tracks:
        for record in track:
            frame_id = int(record["frame_id"])
            mask = np.asarray(record["mask"]).astype(bool)
            if frame_id not in merged:
                merged[frame_id] = mask.copy()
            else:
                merged[frame_id] |= mask
    return [
        {"frame_id": frame_id, "mask": merged[frame_id]}
        for frame_id in sorted(merged)
    ]


def _opening_record(wall, rect, structure_id):
    transform = structure_world_transform(wall, rect)
    other_axis = 1 - wall["axis"]
    corners = []
    for u in rect[:2]:
        for z in rect[2:]:
            point = wall["origin"] + wall["tangent"] * u + np.array([0.0, 0.0, z])
            corners.append(point)
    corners = np.asarray(corners)
    return {
        "structure_id": structure_id,
        "wall_id": wall["wall_id"],
        "rect": [float(value) for value in rect],
        "horizontal_bounds": [
            float(corners[:, other_axis].min()), float(corners[:, other_axis].max())
        ],
        "vertical_bounds": [float(rect[2]), float(rect[3])],
        "transform": transform.tolist(),
    }


def structure_world_transform(wall, rect):
    """Map normalized canonical X/Y/Z geometry to a closed wall opening."""
    rotation = np.stack([wall["tangent"], wall["local_y"], np.array([0.0, 0.0, 1.0])], axis=1)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    center_u = (rect[0] + rect[1]) * 0.5
    matrix[:3, 3] = (
        wall["origin"] + wall["tangent"] * center_u + np.array([0.0, 0.0, rect[2]])
    )
    return matrix


def public_structure_record(instance):
    return {
        key: value for key, value in instance.items()
        if key not in {"mask_track", "wall_spec", "original_mesh", "T", "parts"}
    }


def localize_room_structures(raw_tracks, intrinsics, extrinsics, room_bounds,
                             wall_height, config=None, segmentation_errors=None,
                             exclusion_tracks=None, exclusion_overlap_threshold=0.5,
                             wall_segments=None):
    """Project, fuse and deduplicate closed door/window tracks on known walls."""
    config = config or RoomStructureConfig()
    wall_specs = build_wall_specs(room_bounds, wall_height, wall_segments)
    wall_order = tuple(wall_specs)
    exclusions_by_frame = {}
    for object_category, object_instances in (exclusion_tracks or {}).items():
        for object_index, track in enumerate(object_instances):
            for record in track:
                frame_id = int(record["frame_id"])
                exclusions_by_frame.setdefault(frame_id, []).append(
                    (f"{object_category}:{object_index}", np.asarray(record["mask"]).astype(bool))
                )
    track_summaries = []
    rejected = []
    known_object_exclusions = []
    dedup_pairs = []
    merged_groups = []
    raw_counts = {}
    for category in STRUCTURE_CATEGORIES:
        category_tracks = (raw_tracks or {}).get(category) or []
        raw_counts[category] = len(category_tracks)
        for track_index, track in enumerate(category_tracks):
            track_id = f"{category}_track{track_index}"
            observations = []
            for record in track:
                frame_id = int(record["frame_id"])
                if frame_id < 0 or frame_id >= len(intrinsics):
                    continue
                mask = np.asarray(record["mask"]).astype(bool)
                mask_area = int(np.count_nonzero(mask))
                excluded = False
                if mask_area:
                    for object_id, object_mask in exclusions_by_frame.get(frame_id, []):
                        if object_mask.shape != mask.shape:
                            continue
                        overlap = np.count_nonzero(mask & object_mask) / mask_area
                        if overlap >= exclusion_overlap_threshold:
                            known_object_exclusions.append({
                                "track_id": track_id,
                                "frame_id": frame_id,
                                "object_id": object_id,
                                "structure_mask_overlap": float(overlap),
                            })
                            excluded = True
                            break
                if excluded:
                    continue
                observation = _observe_mask(
                    mask, frame_id, intrinsics[frame_id], extrinsics[frame_id],
                    wall_specs, config,
                )
                if observation is not None:
                    observation["track_id"] = track_id
                    observations.append(observation)
            if not observations:
                rejected.append({"track_id": track_id, "reason": "no_valid_wall_projection"})
                continue
            wall_counts = {
                wall_id: sum(item["wall_id"] == wall_id for item in observations)
                for wall_id in wall_order
            }
            wall_id = max(wall_order, key=lambda key: wall_counts[key])
            observations = [item for item in observations if item["wall_id"] == wall_id]
            if len(observations) < config.min_track_observations:
                rejected.append({
                    "track_id": track_id,
                    "reason": "insufficient_consistent_observations",
                    "valid_observations": len(observations),
                })
                continue
            rect, inlier_frames = _fuse_observations(observations)
            wall = wall_specs[wall_id]
            rect_width = rect[1] - rect[0]
            rect_height = rect[3] - rect[2]
            aspect_ratio = max(rect_width / max(rect_height, 1e-6), rect_height / max(rect_width, 1e-6))
            if aspect_ratio > config.max_aspect_ratio:
                rejected.append({
                    "track_id": track_id,
                    "reason": "extreme_aspect_ratio_likely_trim_or_fragment",
                    "aspect_ratio": float(aspect_ratio),
                })
                continue
            wall_area = float(np.diff(wall["u_bounds"])[0] * np.diff(wall["z_bounds"])[0])
            opening_area = (rect[1] - rect[0]) * (rect[3] - rect[2])
            if opening_area / max(wall_area, 1e-9) > config.max_opening_area_fraction:
                rejected.append({
                    "track_id": track_id,
                    "reason": "opening_covers_nearly_entire_wall",
                    "opening_area_fraction": float(opening_area / max(wall_area, 1e-9)),
                })
                continue
            track_summaries.append({
                "track_id": track_id,
                "category": category,
                "wall_id": wall_id,
                "rect": rect,
                "observations": observations,
                "inlier_frames": inlier_frames,
                "mask_support": int(sum(item["mask_area"] for item in observations)),
                "quality": float(max(item["quality"] for item in observations)),
                "raw_track": track,
            })

    candidates = []
    for category in STRUCTURE_CATEGORIES:
        summaries = [item for item in track_summaries if item["category"] == category]
        union_find = _UnionFind(len(summaries))
        for first in range(len(summaries)):
            for second in range(first + 1, len(summaries)):
                a = summaries[first]
                b = summaries[second]
                pair = {
                    "category": category,
                    "track_a": a["track_id"],
                    "track_b": b["track_id"],
                    "same_wall": a["wall_id"] == b["wall_id"],
                    "merge": False,
                }
                if pair["same_wall"]:
                    metrics = _rect_metrics(a["rect"], b["rect"])
                    merge, reason = _should_merge(metrics, config)
                    pair.update(metrics)
                    pair["merge"] = merge
                    pair["reason"] = reason
                    if merge:
                        union_find.union(first, second)
                else:
                    pair["reason"] = "different_wall"
                dedup_pairs.append(pair)
        groups = {}
        for index in range(len(summaries)):
            groups.setdefault(union_find.find(index), []).append(summaries[index])
        for group in groups.values():
            observations = [item for summary in group for item in summary["observations"]]
            rect, inlier_frames = _fuse_observations(observations)
            wall_id = group[0]["wall_id"]
            mask_track = _merge_mask_tracks([summary["raw_track"] for summary in group])
            inlier_set = set(inlier_frames)
            reference_observations = [
                item for item in observations if item["frame_id"] in inlier_set
            ] or observations
            best = max(reference_observations, key=lambda item: item["quality"])
            candidates.append({
                "category": category,
                "wall_id": wall_id,
                "wall_spec": wall_specs[wall_id],
                "rect": rect,
                "observations": observations,
                "inlier_frames": inlier_frames,
                "source_track_ids": [summary["track_id"] for summary in group],
                "mask_support": int(sum(summary["mask_support"] for summary in group)),
                "quality": float(max(summary["quality"] for summary in group)),
                "best_frame_id": int(best["frame_id"]),
                "mask_track": mask_track,
                "status": "localized",
            })
            if len(group) > 1:
                merged_groups.append({
                    "category": category,
                    "source_track_ids": [summary["track_id"] for summary in group],
                    "rect": rect,
                })

    conflicts = []
    conflicted = set()
    for first in range(len(candidates)):
        if first in conflicted:
            continue
        for second in range(first + 1, len(candidates)):
            if second in conflicted:
                continue
            a = candidates[first]
            b = candidates[second]
            if a["wall_id"] != b["wall_id"]:
                continue
            metrics = _rect_metrics(a["rect"], b["rect"])
            if (
                metrics["iou"] < config.conflict_iou_threshold
                and metrics["containment"] < 0.80
            ):
                continue
            score_a = (len(a["observations"]), a["mask_support"], -first)
            score_b = (len(b["observations"]), b["mask_support"], -second)
            loser = second if score_a >= score_b else first
            conflicted.add(loser)
            conflicts.append({
                "candidate_a": a["source_track_ids"],
                "candidate_b": b["source_track_ids"],
                "rejected": candidates[loser]["source_track_ids"],
                **metrics,
            })
            if loser == first:
                break

    accepted = [item for index, item in enumerate(candidates) if index not in conflicted]
    accepted.sort(key=lambda item: (
        STRUCTURE_CATEGORIES.index(item["category"]),
        wall_order.index(item["wall_id"]),
        (item["rect"][0] + item["rect"][1]) * 0.5,
    ))
    counters = {category: 0 for category in STRUCTURE_CATEGORIES}
    instances = []
    for candidate in accepted:
        category = candidate["category"]
        index = counters[category]
        counters[category] += 1
        structure_id = f"{category}:{index}"
        candidate["structure_id"] = structure_id
        candidate["index"] = index
        candidate["opening"] = _opening_record(candidate["wall_spec"], candidate["rect"], structure_id)
        rect = candidate["rect"]
        width = rect[1] - rect[0]
        height = rect[3] - rect[2]
        warnings = []
        if max(width / max(height, 1e-6), height / max(width, 1e-6)) > 8.0:
            warnings.append("extreme_width_height_aspect_ratio")
        if category == "door":
            if rect[2] > 0.15 * wall_height:
                warnings.append("door_bottom_unusually_far_above_floor")
            if height < 0.35 * wall_height:
                warnings.append("door_unusually_short_relative_to_wall")
        elif height < 0.08 * wall_height:
            warnings.append("window_unusually_short_relative_to_wall")
        candidate["warnings"] = warnings
        candidate["room_bounds"] = [np.asarray(value).tolist() for value in room_bounds]
        instances.append(candidate)

    report = {
        "enabled": True,
        "coordinate_system": "internal_z_up_wall_local_u_z_front_minus_y_inward",
        "wall_height": float(wall_height),
        "room_bounds": [np.asarray(value).tolist() for value in room_bounds],
        "config": asdict(config),
        "raw_track_counts": raw_counts,
        "segmentation_errors": segmentation_errors or {},
        "rejected_tracks": rejected,
        "known_object_exclusions": known_object_exclusions,
        "instances": [public_structure_record(item) for item in instances],
        "warnings": [
            f"{category}: no accepted structure instances"
            for category in STRUCTURE_CATEGORIES if counters[category] == 0
        ],
    }
    if wall_segments is not None:
        report["wall_segments"] = wall_segments
    dedup_report = {
        "method": "same_category_wall_rectangle_union_find",
        "raw_track_counts": raw_counts,
        "localized_track_counts": {
            category: sum(item["category"] == category for item in track_summaries)
            for category in STRUCTURE_CATEGORIES
        },
        "instances_after": dict(counters),
        "pairs": dedup_pairs,
        "merged_groups": merged_groups,
        "conflicts": conflicts,
        "source_to_structure": {
            source: item["structure_id"]
            for item in instances for source in item["source_track_ids"]
        },
    }
    return instances, report, dedup_report


def save_room_structure_reports(output_dir, report, dedup_report):
    import json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "room_structures.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    (output_dir / "structure_dedup_report.json").write_text(
        json.dumps(dedup_report, indent=2, ensure_ascii=False)
    )


def render_room_structures_preview(report, output_path, panel_size=(640, 400)):
    """Draw the accepted wall elevations in their local u/z frames."""
    width, height = panel_size
    bounds = np.asarray(report["room_bounds"], dtype=np.float64)
    wall_height = float(report["wall_height"])
    specs = build_wall_specs(bounds, wall_height, report.get("wall_segments"))
    canvas = Image.new("RGB", (width * 2, height * ((len(specs) + 1) // 2)), "white")
    draw = ImageDraw.Draw(canvas)
    instances = report.get("instances") or []
    for wall_index, wall_id in enumerate(specs):
        offset_x = (wall_index % 2) * width
        offset_y = (wall_index // 2) * height
        spec = specs[wall_id]
        u0, u1 = spec["u_bounds"]
        span = max(u1 - u0, 1e-6)
        scale = min((width - 80) / span, (height - 90) / max(wall_height, 1e-6))

        def pixel(u, z):
            return (
                offset_x + 40 + (u - u0) * scale,
                offset_y + height - 35 - z * scale,
            )

        draw.text((offset_x + 15, offset_y + 12), wall_id, fill="black")
        outline = [pixel(u0, 0), pixel(u1, 0), pixel(u1, wall_height), pixel(u0, wall_height), pixel(u0, 0)]
        draw.line(outline, fill=(70, 70, 70), width=2)
        for instance in instances:
            if instance["wall_id"] != wall_id:
                continue
            rect = instance["rect"]
            corners = [pixel(rect[0], rect[2]), pixel(rect[1], rect[3])]
            box = [
                min(corners[0][0], corners[1][0]), min(corners[0][1], corners[1][1]),
                max(corners[0][0], corners[1][0]), max(corners[0][1], corners[1][1]),
            ]
            color = (38, 130, 190) if instance["category"] == "window" else (180, 95, 35)
            draw.rectangle(box, outline=color, width=3)
            draw.text((box[0] + 3, box[1] - 16), instance["structure_id"], fill=color)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
