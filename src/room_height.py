"""Independent room-height estimation from SAM ceiling masks."""

from dataclasses import asdict, dataclass

import numpy as np

from src.room_structure import _subsample, _weighted_mad, _weighted_median


@dataclass(frozen=True)
class RoomHeightConfig:
    min_mask_points: int = 500
    max_fit_points: int = 10000
    horizontal_tolerance_deg: float = 12.0
    residual_to_room_diagonal: float = 0.015
    min_inlier_fraction: float = 0.60
    min_span_to_room_extent: float = 0.15
    min_observations: int = 2
    max_height_mad_fraction: float = 0.08
    min_height_to_room_diagonal: float = 0.08
    max_height_to_room_diagonal: float = 1.5


def _horizontal_observation(points, room_bounds, config):
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < config.min_mask_points:
        return None, "insufficient_finite_points"
    points = _subsample(points, config.max_fit_points)
    lo, hi = [np.asarray(value, dtype=np.float64) for value in room_bounds]
    extent = hi - lo
    diagonal = float(np.linalg.norm(extent))
    threshold = max(diagonal * config.residual_to_room_diagonal, 1e-5)

    def fit(values):
        center = values.mean(axis=0)
        covariance = (values - center).T @ (values - center)
        _, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        if normal[2] < 0:
            normal = -normal
        return center, normal

    center, normal = fit(points)
    residuals = np.abs((points - center) @ normal)
    inliers = residuals <= threshold
    if np.count_nonzero(inliers) < max(
        config.min_mask_points, int(len(points) * config.min_inlier_fraction)
    ):
        return None, "no_consistent_horizontal_plane"
    center, normal = fit(points[inliers])
    if normal[2] < np.cos(np.radians(config.horizontal_tolerance_deg)):
        return None, "plane_not_horizontal"
    residuals = np.abs((points - center) @ normal)
    inliers = residuals <= threshold
    selected = points[inliers]
    if len(selected) < config.min_mask_points:
        return None, "insufficient_plane_inliers"
    spans = np.percentile(selected[:, :2], 98, axis=0) - np.percentile(
        selected[:, :2], 2, axis=0
    )
    if float(spans.max()) < float(extent.min()) * config.min_span_to_room_extent:
        return None, "insufficient_horizontal_span"
    center_xy = np.median(selected[:, :2], axis=0)
    if np.any(center_xy < lo - 0.1 * extent) or np.any(center_xy > hi + 0.1 * extent):
        return None, "ceiling_center_outside_room"
    residual = float(np.median(np.abs((selected - center) @ normal)))
    height = float(np.median(selected[:, 2]))
    return {
        "height": height,
        "normal": normal.tolist(),
        "residual": residual,
        "point_count": int(len(points)),
        "inlier_count": int(len(selected)),
        "inlier_fraction": float(len(selected) / len(points)),
        "span": spans.tolist(),
        "weight": float(min(len(selected), 20000) / (residual + threshold)),
    }, None


def estimate_room_height(world_points, ceiling_masks, camera_centers, room_bounds,
                         default_height=2.8, config=None):
    """Return a ceiling-derived height or the explicit default, with an audit report."""
    config = config or RoomHeightConfig()
    if not np.isfinite(default_height) or default_height <= 0:
        raise ValueError("Default room height must be positive and finite")
    lo, hi = [np.asarray(value, dtype=np.float64) for value in room_bounds]
    extent = hi - lo
    diagonal = float(np.linalg.norm(extent))
    candidates = []
    rejected = []
    for mask_index, record in enumerate(ceiling_masks or []):
        frame_id = int(record["frame_id"])
        if frame_id < 0 or frame_id >= len(world_points):
            continue
        mask = np.asarray(record["mask"]).astype(bool)
        if mask.shape != world_points[frame_id].shape[:2]:
            rejected.append({"frame_id": frame_id, "reason": "mask_shape_mismatch"})
            continue
        candidate, reason = _horizontal_observation(
            world_points[frame_id][mask], room_bounds, config
        )
        if candidate is None:
            rejected.append({"frame_id": frame_id, "reason": reason})
            continue
        candidate.update({"frame_id": frame_id, "mask_index": mask_index})
        candidates.append(candidate)

    cameras = np.asarray(camera_centers, dtype=np.float64)
    camera_limit = float(np.percentile(cameras[:, 2], 90)) if len(cameras) else 0.0
    clearance = max(0.01 * diagonal, 0.02 * max(camera_limit, 0.0))
    compatible = []
    for candidate in candidates:
        height = candidate["height"]
        reason = None
        if height <= camera_limit + clearance:
            reason = "ceiling_not_above_cameras"
        elif not _height_ratio_ok(height, diagonal, config):
            reason = "implausible_height_to_room_diagonal"
        if reason:
            rejected.append({"frame_id": candidate["frame_id"], "reason": reason})
        else:
            compatible.append(candidate)

    fallback_reason = None
    if len(compatible) < config.min_observations:
        fallback_reason = "insufficient_consistent_ceiling_observations"
        height = float(default_height)
        source = "default"
    else:
        heights = np.asarray([item["height"] for item in compatible])
        weights = np.asarray([item["weight"] for item in compatible])
        height = _weighted_median(heights, weights)
        mad = _weighted_mad(heights, weights, height)
        spread = float(np.percentile(heights, 90) - np.percentile(heights, 10))
        disagreement = max(mad, spread)
        if disagreement > max(abs(height) * config.max_height_mad_fraction, 1e-6):
            fallback_reason = "inconsistent_multiview_ceiling_heights"
            height = float(default_height)
            source = "default"
        else:
            source = "ceiling_multi_view"
    report = {
        "coordinate_system": "internal_z_up_floor_zero",
        "height": float(height),
        "source": source,
        "default_height": float(default_height),
        "fallback_reason": fallback_reason,
        "absolute_scale_status": "reconstruction_units_not_independently_metric_calibrated",
        "config": asdict(config),
        "ceiling_mask_count": len(ceiling_masks or []),
        "valid_observations": compatible,
        "accepted_observations": compatible if source == "ceiling_multi_view" else [],
        "rejected_observations": rejected,
        "camera_z_p90": camera_limit,
        "room_diagonal": diagonal,
    }
    return float(height), report


def _height_ratio_ok(height, diagonal, config):
    ratio = float(height) / max(float(diagonal), 1e-9)
    return config.min_height_to_room_diagonal <= ratio <= config.max_height_to_room_diagonal
