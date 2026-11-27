"""AABB room-bounds estimation from SAM wall masks.

The pipeline assumes the room is an axis-aligned rectangle in the room-aligned
Z-up frame, so the four wall *inner* faces are simply::

    x = x_min, x = x_max, y = y_min, y = y_max

Historically these bounds came from ``compute_floor_footprint`` (near-floor
points plus the bounds of every object mesh plus a margin).  This module instead
fits the walls that SAM3 already segmented and turns them into the same four
scalars; the floor-footprint result is kept as a per-side fallback and sanity
prior.

The estimation has four stages, matching the staged design:

1. fit one vertical plane per wall mask (2D PCA in XY, residual/vertical-extent/
   span filters, inward normal from the room interior reference, side label);
2. aggregate observations per side with a weighted median and weighted MAD, and
   fall back to the floor-footprint bound when a side is unsupported/unstable;
3. refine the accepted side positions point-wise (assign sampled wall points to
   the nearest accepted side plane, re-estimate with a weighted median, repeat);
4. validate the rectangle (floor points must stay inside, minimum extent, finite
   bounds, limited deviation from the fallback prior) and fall back per side.

Only wall masks produced earlier by ``segment_wall_and_floor`` are used, so
there is no extra model cost.  The raw ``sam3d_results.pkl`` and all instance
data are untouched; downstream floor/wall generation and Stage 5 snapping keep
consuming one frozen ``(lo, hi)`` pair.
"""

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


SIDE_KEYS = ("x_min", "x_max", "y_min", "y_max")
SIDE_AXIS = {"x_min": 0, "x_max": 0, "y_min": 1, "y_max": 1}
SIDE_SIGN = {"x_min": 1.0, "x_max": -1.0, "y_min": 1.0, "y_max": -1.0}


@dataclass(frozen=True)
class RoomBoundsConfig:
    """Thresholds for the SAM-wall AABB estimation."""

    max_fit_points: int = 5000
    max_em_points_per_mask: int = 1200
    min_mask_points: int = 500
    verticality_tolerance_deg: float = 10.0
    max_plane_residual: float = 0.05
    min_vertical_extent: float = 0.4
    min_span: float = 0.30
    min_z: float = 0.10
    # Per-side aggregation.
    min_candidates_per_side: int = 1
    min_points_per_side: int = 5000
    max_position_mad: float = 0.08
    max_prior_deviation: float = 0.5
    floor_containment_tolerance: float = 0.10
    # Point-wise refinement.
    em_assign_tolerance: float = 0.15
    em_iterations: int = 3
    em_min_points_per_side: int = 500
    # Rectangle sanity.
    min_room_extent: float = 0.5
    # Clearance in current scene units for unsupported floor-fallback sides.
    camera_clearance: float = 0.01


def camera_centers_from_extrinsics(extrinsics) -> np.ndarray:
    """Camera centers in world coordinates from OpenCV world-to-camera matrices."""
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    return -np.einsum("nij,nj->ni", np.transpose(rotation, (0, 2, 1)), translation)


def constrain_fallback_room_bounds(lo, hi, side_sources, camera_centers, clearance=0.01):
    """Move only unsupported fallback sides outward enough to contain the cameras."""
    lo = np.asarray(lo, dtype=np.float64).copy()
    hi = np.asarray(hi, dtype=np.float64).copy()
    if lo.shape != (2,) or hi.shape != (2,) or not np.isfinite([*lo, *hi]).all():
        raise ValueError("Room bounds must be finite 2D points")
    if np.any(hi <= lo):
        raise ValueError("Room bounds must have a positive extent")
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("Camera clearance must be finite and nonnegative")
    centers = np.asarray(camera_centers, dtype=np.float64)
    if centers.size == 0:
        centers = np.empty((0, 3), dtype=np.float64)
    centers = centers.reshape((-1, centers.shape[-1]))
    centers = centers[np.isfinite(centers).all(axis=1)]
    report = {
        "clearance": float(clearance),
        "fallback_sides": [key for key in SIDE_KEYS if (
            side_sources.get(key, {}).get("source") if isinstance(side_sources.get(key), dict)
            else side_sources.get(key)
        ) == "floor_fallback"],
        "adjustments": [],
        "observed_wall_violations": [],
    }
    if len(centers) == 0:
        report["camera_xy_bounds"] = None
        return lo, hi, report
    camera_xy = centers[:, :2]
    camera_lo = camera_xy.min(axis=0)
    camera_hi = camera_xy.max(axis=0)
    report["camera_xy_bounds"] = {"lo": camera_lo.tolist(), "hi": camera_hi.tolist()}
    for side in SIDE_KEYS:
        axis = SIDE_AXIS[side]
        is_min = side.endswith("min")
        source = side_sources.get(side, {})
        source = source.get("source") if isinstance(source, dict) else source
        old_position = float(lo[axis] if is_min else hi[axis])
        camera_extreme = float(camera_lo[axis] if is_min else camera_hi[axis])
        required = camera_extreme - clearance if is_min else camera_extreme + clearance
        outside = camera_extreme < old_position + clearance if is_min else camera_extreme > old_position - clearance
        if source == "floor_fallback":
            position = min(old_position, required) if is_min else max(old_position, required)
            if position != old_position:
                if is_min:
                    lo[axis] = position
                else:
                    hi[axis] = position
                report["adjustments"].append({
                    "side": side,
                    "axis": axis,
                    "previous_position": old_position,
                    "position": float(position),
                    "camera_extreme": camera_extreme,
                })
        elif outside:
            report["observed_wall_violations"].append({
                "side": side, "position": old_position,
                "camera_extreme": camera_extreme,
            })
    return lo, hi, report


def _weighted_median(values, weights) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(values) == 0:
        raise ValueError("weighted median requires at least one value")
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    half = 0.5 * cumulative[-1]
    return float(sorted_values[int(np.searchsorted(cumulative, half))])


def _weighted_mad(values, weights, center) -> float:
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        return 0.0
    return _weighted_median(np.abs(values - center), weights)


def _subsample(points: np.ndarray, limit: int) -> np.ndarray:
    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, limit).astype(np.int64)
    return points[indices]


def _fit_wall_observation(points: np.ndarray, interior_xy: np.ndarray,
                          config: RoomBoundsConfig) -> Optional[Dict]:
    """Fit one vertical wall plane from a single mask's world points."""
    points = np.asarray(points, dtype=np.float64)
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] >= config.min_z)
    points = points[valid]
    full_count = int(len(points))
    if full_count < config.min_mask_points:
        return None
    working = _subsample(points, config.max_fit_points)

    # Reject non-vertical planes before the XY line fit.
    centered_3d = working[:, :3] - working[:, :3].mean(axis=0)
    covariance_3d = centered_3d.T @ centered_3d
    try:
        _, eigenvectors_3d = np.linalg.eigh(covariance_3d)
    except np.linalg.LinAlgError:
        return None
    normal_3d = eigenvectors_3d[:, 0]
    if abs(float(normal_3d[2])) > np.sin(np.radians(config.verticality_tolerance_deg)):
        return None

    xy = working[:, :2]
    centroid_xy = xy.mean(axis=0)
    centered_xy = xy - centroid_xy
    covariance_2d = centered_xy.T @ centered_xy
    try:
        _, eigenvectors_2d = np.linalg.eigh(covariance_2d)
    except np.linalg.LinAlgError:
        return None
    normal_xy = eigenvectors_2d[:, 0]
    norm = float(np.linalg.norm(normal_xy))
    if norm < 1e-9:
        return None
    normal_xy = normal_xy / norm
    tangent_xy = np.array([-normal_xy[1], normal_xy[0]], dtype=np.float64)

    residual = float(np.median(np.abs(centered_xy @ normal_xy)))
    if residual > config.max_plane_residual:
        return None
    projections = centered_xy @ tangent_xy
    span = float(np.percentile(projections, 98) - np.percentile(projections, 2))
    if span < config.min_span:
        return None
    z_extent = float(np.percentile(working[:, 2], 98) - np.percentile(working[:, 2], 2))
    if z_extent < config.min_vertical_extent:
        return None

    # Orient the normal toward the room interior, then label the side.
    if np.dot(normal_xy, np.asarray(interior_xy, dtype=np.float64) - centroid_xy) < 0:
        normal_xy = -normal_xy
    axis = 0 if abs(normal_xy[0]) >= abs(normal_xy[1]) else 1
    if max(abs(normal_xy[0]), abs(normal_xy[1])) < np.cos(
        np.radians(config.verticality_tolerance_deg)
    ):
        return None
    side = "min" if normal_xy[axis] > 0 else "max"
    side_key = f"{'x' if axis == 0 else 'y'}_{side}"

    position = float(np.median(points[:, axis]))
    weight = min(full_count, 20000) / (max(residual, 0.002) + 0.01)
    em_points = _subsample(points, config.max_em_points_per_mask)
    return {
        "side": side_key,
        "axis": int(axis),
        "position": position,
        "normal_xy": normal_xy,
        "residual": residual,
        "point_count": full_count,
        "weight": float(weight),
        "span": span,
        "z_extent": z_extent,
        "centroid": working.mean(axis=0),
        "em_points": em_points,
    }


def fit_wall_candidates(world_points, wall_masks, interior_xy=None,
                        camera_centers=None, config=None) -> List[Dict]:
    """Fit one vertical-plane observation per wall mask."""
    config = config or RoomBoundsConfig()
    if interior_xy is None:
        if camera_centers is not None and len(camera_centers) > 0:
            interior_xy = np.asarray(camera_centers, dtype=np.float64)[:, :2].mean(axis=0)
        else:
            interior_xy = np.zeros(2, dtype=np.float64)
    observations = []
    for mask_index, record in enumerate(wall_masks):
        frame_id = int(record["frame_id"])
        mask = np.asarray(record["mask"]).astype(bool)
        if frame_id < 0 or frame_id >= len(world_points):
            continue
        points = world_points[frame_id][mask]
        observation = _fit_wall_observation(points, interior_xy, config)
        if observation is None:
            continue
        observation = dict(observation)
        observation["observation_id"] = mask_index
        observation["frame_id"] = frame_id
        observations.append(observation)
    return observations


def _floor_xy_extent(floor_points) -> Optional[np.ndarray]:
    if floor_points is None:
        return None
    points = np.asarray(floor_points, dtype=np.float64)
    if len(points) < 3:
        return None
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) < 3:
        return None
    lo = np.percentile(points[:, :2], 2, axis=0)
    hi = np.percentile(points[:, :2], 98, axis=0)
    return np.stack([lo, hi])


def _side_contains_wall(side_key: str, position: float, floor_extent, tolerance: float) -> bool:
    """Wall inner face must not cut significantly into the floor point extent."""
    if floor_extent is None:
        return True
    axis = SIDE_AXIS[side_key]
    if side_key.endswith("min"):
        return position <= float(floor_extent[0, axis]) + tolerance
    return position >= float(floor_extent[1, axis]) - tolerance


def _side_prior_deviation(side_key: str, position: float, fallback_lo, fallback_hi) -> float:
    axis = SIDE_AXIS[side_key]
    fallback = float(fallback_lo[axis] if side_key.endswith("min") else fallback_hi[axis])
    return abs(position - fallback)


def _aggregate_side(side_key: str, observations: List[Dict], fallback_lo, fallback_hi,
                    floor_extent, config: RoomBoundsConfig) -> Dict:
    axis = SIDE_AXIS[side_key]
    fallback_position = float(fallback_lo[axis] if side_key.endswith("min") else fallback_hi[axis])
    if not observations:
        return {
            "position": fallback_position,
            "source": "floor_fallback",
            "candidate_count": 0,
            "point_count": 0,
            "weighted_mad": None,
            "prior_deviation": 0.0,
            "warnings": ["no SAM wall observation for this side"],
            "_accepted": False,
        }
    positions = np.array([observation["position"] for observation in observations])
    weights = np.array([observation["weight"] for observation in observations])
    position = _weighted_median(positions, weights)
    mad = _weighted_mad(positions, weights, position)
    point_count = int(sum(observation["point_count"] for observation in observations))
    prior_deviation = _side_prior_deviation(side_key, position, fallback_lo, fallback_hi)
    warnings = []
    accepted = True
    if len(observations) < config.min_candidates_per_side:
        accepted = False
        warnings.append(f"only {len(observations)} candidate(s) for this side")
    if point_count < config.min_points_per_side:
        accepted = False
        warnings.append(f"only {point_count} wall points for this side")
    if mad > config.max_position_mad:
        accepted = False
        warnings.append(f"position MAD {mad:.3f} m exceeds {config.max_position_mad}")
    if prior_deviation > config.max_prior_deviation:
        accepted = False
        warnings.append(
            f"position deviates {prior_deviation:.3f} m from the floor-footprint prior"
        )
    if not _side_contains_wall(side_key, position, floor_extent,
                               config.floor_containment_tolerance):
        accepted = False
        warnings.append("candidate wall cut into the floor point extent")
    if not accepted:
        position = fallback_position
    return {
        "position": float(position),
        "source": "sam_wall" if accepted else "floor_fallback",
        "candidate_count": len(observations),
        "point_count": point_count,
        "weighted_mad": round(float(mad), 6),
        "prior_deviation": round(float(prior_deviation), 6),
        "warnings": warnings,
        "_accepted": bool(accepted),
    }


def _refine_sides(sides: Dict[str, Dict], observations: List[Dict],
                  fallback_lo, fallback_hi, floor_extent,
                  config: RoomBoundsConfig) -> Dict[str, Dict]:
    """Point-wise EM refinement of accepted side positions."""
    accepted = {key for key, info in sides.items() if info["_accepted"]}
    if len(accepted) < 2:
        return sides
    point_sets = []
    weight_sets = []
    for observation in observations:
        if observation["side"] not in accepted:
            continue
        points = np.asarray(observation["em_points"], dtype=np.float64)
        if len(points) == 0:
            continue
        per_point_weight = observation["weight"] / max(1, len(points))
        point_sets.append(points)
        weight_sets.append(np.full(len(points), per_point_weight, dtype=np.float64))
    if not point_sets:
        return sides
    points = np.concatenate(point_sets, axis=0)
    weights = np.concatenate(weight_sets, axis=0)

    positions = {key: sides[key]["position"] for key in accepted}
    for _ in range(max(0, config.em_iterations)):
        best_distance = np.full(len(points), np.inf)
        best_side = np.full(len(points), "", dtype=object)
        for key in accepted:
            axis = SIDE_AXIS[key]
            distance = np.abs(points[:, axis] - positions[key])
            closer = distance < best_distance
            best_distance[closer] = distance[closer]
            best_side[closer] = key
        assigned = best_distance <= config.em_assign_tolerance
        if not np.any(assigned):
            break
        updated = {}
        for key in accepted:
            selection = assigned & (best_side == key)
            if int(np.count_nonzero(selection)) < config.em_min_points_per_side:
                continue
            updated[key] = _weighted_median(points[selection, SIDE_AXIS[key]],
                                             weights[selection])
        if not updated:
            break
        positions.update(updated)

    for key in accepted:
        position = positions[key]
        if not _side_contains_wall(key, position, floor_extent,
                                   config.floor_containment_tolerance):
            sides[key]["warnings"].append("refined wall cut into the floor point extent")
            continue
        if _side_prior_deviation(key, position, fallback_lo, fallback_hi) > config.max_prior_deviation:
            sides[key]["warnings"].append("refined wall deviated too far from the fallback prior")
            continue
        sides[key]["position"] = float(position)
        sides[key]["source"] = "sam_wall"
    return sides


def estimate_room_bounds(world_points, wall_masks, floor_points, fallback_bounds,
                         camera_centers=None, config=None):
    """Estimate the four AABB wall inner planes from SAM wall masks.

    Args:
        world_points: room-aligned ``(S, H, W, 3)`` VGGT depth-derived points.
        wall_masks: list of ``{"frame_id", "mask"}`` from ``segment_wall_and_floor``.
        floor_points: room-aligned floor-mask points (used for containment checks).
        fallback_bounds: ``(lo, hi)`` floor-footprint result used as prior/fallback.
        camera_centers: optional ``(S, 3)`` camera centers; used as interior ref
            when floor points are unavailable.
        config: optional :class:`RoomBoundsConfig`.

    Returns:
        ``(lo, hi, report, debug)`` where ``lo``/``hi`` are the final 2D bounds,
        ``report`` is JSON-serializable, and ``debug`` holds top-view arrays for
        the optional preview renderer.
    """
    config = config or RoomBoundsConfig()
    fallback_lo = np.asarray(fallback_bounds[0], dtype=np.float64).copy()
    fallback_hi = np.asarray(fallback_bounds[1], dtype=np.float64).copy()
    if fallback_lo.shape != (2,) or fallback_hi.shape != (2,):
        raise ValueError("fallback bounds must be two 2D points")
    if np.any(fallback_hi <= fallback_lo):
        raise ValueError("fallback bounds must have a positive extent")

    floor_extent = _floor_xy_extent(floor_points)
    interior_xy = None
    if floor_extent is not None:
        interior_xy = floor_extent.mean(axis=0)
    elif floor_points is not None and len(floor_points) > 0:
        interior_xy = np.asarray(floor_points, dtype=np.float64)[:, :2].mean(axis=0)
    elif camera_centers is not None and len(camera_centers) > 0:
        interior_xy = np.asarray(camera_centers, dtype=np.float64)[:, :2].mean(axis=0)

    observations = fit_wall_candidates(
        world_points, wall_masks, interior_xy=interior_xy,
        camera_centers=camera_centers, config=config,
    )
    by_side = {key: [] for key in SIDE_KEYS}
    for observation in observations:
        by_side[observation["side"]].append(observation)

    sides = {}
    for side_key in SIDE_KEYS:
        sides[side_key] = _aggregate_side(
            side_key, by_side[side_key], fallback_lo, fallback_hi,
            floor_extent, config,
        )
    sides = _refine_sides(sides, observations, fallback_lo, fallback_hi,
                          floor_extent, config)

    final_lo = np.array([sides["x_min"]["position"], sides["y_min"]["position"]],
                        dtype=np.float64)
    final_hi = np.array([sides["x_max"]["position"], sides["y_max"]["position"]],
                        dtype=np.float64)
    warnings = []
    for side_key in ("x_min", "x_max", "y_min", "y_max"):
        for warning in sides[side_key].get("warnings", []):
            warnings.append(f"{side_key}: {warning}")
    extents = final_hi - final_lo
    if not np.isfinite(final_lo).all() or not np.isfinite(final_hi).all():
        warnings.append("non-finite room bounds; reverted to floor-footprint bounds")
        final_lo, final_hi = fallback_lo.copy(), fallback_hi.copy()
    elif np.any(extents < config.min_room_extent):
        warnings.append(
            f"room extent {extents.tolist()} below minimum {config.min_room_extent}; "
            "reverted to floor-footprint bounds"
        )
        final_lo, final_hi = fallback_lo.copy(), fallback_hi.copy()
    final_lo, final_hi, camera_containment = constrain_fallback_room_bounds(
        final_lo, final_hi, sides, camera_centers, config.camera_clearance,
    )
    for adjustment in camera_containment["adjustments"]:
        sides[adjustment["side"]]["position"] = adjustment["position"]
        sides[adjustment["side"]]["camera_containment"] = adjustment
    for violation in camera_containment["observed_wall_violations"]:
        warnings.append(
            f"{violation['side']}: camera lies outside a SAM-supported wall; "
            "the observed wall was not moved"
        )

    report = {
        "mode": "hybrid",
        "config": asdict(config),
        "camera_containment": camera_containment,
        "fallback_bounds": {"lo": fallback_lo.tolist(), "hi": fallback_hi.tolist()},
        "floor_point_extent": (
            {"lo": floor_extent[0].tolist(), "hi": floor_extent[1].tolist()}
            if floor_extent is not None else None
        ),
        "final_bounds": {"lo": final_lo.tolist(), "hi": final_hi.tolist()},
        "sides": {
            key: {field: value for field, value in info.items() if not field.startswith("_")}
            for key, info in sides.items()
        },
        "n_observations": len(observations),
        "n_observations_by_side": {key: len(by_side[key]) for key in SIDE_KEYS},
        "n_accepted_sides": sum(
            1 for info in sides.values() if info.get("source") == "sam_wall"
        ),
        "warnings": warnings,
        "observations": [
            {
                "observation_id": observation["observation_id"],
                "frame_id": observation["frame_id"],
                "side": observation["side"],
                "position": round(float(observation["position"]), 6),
                "point_count": int(observation["point_count"]),
                "weight": round(float(observation["weight"]), 4),
                "residual": round(float(observation["residual"]), 6),
                "span": round(float(observation["span"]), 6),
                "z_extent": round(float(observation["z_extent"]), 6),
            }
            for observation in observations
        ],
    }
    debug = {
        "wall_points_by_side": {
            key: (
                np.concatenate(
                    [np.asarray(item["em_points"], dtype=np.float64)[:, :2]
                     for item in by_side[key]],
                    axis=0,
                )
                if by_side[key] else np.empty((0, 2), dtype=np.float64)
            )
            for key in SIDE_KEYS
        },
        "floor_points_xy": (
            np.asarray(floor_points, dtype=np.float64)[:, :2]
            if floor_points is not None and len(floor_points) else np.empty((0, 2))
        ),
        "final_lo": final_lo,
        "final_hi": final_hi,
        "fallback_lo": fallback_lo,
        "fallback_hi": fallback_hi,
        "observations": observations,
    }
    return final_lo, final_hi, report, debug


def format_room_bounds_summary(report: Dict) -> str:
    """Compact one-line summary for pipeline logging."""
    bounds = report.get("final_bounds") or {}
    if not bounds:
        return "unavailable"
    lo = bounds.get("lo", [float("nan"), float("nan")])
    hi = bounds.get("hi", [float("nan"), float("nan")])
    accepted = report.get("n_accepted_sides", 0)
    return (
        f"x[{lo[0]:.3f}, {hi[0]:.3f}] y[{lo[1]:.3f}, {hi[1]:.3f}] "
        f"({accepted}/4 sides from SAM walls, {report.get('n_observations', 0)} observations)"
    )


def render_room_bounds_preview(report: Dict, debug: Dict, output_path: str,
                               image_size: int = 900) -> None:
    """Render a top-down wall/floor point cloud with old and new rectangles."""
    from PIL import Image, ImageDraw

    final_lo = np.asarray(debug["final_lo"], dtype=np.float64)
    final_hi = np.asarray(debug["final_hi"], dtype=np.float64)
    fallback_lo = np.asarray(debug["fallback_lo"], dtype=np.float64)
    fallback_hi = np.asarray(debug["fallback_hi"], dtype=np.float64)
    wall_points = debug["wall_points_by_side"]
    floor_xy = debug["floor_points_xy"]

    points = [final_lo, final_hi, fallback_lo, fallback_hi]
    for side_points in wall_points.values():
        if len(side_points):
            points.append(side_points)
    if len(floor_xy):
        points.append(floor_xy)
    all_points = np.concatenate([
        np.asarray(item, dtype=np.float64).reshape(-1, 2) for item in points
    ], axis=0)
    lo = all_points.min(axis=0) - 0.2
    hi = all_points.max(axis=0) + 0.2
    extent = np.maximum(hi - lo, 1e-3)
    scale = (image_size - 60) / float(extent.max())
    offset = np.array([30.0, 30.0])

    def to_pixel(xy):
        xy = np.asarray(xy, dtype=np.float64)
        pixel = (xy - lo) * scale + offset
        # image y grows downward; flip so +y stays up
        return np.stack([pixel[..., 0], image_size - pixel[..., 1]], axis=-1)

    image = Image.new("RGB", (image_size, image_size), "white")
    draw = ImageDraw.Draw(image)
    palette = {
        "x_min": (214, 39, 40), "x_max": (255, 127, 14),
        "y_min": (31, 119, 180), "y_max": (44, 160, 44),
    }
    if len(floor_xy):
        sampled = _subsample(floor_xy, 3000)
        for pixel in to_pixel(sampled):
            draw.point((float(pixel[0]), float(pixel[1])), fill=(200, 200, 200))
    for key, side_points in wall_points.items():
        if not len(side_points):
            continue
        sampled = _subsample(side_points, 2500)
        color = palette[key]
        for pixel in to_pixel(sampled):
            draw.point((float(pixel[0]), float(pixel[1])), fill=color)

    def draw_rectangle(low, high, color, width, label):
        corners = np.array([
            [low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]
        ])
        pixels = to_pixel(corners)
        draw.line([tuple(p) for p in np.vstack([pixels, pixels[:1]])],
                  fill=color, width=width)
        draw.text((float(pixels[0][0]) + 3, float(pixels[0][1]) - 12), label, fill=color)

    draw_rectangle(fallback_lo, fallback_hi, (255, 140, 0), 3, "floor footprint (old)")
    draw_rectangle(final_lo, final_hi, (0, 90, 0), 4, "AABB walls (new)")
    for key in SIDE_KEYS:
        position = report["sides"][key]
        label = f"{key}: {position['position']:.3f} [{position['source']}]"
        draw.text((5, 5 + 14 * SIDE_KEYS.index(key)), label, fill=palette[key])
    image.save(output_path)
