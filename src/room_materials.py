"""Fit tileable room materials to rectified surface evidence and keep an auditable recipe."""

import cv2
import numpy as np

from src.room_surface_pattern import measure_seams


def observed_color(rgb, known):
    """Use a robust central palette from the observed pixels, in sRGB."""
    if np.count_nonzero(known) < 32:
        return None
    pixels = rgb[known].astype(np.float32)
    lab = cv2.cvtColor((pixels / 255.).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    # Restrict the estimate to the center of the lightness distribution.
    lo, hi = np.percentile(lab[:, 0], [20, 80])
    median = np.median(lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)], axis=0)
    return _lab_rgb(median.reshape(1, 1, 3))[0, 0].tolist()


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)


def _lab_rgb(lab):
    return np.rint(255 * cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)).clip(0, 255).astype(np.uint8)


def tint_texture(image, target, strength, low_frequency_strength=1.):
    lab = _lab(image)
    anchor = _lab(np.asarray(target).reshape(1, 1, 3))[0, 0]
    centered = lab - np.median(lab, axis=(0, 1))
    if low_frequency_strength < 1.:
        # Suppress broad mottling without blurring the original fine particles or tile seam.
        sigma = min(image.shape[:2]) * .055
        radius = max(1, int(np.ceil(3 * sigma)))
        padded = np.pad(centered, ((radius, radius), (radius, radius), (0, 0)), mode="wrap")
        low = cv2.GaussianBlur(padded, (0, 0), sigma)[radius:-radius, radius:-radius]
        centered = centered - (1. - low_frequency_strength) * (low - np.median(low, axis=(0, 1)))
    return _lab_rgb(anchor + strength * centered)


def _signature(lightness, mask, lags):
    """Multi-scale directional contrast, evaluated only across contiguous known pixels."""
    values = []
    for lag in lags:
        for img, valid in ((lightness, mask), (lightness.T, mask.T)):
            contiguous = cv2.erode(valid.astype(np.uint8), np.ones((1, lag + 1), np.uint8)) != 0
            safe = contiguous[:, lag // 2:lag // 2 + img.shape[1] - lag]
            diff = np.abs(img[:, lag:] - img[:, :-lag])[safe]
            values.append(float(np.percentile(diff, 75)) if len(diff) >= 32 else np.nan)
    return np.asarray(values)


def _pattern(tile):
    """Make a quarter-turn carpet square lattice from a continuous carpet donor."""
    # Mild per-tile contrast keeps the grid visible after recoloring.
    tile = cv2.resize(tile, (512, 512), interpolation=cv2.INTER_AREA)
    alternate = np.rot90(tile)
    a = np.clip(tile.astype(float) * .92, 0, 255).astype(np.uint8)
    b = np.clip(alternate.astype(float) * 1.05, 0, 255).astype(np.uint8)
    return np.concatenate((np.concatenate((a, b), axis=1), np.concatenate((b, a), axis=1)), axis=0)


def _checker_candidate(candidate):
    # Normal map rotates with each tile so the local tangent-space vector still points along the pile.
    normal = cv2.resize(candidate["normal"], (512, 512), interpolation=cv2.INTER_AREA)
    other = np.rot90(normal).copy()
    other[..., 0], other[..., 1] = other[..., 1].copy(), 255 - other[..., 0].copy()
    rough = cv2.resize(candidate["rough_map"], (512, 512), interpolation=cv2.INTER_AREA)
    return {
        **{k: v for k, v in candidate.items() if k != "ao"},
        "base_color": _pattern(candidate["base_color"]),
        "normal": np.concatenate((np.concatenate((normal, other), 1), np.concatenate((other, normal), 1))),
        "rough_map": np.block([[rough, np.rot90(rough)], [np.rot90(rough), rough]]),
        "nominal_m": [1., 1.], "has_source_dimensions": False, "pattern": "quarter_turn_carpet_tiles",
    }


def repeat_uv(xy, angle, size, offset=(0., 0.)):
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return (xy @ rotation) / size + offset


def _measured_uv(candidate, donor, observed, fallback_size):
    period = observed["spacing_m"]
    origin = observed["seam_offset_m"]
    angle = observed["angle_degrees"]
    if observed["kind"] == "square_grid":
        size = [period * 2] * 2  # the donor tile contains a 2 × 2 quarter-turn grid
        return angle, size, (-np.asarray(origin) / size).tolist()
    nominal = np.asarray(candidate["nominal_m"], dtype=float)
    measured = measure_seams(donor, np.ones(donor.shape, dtype=bool), nominal,
                             "repeat", angles=(0, 90))
    if measured["status"] != "measured":
        return None
    axis = int(measured["angle_degrees"] == 90)
    scale = period / measured["spacing_m"]
    if not .55 <= scale <= 1.65:
        return None
    size = np.asarray(fallback_size, dtype=float)
    size[axis] = nominal[axis] * scale
    # The other axis keeps the texture's length. Match the donor seam phase only across boards.
    offset = np.zeros(2)
    offset[axis] = (measured["seam_offset_m"][0] / nominal[axis] - origin[0] / size[axis]) % 1.
    return angle - 90 * axis, size.tolist(), offset.tolist()


def rank_textures(surface, rgb, known, candidates, color, pattern="repeat", observed=None):
    if color is None:
        raise ValueError(f"No observed texture evidence for {surface.name}")
    # Match the physical scale of contrast rather than the phase of individual boards.
    cols = max(16, min(240, round(surface.width * 34)))
    rows = max(16, min(240, round(surface.height * 34)))
    x, y = np.meshgrid((np.arange(cols) + .5) * surface.width / cols,
                       (np.arange(rows) + .5) * surface.height / rows)
    xy = np.stack((x, y), axis=-1)
    gray = cv2.resize(_lab(rgb)[..., 0], (cols, rows), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(known.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) > .95
    lags = [lag for lag in (2, 4, 8, 14) if lag < min(cols, rows)]
    target = _signature(gray, valid, lags)
    ranked = []
    ref_color = _lab(np.asarray(color).reshape(1, 1, 3))[0, 0]
    for candidate in candidates:
        if pattern == "carpet_tiles":
            candidate = _checker_candidate(candidate)
        original = candidate["base_color"]
        lab = _lab(original)
        donor = cv2.resize(lab[..., 0], (384, 384), interpolation=cv2.INTER_AREA)
        color_cost = float(np.linalg.norm(np.median(lab, axis=(0, 1))[1:] - ref_color[1:])) * .006
        poses = []
        for angle in ((0, 45, 90, 135) if pattern == "repeat" else (0, 45)):
            for factor in (.75, 1., 1.25):
                poses.append((angle, (np.asarray(candidate["nominal_m"]) * factor).tolist(), [0., 0.],
                              .07 * abs(np.log(factor)), "contrast"))
        if observed and observed["status"] == "measured":
            uv = _measured_uv(candidate, donor, observed, candidate["nominal_m"])
            if uv is not None:
                poses.append((*uv, 0., "measured_seams"))
        best_contrast = None
        for angle, size, offset, scale_cost, method in poses:
            uv = repeat_uv(xy, angle, size, offset)
            sample = cv2.remap(donor, (uv[..., 0] * donor.shape[1]).astype(np.float32),
                               (uv[..., 1] * donor.shape[0]).astype(np.float32),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            measured = _signature(sample, valid, lags)
            good = np.isfinite(target) & np.isfinite(measured)
            strength = 1.
            score = color_cost + scale_cost
            if np.any(good):
                strength = float(np.clip(np.median((target[good] + .5) / (measured[good] + .5)), .28, 1.))
                score += float(np.mean(np.abs(np.log1p(strength * measured[good]) - np.log1p(target[good]))))
            recipe = {"asset": candidate["asset"], "provider": candidate["provider"],
                      "source": candidate["source"], "tile_m": size, "uv_offset": offset,
                      "uv_rotation_degrees": angle, "uv_fit": method,
                      "pattern_strength": strength, "base_srgb": color,
                      "pattern": candidate.get("pattern", "repeat"), "score": round(score, 5),
                      "source_dimensions": candidate["has_source_dimensions"],
                      "normal_scale": .55 if surface.kind == "floor" else .22}
            if method == "measured_seams":
                ranked.append((score, candidate, recipe))
            elif best_contrast is None or score < best_contrast[0]:
                best_contrast = (score, candidate, recipe)
        ranked.append(best_contrast)
    return [(candidate, recipe) for _, candidate, recipe in sorted(ranked, key=lambda item: item[0])]


def texture_treatment(candidate, recipe):
    color = tint_texture(candidate["base_color"], recipe["base_srgb"], recipe["pattern_strength"],
                         recipe.get("low_frequency_strength", 1.))
    return {**candidate, "base_color": color, "roughness": 1., "normal_scale": recipe["normal_scale"]}


def wall_bands(rgb, known, surface):
    """Report candidate bands, using height from the current floor as the coordinate."""
    rows = len(rgb)
    records = []
    for indices in np.array_split(np.arange(rows), max(4, round(surface.height / .12))):
        if len(indices):
            records.append({"z_m": [round(surface.height * (1 - (indices[-1] + 1) / rows), 3),
                                   round(surface.height * (1 - indices[0] / rows), 3)],
                            "coverage": round(float(known[indices].mean()), 3),
                            "color_srgb": observed_color(rgb[indices], known[indices])})
    return records
