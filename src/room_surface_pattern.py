"""Measure floor seam direction, period and phase independently of the texture donor."""

import cv2
import numpy as np


def _directional_profile(xy, gradients, axis, step):
    direction = np.array([np.cos(axis), np.sin(axis)])
    projection = xy @ direction
    origin = np.floor(projection.min() / step) * step
    bins = np.rint((projection - origin) / step).astype(int)
    counts = np.bincount(bins)
    parallel = np.abs(gradients @ direction)
    across = np.abs(gradients @ np.array([-direction[1], direction[0]]))
    aligned = np.maximum(parallel - 1.35 * across, 0.)
    means = np.bincount(bins, aligned) / np.maximum(counts, 1)
    valid = counts >= max(4, np.percentile(counts[counts > 0], 50) * .15)
    if valid.sum() < 18:
        return None
    index = np.arange(len(counts))
    filled = np.interp(index, index[valid], means[valid])
    smooth = cv2.GaussianBlur(filled.reshape(1, -1), (0, 0), .16 / step).ravel()
    high = (filled - smooth) * valid
    weight = np.minimum(counts / max(np.percentile(counts[valid], 65), 1), 1)
    values = high * weight * np.hanning(len(counts))
    if np.linalg.norm(values) < 1e-6:
        return None
    support = min(1., aligned.sum() / max(.30 * np.hypot(*gradients.T).sum(), 1e-6))
    return origin + index * step, values, valid.sum() * step, support


def _powers(profile, periods):
    if profile is None:
        return np.zeros(len(periods)), np.zeros(len(periods))
    coords, values, observed_width, support = profile
    waves = np.exp(-2j * np.pi * coords[:, None] / periods[None, :])
    power = (values @ waves) / np.sum(np.abs(values))
    coherence = np.abs(power) * np.sqrt(support) * (observed_width >= 2.8 * periods)
    phase = np.mod(-np.angle(power) / (2. * np.pi) * periods, periods)
    return coherence, phase


def _edge_samples(lightness, known, physical_size, density):
    cols, rows = np.maximum(20, np.ceil(np.asarray(physical_size) * density)).astype(int)
    gray = cv2.resize(lightness.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(known.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA) > .96
    mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    if np.count_nonzero(mask) < 600:
        return None
    smooth = cv2.GaussianBlur(gray, (5, 5), .85)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    dx, dy = np.asarray(physical_size) / [cols, rows]
    gradients = np.column_stack((gx[mask] / dx, gy[mask] / dy))
    # Avoid one bright beam or furniture silhouette dominating a periodic signal.
    cap = max(1., np.percentile(np.abs(gradients), 98))
    gradients = np.clip(gradients, -cap, cap)
    y, x = np.nonzero(mask)
    xy = np.column_stack(((x + .5) * dx, (y + .5) * dy))
    return xy, gradients


def _combined_spectrum(samples, axis, periods):
    results = [_powers(_directional_profile(xy, gradients, axis, .012), periods)
               for xy, gradients in samples]
    coherence, phase = np.asarray(results).transpose(1, 0, 2)
    waves = coherence * np.exp(2j * np.pi * phase / periods)
    agreement = np.abs(waves.sum(axis=0)) / np.maximum(coherence.sum(axis=0), 1e-9)
    phase = np.mod(np.angle(waves.sum(axis=0)) * periods / (2. * np.pi), periods)
    return np.median(coherence, axis=0) * agreement, phase


def measure_seams(lightness, known, physical_size, pattern, *, angles=None):
    """A periodic edge measurement. Weak evidence returns a recorded, unused estimate."""
    square = pattern == "carpet_tiles"
    # Resampling can amplify diagonal harmonics of a square grid in a patchy projection.
    densities = (58., 72., 86.) if square else (65.,)
    samples = [result for density in densities
               if (result := _edge_samples(lightness, known, physical_size, density)) is not None]
    if not samples:
        return {"status": "insufficient_coverage"}
    periods = np.linspace(.28, .68, 101) if square else np.linspace(.075, .34, 119)
    if angles is None:
        angles = range(0, 90 if square else 180, 5)
    proposals = []
    for angle in angles:
        axis = np.deg2rad(angle)
        first, phase = _combined_spectrum(samples, axis, periods)
        if square:
            second, phase_y = _combined_spectrum(samples, axis + np.pi / 2, periods)
            score = np.sqrt(first * second)
        else:
            score = first
        index = int(np.argmax(score))
        offsets = [float(phase[index])]
        if square:
            offsets.append(float(phase_y[index]))
        proposals.append((float(score[index]), angle, float(periods[index]), offsets))
    # Edge energy from different views and sites remains noisy at capture resolution.
    threshold = .17 if square else .22
    best = max(proposals, key=lambda proposal: proposal[0])
    aligned = next((proposal for proposal in proposals if proposal[1] == 0), None)
    # Prefer cuts aligned to the orthogonal shell only when both fits are credible and close.
    if square and aligned and aligned[0] >= max(threshold, best[0] - .02):
        best = aligned
    score, angle, spacing, offsets = best
    return {"status": "measured" if score >= threshold else "weak_periodicity",
            "coherence": round(score, 4), "threshold": threshold, "angle_degrees": angle,
            "sampling_densities": list(densities),
            "spacing_m": round(spacing, 4), "seam_offset_m": [round(value, 4) for value in offsets],
            "kind": "square_grid" if square else "board_pitch"}
