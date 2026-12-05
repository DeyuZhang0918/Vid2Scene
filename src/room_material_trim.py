"""Infer supported horizontal finishes and bake them into existing shell UVs."""

from collections import defaultdict

import cv2
import numpy as np

from src.room_materials import observed_color, repeat_uv, tint_texture


def _runs(mask):
    indices = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(indices[::2], indices[1::2])


def _segments(profile, valid, z, bounds, minimum_height, max_height):
    in_region = (z >= bounds[0]) & (z <= bounds[1])
    valid = in_region & cv2.morphologyEx(valid.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                                        np.ones((5, 1), np.uint8)).ravel().astype(bool)
    for first, end in _runs(valid):
        delta = z[first] - z[end - 1] + abs(z[1] - z[0])
        if minimum_height <= delta <= max_height:
            yield first, end, float(np.mean(profile[first:end]))


def _zone(surface, z, rgb, sample, first, last, score, kind, style):
    subset = sample[first:last]
    if np.count_nonzero(subset) < 45:
        return None
    step = abs(z[1] - z[0])
    interval = [float(max(0., z[last - 1] - step / 2)), float(z[first] + step / 2)]
    if kind == "skirting":
        interval[0] = 0.
    return {
        "wall": surface.name, "kind": kind, "style": style, "z_m": [round(v, 4) for v in interval],
        "color_srgb": observed_color(rgb[first:last], subset),
        "support_pixels": int(np.count_nonzero(subset)), "span_fraction": round(score, 4),
        "source": "fit_frames_depth_verified",
    }


def _trim_pixels(surface, entry):
    rgb, known, counts = entry["trim"]
    z = surface.height * (1. - (np.arange(len(rgb)) + .5) / len(rgb))
    known = known & (counts >= 3)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    warm = known & (r - g >= 13) & (g - b >= 6) & (r >= 65) & (r <= 220)
    return z, rgb, known, warm


def _painted_skirting(surface, z, rgb, known, warm):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)
    light = lab[..., 0]
    pale = known & (np.hypot(lab[..., 1], lab[..., 2]) <= 16.) & ~warm

    def columns(values, mask, rows):
        counts = mask[rows].sum(axis=0)
        means = (values[rows] * mask[rows]).sum(axis=0) / np.maximum(counts, 1)
        return means, counts >= max(2, .6 * rows.sum())

    reference, seen_reference = columns(light, known, (z >= .22) & (z <= .34))
    best = None
    for top in z[(z >= .06) & (z <= .22)]:
        above, seen_above = columns(light, known, (z >= top + .01) & (z <= top + .065))
        below, seen_below = columns(light, pale, (z >= top - .06) & (z <= top - .008))
        edge = below - above
        supported = seen_above & seen_below & seen_reference & (edge >= 1.45) & (below - reference >= 1.55)
        span = supported.mean()
        if span < .13:
            continue
        # A consistent horizontal edge distinguishes a low-contrast painted board from a smooth gradient.
        score = span * np.mean(np.clip(edge[supported], 0., 8.))
        if best is None or score > best[0]:
            best = score, top, span, supported
    if best is None:
        return None
    _, top, span, supported = best
    rows = (z >= .025) & (z <= top)
    return _zone(surface, z, rgb, pale & supported, np.flatnonzero(rows)[0], np.flatnonzero(rows)[-1] + 1,
                 span, "skirting", "paint")


def _wall_zones(surface, entry):
    z, rgb, known, warm = _trim_pixels(surface, entry)
    if len(rgb) < 8:
        return []
    warm_ratio = np.sum(warm, axis=1) / np.maximum(1, known.sum(axis=1))
    span = warm.mean(axis=1)
    broad_wood = (span >= .12) & (warm_ratio >= .46)
    proposals = []
    for kind, bounds, min_height, max_height in [
        ("rail", (.34, 1.22), .068, .39), ("skirting", (.015, .24), .04, .18),
    ]:
        for start, end, strength in _segments(span, broad_wood, z, bounds, min_height, max_height):
            if kind == "skirting" and z[end - 1] > .10:
                continue
            zone = _zone(surface, z, rgb, warm, start, end, strength, kind, "wood")
            if zone:
                proposals.append(zone)

    painted = _painted_skirting(surface, z, rgb, known, warm)
    if painted:
        proposals.append(painted)
    return proposals


def _endpoints(wall):
    return np.stack((wall.origin, wall.origin + wall.width * wall.u))


def _align_adjacent_zones(walls, zones):
    """Use one height at corners where adjacent measurements agree."""
    ends = {wall.name: _endpoints(wall) for wall in walls}
    groups = defaultdict(list)
    for values in zones.values():
        for zone in values:
            groups[zone["kind"], zone["style"]].append(zone)
    for group in groups.values():
        pending = set(range(len(group)))
        while pending:
            component = [min(pending)]
            pending.remove(component[0])
            for index in component:
                zone = group[index]
                neighbors = []
                for candidate in sorted(pending):
                    peer = group[candidate]
                    if np.any(np.abs(np.subtract(zone["z_m"], peer["z_m"])) >= [.10, .095]):
                        continue
                    distance = ends[zone["wall"]][:, None, :] - ends[peer["wall"]][None, :, :]
                    if np.min(np.linalg.norm(distance, axis=-1)) < .02:
                        neighbors.append(candidate)
                component.extend(neighbors)
                pending.difference_update(neighbors)
            if len(component) < 2:
                continue
            intervals = np.asarray([group[index]["z_m"] for index in component])
            if np.any(np.ptp(intervals, axis=0) > [.15, .15]):
                continue
            shared = np.round(np.median(intervals, axis=0), 4).tolist()
            for index in component:
                zone = group[index]
                zone["local_z_m"] = zone["z_m"]
                zone["z_m"] = shared


def detect_trim(walls, evidence):
    """Keep repeated bands, or a well-observed single wall, with a measured extent per wall."""
    groups = defaultdict(list)
    for wall in walls:
        for zone in _wall_zones(wall, evidence[wall.name]):
            groups[zone["kind"], zone["style"]].append(zone)
    selected = {}
    for proposals in groups.values():
        for zone in proposals:
            bottom, top = zone["z_m"]
            peers = {other["wall"] for other in proposals if other["wall"] != zone["wall"]
                     and abs(other["z_m"][0] - bottom) < .10 and abs(other["z_m"][1] - top) < .095}
            if not peers and (zone["span_fraction"] < .39 or zone["support_pixels"] < 240):
                continue
            zone["corroborating_walls"] = sorted(peers)
            key = (zone["wall"], zone["kind"])
            priority = (len(peers), zone["span_fraction"], zone["support_pixels"])
            if key not in selected or priority > selected[key][0]:
                selected[key] = priority, zone
    zones = defaultdict(list)
    for _, value in selected.values():
        zones[value["wall"]].append(dict(value))
    for kind in ("rail", "skirting"):
        confirmed = {name: region for name, values in zones.items() for region in values
                     if region["kind"] == kind and region["style"] == "wood"}
        if len(confirmed) < 2:
            continue
        lo, hi = np.median([r["z_m"] for r in confirmed.values()], axis=0)
        for wall in walls:
            if any(value["kind"] == kind for value in zones.get(wall.name, [])):
                continue
            z, rgb, known, warm = _trim_pixels(wall, evidence[wall.name])
            band = (z >= lo) & (z <= hi)
            outside = ((z >= hi + .04) & (z <= hi + .16)) | ((z >= lo - .16) & (z <= lo - .04))
            inside_score = float(warm[band].mean()) if np.any(band) else 0.
            outside_score = float(warm[outside].mean()) if np.any(outside) else 0.
            if inside_score >= .12 and inside_score - outside_score >= .075:
                first, end = np.flatnonzero(band)[[0, -1]]
                zone = _zone(wall, z, rgb, warm, first, end + 1, inside_score, kind, "wood")
                if zone:
                    zone.update(source="cross_wall_height_with_local_evidence", corroborating_walls=sorted(confirmed))
                    zones[wall.name].append(zone)
                    continue
            if np.any(band) and known[band].mean() < .07 and wall.width <= .65:
                # A short return arc can carry a band around a corner when both
                # adjoining measured wall finishes agree.
                neighbors = set()
                for end in _endpoints(wall):
                    for peer in walls:
                        if peer.name in confirmed and np.min(np.linalg.norm(end - _endpoints(peer), axis=1)) < .02:
                            neighbors.add(peer.name)
                if len(neighbors) >= 2:
                    color = np.median([confirmed[n]["color_srgb"] for n in sorted(neighbors)], axis=0)
                    zones[wall.name].append({
                        "wall": wall.name, "kind": kind, "style": "wood", "z_m": [round(lo, 4), round(hi, 4)],
                        "color_srgb": np.rint(color).astype(int).tolist(), "support_pixels": 0,
                        "span_fraction": 0., "source": "short_return_between_matching_walls",
                        "corroborating_walls": sorted(neighbors),
                    })
    _align_adjacent_zones(walls, zones)
    return dict(zones), [zone for group in groups.values() for zone in group]


def _sample(image, uv):
    return cv2.remap(image, (uv[..., 0] * image.shape[1] - .5).astype(np.float32),
                     (uv[..., 1] * image.shape[0] - .5).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _encode_normal(image, scale, angle=0):
    vector = image.astype(np.float32) / 127.5 - 1.
    rotation = np.deg2rad(angle)
    cs, sn = np.cos(rotation), np.sin(rotation)
    x, y = vector[..., :2].transpose(2, 0, 1)
    vector[..., :2] = scale * np.stack((cs * x + sn * y, -sn * x + cs * y), axis=-1)
    vector /= np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1.e-6)
    return np.rint((vector + 1.) * 127.5).clip(0, 255).astype(np.uint8)


def _wood_uv(wood, xy):
    gray = cv2.cvtColor(wood["base_color"], cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), .8)
    horizontal, vertical = [np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, dx, dy)))
                            for dx, dy in ((1, 0), (0, 1))]
    # Vertical donor grain has more change along X. Rotate it along the wall run.
    if horizontal > vertical:
        return np.stack((.15 - .20 * xy[..., 1], xy[..., 0] / wood["nominal_m"][1]), axis=-1), -90
    return np.stack((xy[..., 0] / wood["nominal_m"][0], .15 + .20 * xy[..., 1]), axis=-1), 0


def apply_trim(surface, treatment, recipe, zones, wood):
    """Bake the paint, wood and skirting into a continuous per-wall PBR atlas."""
    if not zones or treatment is None:
        return treatment
    width = int(np.clip(round(surface.width * 225), 128, 1536))
    height = int(np.clip(round(surface.height * 270), 384, 1024))
    xy = np.stack(np.meshgrid((np.arange(width) + .5) * surface.width / width,
                              (np.arange(height) + .5) * surface.height / height), axis=-1)
    z = surface.height - xy[..., 1]
    if "color" in treatment:
        rgb = np.broadcast_to(np.asarray(treatment["color"], np.uint8), (*z.shape, 3)).copy()
        rough = np.full(z.shape, round(treatment["roughness"] * 255), np.uint8)
        normal = np.full((*z.shape, 3), (128, 128, 255), np.uint8)
    else:
        angle = recipe["uv_rotation_degrees"]
        uv = repeat_uv(xy, angle, recipe["tile_m"], recipe.get("uv_offset", (0., 0.)))
        rgb = _sample(treatment["base_color"], uv)
        rough = _sample(treatment["rough_map"], uv)
        normal = _encode_normal(_sample(treatment["normal"], uv), treatment.get("normal_scale", 1.), angle)
    if wood and any(zone["style"] == "wood" for zone in zones):
        wood_uv, wood_angle = _wood_uv(wood, xy)
    for zone in zones:
        lo, hi = zone["z_m"]
        band = (z >= lo) & (z <= hi)
        if zone["style"] == "wood" and wood:
            color = _sample(tint_texture(wood["base_color"], zone["color_srgb"], .65), wood_uv)
            rgb[band] = color[band]
            rough[band] = _sample(wood["rough_map"], wood_uv)[band]
            normal[band] = _encode_normal(_sample(wood["normal"], wood_uv), .25, wood_angle)[band]
        else:
            rgb[band] = zone["color_srgb"]
            rough[band] = 150 if zone["style"] == "wood" else 205
            normal[band] = [128, 128, 255]
        lip = band & (np.minimum(z - lo, hi - z) < .007)
        rgb[lip] = (rgb[lip] * .88).astype(np.uint8)
    return {
        "asset": f"{treatment['asset']}_trim_atlas", "base_color": rgb, "rough_map": rough,
        "normal": normal, "roughness": 1., "normal_scale": 1., "clamp_uv": True,
    }
