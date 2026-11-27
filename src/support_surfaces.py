"""Support-surface extraction and placement for Stage 5.

The deterministic core works on *upward-facing horizontal surfaces* instead of
axis-aligned bounding boxes.  A support object contributes one candidate per
planar/curved tier of each named part; the target contributes its bottom
footprint.  A surface candidate is scored by footprint overlap, compactness
(thickness of the tier) and height, and the final placement only moves the
target in Z (plus an optional bounded XY snap when the target's reconstructed
position is just off the support).
"""

import numpy as np

from src.replacement.sand3d_asset import GLB_TO_ZUP  # noqa: F401  (documented frame)


UP_NORMAL_THRESHOLD = 0.94  # within ~20 degrees of +Z
SOFT_PART_KEYWORDS = (
    "cushion", "pillow", "sofa", "bed", "mattress", "upholst", "pad", "seat",
)


# ---------------------------------------------------------------- 2D helpers

def convex_hull_2d(points):
    """Andrew's monotone chain; returns a counter-clockwise hull (N, 2)."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return points
    points = np.unique(np.round(points, 6), axis=0)
    if len(points) < 3:
        return points
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if len(hull) >= 3 else points


def polygon_area(polygon):
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ensure_ccw(polygon):
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(polygon) < 3:
        return polygon
    signed = 0.5 * (
        np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1))
        - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))
    )
    return polygon if signed >= 0 else polygon[::-1]


def _is_inside(point, polygon):
    """Convex polygon inside test, CCW polygon."""
    for index in range(len(polygon)):
        a = polygon[index]
        b = polygon[(index + 1) % len(polygon)]
        if (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) < -1e-12:
            return False
    return True


def clip_polygon(subject, clipper):
    """Sutherland-Hodgman clipping of a convex subject by a convex clipper."""
    subject = _ensure_ccw(subject)
    clipper = _ensure_ccw(clipper)
    if len(subject) < 3 or len(clipper) < 3:
        return np.empty((0, 2), dtype=np.float64)
    output = subject
    for index in range(len(clipper)):
        if len(output) == 0:
            break
        a = clipper[index]
        b = clipper[(index + 1) % len(clipper)]
        edge = b - a
        inside = []
        previous = output[-1]
        previous_inside = edge[0] * (previous[1] - a[1]) - edge[1] * (previous[0] - a[0]) >= 0
        for current in output:
            current_inside = edge[0] * (current[1] - a[1]) - edge[1] * (current[0] - a[0]) >= 0
            if current_inside:
                if not previous_inside:
                    inside.append(_line_intersection(previous, current, a, b))
                inside.append(current)
            elif previous_inside:
                inside.append(_line_intersection(previous, current, a, b))
            previous = current
            previous_inside = current_inside
        output = np.asarray(inside, dtype=np.float64)
    return output if len(output) >= 3 else np.empty((0, 2), dtype=np.float64)


def _line_intersection(p1, p2, a, b):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = a
    x4, y4 = b
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-12:
        return np.asarray(p1, dtype=np.float64)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
    return np.asarray([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], dtype=np.float64)


def polygon_overlap_area(first, second):
    return polygon_area(clip_polygon(first, second))


def _closest_point_inside(point, polygon):
    """Approximate nearest point inside a convex polygon (centroid fallback)."""
    point = np.asarray(point, dtype=np.float64)
    if len(polygon) >= 3 and _is_inside(point, polygon):
        return point.copy()
    candidates = []
    centroid = np.mean(polygon, axis=0) if len(polygon) else point
    candidates.append(centroid)
    for index in range(len(polygon)):
        a = polygon[index]
        b = polygon[(index + 1) % len(polygon)]
        edge = b - a
        denom = np.dot(edge, edge)
        if denom < 1e-12:
            candidates.append(a)
            continue
        t = np.clip(np.dot(point - a, edge) / denom, 0.0, 1.0)
        candidates.append(a + t * edge)
    return min(candidates, key=lambda candidate: np.linalg.norm(candidate - point))


# ---------------------------------------------------------------- mesh helpers

def _world_vertices(mesh, transform):
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    matrix = np.asarray(transform, dtype=np.float64)
    world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    return world, faces


def _triangle_geometry(vertices, faces):
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals = np.divide(normals, lengths[:, None], out=np.zeros_like(normals), where=valid[:, None])
    areas = 0.5 * lengths
    centers = tri.mean(axis=1)
    return tri, normals, areas, centers, valid


def _extract_from_mesh(mesh, transform, prefix, min_area):
    vertices, faces = _world_vertices(mesh, transform)
    if len(faces) == 0:
        return []
    tri, normals, areas, centers, valid = _triangle_geometry(vertices, faces)
    up = valid & (normals[:, 2] > UP_NORMAL_THRESHOLD)
    if not np.any(up):
        return []
    indices = np.where(up)[0]
    order = indices[np.argsort(centers[indices, 2])]
    clusters = []
    current = [order[0]]
    for index in order[1:]:
        if centers[index, 2] - centers[current[-1], 2] <= 0.015:
            current.append(index)
        else:
            clusters.append(np.asarray(current))
            current = [index]
    clusters.append(np.asarray(current))

    surfaces = []
    for cluster_index, cluster in enumerate(clusters):
        area = float(areas[cluster].sum())
        if area < min_area:
            continue
        weights = areas[cluster]
        z_mean = float(np.average(centers[cluster, 2], weights=weights))
        z_max = float(tri[cluster][:, :, 2].max())
        points = tri[cluster][:, :, :2].reshape(-1, 2)
        hull = convex_hull_2d(points)
        hull_area = polygon_area(hull)
        compactness = float(min(area / hull_area, 1.0)) if hull_area > 1e-9 else 0.0
        normal = np.average(normals[cluster], axis=0, weights=weights)
        length = np.linalg.norm(normal)
        normal = normal / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
        name = prefix
        soft = any(keyword in prefix.lower() for keyword in SOFT_PART_KEYWORDS)
        z_use = z_max - (0.005 if soft else 0.0)
        surfaces.append({
            "id": f"{prefix}#{cluster_index}",
            "part": prefix,
            "z": round(z_mean, 6),
            "z_max": round(z_max, 6),
            "z_use": round(z_use, 6),
            "area": round(area, 6),
            "hull_area": round(hull_area, 6),
            "compactness": round(compactness, 4),
            "footprint": np.round(hull, 6).tolist(),
            "bbox_xy": np.round(np.column_stack([points.min(axis=0), points.max(axis=0)]), 6).tolist(),
            "center_xy": np.round(points.mean(axis=0), 6).tolist(),
            "normal": np.round(normal, 5).tolist(),
            "soft": bool(soft),
            "triangles": int(len(cluster)),
        })
    return surfaces


def extract_surfaces(instance_info, min_area=0.004):
    """Return all upward horizontal surface candidates in world coordinates."""
    transform = np.asarray(instance_info["T"], dtype=np.float64)
    surfaces = []
    parts = instance_info.get("parts")
    if parts:
        for part in parts:
            surfaces.extend(_extract_from_mesh(part["mesh"], transform, part["name"], min_area))
    else:
        surfaces.extend(_extract_from_mesh(instance_info["original_mesh"], transform, "mesh", min_area))
    surfaces.sort(key=lambda surface: (surface["z"], -surface["area"]))
    return surfaces


def bottom_footprint(instance_info, band=0.02):
    """Convex hull of the target's lowest vertices in world coordinates."""
    transform = np.asarray(instance_info["T"], dtype=np.float64)
    vertices_list = []
    parts = instance_info.get("parts")
    meshes = [part["mesh"] for part in parts] if parts else [instance_info["original_mesh"]]
    for mesh in meshes:
        world, _ = _world_vertices(mesh, transform)
        vertices_list.append(world)
    vertices = np.concatenate(vertices_list, axis=0)
    z_min = float(vertices[:, 2].min())
    z_max = float(vertices[:, 2].max())
    band = min(max(band, 0.005), max((z_max - z_min) * 0.25, 0.005))
    points = vertices[vertices[:, 2] <= z_min + band][:, :2]
    hull = convex_hull_2d(points)
    area = polygon_area(hull)
    return {
        "z_min": z_min,
        "z_max": z_max,
        "footprint": hull.tolist(),
        "area": float(area),
        "centroid": np.round(points.mean(axis=0), 6).tolist(),
    }


def scored_candidates(target, surfaces, max_height_above=0.30):
    """Attach overlap and geometry scores to support surfaces for one target."""
    target_footprint = np.asarray(target["footprint"], dtype=np.float64)
    target_area = max(float(target["area"]), 1e-9)
    target_bottom = float(target["z_min"])
    scored = []
    for surface in surfaces:
        if surface["z_use"] > target_bottom + max_height_above:
            continue
        overlap = polygon_overlap_area(target_footprint, np.asarray(surface["footprint"], dtype=np.float64))
        ratio = float(overlap / target_area) if target_area > 0 else 0.0
        height_gap = target_bottom - surface["z_use"]
        height_score = 1.0 / (1.0 + max(0.0, height_gap) / 0.25)
        score = 2.0 * ratio + 0.6 * surface["compactness"] + 0.25 * height_score
        scored.append({**surface, "overlap_ratio": round(ratio, 5),
                       "overlap_area": round(float(overlap), 6),
                       "height_gap": round(float(height_gap), 6),
                       "score": round(float(score), 5)})
    scored.sort(key=lambda item: (-item["score"], item["z"]))
    return scored


def choose_surface(candidates, assigned_id=None, min_overlap=0.05,
                   assigned_max_height_above=0.15):
    """Prefer the DSH-assigned surface if it is geometrically plausible.

    A surface chosen by the DSH agent may have zero footprint overlap when the
    reconstructed target sits just off the support (the optional bounded XY
    snap exists exactly for this case).  We therefore accept an assigned
    surface unless it is clearly too high above the target's current bottom;
    in that case, or when the assignment is missing, fall back to geometry.
    """
    if assigned_id:
        for candidate in candidates:
            if candidate["id"] != assigned_id:
                continue
            # height_gap = target_bottom - surface_z; negative means the
            # assigned surface is above the current target bottom.
            if candidate["overlap_ratio"] >= 0.01 or candidate["height_gap"] >= -assigned_max_height_above:
                return candidate
    for candidate in candidates:
        if candidate["overlap_ratio"] >= min_overlap:
            return candidate
    return candidates[0] if candidates else None


def place_on_surface(instance_info, surface, sink=0.0, xy_snap=True,
                     max_xy_shift=0.30, min_overlap_for_no_snap=0.5):
    """Move the object in Z (and optionally snap XY) onto a support surface."""
    target = bottom_footprint(instance_info)
    overlap_before = polygon_overlap_area(
        np.asarray(target["footprint"], dtype=np.float64),
        np.asarray(surface["footprint"], dtype=np.float64),
    ) / max(target["area"], 1e-9)
    translation = np.zeros(3, dtype=np.float64)
    translation[2] = float(surface["z_use"]) + float(sink) - float(target["z_min"])

    if xy_snap and overlap_before < min_overlap_for_no_snap:
        polygon = np.asarray(surface["footprint"], dtype=np.float64)
        centroid = np.asarray(target["centroid"], dtype=np.float64)
        if len(polygon) >= 3:
            destination = _closest_point_inside(centroid, polygon)
            shift = destination - centroid
            length = float(np.linalg.norm(shift))
            if length > max_xy_shift:
                shift = shift / length * max_xy_shift
            translation[0] = float(shift[0])
            translation[1] = float(shift[1])
            translation[2] = float(surface["z_use"]) + float(sink) - float(target["z_min"])

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = translation
    instance_info["T"] = matrix @ np.asarray(instance_info["T"], dtype=np.float64)

    after = bottom_footprint(instance_info)
    overlap_after = polygon_overlap_area(
        np.asarray(after["footprint"], dtype=np.float64),
        np.asarray(surface["footprint"], dtype=np.float64),
    ) / max(after["area"], 1e-9)
    return instance_info, {
        "surface_id": surface["id"],
        "surface_part": surface["part"],
        "surface_z": surface["z_use"],
        "surface_footprint": surface["footprint"],
        "previous_bottom_z": round(float(target["z_min"]), 6),
        "new_bottom_z": round(float(after["z_min"]), 6),
        "overlap_before": round(float(overlap_before), 5),
        "overlap_after": round(float(overlap_after), 5),
        "translation": [round(float(v), 6) for v in translation],
        "sink": float(sink),
    }
