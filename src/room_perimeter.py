"""Compose observed orthogonal perimeter changes into one closed boundary."""

import numpy as np


def _grid(polygons):
    coordinates = np.concatenate(polygons)
    x, y = (np.unique(coordinates[:, axis]) for axis in range(2))
    centers = np.meshgrid((x[1:] + x[:-1]) * .5, (y[1:] + y[:-1]) * .5, indexing="ij")
    return x, y, centers


def _occupied(polygon, centers):
    x, y = centers
    inside = np.zeros_like(x, dtype=bool)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        if start[0] == end[0]:
            inside ^= ((start[1] > y) != (end[1] > y)) & (x < start[0])
    return inside


def _outline(x, y, occupied):
    outgoing = {}
    padded = np.pad(occupied, 1)
    for i, j in np.argwhere(occupied):
        # The room lies to the left of each directed boundary edge.
        neighbors = (
            (padded[i + 1, j], (i, j), (i + 1, j)),
            (padded[i + 2, j + 1], (i + 1, j), (i + 1, j + 1)),
            (padded[i + 1, j + 2], (i + 1, j + 1), (i, j + 1)),
            (padded[i, j + 1], (i, j + 1), (i, j)),
        )
        for filled, start, end in neighbors:
            if filled:
                continue
            if start in outgoing:
                return None  # Diagonal contact creates a non-simple boundary.
            outgoing[start] = end
    if not outgoing:
        return None

    first = min(outgoing)
    node = first
    vertices = []
    for _ in range(len(outgoing)):
        vertices.append((x[node[0]], y[node[1]]))
        node = outgoing.get(node)
        if node is None or node == first:
            break
    if node != first or len(vertices) != len(outgoing):
        return None  # Disconnected islands or an interior hole.
    polygon = np.asarray(vertices)
    incoming = polygon - np.roll(polygon, 1, axis=0)
    outgoing_vectors = np.roll(polygon, -1, axis=0) - polygon
    turns = incoming[:, 0] * outgoing_vectors[:, 1] != incoming[:, 1] * outgoing_vectors[:, 0]
    return polygon[turns]


def change_corner(baseline, box, *, add):
    """Add or cut one rectangle, rejecting holes and disconnected extensions."""
    (x0, y0), (x1, y1) = box
    rectangle = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    x, y, centers = _grid([baseline, rectangle])
    room = _occupied(baseline, centers)
    change = _occupied(rectangle, centers)
    return _outline(x, y, room | change if add else room & ~change)


def combine_perimeters(baseline, alternatives):
    """Apply non-overlapping changes from the same rectangular prior."""
    if len(alternatives) == 1:
        return alternatives[0]
    x, y, centers = _grid([baseline, *alternatives])
    prior = _occupied(baseline, centers)
    modified = np.zeros_like(prior)
    for polygon in alternatives:
        change = _occupied(polygon, centers) ^ prior
        if np.any(modified & change):
            return None
        modified |= change
    return _outline(x, y, prior ^ modified)


def label_perimeter(polygon, references):
    """Carry wall names and observation provenance onto the combined edges."""
    used = set()
    edges = []
    source_rank = {"original_extent": 0, "inferred_return": 1, "observed_return": 2, "observed_plane": 2}
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        tangent = int(np.argmax(np.abs(end - start)))
        axis = 1 - tangent
        lo, hi = sorted((start[tangent], end[tangent]))
        direction = np.sign(end[tangent] - start[tangent])
        matches = []
        for wall in references:
            a, b = np.asarray(wall["start"]), np.asarray(wall["end"])
            if not (np.isclose(a[axis], start[axis], atol=1e-8, rtol=0)
                    and np.isclose(b[axis], start[axis], atol=1e-8, rtol=0)
                    and np.sign(b[tangent] - a[tangent]) == direction):
                continue
            wall_lo, wall_hi = sorted((a[tangent], b[tangent]))
            overlap = min(hi, wall_hi) - max(lo, wall_lo)
            if overlap > 1e-8:
                matches.append((round(overlap, 8), source_rank.get(wall["source"], 0), wall["id"], wall["source"]))
        if matches:
            _, _, name, source = max(matches)
        else:
            normal = (end - start)[::-1] * [-1, 1]
            name = f"{'xy'[axis]}_{'min' if normal[axis] > 0 else 'max'}"
            source = "original_extent"
        unique = name
        suffix = 2
        while unique in used:
            unique = f"{name}_{suffix}"
            suffix += 1
        used.add(unique)
        edges.append((unique, source))
    return edges
