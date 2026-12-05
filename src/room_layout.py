"""Fit observed wall and corner changes, then build the room shell."""

from dataclasses import asdict, dataclass

import numpy as np
import trimesh

from src.wall_generation import _validate_opening
from src.room_perimeter import change_corner, combine_perimeters, label_perimeter


# Counterclockwise so the left-hand normal always points into the room.
PERIMETER = ("y_min", "x_max", "y_max", "x_min")
LAYOUT_AXES = {"x": 0, "y": 1}


@dataclass(frozen=True)
class WallBand:
    axis: int
    inward: int
    position: float
    span: tuple[float, float]
    frames: tuple[int, ...]


def group_wall_observations(observations, scale, *, split_spans=False):
    """Group parallel mask planes, optionally keeping separated spans distinct."""
    bands = []
    for axis in range(2):
        for inward in (-1, 1):
            pending = [obs for obs in observations if obs["axis"] == axis and obs["inward"] == inward]
            while pending:
                positions = np.array([obs["position"] for obs in pending])
                neighbors = np.abs(positions[:, None] - positions) <= .07 * scale
                best = int(np.argmax(neighbors.sum(axis=1)))
                group = [obs for obs, include in zip(pending, neighbors[best]) if include]
                pending = [obs for obs, include in zip(pending, neighbors[best]) if not include]
                groups = [group]
                if split_spans:
                    groups = []
                    extent = -np.inf
                    for observation in sorted(group, key=lambda item: item["span"][0]):
                        lo, hi = observation["span"]
                        if lo > extent + .12 * scale:
                            groups.append([])
                        groups[-1].append(observation)
                        extent = max(extent, hi)
                for group in groups:
                    frames = tuple(sorted({obs["frame_id"] for obs in group}))
                    if len(frames) < 8 or frames[-1] - frames[0] < 9:
                        continue
                    spans = np.array([obs["span"] for obs in group])
                    bands.append(WallBand(axis, inward, float(np.median([obs["position"] for obs in group])),
                                          (float(np.quantile(spans[:, 0], .10)), float(np.quantile(spans[:, 1], .90))),
                                          frames))
    return bands


def _corners(bounds):
    (x0, y0), (x1, y1) = bounds
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)


def _side_parameters(bounds, side):
    axis = LAYOUT_AXES[side[0]]
    is_high = side.endswith("max")
    return axis, -1 if is_high else 1, float(bounds[int(is_high), axis])


def _side_candidates(bounds, side, bands, scale, finite_bands=None):
    axis, inward, original = _side_parameters(bounds, side)
    along_lo, along_hi = bounds[:, 1 - axis]
    parallel = [p for p in bands if p.axis == axis and p.inward == inward]
    finite_bands = bands if finite_bands is None else finite_bands
    max_depth = min(1.5 * scale, .75 * (bounds[1, axis] - bounds[0, axis]))
    for front in (p for p in finite_bands if p.axis == axis and p.inward == inward):
        if front.span[1] - front.span[0] < .40 * scale:
            continue
        for base in parallel:
            offset = (front.position - base.position) * inward
            if not .23 * scale <= abs(offset) <= max_depth:
                continue
            direction = 1 if offset > 0 else -1
            kind = "protrusion" if direction > 0 else "recess"
            base_matches_prior = abs(base.position - original) <= .24 * scale
            prior_at_recess_back = kind == "recess" and abs(front.position - original) <= .24 * scale
            if base_matches_prior:
                if not .27 * scale <= (front.position - original) * inward * direction <= max_depth:
                    continue
            elif not prior_at_recess_back:
                continue
            cross_lo, cross_hi = sorted((front.position, base.position))
            returns = []
            limits = list(front.span)
            ends = [original, original] if base_matches_prior else [base.position, base.position]
            observed_ends = [False, False]
            for index, sign in enumerate((-1, 1)):
                end = front.span[index]
                matching = [
                    p for p in finite_bands
                    if p.axis != axis and p.inward == sign * direction
                    and abs(p.position - end) <= .22 * scale
                    and p.span[0] <= cross_lo + .16 * scale
                    and p.span[1] >= cross_hi - .16 * scale
                ]
                cross = max(matching, key=lambda p: len(p.frames), default=None)
                returns.append(cross)
                limits[index] = cross.position if cross else end + sign * .045 * scale
                if cross and base.span[index] * sign > limits[index] * sign + .22 * scale:
                    ends[index] = base.position
                    observed_ends[index] = True
            if not any(observed_ends):
                continue
            # If the prior encloses the whole recess, both original flanks
            # must be observed before moving the perimeter back to the base.
            if not base_matches_prior and not all(observed_ends):
                continue
            if not along_lo + .30 * scale < limits[0] < limits[1] < along_hi - .30 * scale:
                continue
            yield {"side": side, "kind": kind, "front": front, "base": base, "returns": returns,
                   "positions": ends, "observed_ends": observed_ends,
                   "limits": limits, "depth": abs(offset), "axis": axis}


def _boundary(bounds, step=None):
    corners = _corners(bounds)
    special = {}
    if step:
        i = PERIMETER.index(step["side"])
        axis = step["axis"]
        along = 1 - axis
        ascending = corners[i, along] < corners[(i + 1) % 4, along]
        low, high = step["positions"]
        t0, t1 = step["limits"]
        front = step["front"].position
        corners[i, axis] = low if ascending else high
        corners[(i + 1) % 4, axis] = high if ascending else low
        points = np.array([[low, t0], [front, t0], [front, t1], [high, t1]])
        if axis == 1:
            points = points[:, ::-1]
        sources = [
            "observed_plane" if step["observed_ends"][0] else "original_extent",
            "observed_return" if step["returns"][0] else "inferred_return",
            "observed_plane",
            "observed_return" if step["returns"][1] else "inferred_return",
            "observed_plane" if step["observed_ends"][1] else "original_extent",
        ]
        names = ["lower", "lower_return", "front", "upper_return", "upper"]
        if not ascending:
            points, names, sources = points[::-1], names[::-1], sources[::-1]
        special[i] = (points, [f'{step["side"]}_{name}' for name in names], sources)
    vertices, edges = [], []
    for i, side in enumerate(PERIMETER):
        vertices.append(corners[i])
        if i in special:
            points, names, sources = special[i]
            vertices.extend(points)
            edges.extend(zip(names, sources))
        else:
            edges.append((side, "original_extent"))
    return np.asarray(vertices), edges


def _covers_run(band, start, end, scale):
    lo, hi = sorted((start, end))
    margin = min(.16 * scale, .25 * (hi - lo))
    return band.span[0] <= lo + margin and band.span[1] >= hi - margin


def _continues_from(bands, end, direction, scale, distance=None):
    if distance is None:
        distance = .35 * scale
    for band in bands:
        lo, hi = sorted(direction * (limit - end) for limit in band.span)
        # The mask can stop short of the junction after erosion. Look for
        # observed wall on the expected side within the continuation interval.
        if min(hi, distance) - max(lo, 0.) >= .5 * distance:
            return True
    return False


def _corner_edit(baseline, corner, end, sides, kind, new_faces):
    box = np.stack([np.minimum(corner, end), np.maximum(corner, end)])
    polygon = change_corner(baseline, box, add=kind == "recess")
    if polygon is None:
        return None
    edges = []
    for start, stop in zip(polygon, np.roll(polygon, -1, axis=0)):
        normal = (stop - start)[::-1] * [-1, 1]
        axis = int(np.argmax(np.abs(normal)))
        face = next((band for band in new_faces if band.axis == axis and band.position == start[axis]), None)
        side = f"{'xy'[axis]}_{'min' if normal[axis] > 0 else 'max'}"
        if face is None:
            edges.append((side, "original_extent"))
        else:
            edges.append((f"{sides[axis]}_corner_{sides[1-axis]}", "observed_plane"))
    return {"location": "corner", "kind": kind, "sides": sides, "bounds_xy": box.tolist(),
            "faces": new_faces, "polygon": polygon, "edges": edges}


def _corner_candidates(bounds, baseline, finite_bands, scale, occupied_sides):
    for index, corner in enumerate(baseline):
        sides = tuple(sorted((PERIMETER[index - 1], PERIMETER[index])))  # X then Y.
        if occupied_sides.intersection(sides):
            continue
        signs = np.array([_side_parameters(bounds, side)[1] for side in sides])
        maximum = np.minimum(1.5 * scale, .75 * (bounds[1] - bounds[0]))
        base = [[band for band in finite_bands if band.axis == axis and band.inward == signs[axis]
                 and abs(band.position - corner[axis]) <= .12 * scale] for axis in range(2)]
        if not all(base):
            continue
        setbacks = [[band for band in finite_bands if band.axis == axis and band.inward == signs[axis]
                     and .27 * scale <= (band.position - corner[axis]) * signs[axis] <= maximum[axis]]
                    for axis in range(2)]
        for x_face in setbacks[0]:
            for y_face in setbacks[1]:
                end = np.array([x_face.position, y_face.position])
                if (not _covers_run(x_face, corner[1], end[1], scale)
                        or not _covers_run(y_face, corner[0], end[0], scale)
                        or not _continues_from(base[0], end[1], signs[1], scale)
                        or not _continues_from(base[1], end[0], signs[0], scale)):
                    continue
                candidate = _corner_edit(baseline, corner, end, sides, "protrusion", (x_face, y_face))
                if candidate:
                    yield candidate
        for normal_axis in range(2):
            tangent = 1 - normal_axis
            backs = [band for band in finite_bands if band.axis == normal_axis and band.inward == signs[normal_axis]
                     and .27 * scale <= (corner[normal_axis] - band.position) * signs[normal_axis] <= maximum[normal_axis]]
            returns = [band for band in finite_bands if band.axis == tangent and band.inward == -signs[tangent]
                       and .40 * scale <= (band.position - corner[tangent]) * signs[tangent] <= maximum[tangent]]
            for back in backs:
                # Long wall masks often stop short of the corner after erosion.
                # Require a captured continuation beyond the prior boundary and
                # use the two short faces to locate the remaining corner.
                depth = abs(back.position - corner[normal_axis])
                if not _continues_from(base[tangent], corner[normal_axis], -signs[normal_axis], scale,
                                       distance=min(.30 * scale, .40 * depth)):
                    continue
                for return_face in returns:
                    if (not _covers_run(back, corner[tangent], return_face.position, scale)
                            or not _covers_run(return_face, corner[normal_axis], back.position, scale)
                            or not _continues_from(base[normal_axis], return_face.position, signs[tangent], scale)):
                        continue
                    end = corner.copy()
                    end[normal_axis], end[tangent] = back.position, return_face.position
                    candidate = _corner_edit(baseline, corner, end, sides, "recess", (back, return_face))
                    if candidate:
                        yield candidate


def _outside_distance(points, polygon):
    """Return zero inside the polygon, Euclidean distance to its edge outside."""
    points = np.asarray(points)[:, :2]
    inside = np.zeros(len(points), dtype=bool)
    distance = np.full(len(points), np.inf)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        delta = end - start
        local = points - start
        projection = np.clip((local @ delta) / (delta @ delta), 0., 1.)
        distance = np.minimum(distance, np.linalg.norm(local - projection[:, None] * delta, axis=1))
        if delta[1] != 0:
            inside ^= ((start[1] > points[:, 1]) != (end[1] > points[:, 1])) & (points[:, 0] < start[0])
    return np.where(inside, 0., distance)


def perimeter_segments(polygon, edges):
    """Describe the finite inner faces of a counterclockwise footprint."""
    segments = []
    for (wall_id, source), start, end in zip(edges, polygon, np.roll(polygon, -1, axis=0)):
        direction = end - start
        inward = direction[::-1] * [-1, 1] / np.linalg.norm(direction)
        segments.append({"id": wall_id, "source": source, "start": start.tolist(),
                         "end": end.tolist(), "inward": inward.tolist()})
    return segments


def wall_step_config(scale):
    from src.room_structure import RoomBoundsConfig

    return RoomBoundsConfig(
        min_mask_points=100, min_vertical_extent=.35 * scale, min_span=.18 * scale,
        min_z=.10 * scale, max_plane_residual=.08 * scale, verticality_tolerance_deg=16.,
    )


def wall_step_observation(points, camera, frame, config):
    from src.room_structure import _fit_wall_observation

    observation = _fit_wall_observation(points, camera[:2], config)
    if observation is None:
        return None
    axis = observation["axis"]
    return {
        "axis": axis, "inward": int(np.sign(observation["normal_xy"][axis])),
        "frame_id": int(frame), "position": observation["position"], "residual": observation["residual"],
        "span": np.quantile(observation["em_points"][:, 1 - axis], [.025, .975]).tolist(),
    }


def fit_layout_from_masks(bounds, height, world_points, wall_masks, floor_masks, cameras, *, wall_thickness=0.):
    """Fit the room perimeter from the in-memory geometry available before SAM3D."""
    from cv2 import erode
    scale = height / 2.5
    config = wall_step_config(scale)
    kernel = np.ones((7, 7), np.uint8)

    def points_in_mask(frame, mask, limit):
        y, x = np.nonzero(mask)
        if len(y) > limit:
            keep = np.linspace(0, len(y) - 1, limit, dtype=int)
            y, x = y[keep], x[keep]
        points = world_points[frame][y, x]
        return points[np.isfinite(points).all(axis=1)]

    observations = []
    for record in wall_masks:
        frame = record["frame_id"]
        mask = erode(record["mask"].astype(np.uint8), kernel)
        observation = wall_step_observation(points_in_mask(frame, mask, 5000), cameras[frame], frame, config)
        if observation is not None:
            observations.append(observation)
    floors = []
    for record in floor_masks:
        points = points_in_mask(record["frame_id"], record["mask"], 600)
        floors.append(points[np.abs(points[:, 2]) <= .075 * scale, :2])
    floor = np.concatenate(floors) if floors else np.empty((0, 2))
    _, unique = np.unique(np.rint(floor / (.075 * scale)), axis=0, return_index=True)
    if not len(unique):
        return {"status": "rectangular_fallback", "reason": "no_near_floor_observations"}
    polygon, edges, changes, _, decisions = fit_room_perimeter(
        bounds, height, observations, floor[unique], cameras, [], wall_thickness=wall_thickness,
    )
    result = {"status": "wall_step_fitted" if changes else "rectangular_fallback", "candidate_checks": decisions}
    if changes:
        reports = [wall_change_report(change) for change in changes]
        result.update(footprint_xy=polygon.tolist(), walls=perimeter_segments(polygon, edges),
                      wall_steps=reports)
        if len(changes) == 1 and changes[0]["location"] == "wall":
            result["wall_step"] = reports[0]
    else:
        result["reason"] = "no_supported_step"
    return result


def wall_change_report(change):
    report = {key: change[key] for key in ("kind", "location", "sides", "bounds_xy")}
    if change["location"] == "corner":
        report["faces"] = [asdict(face) for face in change["faces"]]
    else:
        report.update(side=change["side"], depth=change["depth"],
                      width=change["limits"][1] - change["limits"][0],
                      inferred_returns=sum(band is None for band in change["returns"]),
                      front=asdict(change["front"]), base=asdict(change["base"]),
                      returns=[asdict(band) if band else None for band in change["returns"]],
                      bounds_along_wall=change["limits"], base_positions=change["positions"])
    return report


def _wall_candidates(bounds, bands, scale, occupied, finite_bands):
    for side in PERIMETER:
        if side in occupied:
            continue
        for step in _side_candidates(bounds, side, bands, scale, finite_bands):
            polygon, edges = _boundary(bounds, step)
            x0, x1 = min([*step["positions"], step["front"].position]), max([*step["positions"], step["front"].position])
            box = np.array([[x0, step["limits"][0]], [x1, step["limits"][1]]])
            if step["axis"] == 1:
                box = box[:, ::-1]
            yield {**step, "location": "wall", "sides": (side,), "bounds_xy": box.tolist(),
                   "polygon": polygon, "edges": edges, "faces": (step["front"], *[b for b in step["returns"] if b])}


def _opening_conflict(polygon, edges, height, openings):
    if not openings:
        return None
    spans = {}
    for (name, _), a, b in zip(edges, polygon, np.roll(polygon, -1, axis=0)):
        tangent = int(np.argmax(np.abs(b - a)))
        spans[name] = sorted((a[tangent], b[tangent]))
    for opening in openings:
        wall_id = opening["wall_id"]
        if wall_id not in spans:
            return f"Missing opening wall {wall_id}"
        try:
            _validate_opening(opening, wall_id, spans[wall_id], height)
        except ValueError as error:
            return str(error)
    return None


def fit_room_perimeter(bounds, height, observations, floor_points, camera_centers, openings, *,
                       wall_thickness=0., single_wall=False):
    """Jointly fit non-overlapping wall and corner edits with one valid outline."""
    bounds = np.asarray(bounds, dtype=float)
    scale = height / 2.5
    bands = group_wall_observations(observations, scale)
    finite_bands = group_wall_observations(observations, scale, split_spans=True)
    baseline, edges = _boundary(bounds)
    floor = np.asarray(floor_points)[:, :2]
    cameras = np.asarray(camera_centers)[:, :2]
    prior_floor_distance = _outside_distance(floor, baseline)
    prior_camera_distance = _outside_distance(cameras, baseline)
    old_floor = prior_floor_distance <= .08 * scale
    occupied_sides = {item["wall_id"] for item in openings}
    candidates = list(_wall_candidates(bounds, bands, scale, occupied_sides, finite_bands))
    if not single_wall:
        candidates.extend(_corner_candidates(bounds, baseline, finite_bands, scale, occupied_sides))
    def score(change):
        return 25 * len(change["faces"]) + min(len(change["faces"][0].frames), 60)

    candidates.sort(key=score, reverse=True)
    decisions = []
    supported = []
    camera_tolerance = .005 * scale
    prior_cameras = prior_camera_distance <= camera_tolerance
    max_floor_loss = .018 * max(int(old_floor.sum()), 1)
    min_wall_span = max(.04 * scale, 2 * wall_thickness)
    for change in candidates:
        polygon = change["polygon"]
        camera_distance = _outside_distance(cameras, polygon)
        floor_distance = _outside_distance(floor, polygon)
        outside_cameras = int(np.count_nonzero(camera_distance > camera_tolerance))
        displaced_cameras = int(np.count_nonzero(prior_cameras & (camera_distance > camera_tolerance)))
        floor_conflicts = int(np.count_nonzero(old_floor & (floor_distance > .12 * scale)))
        decision = {"sides": change["sides"], "location": change["location"], "kind": change["kind"],
                    "camera_conflicts": outside_cameras, "floor_conflicts": floor_conflicts, "selected": False}
        decisions.append(decision)
        if change["location"] == "wall":
            decision.update(side=change["side"], front_position=change["front"].position)
        if displaced_cameras or floor_conflicts > max_floor_loss:
            decision["reason"] = "conflicts_with_captured_space"
            continue
        if change["kind"] == "recess":
            # A distant wall visible through an opening can look like a recess.
            # Confirm the added space when one of its returns is inferred.
            new_floor = int(np.count_nonzero((prior_floor_distance > .10 * scale) & (floor_distance <= .08 * scale)))
            new_cameras = int(np.count_nonzero((prior_camera_distance > .08 * scale) & (camera_distance <= .005 * scale)))
            decision.update(added_floor_cells=new_floor, added_camera_frames=new_cameras)
            if any(band is None for band in change.get("returns", ())) and new_floor < 3 and not new_cameras:
                decision["reason"] = "insufficient_evidence_in_added_space"
                continue
        error = _opening_conflict(polygon, change["edges"], height, openings)
        if error:
            decision["opening_conflict"] = error
            continue
        supported.append((change, decision))

    # Keep competing non-overlapping combinations so a locally strong wall
    # does not prevent another edit that is needed to contain the trajectory.
    layouts = [(0., int(np.count_nonzero(~prior_cameras)), [], baseline, edges)]
    for change, decision in supported:
        extensions = []
        for total, _, accepted, _, _ in layouts:
            if single_wall and accepted:
                continue
            trial = [*accepted, (change, decision)]
            polygon = combine_perimeters(baseline, [item["polygon"] for item, _ in trial])
            if polygon is None or np.any(np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1) <= min_wall_span):
                continue
            outside = _outside_distance(cameras, polygon) > camera_tolerance
            if np.any(prior_cameras & outside):
                continue
            if np.count_nonzero(old_floor & (_outside_distance(floor, polygon) > .12 * scale)) > max_floor_loss:
                continue
            trial_edges = change["edges"]
            if accepted:
                references = perimeter_segments(baseline, edges)
                for item, _ in trial:
                    references.extend(perimeter_segments(item["polygon"], item["edges"]))
                trial_edges = label_perimeter(polygon, references)
            if _opening_conflict(polygon, trial_edges, height, openings):
                continue
            extensions.append((total + score(change), int(outside.sum()), trial, polygon, trial_edges))
        layouts = sorted([*layouts, *extensions], key=lambda item: (item[1], -item[0]))[:8]
        if not any(not item[2] for item in layouts):
            layouts.append((0., int(np.count_nonzero(~prior_cameras)), [], baseline, edges))

    _, outside, accepted, polygon, chosen_edges = layouts[0]
    if outside:
        return baseline, edges, [], bands, decisions
    for _, decision in accepted:
        decision["selected"] = True
    return polygon, chosen_edges, [change for change, _ in accepted], bands, decisions


def fit_room_layout(bounds, height, observations, floor_points, camera_centers, openings):
    """Keep the original single-wall fitter interface for existing callers."""
    polygon, edges, changes, bands, decisions = fit_room_perimeter(
        bounds, height, observations, floor_points, camera_centers, openings, single_wall=True,
    )
    return polygon, edges, changes[0] if changes else None, bands, decisions


def _solid(points, z0, z1, material, tile_size, wall_axis=None):
    import mapbox_earcut

    points = np.ascontiguousarray(points, dtype=np.float64)
    triangles = mapbox_earcut.triangulate_float64(
        points, np.array([len(points)], dtype=np.uint32),
    ).reshape(-1, 3)
    mesh = trimesh.creation.extrude_triangulation(points, triangles, z1 - z0)
    mesh.apply_translation((0., 0., z0))
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("Room shell piece must be a watertight solid")
    vertices = np.asarray(mesh.vertices)[mesh.faces].reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)
    uv = vertices[:, :2] if wall_axis is None else vertices[:, [1 - wall_axis, 2]]
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv / tile_size, material=material)
    return mesh


def build_room_shell(polygon, edges, height, floor_thickness, wall_thickness,
                     floor_material, wall_material, floor_tile, wall_tile, openings):
    """Build joined wall solids and extrude floor and ceiling from the same polygon."""
    sizes = np.array([height, floor_thickness, wall_thickness, floor_tile, wall_tile])
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Room height, thickness and texture tile sizes must be positive")
    if polygon.shape != (len(edges), 2) or not np.isfinite(polygon).all():
        raise ValueError("Expected one finite XY vertex per room edge")
    next_points = np.roll(polygon, -1, axis=0)
    tangents = next_points - polygon
    lengths = np.linalg.norm(tangents, axis=1)
    if np.any(lengths <= 2 * wall_thickness):
        raise ValueError("A wall edge is shorter than twice its thickness")
    tangents /= lengths[:, None]
    normals = tangents[:, ::-1] * [-1, 1]
    if not np.allclose((normals * np.roll(normals, 1, axis=0)).sum(axis=1), 0):
        raise ValueError("Adjacent room walls must be orthogonal")
    outer = polygon - wall_thickness * (normals + np.roll(normals, 1, axis=0))
    ceiling_material = trimesh.visual.material.PBRMaterial(
        name="ceiling_plaster", baseColorFactor=[219, 217, 210, 255], roughnessFactor=.95,
    )
    meshes = {
        "floor": _solid(polygon, -floor_thickness, 0., floor_material, floor_tile),
        "ceiling": _solid(polygon, height, height + floor_thickness, ceiling_material, floor_tile),
    }
    wall_records = []
    unknown_walls = {opening["wall_id"] for opening in openings} - {wall_id for wall_id, _ in edges}
    if unknown_walls:
        raise ValueError(f"Openings reference unknown wall segments: {sorted(unknown_walls)}")
    for index, ((wall_id, source), start, end, normal) in enumerate(zip(edges, polygon, next_points, normals)):
        axis = int(np.argmax(np.abs(normal)))
        along = 1 - axis
        u0, u1 = sorted((start[along], end[along]))
        outer0, outer1 = outer[index], outer[(index + 1) % len(outer)]
        if start[along] > end[along]:
            outer0, outer1 = outer1, outer0
        holes = [item for opening in openings
                 if (item := _validate_opening(opening, wall_id, (u0, u1), height)) is not None]
        us = sorted({u0, u1, *(u for hole in holes for u in hole["horizontal_bounds"])})
        zs = sorted({0., height, *(z for hole in holes for z in hole["vertical_bounds"])})
        nodes = []
        pieces = []
        for a, b in zip(us, us[1:]):
            if b - a <= trimesh.constants.tol.merge:
                continue
            p0, p1 = start.copy(), start.copy()
            p0[along], p1[along] = a, b
            q0 = outer0 if a == u0 else p0 - wall_thickness * normal
            q1 = outer1 if b == u1 else p1 - wall_thickness * normal
            quad = np.array([p0, p1, q1, q0])
            for c, d in zip(zs, zs[1:]):
                if d - c <= trimesh.constants.tol.merge:
                    continue
                u, z = (a + b) / 2, (c + d) / 2
                if any(hole["horizontal_bounds"][0] < u < hole["horizontal_bounds"][1]
                       and hole["vertical_bounds"][0] < z < hole["vertical_bounds"][1] for hole in holes):
                    continue
                name = f"wall_{index}_piece_{len(nodes):03d}" if holes else f"wall_{index}"
                nodes.append(name)
                meshes[name] = _solid(quad, c, d, wall_material, wall_tile, wall_axis=axis)
                pieces.append({"name": name, "bounds": meshes[name].bounds.tolist(), "span": [float(a), float(b)]})
        if not pieces:
            raise ValueError(f"Openings remove the entire {wall_id} wall")
        wall_records.append({"id": wall_id, "source": source, "start": start.tolist(), "end": end.tolist(),
                             "inward": normal.tolist(), "nodes": nodes, "openings": holes, "pieces": pieces,
                             "wall_id": wall_id, "axis": "xy"[axis], "span": [float(u0), float(u1)],
                             "inner_plane_position": float(start[axis]), "bottom_z": 0., "height_m": height,
                             "bounds": np.stack([np.min([meshes[n].bounds[0] for n in nodes], axis=0),
                                                 np.max([meshes[n].bounds[1] for n in nodes], axis=0)]).tolist()})
    return meshes, wall_records


def create_layout_shell(layout, height, height_source, floor_info, floor_material,
                        wall_material_dir, wall_thickness, wall_tile, openings):
    """Build the active floor, ceiling and walls, with the regular export metadata."""
    from src.wall_generation import _wall_material

    polygon = np.asarray(layout["footprint_xy"], dtype=np.float64)
    edges = [(wall["id"], wall["source"]) for wall in layout["walls"]]
    meshes, walls = build_room_shell(
        polygon, edges, height, floor_info["thickness_m"], wall_thickness,
        floor_material, _wall_material(wall_material_dir), floor_info["tile_size_m"], wall_tile, openings,
    )
    return meshes, {
        "material_directory": str(wall_material_dir), "coordinate_system": "internal_z_up",
        "wall_alignment": "inner_faces_match_floor_perimeter", "height_source": height_source,
        "height_m": height, "thickness_m": wall_thickness, "tile_size_m": wall_tile,
        "floor_xy_bounds": meshes["floor"].bounds[:, :2].tolist(), "footprint_xy": polygon.tolist(),
        "wall_count": len(walls), "wall_mesh_count": sum(len(wall["nodes"]) for wall in walls),
        "textures": ["Color", "NormalGL", "Roughness"], "walls": walls,
        "openings": [opening for wall in walls for opening in wall["openings"]],
    }
