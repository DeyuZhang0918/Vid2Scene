"""Rebuild a room shell with orthogonal wall and corner changes from cached RGB-D."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metric_scale import load_shell_mask_cache
from src.room_layout import (
    build_room_shell, fit_room_perimeter, perimeter_segments, wall_change_report,
    wall_step_config, wall_step_observation,
)


Z_TO_Y = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])
SHELL_NAMES = re.compile(r"floor|ceiling|wall_\d+(?:_piece_\d+)?")


def _json(source, name):
    return json.loads((source / (name + ".json")).read_text())


def _pixels_to_world(depth, mask, k, e, limit):
    y, x = np.nonzero(mask & (depth > 0))
    if len(y) > limit:
        ids = np.linspace(0, len(y) - 1, limit, dtype=int)
        y, x = y[ids], x[ids]
    pixels = np.column_stack((x, y, np.ones(len(y))))
    rays = np.linalg.solve(k, pixels.T).T
    return (rays * depth[y, x, None]) @ e[:3, :3] - e[:3, 3] @ e[:3, :3]


def _load_evidence(source, height):
    masks = load_shell_mask_cache(source)
    if masks is None:
        raise FileNotFoundError("Expected saved metric_scale/room_shell_masks.npz")
    records = defaultdict(lambda: {"wall": [], "floor": []})
    for kind in ("wall", "floor"):
        for record in masks[kind]:
            records[record["frame_id"]][kind].append(record["mask"])
    scale = height / 2.5
    config = wall_step_config(scale)
    kernel = np.ones((7, 7), np.uint8)
    observations, floors, cameras = [], [], []
    for path in sorted((source / "extrinsics").glob("*.txt"), key=lambda p: int(p.stem)):
        frame = int(path.stem)
        e = np.loadtxt(path)
        center = -e[:3, :3].T @ e[:3, 3]
        cameras.append(center)
        if frame not in records:
            continue
        depth_path = source / "depth" / f"{frame}.png"
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16:
            raise ValueError(f"Expected uint16 reconstruction depth in {depth_path}")
        depth = depth.astype(float) / 1000
        k_path = source / "intrinsics" / f"{frame}.txt"
        k = np.loadtxt(k_path if k_path.is_file() else source / "intrinsic.txt")
        for mask in records[frame]["wall"]:
            points = _pixels_to_world(depth, cv2.erode(mask.astype(np.uint8), kernel).astype(bool), k, e, 5000)
            observation = wall_step_observation(points, center, frame, config)
            if observation is not None:
                observations.append(observation)
        for mask in records[frame]["floor"]:
            points = _pixels_to_world(depth, mask, k, e, 600)
            floors.append(points[np.abs(points[:, 2]) <= .075 * scale])
    if not cameras or not floors:
        raise ValueError("Cached camera trajectory and observed floor points are required")
    floor = np.concatenate(floors)
    _, unique = np.unique(np.rint(floor[:, :2] / (.075 * scale)), axis=0, return_index=True)
    return observations, floor[unique], np.array(cameras)


def _compare_plane(observations, front, interval, prior):
    axis = front.axis
    lo, hi = interval
    # Keep masks centered on the step interval and with most of their extent
    # inside it. Selection uses only horizontal extent and normal, never depth
    # distance to either tested plane.
    candidates = [
        obs for obs in observations
        if obs["axis"] == axis and obs["inward"] == front.inward
        and lo < np.mean(obs["span"]) < hi
        and max(0., min(hi, obs["span"][1]) - max(lo, obs["span"][0]))
        >= .65 * (obs["span"][1] - obs["span"][0])
    ]
    if not candidates:
        return {"wall_observations": 0}
    positions = np.asarray([obs["position"] for obs in candidates])
    return {"wall_observations": len(candidates),
            "frames": sorted({obs["frame_id"] for obs in candidates}),
            "baseline_median_plane_offset": float(np.median(np.abs(positions - prior))),
            "fitted_median_plane_offset": float(np.median(np.abs(positions - front.position)))}


def _held_out(observations, change, bounds):
    if change["location"] == "wall":
        front = change["front"]
        return _compare_plane(observations, front, change["limits"], bounds[int(front.inward < 0), front.axis])
    return {"faces": [
        _compare_plane(observations, face, np.asarray(change["bounds_xy"])[:, 1 - face.axis],
                       bounds[int(change["sides"][face.axis].endswith("max")), face.axis])
        for face in change["faces"]
    ]}


def _plot_layout(output, bounds, polygon, walls, bands, floor, cameras, changes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (full, zoom) = plt.subplots(1, 2, figsize=(12, 8), layout="constrained")
    lo, hi = bounds
    old = np.array([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]), (lo[0], lo[1])])
    for ax in (full, zoom):
        ax.scatter(*floor[:, :2].T, s=3, alpha=.32, color="#abaec0", label="Observed floor")
        ax.plot(*cameras[:, :2].T, color="#4081c7", lw=1.1, alpha=.8, label="Captured trajectory")
        ax.plot(*old.T, color="#1c2535", ls="--", lw=1.4, alpha=.65, label="Previous rectangle")
        ax.fill(*polygon.T, color="#6fd8b0", alpha=.09)
        for band in bands:
            points = np.column_stack((np.repeat(band.position, 2), band.span))
            if band.axis == 1:
                points = points[:, ::-1]
            ax.plot(*points.T, color="#9256d4", alpha=.32, lw=2)
        ax.plot([], [], color="#9256d4", alpha=.5, lw=2, label="Multi-view wall evidence")
        for wall in walls:
            inferred = wall["source"] == "inferred_return"
            ax.plot(*np.array([wall["start"], wall["end"]]).T,
                    color="#dd8529" if inferred else "#087c64", ls="--" if inferred else "-", lw=2.4)
        ax.plot([], [], color="#087c64", lw=2.4, label="New shell")
        if any(wall["source"] == "inferred_return" for wall in walls):
            ax.plot([], [], color="#dd8529", ls="--", lw=2.4, label="Inferred return")
        ax.set(aspect="equal", xlabel="X (scene units)", ylabel="Y (scene units)")
        ax.grid(alpha=.14)
    full.set(title="Room perimeter")
    full.legend(loc="upper right", fontsize=8, framealpha=.95)
    if changes:
        boxes = np.asarray([change["bounds_xy"] for change in changes])
        limits = np.stack([boxes[:, 0].min(axis=0) - .6, boxes[:, 1].max(axis=0) + .6])
        zoom.set(xlim=limits[:, 0], ylim=limits[:, 1], title="Wall and corner changes")
    else:
        zoom.set(title="Rectangular fallback")
    fig.savefig(output, dpi=140)
    plt.close(fig)


def _export(scene, path):
    temp = path.with_suffix(".tmp.glb")
    scene.export(temp)
    temp.replace(path)


def _keeps_opening_planes(original, polygon, edges, openings):
    old_segments = {wall["id"]: wall for wall in original}
    new_segments = {wall["id"]: wall for wall in perimeter_segments(polygon, edges)}
    for opening in openings:
        old, new = old_segments.get(opening["wall_id"]), new_segments.get(opening["wall_id"])
        if old is None or new is None:
            return False
        normal = np.asarray(old["inward"])
        if not np.allclose(normal, new["inward"]) or abs((np.asarray(new["start"]) - old["start"]) @ normal) > 1e-6:
            return False
    return True


def rebuild(source, destination):
    room = _json(source, "room_bounds_estimate")["final_bounds"]
    bounds = np.array([room["lo"], room["hi"]], dtype=float)
    height_report = _json(source, "room_height_estimate")
    height = float(height_report["height"])
    floor_info = _json(source, "floor_material")
    wall_info = _json(source, "wall_material")
    openings = wall_info.get("openings") or []
    observations, floor, cameras = _load_evidence(source, height)
    train = [obs for obs in observations if obs["frame_id"] % 5 != 2]
    test = [obs for obs in observations if obs["frame_id"] % 5 == 2]
    polygon, edges, changes, bands, decisions = fit_room_perimeter(
        bounds, height, train, floor, cameras, openings, wall_thickness=float(wall_info["thickness_m"]),
    )
    preserve_layout = bool(wall_info.get("footprint_xy")) and (
        not changes or not _keeps_opening_planes(wall_info["walls"], polygon, edges, openings)
    )
    if preserve_layout:
        polygon = np.asarray(wall_info["footprint_xy"])
        edges = [(wall["id"], wall["source"]) for wall in wall_info["walls"]]
        changes = []
        for decision in decisions:
            decision["selected"] = False

    scene = trimesh.load(source / "final_scene.glb", force="scene", process=False)
    floor_material = scene.geometry[scene.graph["floor"][1]].visual.material
    old_walls = [node for node in scene.graph.nodes_geometry if node.startswith("wall_") and SHELL_NAMES.fullmatch(node)]
    if not old_walls:
        raise ValueError("No existing wall material to reuse")
    wall_material = scene.geometry[scene.graph[old_walls[0]][1]].visual.material
    meshes, walls = build_room_shell(
        polygon, edges, height, float(floor_info["thickness_m"]), float(wall_info["thickness_m"]),
        floor_material, wall_material, float(floor_info["tile_size_m"]),
        float(wall_info["tile_size_m"]), openings,
    )
    shell = trimesh.Scene()
    for name, mesh in meshes.items():
        shell.add_geometry(mesh, node_name=name, geom_name=name)
    shell.apply_transform(Z_TO_Y)

    destination.mkdir(parents=True, exist_ok=True)
    scene.delete_geometry([scene.graph[node][1] for node in scene.graph.nodes_geometry if SHELL_NAMES.fullmatch(node)])
    object_nodes = set(scene.graph.nodes_geometry)
    for name, mesh in meshes.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name, transform=Z_TO_Y)
    if set(scene.graph.nodes_geometry) != object_nodes | set(meshes):
        raise ValueError("Shell rebuild changed the set of carried-over object nodes")

    geometry_reports = [wall_change_report(change) for change in changes]
    comparisons = [_held_out(test, change, bounds) for change in changes]
    single_step = len(changes) == 1 and changes[0]["location"] == "wall"
    report = {
        "status": "existing_layout_preserved" if preserve_layout else ("wall_step_fitted" if changes else "rectangular_fallback"),
        "source_scene": str(source), "coordinate_system": "internal_z_up", "glb_coordinates": "y_up",
        "input_frame_count": len(cameras), "floor_evidence_cells": len(floor),
        "old_bounds": bounds.tolist(), "footprint_xy": polygon.tolist(),
        "height": height, "height_source": height_report["source"], "walls": walls,
        "wall_step": geometry_reports[0] if single_step else None,
        "wall_steps": geometry_reports, "candidate_checks": decisions,
        "training_observations": len(train), "held_out_observations": len(test),
        "held_out_front_comparison": comparisons[0] if single_step else {},
        "held_out_wall_changes": comparisons,
        "preserved_object_mesh_nodes": len(object_nodes),
    }
    from src.scene_agent.state import apply_room_layout, build_scene_state, read_json, write_json_atomic
    from src.scene_structure_graph import build_scene_structure_graph, write_scene_structure_graph

    state = read_json(source / "scene_state.json") or build_scene_state(source)
    apply_room_layout(state, report, scene)
    if state.get("secondary_contacts"):
        from src.physical_contacts import assess_secondary_contacts, world_meshes

        contacts, issues = assess_secondary_contacts(state, world_meshes(scene), state["secondary_contacts"])
        if any(item["enforcement"] == "required" for item in issues):
            raise ValueError(f"Room layout breaks required secondary contacts: {issues}")
        state["secondary_contacts"] = contacts
        report["secondary_contact_issues"] = issues
    graph = build_scene_structure_graph(state)
    _export(shell, destination / "room_shell.glb")
    _export(scene, destination / "room_shell_with_objects.glb")
    report["scene_structure_graph"] = write_scene_structure_graph(destination, graph).name
    write_json_atomic(destination / "room_layout.json", report)
    _plot_layout(destination / "layout_comparison.png", bounds, polygon, walls, bands, floor, cameras, changes)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.scene_dir.resolve() == args.output_dir.resolve():
        parser.error("Use a separate output directory for the room layout")
    report = rebuild(args.scene_dir.resolve(), args.output_dir.resolve())
    print(json.dumps({key: report[key] for key in ("status", "wall_steps", "held_out_wall_changes")}, indent=2))


if __name__ == "__main__":
    main()
