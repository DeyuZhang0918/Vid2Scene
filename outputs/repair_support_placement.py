"""Re-run one object-support placement on an exported scene.

Stage 5 normally places supported objects while the pipeline still has their
full instance meshes and transforms. This utility applies the same surface-based
placement to a finished ``final_scene.glb``: it rebuilds the world-space parts of
the target/support from the exported node graph, recomputes the support surfaces
with ``src.support_surfaces``, and rewrites the target nodes with the new
translation. It is useful for repairing one placement without re-running the GPU
stages (for example after adjusting the surface-choice logic).

Usage:
    python outputs/repair_support_placement.py outputs/<scene> pillow:2 --surface seat_cushion_left#0
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh

from src.replacement.sand3d_asset import GLB_TO_ZUP
from src.support_surfaces import (
    bottom_footprint,
    choose_surface,
    extract_surfaces,
    place_on_surface,
    scored_candidates,
)

ZUP_TO_GLB = np.linalg.inv(GLB_TO_ZUP)
PART_PATTERN = re.compile(r"^.+?_p\d+_(.+)$")


def safe_id(instance_id):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", instance_id)


def instance_prefix(instance_id):
    category, index = instance_id.rsplit(":", 1)
    return f"{category}_{index}_p"


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def collect_parts(scene, prefix):
    parts = []
    for node in scene.graph.nodes_geometry:
        if not node.startswith(prefix):
            continue
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(GLB_TO_ZUP @ np.asarray(transform, dtype=np.float64))
        match = PART_PATTERN.match(node)
        name = match.group(1) if match else node
        parts.append({"name": name, "node": node, "mesh": mesh})
    return parts


def bake_scene(scene, overrides):
    """Bake every node's glTF-world matrix into its mesh and return a new scene."""
    rebuilt = trimesh.Scene()
    used = set()
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        matrix = np.asarray(overrides.get(node, transform), dtype=np.float64)
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(matrix)
        base = node or geometry_name
        name = base
        suffix = 0
        while name in used:
            suffix += 1
            name = f"{base}_{suffix}"
        used.add(name)
        rebuilt.add_geometry(mesh, geom_name=name, node_name=name)
    return rebuilt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("target_id")
    parser.add_argument("--surface", default=None, help="support surface id; defaults to the assigned id in support_placements.json")
    parser.add_argument("--sink", type=float, default=0.0)
    parser.add_argument("--max-xy-shift", type=float, default=0.30)
    parser.add_argument("--min-overlap", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir).resolve()
    glb_path = scene_dir / "final_scene.glb"
    placements = read_json(scene_dir / "support_placements.json", {}) or {}
    if args.target_id not in placements:
        raise SystemExit(f"no support placement for {args.target_id}")
    record = placements[args.target_id]
    support_id = record.get("support_instance_id")
    if not support_id:
        raise SystemExit(f"placement has no support_instance_id: {record}")
    surface_id = args.surface or record.get("assigned_surface_id")

    scene = trimesh.load(glb_path, force="scene")
    target_parts = collect_parts(scene, instance_prefix(args.target_id))
    support_parts = collect_parts(scene, instance_prefix(support_id))
    if not target_parts or not support_parts:
        raise SystemExit(f"could not find parts for target={args.target_id} support={support_id}")
    target = {"parts": target_parts, "T": np.eye(4)}
    support = {"parts": support_parts, "T": np.eye(4)}
    target_before = bottom_footprint(target)
    surfaces = extract_surfaces(support)
    candidates = scored_candidates(target_before, surfaces)
    surface = None
    if surface_id:
        surface = next((candidate for candidate in candidates if candidate["id"] == surface_id), None)
        if surface is None:
            # Cluster/index ids can shift; match the part name and nearest z.
            part_name = surface_id.split("#")[0]
            reference_z = None
            for candidate in (record.get("candidates") or []):
                if candidate.get("id") == surface_id:
                    reference_z = candidate.get("z")
            matches = [candidate for candidate in candidates if candidate["part"] == part_name]
            if matches and reference_z is not None:
                surface = min(matches, key=lambda candidate: abs(candidate["z"] - reference_z))
            elif matches:
                surface = matches[0]
    if surface is None:
        surface = choose_surface(candidates, None)
    if surface is None:
        raise SystemExit("no usable support surface candidates on the exported support object")

    _, placement = place_on_surface(
        target, surface, sink=args.sink, xy_snap=True,
        max_xy_shift=args.max_xy_shift,
        min_overlap_for_no_snap=args.min_overlap,
    )
    delta_internal = np.asarray(target["T"], dtype=np.float64)
    print("chosen surface:", surface["id"], "z", surface["z_use"])
    print("placement:", json.dumps(placement, indent=2)[:1200])
    if args.dry_run:
        return
    delta_glb = ZUP_TO_GLB @ delta_internal @ GLB_TO_ZUP
    overrides = {}
    for part in target_parts:
        node = part["node"]
        transform, _ = scene.graph[node]
        overrides[node] = delta_glb @ np.asarray(transform, dtype=np.float64)
    backup = scene_dir / "final_scene_pre_repair.glb"
    if not backup.is_file():
        shutil.copy2(glb_path, backup)
    rebuilt = bake_scene(scene, overrides)
    rebuilt.export(glb_path)
    print(f"repaired {args.target_id} on {surface['id']}; wrote {glb_path}")

    record = dict(record)
    record["method"] = "surface"
    record["selected_by"] = "dsh_repair"
    record["surface"] = surface
    record["placement"] = placement
    placements[args.target_id] = record
    (scene_dir / "support_placements.json").write_text(json.dumps(placements, indent=2, ensure_ascii=False))
    relationships_path = scene_dir / "instance_relationships.json"
    relationships = read_json(relationships_path, {}) or {}
    if args.target_id in relationships:
        relationships[args.target_id]["support_surface_id"] = surface["id"]
        relationships[args.target_id]["support_surface_part"] = surface["part"]
        relationships[args.target_id]["support_placement_method"] = "surface"
        relationships[args.target_id]["support_new_bottom_z"] = placement["new_bottom_z"]
        relationships_path.write_text(json.dumps(relationships, indent=2, ensure_ascii=False))
    print("updated support_placements.json / instance_relationships.json")


if __name__ == "__main__":
    main()
