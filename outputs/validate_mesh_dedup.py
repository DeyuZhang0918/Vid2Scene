#!/usr/bin/env python3
"""Offline validation for post-SAM3D mesh deduplication.

This script replays the planned "deduplicate after SAM3D reconstruction" stage
on already-generated ``sam3d_results.pkl`` files.  It does not touch the
pipeline and does not need a GPU: it only loads the raw SAM3D meshes/layout
transforms, samples their world-space surfaces, and evaluates same-category
overlap.  The production integration will use the same geometric test from
``src/mesh_deduplication.py``; here the per-instance optimal-view mask
(``replacements/{slug}/instance_mask.npy``) is used as the mask-support proxy
for keeper selection, whereas the pipeline will use full-tracklet mask
statistics.

Usage:
    python outputs/validate_mesh_dedup.py \
        outputs/new_batch_stage35_v3/hallway \
        outputs/new_batch_stage35_v3/icl_living_room
"""

import argparse
import json
import os
import pickle
from dataclasses import asdict, dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass
class DedupConfig:
    samples: int = 8000
    seed: int = 0
    # Pairs whose normalized centroid distance exceeds this are not considered.
    scan_centroid_ratio: float = 1.2
    # Merge gates.
    centroid_ratio: float = 0.35
    aabb_overlap_min: float = 0.5
    hull_containment_min: float = 0.5
    nn_tolerance_ratio: float = 0.10
    nn_fraction_min: float = 0.5


def _slug(category, index):
    return f"{category.replace(' ', '_')}_{index}"


def _load_mask_support(scene_dir, category, index):
    """Optimal-view mask pixel count, used as a mask-support proxy offline."""
    path = os.path.join(scene_dir, "replacements", _slug(category, index), "instance_mask.npy")
    if not os.path.isfile(path):
        return 0
    try:
        return int(np.load(path).astype(bool).sum())
    except Exception:
        return 0


def sample_scene(scene_dir, cfg):
    """Return per-instance world-space samples and descriptors."""
    pkl_path = os.path.join(scene_dir, "sam3d_results.pkl")
    with open(pkl_path, "rb") as f:
        results = pickle.load(f)

    instances = []
    for category, items in results.items():
        for index, item in enumerate(items):
            mesh = item["original_mesh"]
            T = np.asarray(item["T"], dtype=np.float64)
            np.random.seed(cfg.seed)
            local_pts, _ = trimesh.sample.sample_surface(mesh, cfg.samples)
            world = (T @ np.c_[local_pts, np.ones(len(local_pts))].T).T[:, :3]
            lo, hi = world.min(0), world.max(0)
            instances.append({
                "instance_id": f"{category}:{index}",
                "category": category,
                "index": index,
                "points": world,
                "centroid": world.mean(0),
                "lo": lo,
                "hi": hi,
                "size": float(np.max(hi - lo)),
                "aabb_volume": float(np.prod(hi - lo)),
                "mesh_area": float(mesh.area) if hasattr(mesh, "area") else 0.0,
                "vertex_count": int(len(mesh.vertices)),
                "mask_support": _load_mask_support(scene_dir, category, index),
            })
    return instances


def pair_metrics(a, b):
    """Geometric comparison of two world-space sampled instances."""
    centroid_dist = float(np.linalg.norm(a["centroid"] - b["centroid"]))
    max_size = max(a["size"], b["size"])
    centroid_ratio = centroid_dist / max_size if max_size > 0 else float("inf")

    tol = max_size * 0.10
    tree_a = cKDTree(a["points"])
    tree_b = cKDTree(b["points"])
    dist_a, _ = tree_b.query(a["points"])
    dist_b, _ = tree_a.query(b["points"])

    inter_lo = np.maximum(a["lo"], b["lo"])
    inter_hi = np.minimum(a["hi"], b["hi"])
    inter_volume = float(np.prod(np.maximum(0.0, inter_hi - inter_lo)))
    smaller_volume = min(a["aabb_volume"], b["aabb_volume"])
    aabb_overlap = inter_volume / smaller_volume if smaller_volume > 0 else 0.0

    if a["aabb_volume"] <= b["aabb_volume"]:
        smaller, larger = a, b
    else:
        smaller, larger = b, a
    hull = trimesh.convex.convex_hull(larger["points"])
    hull_fraction = float(np.mean(hull.contains(smaller["points"])))

    return {
        "centroid_dist": centroid_dist,
        "centroid_ratio": centroid_ratio,
        "max_size": max_size,
        "tolerance": tol,
        "median_nn_a_to_b": float(np.median(dist_a)),
        "median_nn_b_to_a": float(np.median(dist_b)),
        "nn_fraction_a_to_b": float(np.mean(dist_a < tol)),
        "nn_fraction_b_to_a": float(np.mean(dist_b < tol)),
        "aabb_overlap": float(aabb_overlap),
        "hull_containment": hull_fraction,
        "smaller_instance": smaller["instance_id"],
        "larger_instance": larger["instance_id"],
        "smaller_nn_fraction": float(
            np.mean((dist_a if smaller is a else dist_b) < tol)
        ),
    }


def decide(metrics, cfg):
    """Return (should_merge, reason). Same-category is enforced by the caller."""
    if metrics["centroid_ratio"] >= cfg.centroid_ratio:
        return False, f"centroid_ratio={metrics['centroid_ratio']:.3f} >= {cfg.centroid_ratio}"
    if metrics["aabb_overlap"] < cfg.aabb_overlap_min:
        return False, f"aabb_overlap={metrics['aabb_overlap']:.2f} < {cfg.aabb_overlap_min}"
    hull_ok = metrics["hull_containment"] >= cfg.hull_containment_min
    nn_ok = metrics["smaller_nn_fraction"] >= cfg.nn_fraction_min
    if not (hull_ok or nn_ok):
        return False, (
            f"hull={metrics['hull_containment']:.2f} < {cfg.hull_containment_min} and "
            f"nn={metrics['smaller_nn_fraction']:.2f} < {cfg.nn_fraction_min}"
        )
    reason = "hull" if hull_ok else "nn"
    return True, (
        f"centroid_ratio={metrics['centroid_ratio']:.3f}, "
        f"aabb_overlap={metrics['aabb_overlap']:.2f}, "
        f"hull={metrics['hull_containment']:.2f}, "
        f"nn_smaller={metrics['smaller_nn_fraction']:.2f} ({reason})"
    )


def quality_key(inst):
    return (inst["mask_support"], inst["mesh_area"])


def plan_scene(scene_dir, cfg):
    instances = sample_scene(scene_dir, cfg)
    n = len(instances)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    pairs = []
    excluded_pairs = []
    cross_category_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = instances[i], instances[j]
            dist = float(np.linalg.norm(a["centroid"] - b["centroid"]))
            ratio = dist / max(a["size"], b["size"])
            if a["category"] != b["category"]:
                # Informational only: nearest cross-category pairs are useful to
                # show why category isolation is required (e.g. bag on bench).
                if ratio < 0.5:
                    cross_category_pairs.append({
                        "a": a["instance_id"],
                        "b": b["instance_id"],
                        "centroid_ratio": ratio,
                        "centroid_dist": dist,
                    })
                continue
            if ratio > cfg.scan_centroid_ratio:
                if ratio <= 2.0:
                    excluded_pairs.append({
                        "a": a["instance_id"],
                        "b": b["instance_id"],
                        "centroid_ratio": ratio,
                        "centroid_dist": dist,
                        "reason": f"centroid_ratio > scan threshold {cfg.scan_centroid_ratio}",
                    })
                continue
            metrics = pair_metrics(a, b)
            merge, reason = decide(metrics, cfg)
            pairs.append({
                "a": a["instance_id"],
                "b": b["instance_id"],
                "metrics": metrics,
                "merge": bool(merge),
                "reason": reason,
            })
            if merge:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    removed_ids = set()
    merged_groups = []
    for members in groups.values():
        if len(members) < 2:
            continue
        keeper = max(members, key=lambda k: quality_key(instances[k]))
        keeper_id = instances[keeper]["instance_id"]
        removed = [instances[k]["instance_id"] for k in members if k != keeper]
        merged_groups.append({
            "instances": [instances[k]["instance_id"] for k in members],
            "keeper": keeper_id,
            "keeper_quality": quality_key(instances[keeper]),
            "removed": removed,
            "removed_quality": [quality_key(instances[k]) for k in members if k != keeper],
        })
        removed_ids.update(removed)

    # Rebuild per-category ordering after removals and record old -> new ids.
    kept_by_category = {}
    kept_id_mapping = {}
    for cat in dict.fromkeys(inst["category"] for inst in instances):
        for inst in [ins for ins in instances if ins["category"] == cat]:
            if inst["instance_id"] in removed_ids:
                continue
            new_id = f"{cat}:{len(kept_by_category.get(cat, []))}"
            kept_by_category.setdefault(cat, []).append(inst)
            kept_id_mapping[inst["instance_id"]] = new_id

    removed_mapping = {}
    for group in merged_groups:
        keeper_final_id = kept_id_mapping[group["keeper"]]
        group["keeper_final_id"] = keeper_final_id
        for old_id in group["removed"]:
            removed_mapping[old_id] = keeper_final_id

    report = {
        "scene_dir": os.path.abspath(scene_dir),
        "notes": (
            "Offline replay of post-SAM3D mesh dedup. Keeper quality here uses the "
            "retained optimal-view mask pixel count as a mask-support proxy; the "
            "pipeline will use the optimal-frame mask area first and total tracklet "
            "mask pixels as a tie-break."
        ),
        "config": asdict(cfg),
        "instances_before": _counts(instances),
        "instances_after": {cat: len(v) for cat, v in kept_by_category.items()},
        "pairs": pairs,
        "same_category_excluded_pairs": excluded_pairs,
        "cross_category_near_pairs": cross_category_pairs,
        "merged_groups": merged_groups,
        "kept_id_mapping": kept_id_mapping,
        "removed_id_mapping": removed_mapping,
        "instance_quality": {
            inst["instance_id"]: {
                "mask_support": inst["mask_support"],
                "mesh_area": round(inst["mesh_area"], 6),
                "vertex_count": inst["vertex_count"],
                "size": round(inst["size"], 4),
            }
            for inst in instances
        },
    }
    return report


def _counts(instances):
    counts = {}
    for inst in instances:
        counts[inst["category"]] = counts.get(inst["category"], 0) + 1
    return counts


def print_report(report):
    print(f"\n=== {report['scene_dir']}")
    print(f"instances before: {report['instances_before']}")
    print(f"instances after : {report['instances_after']}")

    if report["pairs"]:
        print("\nSame-category candidate pairs:")
        print(f"  {'pair':50s} {'dn':>6s} {'aabb':>6s} {'hull':>6s} "
              f"{'nn_small':>8s} {'decision':>8s}")
        for pair in report["pairs"]:
            m = pair["metrics"]
            decision = "MERGE" if pair["merge"] else "keep"
            print(f"  {pair['a'] + ' vs ' + pair['b']:50s} "
                  f"{m['centroid_ratio']:6.3f} {m['aabb_overlap']:6.2f} "
                  f"{m['hull_containment']:6.2f} {m['smaller_nn_fraction']:8.2f} "
                  f"{decision:>8s}")
            print(f"      {'-> merge: ' if pair['merge'] else '-> no: '}{pair['reason']}")
    else:
        print("\nSame-category candidate pairs: none")

    if report["same_category_excluded_pairs"]:
        print("\nSame-category pairs excluded by the centroid scan threshold:")
        for pair in report["same_category_excluded_pairs"]:
            print(f"  {pair['a']:18s} vs {pair['b']:18s} "
                  f"dn={pair['centroid_ratio']:.3f} dist={pair['centroid_dist']:.3f} m")

    if report["cross_category_near_pairs"]:
        print("\nCross-category close pairs (informational; never merged here):")
        for pair in report["cross_category_near_pairs"]:
            print(f"  {pair['a']:18s} vs {pair['b']:18s} "
                  f"dn={pair['centroid_ratio']:.3f} dist={pair['centroid_dist']:.3f} m")

    if report["merged_groups"]:
        print("\nMerge decisions:")
        for group in report["merged_groups"]:
            keeper_q = group["keeper_quality"]
            removed_q = group["removed_quality"]
            print(f"  keep {group['keeper']:18s} (mask_support={keeper_q[0]}, "
                  f"mesh_area={keeper_q[1]:.4f})")
            for old_id, old_q in zip(group["removed"], removed_q):
                print(f"    remove {old_id:15s} (mask_support={old_q[0]}, "
                      f"mesh_area={old_q[1]:.4f})")
        print("\nID mapping for downstream stages (old id -> final id):")
        for group in report["merged_groups"]:
            keeper = group["keeper"]
            keeper_final = group["keeper_final_id"]
            note = "" if keeper == keeper_final else f"  [reindexed {keeper} -> {keeper_final}]"
            print(f"  kept    {keeper:16s} -> {keeper_final:16s}{note}")
            for old_id in group["removed"]:
                print(f"  removed {old_id:16s} -> merged into keeper "
                      f"{keeper} (final id {keeper_final})")
        print("  other instances keep their ids:")
        for old, new in report["kept_id_mapping"].items():
            if any(old in group["instances"] for group in report["merged_groups"]):
                continue
            print(f"  kept    {old:16s} -> {new:16s}")
    else:
        print("\nMerge decisions: none")


def main():
    parser = argparse.ArgumentParser(description="Offline post-SAM3D mesh dedup validation")
    parser.add_argument("scene_dirs", nargs="+", help="Completed output dirs containing sam3d_results.pkl")
    parser.add_argument("--report_dir", default=os.path.join("outputs", "mesh_dedup_offline"))
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--centroid_ratio", type=float, default=0.35)
    parser.add_argument("--aabb_overlap_min", type=float, default=0.5)
    parser.add_argument("--hull_containment_min", type=float, default=0.5)
    parser.add_argument("--nn_fraction_min", type=float, default=0.5)
    args = parser.parse_args()

    cfg = DedupConfig(
        samples=args.samples,
        seed=args.seed,
        centroid_ratio=args.centroid_ratio,
        aabb_overlap_min=args.aabb_overlap_min,
        hull_containment_min=args.hull_containment_min,
        nn_fraction_min=args.nn_fraction_min,
    )

    os.makedirs(args.report_dir, exist_ok=True)
    for scene_dir in args.scene_dirs:
        report = plan_scene(scene_dir, cfg)
        print_report(report)
        scene_name = os.path.basename(os.path.normpath(scene_dir))
        out_path = os.path.join(args.report_dir, f"{scene_name}_preview.json")
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nreport: {out_path}")


if __name__ == "__main__":
    main()
