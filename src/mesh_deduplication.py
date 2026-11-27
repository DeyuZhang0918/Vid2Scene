"""Post-SAM3D same-category mesh-overlap deduplication.

Stage 2 (``src/sg_deduplication.py``) deduplicates SAM3 tracklets using VGGT
world points back-projected through the masks.  That signal is limited: when a
tracklet only covers the visible part of an object (occlusion, a view change,
or an ID switch), its surface points can be a few centimetres away from the
points of another tracklet of the same physical object, so the point-spacing
based overlap threshold misses the duplicate.  A concrete hallway example:
``office chair:1`` (a chair-back fragment, 5,165 mask pixels in the best view)
and ``office chair:2`` (the complete chair, 29,810 mask pixels) produced two
SAM3D meshes whose centroids were 9.6 cm apart, yet Stage 2 kept both.

After SAM3D every candidate has a *completed* mesh and a world pose ``T``.  Two
duplicate tracklets of the same physical object therefore occupy substantially
the same world volume, even when one mesh is only a fragment.  This module
compares meshes in world space and merges conservative same-category pairs.

The geometry test is deliberately conservative:

* only instances of the **same category** are compared (different categories
  often touch in a scene, e.g. a bag on a bench, and must not be merged);
* candidate pairs have a normalized centroid distance
  ``|c_i - c_j| / max(size_i, size_j) < centroid_ratio``;
* they must additionally overlap in AABB and either place the smaller
  instance's samples inside the larger instance's convex hull or close to its
  surface.

The keeper is the instance with the most mask support (optimal-frame mask area,
then total tracklet mask pixels, then tracklet length), because a partial mask
usually produces a partial, low-quality SAM3D mesh.

This stage runs after ``generate_3d_asset_in_subprocess`` and before Stage 3.5
replacement, so duplicate instances never reach the expensive Seedream/DSH
replacement step.  It writes ``mesh_dedup_report.json`` for audit; the raw
``sam3d_results.pkl`` is kept unchanged, and old->new instance ids are recorded
in the report.
"""

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree


@dataclass(frozen=True)
class MeshDedupConfig:
    """Thresholds for the post-SAM3D mesh-overlap deduplication."""

    samples: int = 8000
    seed: int = 0
    # Pairs farther than this normalized centroid distance are not evaluated.
    scan_centroid_ratio: float = 1.2
    # Merge gates.
    centroid_ratio: float = 0.35
    aabb_overlap_min: float = 0.5
    hull_containment_min: float = 0.5
    nn_tolerance_ratio: float = 0.10
    nn_fraction_min: float = 0.5


def _counts(instances) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for category, items in instances.items():
        counts[category] = len(items)
    return counts


def _mask_quality(masks, optimal_frame_id) -> Tuple[int, int, int]:
    """(optimal-frame mask area, total tracklet mask pixels, tracklet frames)."""
    optimal_area = 0
    total_area = 0
    for frame_data in masks:
        area = int(np.count_nonzero(frame_data["mask"]))
        total_area += area
        if int(frame_data["frame_id"]) == int(optimal_frame_id):
            optimal_area = area
    return optimal_area, total_area, len(masks)


def _sample_world_instance(mesh, T, config: MeshDedupConfig, seed_offset: int):
    """Sample a mesh surface and transform the samples into world coordinates."""
    np.random.seed(config.seed + seed_offset)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    try:
        if len(mesh.faces) > 0:
            local_points, _ = trimesh.sample.sample_surface(mesh, config.samples)
        else:  # degenerate mesh: fall back to vertices
            indices = np.random.choice(
                len(vertices), config.samples, replace=len(vertices) < config.samples
            )
            local_points = vertices[indices]
    except Exception:
        indices = np.random.choice(
            len(vertices), config.samples, replace=len(vertices) < config.samples
        )
        local_points = vertices[indices]
    local_points = np.asarray(local_points, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    world = (T @ np.c_[local_points, np.ones(len(local_points))].T).T[:, :3]
    if len(world) == 0:
        world = (T @ np.c_[vertices, np.ones(len(vertices))].T).T[:, :3]
    return world


def _hull_containment(smaller_points, larger_points) -> float:
    """Fraction of ``smaller_points`` inside the convex hull of ``larger_points``."""
    try:
        hull = ConvexHull(larger_points)
        equations = hull.equations
        inside = np.all(
            smaller_points @ equations[:, :3].T + equations[:, 3] <= 1e-9, axis=1
        )
        return float(np.mean(inside))
    except Exception:
        # QhullError for coplanar/degenerate point sets (e.g. a flat painting).
        return 0.0


def _pair_metrics(first, second, config: MeshDedupConfig) -> Dict[str, float]:
    """World-space comparison of two sampled instances."""
    centroid_dist = float(np.linalg.norm(first["centroid"] - second["centroid"]))
    max_size = max(first["size"], second["size"])
    centroid_ratio = centroid_dist / max_size if max_size > 0 else float("inf")

    tolerance = max_size * config.nn_tolerance_ratio
    tree_first = cKDTree(first["points"])
    tree_second = cKDTree(second["points"])
    dist_first_to_second, _ = tree_second.query(first["points"])
    dist_second_to_first, _ = tree_first.query(second["points"])

    inter_lo = np.maximum(first["lo"], second["lo"])
    inter_hi = np.minimum(first["hi"], second["hi"])
    inter_volume = float(np.prod(np.maximum(0.0, inter_hi - inter_lo)))
    smaller_volume = min(first["aabb_volume"], second["aabb_volume"])
    aabb_overlap = inter_volume / smaller_volume if smaller_volume > 0 else 0.0

    if first["aabb_volume"] <= second["aabb_volume"]:
        smaller, larger = first, second
    else:
        smaller, larger = second, first
    hull_fraction = _hull_containment(smaller["points"], larger["points"])

    nn_fraction_first = float(np.mean(dist_first_to_second < tolerance))
    nn_fraction_second = float(np.mean(dist_second_to_first < tolerance))
    if smaller is first:
        smaller_nn_fraction = nn_fraction_first
    else:
        smaller_nn_fraction = nn_fraction_second

    return {
        "centroid_dist": centroid_dist,
        "centroid_ratio": centroid_ratio,
        "max_size": max_size,
        "tolerance": float(tolerance),
        "median_nn_first_to_second": float(np.median(dist_first_to_second)),
        "median_nn_second_to_first": float(np.median(dist_second_to_first)),
        "nn_fraction_first_to_second": nn_fraction_first,
        "nn_fraction_second_to_first": nn_fraction_second,
        "aabb_overlap": float(aabb_overlap),
        "hull_containment": hull_fraction,
        "smaller_instance": smaller["instance_id"],
        "larger_instance": larger["instance_id"],
        "smaller_nn_fraction": smaller_nn_fraction,
    }


def _decide(metrics: Dict[str, float], config: MeshDedupConfig) -> Tuple[bool, str]:
    """Return ``(should_merge, reason)``; same-category is enforced by the caller."""
    if metrics["centroid_ratio"] >= config.centroid_ratio:
        return False, f"centroid_ratio={metrics['centroid_ratio']:.3f} >= {config.centroid_ratio}"
    if metrics["aabb_overlap"] < config.aabb_overlap_min:
        return False, f"aabb_overlap={metrics['aabb_overlap']:.2f} < {config.aabb_overlap_min}"
    hull_ok = metrics["hull_containment"] >= config.hull_containment_min
    nn_ok = metrics["smaller_nn_fraction"] >= config.nn_fraction_min
    if not (hull_ok or nn_ok):
        return False, (
            f"hull={metrics['hull_containment']:.2f} < {config.hull_containment_min} "
            f"and nn={metrics['smaller_nn_fraction']:.2f} < {config.nn_fraction_min}"
        )
    return True, (
        f"centroid_ratio={metrics['centroid_ratio']:.3f}, "
        f"aabb_overlap={metrics['aabb_overlap']:.2f}, "
        f"hull={metrics['hull_containment']:.2f}, "
        f"nn_smaller={metrics['smaller_nn_fraction']:.2f}"
    )


def _quality_key(instance) -> Tuple[int, int, int, float]:
    return (
        instance["optimal_mask_area"],
        instance["total_mask_area"],
        instance["mask_frames"],
        instance["mesh_area"],
    )


def deduplicate_scene_instances(all_instances, deduplicated_all_masks,
                                all_optimal_frame_ids, config=None, enabled=True,
                                instance_groups=None):
    """Deduplicate SAM3D instances by same-category world-space mesh overlap.

    Args:
        all_instances: category -> list of ``{"original_mesh", "T"}`` dicts
            returned by ``generate_3d_asset_in_subprocess``.
        deduplicated_all_masks: category -> list of per-instance tracklets, each
            a list of ``{"frame_id", "mask"}`` dicts.
        all_optimal_frame_ids: category -> list of optimal frame ids.
        config: optional :class:`MeshDedupConfig`.
        enabled: when False, return the inputs unchanged with ``enabled=False``
            in the report.
        instance_groups: optional category -> per-instance group labels. Only
            same-category instances with the same label can merge; the default
            None preserves the original furniture behavior.

    Returns:
        Tuple ``(all_instances, deduplicated_all_masks, all_optimal_frame_ids,
        report)`` with duplicates removed and instance indices re-indexed per
        category.  ``report`` is JSON-serializable.
    """
    config = config or MeshDedupConfig()
    report = {
        "enabled": bool(enabled),
        "config": asdict(config),
        "instances_before": _counts(all_instances),
    }
    if not enabled:
        report.update({
            "instances_after": _counts(all_instances),
            "pairs": [],
            "excluded_pairs": [],
            "merged_groups": [],
            "kept_id_mapping": {},
            "removed_id_mapping": {},
        })
        return all_instances, deduplicated_all_masks, all_optimal_frame_ids, report

    categories = list(all_instances.keys())
    for category in categories:
        if len(all_instances[category]) != len(deduplicated_all_masks.get(category, [])):
            raise ValueError(f"instance/mask count mismatch for category {category!r}")
        if len(all_instances[category]) != len(all_optimal_frame_ids.get(category, [])):
            raise ValueError(f"instance/optimal-frame count mismatch for category {category!r}")
        if instance_groups is not None and len(instance_groups.get(category, [])) != len(all_instances[category]):
            raise ValueError(f"instance/group count mismatch for category {category!r}")

    instances: List[dict] = []
    for category in categories:
        for index, item in enumerate(all_instances[category]):
            mesh = item["original_mesh"]
            T = item["T"]
            points = _sample_world_instance(mesh, T, config, len(instances))
            lo, hi = points.min(0), points.max(0)
            try:
                mesh_area = float(mesh.area)
            except Exception:
                mesh_area = 0.0
            optimal_area, total_area, frames = _mask_quality(
                deduplicated_all_masks[category][index],
                all_optimal_frame_ids[category][index],
            )
            instances.append({
                "instance_id": f"{category}:{index}",
                "category": category,
                "index": index,
                "group_key": instance_groups[category][index] if instance_groups is not None else None,
                "points": points,
                "centroid": points.mean(0),
                "lo": lo,
                "hi": hi,
                "size": float(np.max(hi - lo)),
                "aabb_volume": float(np.prod(hi - lo)),
                "mesh_area": mesh_area,
                "vertex_count": int(len(mesh.vertices)),
                "optimal_mask_area": optimal_area,
                "total_mask_area": total_area,
                "mask_frames": frames,
            })

    count = len(instances)
    parent = list(range(count))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first, second):
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[root_second] = root_first

    pairs = []
    excluded_pairs = []
    for first_index in range(count):
        for second_index in range(first_index + 1, count):
            first = instances[first_index]
            second = instances[second_index]
            if first["category"] != second["category"]:
                continue
            if first["group_key"] != second["group_key"]:
                continue
            centroid_dist = float(np.linalg.norm(first["centroid"] - second["centroid"]))
            max_size = max(first["size"], second["size"])
            ratio = centroid_dist / max_size if max_size > 0 else float("inf")
            if ratio > config.scan_centroid_ratio:
                if ratio <= 2.0:
                    excluded_pairs.append({
                        "instance_a": first["instance_id"],
                        "instance_b": second["instance_id"],
                        "centroid_ratio": float(ratio),
                        "centroid_dist": centroid_dist,
                        "reason": f"centroid_ratio > scan threshold {config.scan_centroid_ratio}",
                    })
                continue
            metrics = _pair_metrics(first, second, config)
            should_merge, reason = _decide(metrics, config)
            pairs.append({
                "instance_a": first["instance_id"],
                "instance_b": second["instance_id"],
                "metrics": metrics,
                "merge": bool(should_merge),
                "reason": reason,
            })
            if should_merge:
                union(first_index, second_index)

    groups: Dict[int, List[int]] = {}
    for node in range(count):
        groups.setdefault(find(node), []).append(node)

    removed_ids = set()
    merged_groups = []
    for members in groups.values():
        if len(members) < 2:
            continue
        keeper = max(members, key=lambda member: _quality_key(instances[member]))
        keeper_id = instances[keeper]["instance_id"]
        removed = [instances[member]["instance_id"] for member in members if member != keeper]
        merged_groups.append({
            "instances": [instances[member]["instance_id"] for member in members],
            "keeper": keeper_id,
            "keeper_quality": {
                "optimal_mask_area": int(instances[keeper]["optimal_mask_area"]),
                "total_mask_area": int(instances[keeper]["total_mask_area"]),
                "mask_frames": int(instances[keeper]["mask_frames"]),
                "mesh_area": float(instances[keeper]["mesh_area"]),
            },
            "removed": removed,
            "removed_quality": [
                {
                    "optimal_mask_area": int(instances[member]["optimal_mask_area"]),
                    "total_mask_area": int(instances[member]["total_mask_area"]),
                    "mask_frames": int(instances[member]["mask_frames"]),
                    "mesh_area": float(instances[member]["mesh_area"]),
                }
                for member in members if member != keeper
            ],
        })
        removed_ids.update(removed)

    # Rebuild the per-category lists preserving their original order.
    filtered_all_instances = {}
    filtered_all_masks = {}
    filtered_optimal_ids = {}
    kept_id_mapping = {}
    for category in categories:
        kept_instances = []
        kept_masks = []
        kept_optimal_ids = []
        for old_index in range(len(all_instances[category])):
            old_id = f"{category}:{old_index}"
            if old_id in removed_ids:
                continue
            new_id = f"{category}:{len(kept_instances)}"
            kept_id_mapping[old_id] = new_id
            kept_instances.append(all_instances[category][old_index])
            kept_masks.append(deduplicated_all_masks[category][old_index])
            kept_optimal_ids.append(all_optimal_frame_ids[category][old_index])
        filtered_all_instances[category] = kept_instances
        filtered_all_masks[category] = kept_masks
        filtered_optimal_ids[category] = kept_optimal_ids

    removed_id_mapping = {}
    for group in merged_groups:
        keeper_final_id = kept_id_mapping[group["keeper"]]
        group["keeper_final_id"] = keeper_final_id
        for old_id in group["removed"]:
            removed_id_mapping[old_id] = keeper_final_id

    report.update({
        "instances_after": _counts(filtered_all_instances),
        "pairs": pairs,
        "excluded_pairs": excluded_pairs,
        "merged_groups": merged_groups,
        "kept_id_mapping": kept_id_mapping,
        "removed_id_mapping": removed_id_mapping,
        "instances": {
            instance["instance_id"]: {
                "category": instance["category"],
                "optimal_mask_area": int(instance["optimal_mask_area"]),
                "total_mask_area": int(instance["total_mask_area"]),
                "mask_frames": int(instance["mask_frames"]),
                "vertex_count": int(instance["vertex_count"]),
                "mesh_area": float(instance["mesh_area"]),
                "size": float(instance["size"]),
                "centroid": [float(value) for value in instance["centroid"]],
            }
            for instance in instances
        },
    })
    return (filtered_all_instances, filtered_all_masks, filtered_optimal_ids, report)


def format_mesh_dedup_summary(report: Dict) -> str:
    """One-line summary for pipeline logging."""
    if not report.get("enabled"):
        return "disabled"
    before = sum(report.get("instances_before", {}).values())
    after = sum(report.get("instances_after", {}).values())
    removed = sum(len(group["removed"]) for group in report.get("merged_groups", []))
    if removed == 0:
        return f"{before} instances -> no duplicates removed"
    groups = []
    for group in report["merged_groups"]:
        groups.append(
            f"{', '.join(group['removed'])} -> {group['keeper']} "
            f"(final id {group['keeper_final_id']})"
        )
    return f"{before} -> {after} instances; merged: " + "; ".join(groups)
