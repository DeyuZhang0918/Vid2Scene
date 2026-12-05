"""SAM3D asset preparation, deduplication and wall-constrained structure poses."""

import numpy as np

from src.mesh_deduplication import MeshDedupConfig, deduplicate_scene_instances
from src.replacement.sand3d_asset import canonical_target_extents
from src.room_structure_generation import (
    STRUCTURE_CATEGORIES,
    WALL_ORDER,
    _opening_record,
    build_wall_specs,
)


def build_structure_generation_inputs(candidates):
    masks = {category: [] for category in STRUCTURE_CATEGORIES}
    frame_ids = {category: [] for category in STRUCTURE_CATEGORIES}
    grouped = {category: [] for category in STRUCTURE_CATEGORIES}
    records = []
    for candidate in candidates:
        category = candidate["category"]
        index = len(grouped[category])
        grouped[category].append(candidate)
        masks[category].append(candidate["mask_track"])
        frame_ids[category].append(int(candidate["best_frame_id"]))
        records.append({
            "category": category,
            "generation_index": index,
            "source_track_ids": candidate["source_track_ids"],
            "wall_id": candidate["wall_id"],
            "best_frame_id": int(candidate["best_frame_id"]),
            "visible_wall_rect": [float(value) for value in candidate["rect"]],
            "size_source": "sam3d_complete_mesh_after_generation",
        })
    return masks, frame_ids, grouped, records


def attach_structure_candidates(generated, grouped):
    for category, category_instances in generated.items():
        candidates = grouped.get(category, [])
        if len(category_instances) != len(candidates):
            raise ValueError(f"SAM3D structure/candidate count mismatch for {category}")
        for info, candidate in zip(category_instances, candidates):
            info["structure_candidate"] = candidate
            info["sam3d_initial_T"] = np.asarray(info["T"], dtype=np.float64).copy()
    return generated


def _resolve_structure_wall(info, wall_height, wall_segments=None):
    candidate = info["structure_candidate"]
    specs = build_wall_specs(candidate["room_bounds"], wall_height, wall_segments)
    center_local = _local_center(info["original_mesh"])
    transform = np.asarray(info["T"], dtype=np.float64)
    center = transform[:3, :3] @ center_local + transform[:3, 3]
    distances = {}
    for wall_id, spec in specs.items():
        normal_distance = float((center - spec["origin"]) @ spec["inward"])
        u = float(center @ spec["tangent"])
        beyond_span = u - float(np.clip(u, *spec["u_bounds"])) if wall_segments is not None else 0.
        distances[wall_id] = float(np.hypot(normal_distance, beyond_span))
    ray_wall_id = candidate["wall_id"]
    nearest = min(distances, key=distances.get)
    reassignment = None
    if nearest != ray_wall_id and distances[nearest] < distances[ray_wall_id] * 0.75:
        candidate = dict(candidate)
        candidate["ray_wall_id"] = ray_wall_id
        candidate["wall_id"] = nearest
        candidate["wall_spec"] = specs[nearest]
        candidate["wall_reassignment"] = {
            "from": ray_wall_id,
            "to": nearest,
            "ray_wall_distance": distances[ray_wall_id],
            "sam3d_nearest_wall_distance": distances[nearest],
        }
        info["structure_candidate"] = candidate
        reassignment = candidate["wall_reassignment"]
    return candidate, reassignment


def deduplicate_structure_assets(generated, masks, frame_ids, enabled=True,
                                 wall_height=2.8, wall_segments=None):
    for category_instances in generated.values():
        for info in category_instances:
            _resolve_structure_wall(info, wall_height, wall_segments)
    config = MeshDedupConfig(aabb_overlap_min=0.20, nn_fraction_min=0.75)
    instance_groups = {
        category: [info["structure_candidate"]["wall_id"] for info in items]
        for category, items in generated.items()
    }
    filtered, filtered_masks, filtered_frames, report = deduplicate_scene_instances(
        generated, masks, frame_ids, config, enabled=enabled,
        instance_groups=instance_groups,
    )
    from src.room_structure_generation import _merge_mask_tracks
    for group in report["merged_groups"]:
        category = group["keeper"].split(":", 1)[0]
        keeper_id = group["keeper_final_id"]
        keeper_index = int(keeper_id.split(":", 1)[1])
        member_indices = [int(value.split(":", 1)[1]) for value in group["instances"]]
        merged_track = _merge_mask_tracks([masks[category][index] for index in member_indices])
        filtered_masks[category][keeper_index] = merged_track
        candidate = filtered[category][keeper_index]["structure_candidate"]
        candidate["mask_track"] = merged_track
        candidate["source_track_ids"] = [
            source for index in member_indices
            for source in generated[category][index]["structure_candidate"]["source_track_ids"]
        ]
        candidate["observations"] = [
            observation for index in member_indices
            for observation in generated[category][index]["structure_candidate"]["observations"]
        ]
        candidate["mask_support"] = sum(
            generated[category][index]["structure_candidate"]["mask_support"]
            for index in member_indices
        )
        group["source_track_ids"] = list(candidate["source_track_ids"])
        group["wall_id"] = candidate["wall_id"]
    for category, category_instances in filtered.items():
        for index, info in enumerate(category_instances):
            old_index = next(
                old for old, candidate in enumerate(generated[category])
                if candidate is info
            )
            old_id = f"{category}:{old_index}"
            new_id = f"{category}:{index}"
            if not enabled:
                report["kept_id_mapping"][old_id] = new_id
            elif report["kept_id_mapping"].get(old_id) != new_id:
                raise ValueError(f"Unexpected structure dedup mapping: {old_id} -> {new_id}")
    return filtered, filtered_masks, filtered_frames, report


def _local_center(mesh):
    return np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)


def _wall_placement(info, wall_height, wall_segments=None):
    candidate, wall_reassignment = _resolve_structure_wall(info, wall_height, wall_segments)
    wall_reassignment = wall_reassignment or candidate.get("wall_reassignment")
    wall = candidate["wall_spec"]
    mesh = info["original_mesh"]
    initial = np.asarray(info["sam3d_initial_T"], dtype=np.float64)
    current = np.asarray(info["T"], dtype=np.float64)
    scales = np.linalg.norm(initial[:3, :3], axis=0)
    if np.any(scales <= 1e-9) or not np.isfinite(scales).all():
        raise ValueError("Degenerate initial SAM3D structure scale")
    tangent = np.asarray(wall["tangent"], dtype=np.float64)
    inward = np.asarray(wall["inward"], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0])
    desired = np.column_stack([tangent, up, inward])
    linear = desired * scales[None, :]
    center_local = _local_center(mesh)
    current_center = current[:3, :3] @ center_local + current[:3, 3]
    origin = np.asarray(wall["origin"], dtype=np.float64)
    oriented = np.asarray(mesh.vertices, dtype=np.float64) @ linear.T
    lower = oriented.min(axis=0)
    upper = oriented.max(axis=0)
    axis = wall["axis"]
    width = float(upper[1 - axis] - lower[1 - axis])
    depth = float(upper[axis] - lower[axis])
    height = float(upper[2] - lower[2])
    if min(width, depth, height) <= 1e-8:
        raise ValueError("Degenerate wall-oriented SAM3D structure")
    wall_u0, wall_u1 = [float(value) for value in wall["u_bounds"]]
    if width > wall_u1 - wall_u0 or height > wall_height:
        raise ValueError(
            f"Complete SAM3D structure exceeds wall: width={width:.4f}, "
            f"height={height:.4f}, wall_height={wall_height:.4f}"
        )

    visible = candidate["rect"]
    visible_center_u = (visible[0] + visible[1]) * 0.5
    visible_center_z = (visible[2] + visible[3]) * 0.5
    center_u = float((current_center - origin) @ tangent)
    center_z = float(current_center[2])
    full_u0, full_u1 = center_u - width * 0.5, center_u + width * 0.5
    full_z0, full_z1 = center_z - height * 0.5, center_z + height * 0.5
    overlap_u = max(0.0, min(full_u1, visible[1]) - max(full_u0, visible[0]))
    overlap_z = max(0.0, min(full_z1, visible[3]) - max(full_z0, visible[2]))
    visible_correction = None
    if wall_reassignment is not None:
        visible_correction = "not_used_after_sam3d_wall_reassignment"
    elif overlap_u * overlap_z <= 1e-8:
        center_u = visible_center_u
        center_z = visible_center_z
        visible_correction = "recentered_to_visible_wall_observation"
    unclamped_u, unclamped_z = center_u, center_z
    center_u = float(np.clip(
        center_u, wall_u0 + width * 0.5, wall_u1 - width * 0.5
    ))
    if candidate["category"] == "door":
        center_z = height * 0.5
    else:
        center_z = float(np.clip(center_z, height * 0.5, wall_height - height * 0.5))
    target_center = origin + tangent * center_u + up * center_z
    translation = target_center - linear @ center_local
    transform = np.eye(4)
    transform[:3, :3] = linear
    transform[:3, 3] = translation
    placed = oriented + translation
    u_values = (placed - origin) @ tangent
    rect = [
        float(u_values.min()), float(u_values.max()),
        float(placed[:, 2].min()), float(placed[:, 2].max()),
    ]
    refinement = {
        "method": "sam3d_complete_mesh_wall_constraint",
        "scale_source": "initial_sam3d_T_preserved",
        "wall_reassignment": wall_reassignment,
        "visible_correction": visible_correction,
        "wall_tangent_shift": float(center_u - unclamped_u),
        "window_bottom_shift": (
            float(center_z - unclamped_z) if candidate["category"] == "window" else None
        ),
        "door_bottom_z": float(rect[2]) if candidate["category"] == "door" else None,
        "window_bottom_z": float(rect[2]) if candidate["category"] == "window" else None,
        "embedded_depth": depth,
        "wall_inner_plane_position": float(wall["position"]),
        "full_wall_rect": rect,
    }
    return transform, rect, refinement


def constrain_structure_assets(generated, wall_height, wall_segments=None):
    accepted = []
    rejected = []
    for category in STRUCTURE_CATEGORIES:
        for info in generated.get(category, []):
            candidate = info["structure_candidate"]
            try:
                transform, rect, refinement = _wall_placement(info, wall_height, wall_segments)
            except (ValueError, FloatingPointError) as error:
                rejected.append({
                    "source_track_ids": candidate["source_track_ids"],
                    "wall_id": candidate["wall_id"],
                    "reason": str(error),
                })
                continue
            instance = dict(info["structure_candidate"])
            instance.update({
                "original_mesh": info["original_mesh"],
                "T": transform,
                "rect": rect,
                "pose_refinement": refinement,
                "alignment": info.get("alignment"),
                "target": {
                    **canonical_target_extents(info["original_mesh"]),
                    "source": "sam3d_complete_mesh_local_bbox_and_wall_projection",
                },
            })
            accepted.append(instance)
    wall_order = WALL_ORDER if wall_segments is None else tuple(wall["id"] for wall in wall_segments)
    accepted.sort(key=lambda item: (
        STRUCTURE_CATEGORIES.index(item["category"]),
        wall_order.index(item["wall_id"]),
        (item["rect"][0] + item["rect"][1]) * 0.5,
    ))
    counters = {category: 0 for category in STRUCTURE_CATEGORIES}
    instances = []
    for instance in accepted:
        category = instance["category"]
        index = counters[category]
        counters[category] += 1
        instance["structure_id"] = f"{category}:{index}"
        instance["index"] = index
        instance["opening"] = _opening_record(
            instance["wall_spec"], instance["rect"], instance["structure_id"]
        )
        instance["opening"]["size_source"] = "sam3d_complete_mesh_wall_projection"
        instances.append(instance)
    return instances, rejected
