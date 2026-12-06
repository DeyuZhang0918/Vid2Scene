"""Select diverse captured views from complete-structure projection, not only SAM's best frame."""

import itertools
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.room_structure_generation import room_wall_specs
from src.scene_agent.state import read_json, referenced_path, safe_id


def original_track(scene_dir, record, review=None):
    """Trace an exported object through review renumbering to its captured frames."""
    scene_dir = Path(scene_dir)
    instance_id = record["instance_id"]
    if review is None:
        review = read_json(scene_dir / "instance_review" / "review_report.json", {}) or {}
    mapping = (review.get("kept_id_mapping") or {}).get(record["kind"]) or {}
    source_id = next((old for old, new in mapping.items() if new == instance_id), instance_id)
    legacy = referenced_path(scene_dir, (record.get("evidence") or {}).get("review_metadata"))
    source_dir = scene_dir / "instance_review" / "evidence" / safe_id(source_id)
    metadata_path = source_dir / "metadata.json"
    if not metadata_path.is_file() and source_id == instance_id and legacy and legacy.is_file():
        metadata_path = legacy
    metadata = read_json(metadata_path, {}) or {}
    if metadata.get("instance_id", source_id) != source_id:
        metadata = {}
    frame = metadata.get("optimal_frame_id")
    if frame is None and record["kind"] == "structure":
        frame = (record.get("structure") or {}).get("best_frame_id")
    frame = int(frame) if frame is not None else None
    clippings = {}
    if metadata:
        for path in metadata_path.parent.glob("supplemental_frame_*.jpg"):
            if match := re.fullmatch(r"supplemental_frame_(\d+)", path.stem):
                clippings[int(match[1])] = str(path.resolve())
    legacy_frame = (read_json(legacy, {}) or {}).get("optimal_frame_id") if legacy else None
    return {
        "original_track_id": source_id, "track_ids": metadata.get("source_track_ids") or [],
        "optimal_frame": frame, "legacy_frame": legacy_frame,
        "metadata": str(metadata_path.resolve()) if metadata else None,
        "supplemental": dict(sorted(clippings.items())),
    }


def floor_contact_views(scene_dir, record, gap, limit=4):
    """Find captured views with room in the image around the projected object base."""
    scene_dir = Path(scene_dir)
    bounds = np.asarray(record["world_bounds"])
    base_parts = [np.asarray(part["world_bounds"]) for part in record.get("parts") or []
                  if part.get("world_bounds") and part["world_bounds"][0][2] <= bounds[0, 2] + 0.02]
    base = np.stack(base_parts).mean(axis=(0, 1)) if base_parts else bounds.mean(axis=0)
    base[2] = bounds[0, 2]
    floor = base - np.array([0., 0., gap])
    above = base + np.array([0., 0., min(0.2, (bounds[1, 2] - bounds[0, 2]) / 2)])
    first = next(iter((scene_dir / "color").glob("*.jpg")), None)
    if first is None:
        return []
    with Image.open(first) as image:
        size = np.asarray(image.size)
    ranked = []
    for path in (scene_dir / "extrinsics").glob("*.txt"):
        if not path.stem.isdecimal():
            continue
        real = scene_dir / "color" / f"{path.stem}.jpg"
        intrinsic = scene_dir / "intrinsics" / f"{path.stem}.txt"
        if not real.is_file() or not intrinsic.is_file():
            continue
        pose = np.loadtxt(path)
        camera = np.stack([base, floor, above]) @ pose[:3, :3].T + pose[:3, 3]
        if np.any(camera[:, 2] <= 0):
            continue
        pixels = camera @ np.loadtxt(intrinsic)[:3, :3].T
        pixels = pixels[:, :2] / pixels[:, 2:]
        relative = pixels / size
        margin = float(np.minimum(relative, 1 - relative).min())
        if margin < 0.01:
            continue
        score = min(margin, 0.15) + 0.12 / max(0.5, camera[0, 2])
        ranked.append((score, {
            "frame_id": int(path.stem), "real": str(real.resolve()),
            "projected_base_xy": pixels[0].round(1).tolist(),
            "projected_floor_xy": pixels[1].round(1).tolist(),
        }))
    ranked.sort(key=lambda item: (-item[0], item[1]["frame_id"]))
    selected = []
    for _, view in ranked:
        if all(abs(view["frame_id"] - old["frame_id"]) >= 4 for old in selected):
            selected.append(view)
        if len(selected) == limit:
            return selected
    return (selected + [view for _, view in ranked if view not in selected])[:limit]


def _structure_entry(scene_dir, instance_id):
    path = Path(scene_dir) / "room_structures.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    entries = data.get("instances") or []
    if isinstance(entries, dict):
        return entries.get(instance_id) or {}
    return next((entry for entry in entries if entry.get("structure_id") == instance_id), {})


def candidate_structure_frames(scene_dir, state, instance_id, limit=4):
    record = (state.get("objects") or {}).get(instance_id)
    if not record or record.get("kind") != "structure":
        return []
    structure = record.get("structure") or {}
    wall_id = structure.get("wall_id")
    room = state.get("room") or {}
    specs = room_wall_specs(room)
    wall = specs.get(wall_id)
    if wall is None:
        return []
    scene_dir = Path(scene_dir)
    bounds = np.asarray(record["world_bounds"], dtype=np.float64)
    points = np.asarray(list(itertools.product(*bounds.T)))
    center = bounds.mean(axis=0)
    inward = wall["inward"]
    wall_center = center.copy()
    wall_center[wall["axis"]] = wall["position"]
    with Image.open(scene_dir / "color" / "0.jpg") as image:
        width, height = image.size
    observations = {
        int(item["frame_id"]): item for item in _structure_entry(scene_dir, instance_id).get("observations") or []
    }
    optimal = _structure_entry(scene_dir, instance_id).get("best_frame_id")
    if optimal is None:
        metadata = record.get("evidence") or {}
        optimal = (metadata.get("images") or {}).get("optimal_frame_id")
    ranked = []
    for extrinsic_path in sorted((scene_dir / "extrinsics").glob("*.txt"), key=lambda path: int(path.stem)):
        frame_id = int(extrinsic_path.stem)
        extrinsic = np.loadtxt(extrinsic_path)
        intrinsic = np.loadtxt(scene_dir / "intrinsics" / f"{frame_id}.txt")
        camera_center = -extrinsic[:3, :3].T @ extrinsic[:3, 3]
        offset = camera_center - center
        view_cos = float(offset @ inward / max(np.linalg.norm(offset), 1e-9))
        if view_cos <= 0:
            continue
        if room.get("footprint_xy"):
            direction = wall_center - camera_center
            hidden = False
            for other_id, other in specs.items():
                axis = other["axis"]
                if other_id == wall_id or abs(direction[axis]) <= 1e-9:
                    continue
                fraction = (other["position"] - camera_center[axis]) / direction[axis]
                if not 0.0 < fraction < 1.0 - 1e-6:
                    continue
                hit = camera_center + direction * fraction
                if other["span"][0] <= hit[1 - axis] <= other["span"][1] and 0 <= hit[2] <= room["height"]:
                    hidden = True
                    break
            if hidden:
                continue
        camera = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        if np.any(camera[:, 2] <= 1e-6):
            continue
        pixels = (camera[:, :2] / camera[:, 2:3]) @ intrinsic[:2, :2].T + intrinsic[:2, 2]
        lower = pixels.min(axis=0)
        upper = pixels.max(axis=0)
        extent = np.maximum(upper - lower, 1e-6)
        intersection_lo = np.maximum(lower, 0)
        intersection_hi = np.minimum(upper, [width, height])
        intersection = np.maximum(intersection_hi - intersection_lo, 0)
        visible_fraction = float(np.prod(intersection) / np.prod(extent))
        if visible_fraction < 0.04:
            continue
        area = float(extent[0] * extent[1] / (width * height))
        if area < 0.0003 or area > 1.5:
            continue
        complete = bool(lower.min() >= 0 and upper[0] < width and upper[1] < height)
        margin = float(min(lower[0] / width, lower[1] / height, (width - upper[0]) / width, (height - upper[1]) / height))
        score = (
            2.0 * view_cos + min(area / 0.12, 1.0)
            + max(-0.5, min(margin * 8.0, 0.8)) + visible_fraction
            + (0.8 if complete else 0.0)
        )
        observation = observations.get(frame_id) or {}
        ranked.append({
            "frame_id": frame_id,
            "score": float(score),
            "complete_projected_geometry": complete,
            "view_cos": view_cos,
            "image_area_ratio": area,
            "edge_margin": margin,
            "visible_box_fraction": visible_fraction,
            "projected_box": [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])],
            "sam_mask_area": observation.get("mask_area"),
            "sam_clipped": observation.get("clipped"),
            "used_by_localization": bool(observation),
            "sam_optimal": int(frame_id) == int(optimal) if optimal is not None else False,
        })
    ranked.sort(key=lambda item: (-item["score"], item["frame_id"]))
    selected = []

    def add(item):
        if item is not None and item["frame_id"] not in {entry["frame_id"] for entry in selected}:
            selected.append(item)

    pinned = []
    for frame_id in structure.get("evidence_frame_ids") or []:
        item = next((entry for entry in ranked if entry["frame_id"] == int(frame_id)), None)
        if item is not None:
            pinned.append(item)
    for item in pinned[:2]:
        add(item)
    if pinned and optimal is not None:
        add(next((item for item in ranked if item["frame_id"] == int(optimal)), None))
    for item in pinned[2:]:
        add(item)
    complete = [item for item in ranked if item["complete_projected_geometry"]]
    if complete:
        add(complete[0])
        add(next((item for item in complete[1:] if all(abs(item["frame_id"] - old["frame_id"]) >= 2 for old in selected)), None))
    partial = [item for item in ranked if not item["complete_projected_geometry"] and item["visible_box_fraction"] > 0.2]
    if partial:
        distant = next((
            item for item in partial
            if all(abs(item["frame_id"] - old["frame_id"]) >= 20 for old in selected)
        ), None)
        add(distant or partial[0])
    if not pinned and optimal is not None:
        add(next((item for item in ranked if item["frame_id"] == int(optimal)), None))
    for item in ranked:
        if len(selected) >= limit:
            break
        if all(abs(item["frame_id"] - old["frame_id"]) >= 2 for old in selected):
            add(item)
    for item in ranked:
        if len(selected) >= limit:
            break
        add(item)
    result = selected[:max(1, int(limit))]
    for item in result:
        if item["sam_optimal"]:
            item["selection_reason"] = "original_sam_optimal_for_comparison"
        elif item["frame_id"] in {entry["frame_id"] for entry in pinned}:
            item["selection_reason"] = "retained_multiview_evidence"
        elif item["complete_projected_geometry"]:
            item["selection_reason"] = "complete_projected_geometry_inside_frame"
        else:
            item["selection_reason"] = "frontal_partial_view_for_detail"
        item["real"] = str((scene_dir / "color" / f"{item['frame_id']}.jpg").resolve())
    return result


def candidate_views(scene_dir, state, instance_id, render_manifest=None, limit=4):
    candidates = candidate_structure_frames(scene_dir, state, instance_id, limit=limit)
    manifests = {entry["frame_id"]: entry for entry in (render_manifest or {}).get("frames") or []}
    views = []
    for candidate in candidates:
        frame = manifests.get(candidate["frame_id"]) or {}
        isolated = (frame.get("isolated") or {}).get(instance_id) or {}
        views.append({
            **candidate,
            "comparison": frame.get("comparison"),
            "isolated_comparison": isolated.get("comparison"),
        })
    return views


def write_candidate_evidence(scene_dir, state, instance_id, output_dir, limit=4):
    candidates = candidate_structure_frames(scene_dir, state, instance_id, limit=limit)
    if not candidates:
        return None
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    for candidate in candidates:
        frame_id = candidate["frame_id"]
        image = Image.open(candidate["real"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        lower = np.asarray(candidate["projected_box"][:2])
        upper = np.asarray(candidate["projected_box"][2:])
        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, [image.width - 1, image.height - 1])
        color = (40, 220, 80) if candidate["complete_projected_geometry"] else (255, 170, 40)
        draw.rectangle([*lower.tolist(), *upper.tolist()], outline=color, width=3)
        draw.text((6, 6), f"frame {frame_id} | complete={candidate['complete_projected_geometry']}", fill=color)
        projection = output_dir / f"frame_{frame_id:04d}_projection.jpg"
        image.save(projection, quality=93)
        candidate["projection"] = str(projection)
        panels.append((candidate, image))
    tile_width, tile_height = 360, 310
    canvas = Image.new("RGB", (tile_width * len(panels), tile_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (candidate, image) in enumerate(panels):
        x = index * tile_width
        fitted = image.copy()
        fitted.thumbnail((tile_width, 260), Image.LANCZOS)
        canvas.paste(fitted, (x, 42))
        draw.text((x + 5, 5), f"frame {candidate['frame_id']} | {candidate['selection_reason']}", fill="black")
        draw.text((x + 5, 22), f"complete={candidate['complete_projected_geometry']} view={candidate['view_cos']:.3f} SAM={candidate['sam_mask_area']}", fill="black")
    sheet = output_dir / "candidate_frames.jpg"
    canvas.save(sheet, quality=93)
    report = {
        "instance_id": instance_id,
        "strategy": "retained_reviewed_frames_plus_complete_projection_frontal_detail_and_original_sam_optimal",
        "note": "A frame can be useful even when SAM did not select it; absence of a SAM observation is not absence of the object.",
        "contact_sheet": str(sheet),
        "candidates": candidates,
    }
    (output_dir / "candidate_frames.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report
