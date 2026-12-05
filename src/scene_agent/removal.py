"""Image evidence and independent verification for furniture removal revisions."""

import re
from math import dist
from pathlib import Path

from src.scene_agent.state import read_json, referenced_path, safe_id, write_json_atomic


def removal_evidence(scene_dir, record, review):
    evidence = record.get("evidence") or {}
    images = evidence.get("images") or {}
    instance_id = record["instance_id"]
    source_id = next((
        old_id for old_id, kept_id in (review.get("kept_id_mapping") or {}).get("furniture", {}).items()
        if kept_id == instance_id
    ), None)
    metadata = referenced_path(scene_dir, evidence.get("review_metadata"))
    if source_id:
        metadata = scene_dir / "instance_review" / "evidence" / safe_id(source_id) / "metadata.json"
    views = [
        referenced_path(scene_dir, ref)
        for ref in (images.get("review_sheet"), images.get("sam3_mask_overlay"), evidence.get("reference_crop"))
        if ref
    ]
    frames = []
    frame_id = None
    if metadata and metadata.is_file():
        frame_id = read_json(metadata, {}).get("optimal_frame_id")
        if frame_id is not None:
            frames.append(int(frame_id))
        views.append(metadata.parent / "evidence_sheet.jpg")
        for path in sorted(metadata.parent.glob("supplemental_frame_*.jpg")):
            match = re.fullmatch(r"supplemental_frame_(\d+)\.jpg", path.name)
            if match:
                frames.append(int(match[1]))
                views.append(path)
    frames = sorted({
        frame for frame in frames
        if (scene_dir / "color" / f"{frame}.jpg").is_file()
        and (scene_dir / "extrinsics" / f"{frame}.txt").is_file()
    })
    return {
        "images": list(dict.fromkeys(str(path.resolve()) for path in views if path.is_file())),
        "frames": frames,
        "optimal_frame": int(frame_id) if frame_id is not None and int(frame_id) in frames else None,
    }


def removal_retained_evidence(scene_dir, removed, retained_objects, review):
    retained = {}
    def center(record):
        lo, hi = record["world_bounds"]
        return [(lower + upper) / 2 for lower, upper in zip(lo, hi)]

    for key, record in retained_objects.items():
        if record["kind"] != "furniture":
            continue
        evidence = removal_evidence(scene_dir, record, review)
        if evidence["images"]:
            retained[key] = {
                "category": record["category"], "world_bounds": record["world_bounds"],
                "original_images": evidence["images"][:1],
                "optimal_frame": evidence["optimal_frame"],
            }
    closest = sorted(
        (item for item in retained.values()
         if item["category"] == removed["category"] and item["optimal_frame"] is not None),
        key=lambda item: dist(center(removed), center(item)),
    )[:2]
    return retained, {item["optimal_frame"] for item in closest}


def run_removal_verifier(instance_id, original, retained,
                         parent_manifest, candidate_manifest, job_dir, runner):
    def comparison_paths(manifest):
        return {
            item["frame_id"]: str(Path(item["comparison"]).resolve())
            for item in manifest.get("frames") or []
            if item.get("comparison") and Path(item["comparison"]).is_file()
        }

    before = comparison_paths(parent_manifest)
    after = comparison_paths(candidate_manifest)
    comparisons = [
        {"frame_id": frame, "before": before[frame], "after": after[frame]}
        for frame in sorted(before.keys() & after.keys())
    ]
    failure = {"instance_id": instance_id, "accepted": False, "valid": False}
    if not any(view["frame_id"] in original["frames"] for view in comparisons) or not original["images"]:
        return {**failure, "error": "No matched captured views or original mask evidence for removal"}
    payload_path = job_dir / "verifier_input.json"
    output_path = job_dir / "verdict.json"
    write_json_atomic(payload_path, {
        "instance_id": instance_id, "original_images": original["images"], "original_frames": original["frames"],
        "comparisons": comparisons, "retained_instances": retained,
    })
    prompt = f"""Independently verify a candidate removal of {instance_id} from an indoor reconstruction.
Read {payload_path}. Use read_image on the original mask evidence and the matched before and
after comparisons at the listed original_frames. Additional comparisons include the optimal
captured viewpoints of likely retained instances.

Accept a duplicate only when the real evidence identifies the same physical object in
another retained instance, and the after images still represent that object. Inspect and
cite that retained instance's own original evidence and its optimal-frame after comparison
when supplied. Judge identity across viewpoints. For instance, a duplicate part can fill
a cropped edge that the retained asset misses in one view while the retained asset still
clearly represents the real object in a better view. Record any remaining pose or geometry
issue in the observation. Similar furniture or mesh overlap alone is insufficient.
Accept a false_detection only with positive visual evidence that the removed mesh has no
distinct physical counterpart of its claimed kind, such as a room-shell fragment or a
clearly unrelated surface. A collision, poor pose, incomplete mask, occlusion or missing
view alone is insufficient. Reject ambiguous evidence and any removal that loses a
distinct real object. Explain the deciding visual features and the effect of removal.

Write {output_path} with keys instance_id, decision (accept|reject), finding
(duplicate|false_detection|uncertain), retained_instance_id (ID for a duplicate, null
otherwise), observation (specific comparison), and evidence (absolute paths actually
inspected). For acceptance cite original mask evidence and both sides of at least one
matched comparison. Do not modify any other file.
"""
    paths = set(original["images"])
    paths.update(view[side] for view in comparisons for side in ("before", "after"))
    paths.update(path for item in retained.values() for path in item["original_images"])
    codex = getattr(runner, "backend", None) == "codex"
    kwargs = {"read_evidence": sorted(paths)} if codex else {}
    result = runner.run(job_dir, prompt, tag="removal_verifier", **kwargs)
    try:
        verdict = read_json(output_path, {})
    except ValueError:
        verdict = None
    report = {**failure, "verdict": verdict, "dsh": result}
    if not result.get("completed") or not isinstance(verdict, dict):
        return report
    cited = verdict.get("evidence")
    if not isinstance(cited, list) or any(not isinstance(path, str) for path in cited):
        return report
    cited = {str(Path(path).resolve()) for path in cited}
    valid = bool(
        verdict.get("instance_id") == instance_id
        and verdict.get("decision") in {"accept", "reject"}
        and isinstance(verdict.get("observation"), str) and verdict["observation"].strip()
        and cited and cited <= paths
        and (not codex or cited <= set(result.get("evidence_reads") or []))
    )
    retained_id = verdict.get("retained_instance_id")
    finding = verdict.get("finding")
    if verdict.get("decision") == "accept":
        peer = retained.get(retained_id) if isinstance(retained_id, str) else None
        peer_after = after.get(peer["optimal_frame"]) if peer else None
        valid = bool(valid and cited.intersection(original["images"]) and any(
            view["frame_id"] in original["frames"] and {view["before"], view["after"]} <= cited
            for view in comparisons
        ) and (
            (finding == "false_detection" and retained_id is None)
            or (finding == "duplicate" and peer and cited.intersection(peer["original_images"])
                and (peer_after is None or peer_after in cited))
        ))
    return {**report, "valid": valid, "accepted": valid and verdict["decision"] == "accept"}
