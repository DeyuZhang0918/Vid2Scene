"""Review post-SAM3D candidates with one evidence-guided DSH agent."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.replacement.front_view import prepare_reference
from src.replacement.instance_replacer import _safe_id, _save_sam3_images


DISPLAY_CATEGORIES = {"television", "tv", "monitor", "display", "laptop"}


def _neutralize_display_content(image, mask, category):
    """Keep display silhouettes while removing unrelated screen imagery."""
    if category.strip().lower() not in DISPLAY_CATEGORIES:
        return np.asarray(image, dtype=np.uint8), False
    mask = np.asarray(mask, dtype=bool)
    interior = cv2.erode(
        mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=2
    ).astype(bool)
    result = np.asarray(image, dtype=np.uint8).copy()
    result[interior] = np.array([72, 72, 72], dtype=np.uint8)
    return result, True


def _mask_at(track, frame_id):
    for record in track:
        if int(record["frame_id"]) == int(frame_id):
            return np.asarray(record["mask"], dtype=bool)
    raise KeyError(f"No mask for frame {frame_id}")


def _overlay(image, mask, label):
    array = np.asarray(image, dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    if array.shape[:2] != mask.shape:
        raise ValueError("Review image and mask shapes differ")
    result = array.copy()
    result[mask] = (
        0.45 * result[mask].astype(np.float32)
        + 0.55 * np.array([255.0, 64.0, 64.0])
    ).astype(np.uint8)
    rendered = Image.fromarray(result)
    ys, xs = np.where(mask)
    if len(xs):
        draw = ImageDraw.Draw(rendered)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        draw.rectangle(box, outline=(255, 255, 255), width=2)
        draw.text((max(2, box[0]), max(2, box[1] - 14)), label, fill=(255, 255, 255))
    return rendered


def _save_sheet(instance_id, optimal_path, crop_path, output_path,
                content_neutralized=False):
    labels = (
        ("Full frame + SAM3 mask", "Original crop + context")
        if not content_neutralized else
        ("Mask + neutralized display", "Neutralized crop; shape unchanged")
    )
    panels = []
    for label, path in zip(labels, (optimal_path, crop_path)):
        with Image.open(path) as source:
            image = source.convert("RGB")
            height = 448
            width = max(1, int(round(image.width * height / image.height)))
            panels.append((label, image.resize((width, height), Image.LANCZOS)))
    label_height = 30
    gap = 8
    canvas = Image.new(
        "RGB",
        (sum(image.width for _, image in panels) + gap * 3, 448 + label_height + gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    x = gap
    for label, image in panels:
        canvas.paste(image, (x, label_height))
        draw.text((x + 2, 7), f"{instance_id} | {label}", fill="black")
        x += image.width + gap
    canvas.save(output_path, quality=93)


def _supplemental_records(track, optimal_frame_id, limit=2):
    eligible = [
        record for record in track
        if int(record["frame_id"]) != int(optimal_frame_id)
        and np.asarray(record["mask"], dtype=bool).any()
    ]
    eligible.sort(
        key=lambda record: int(np.count_nonzero(record["mask"])), reverse=True
    )
    if len(eligible) <= limit:
        return eligible
    first = eligible[0]
    remaining = sorted(
        eligible[1:],
        key=lambda record: abs(int(record["frame_id"]) - int(first["frame_id"])),
        reverse=True,
    )
    return [first, remaining[0]]


def prepare_instance_evidence(instance_id, kind, category, info, track,
                              optimal_frame_id, colors, review_root):
    evidence_dir = Path(review_root) / "evidence" / _safe_id(instance_id)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    mask = _mask_at(track, optimal_frame_id)
    original_image = np.asarray(colors[int(optimal_frame_id)], dtype=np.uint8)
    image, content_neutralized = _neutralize_display_content(
        original_image, mask, category
    )
    saved = _save_sam3_images(image, mask, evidence_dir, category, instance_id)
    reference = prepare_reference(image, mask, out_dir=evidence_dir)
    sheet_path = evidence_dir / "evidence_sheet.jpg"
    _save_sheet(
        instance_id, saved["sam3_mask_overlay"], reference["paths"]["crop"], sheet_path,
        content_neutralized=content_neutralized,
    )

    supplemental = []
    for record in _supplemental_records(track, optimal_frame_id):
        frame_id = int(record["frame_id"])
        overlay_path = evidence_dir / f"supplemental_frame_{frame_id}.jpg"
        supplemental_image, _ = _neutralize_display_content(
            colors[frame_id], record["mask"], category
        )
        _overlay(
            supplemental_image, record["mask"], f"{instance_id} | frame {frame_id}"
        ).save(overlay_path, quality=92)
        supplemental.append({"frame_id": frame_id, "overlay": str(overlay_path)})

    mesh = info["original_mesh"]
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    candidate = info.get("structure_candidate") or {}
    metadata = {
        "instance_id": instance_id,
        "kind": kind,
        "category": category,
        "content_neutralized": content_neutralized,
        "content_neutralization_note": (
            "Only eroded display-mask interiors are neutral gray; mask and silhouette "
            "are unchanged. Original input frames and SAM3D generation are unchanged."
            if content_neutralized else None
        ),
        "optimal_frame_id": int(optimal_frame_id),
        "track_frames": len(track),
        "total_mask_area": int(sum(np.count_nonzero(record["mask"]) for record in track)),
        "local_extents_reconstruction_units": (bounds[1] - bounds[0]).tolist(),
        "source_track_ids": candidate.get("source_track_ids") or [],
        "wall_id": candidate.get("wall_id"),
        "visible_wall_rect_reconstruction_units": candidate.get("rect"),
        "note": "Geometry values are historical reconstruction units, not calibrated metres.",
    }
    metadata_path = evidence_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    evidence_paths = [
        str(sheet_path), saved["sam3_mask_overlay"], reference["paths"]["crop"],
        reference["paths"]["cutout"], saved["sam3_optimal_view"], saved["sam3_mask"],
        *[item["overlay"] for item in supplemental],
    ]
    return {
        "instance_id": instance_id,
        "kind": kind,
        "category": category,
        "evidence_dir": str(evidence_dir),
        "evidence_sheet": str(sheet_path),
        "mask_overlay": saved["sam3_mask_overlay"],
        "reference_crop": reference["paths"]["crop"],
        "reference_cutout": reference["paths"]["cutout"],
        "supplemental_views": supplemental,
        "metadata": str(metadata_path),
        "evidence_paths": evidence_paths,
    }


def _review_prompt(index_path, decisions_path, count):
    return f"""# Task: audit reconstructed indoor object candidates

One video reconstruction run produced {count} furniture and closed door/window
candidates. Decide whether each candidate's SAM3 mask actually isolates the claimed
real object, rather than a piece of the room shell or another false detection.
This is a semantic/segmentation audit, not a request to rebuild or move anything.

## How to inspect evidence
- Read the JSON index first: {index_path}
- Use read_image on every candidate's `evidence_sheet` (full frame with red SAM3
  mask + original crop) before finalizing decisions. Read metadata when useful.
- Compare sheets for same-category candidates before accepting them as distinct.
  Match their physical location and visible boundaries using fixed landmarks across
  frames. For unclear identity or category, inspect the relevant supplemental views
  for the candidate and any plausible duplicate.
- Red pixels are the proposed object mask; the white box is only its image bounds.
  The category string is a hypothesis, not proof.

## Decision rules
- `accept`: the mask contains a real, spatially distinct instance of the claimed object,
  even if the mask is incomplete or the object is partially occluded.
- If multiple tracks cover one physical object of the claimed category, accept only
  the candidate with the clearest and most complete mask coverage across frames.
  Reject the other tracks as duplicates, including tracks that isolate a real part
  of the object. Give the kept instance_id and the shared location or feature in
  each duplicate's reason. Similar appearance or partial masks alone do not establish
  a duplicate.
- `reject`: positive visual evidence that this is a false candidate, especially a bare
  wall/floor/ceiling area, wallpaper, wall panel, baseboard, molding, door/window trim,
  or another room-shell fragment with no independently existing claimed object.
- Reject a mask when visible features establish a different object category, even if
  it isolates a real movable object. For example, reject a TV stand candidate if the
  views clearly identify a separate coffee table in front of the sofa. Use `uncertain`
  if the views show only a clipped furniture corner with no identifying features.
- Do NOT reject merely because an object is flat, thin, wall-mounted, transparent,
  textureless, partially occluded, seen at an oblique angle, or has an incomplete mask.
  Real paintings, boards, doors and windows can have all of these properties.
- Some display evidence is explicitly labelled `neutralized`: unrelated screen imagery
  was replaced with gray without changing the mask or silhouette. Judge the physical
  display/frame, and do not reject it merely because its screen content is unavailable.
- Look for independent boundaries and multi-view support. A flat rectangle alone is not
  enough evidence for rejection; a painting or board must not be deleted just because
  it hangs on a wall. Conversely, a featureless wall patch with no separate object
  boundary should not become furniture.
- `uncertain`: evidence is genuinely insufficient. Uncertain candidates are retained.

## Output contract
Write valid JSON to exactly: {decisions_path}
Shape:
{{"decisions": [{{"instance_id": "...", "category": "...", "decision": "accept|reject|uncertain", "observation": "what is actually visible", "reason": "concise evidence-based reason", "confidence": 0.0, "evidence": ["absolute image path used"]}}]}}
- Include exactly one entry for every indexed instance_id, with its exact category.
- Cite only images from that instance's own index entry, with at least one image per
  decision. Name the compared candidate in the reason for a duplicate rejection.
- A reject requires a concrete reason and direct visual evidence, not a guess.
- Do not modify evidence or any pipeline files. Do not use the network.
- After writing decisions.json, re-read it to check JSON validity and full coverage,
  then finish with a short summary.
"""


def validate_review_decisions(payload, items):
    errors = []
    expected = {item["instance_id"]: item for item in items}
    if not isinstance(payload, dict) or not isinstance(payload.get("decisions"), list):
        return {}, ["decisions.json must contain a decisions list"]
    entries = payload["decisions"]
    seen = set()
    validated = {}
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"decision {position} is not an object")
            continue
        instance_id = entry.get("instance_id")
        if instance_id not in expected:
            errors.append(f"unknown instance_id: {instance_id}")
            continue
        if instance_id in seen:
            errors.append(f"duplicate instance_id: {instance_id}")
            continue
        seen.add(instance_id)
        item = expected[instance_id]
        if entry.get("category") != item["category"]:
            errors.append(f"{instance_id}: category mismatch")
            continue
        decision = entry.get("decision")
        if decision not in {"accept", "reject", "uncertain"}:
            errors.append(f"{instance_id}: invalid decision {decision}")
            continue
        evidence = entry.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"{instance_id}: no cited evidence")
            continue
        allowed = {str(Path(path).resolve()) for path in item["evidence_paths"]}
        resolved = []
        for path in evidence:
            if not isinstance(path, str):
                errors.append(f"{instance_id}: non-string evidence path")
                continue
            absolute = str(Path(path).resolve())
            if absolute not in allowed or not Path(absolute).is_file():
                errors.append(f"{instance_id}: invalid evidence path {path}")
                continue
            resolved.append(absolute)
        if not resolved:
            continue
        reason = str(entry.get("reason") or "").strip()
        observation = str(entry.get("observation") or "").strip()
        if not reason or not observation:
            errors.append(f"{instance_id}: reason and observation are required")
            continue
        confidence = entry.get("confidence")
        if not isinstance(confidence, (int, float)) or not np.isfinite(confidence) \
                or not 0.0 <= float(confidence) <= 1.0:
            errors.append(f"{instance_id}: confidence must be in [0, 1]")
            continue
        validated[instance_id] = {
            "instance_id": instance_id,
            "category": item["category"],
            "kind": item["kind"],
            "decision": decision,
            "observation": observation,
            "reason": reason,
            "confidence": float(confidence),
            "evidence": resolved,
        }
    missing = sorted(set(expected) - seen)
    if missing:
        errors.append(f"missing decisions: {missing}")
    if len(entries) != len(expected):
        errors.append(f"expected {len(expected)} decisions, received {len(entries)}")
    return validated, errors


def filter_reviewed_scene(all_instances, all_masks, all_optimal,
                          structure_instances, structure_masks, structure_optimal,
                          removed_ids):
    removed_ids = set(removed_ids)
    mappings = {"furniture": {}, "structure": {}}
    outputs = []
    for kind, instances, masks, optimal in (
        ("furniture", all_instances, all_masks, all_optimal),
        ("structure", structure_instances, structure_masks, structure_optimal),
    ):
        kept_instances = {}
        kept_masks = {}
        kept_optimal = {}
        for category, category_instances in instances.items():
            kept_instances[category] = []
            kept_masks[category] = []
            kept_optimal[category] = []
            if not (len(category_instances) == len(masks[category]) == len(optimal[category])):
                raise ValueError(f"Review input count mismatch for {category}")
            for old_index, info in enumerate(category_instances):
                old_id = f"{category}:{old_index}"
                if old_id in removed_ids:
                    continue
                new_id = f"{category}:{len(kept_instances[category])}"
                mappings[kind][old_id] = new_id
                kept_instances[category].append(info)
                kept_masks[category].append(masks[category][old_index])
                kept_optimal[category].append(optimal[category][old_index])
        outputs.extend([kept_instances, kept_masks, kept_optimal])
    return *outputs, mappings


def _dsh_summary(result):
    return {
        key: result.get(key) for key in (
            "returncode", "completed", "timed_out", "elapsed_seconds", "session_id",
            "tool_calls", "tool_errors", "events_path", "stderr_path", "final_reason",
            "backend", "model", "reasoning_effort",
        )
    }


def run_direct_review(items, client=None, max_attempts=2):
    """Fallback to per-instance DeepSeek JSON review after harness failures."""
    from src.deepseek_client import DeepSeekClient

    client = client or DeepSeekClient(timeout=300, max_retries=2)
    decisions = {}
    errors = {}
    attempts = []
    for item in items:
        instance_id = item["instance_id"]
        image_path = item["evidence_sheet"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.thumbnail((1280, 720), Image.LANCZOS)
            image = image.copy()
        user = f"""Audit one ordinary indoor reconstruction candidate: {instance_id} ({item['kind']}).
The attached sheet shows the real frame with the proposed SAM mask and its original crop.
Accept an incomplete or occluded mask if the visible features still identify the claimed
object. Reject only when positive evidence shows a room-shell fragment or a different
object category. A real object with inconclusive category evidence is uncertain. A clipped
furniture corner alone cannot establish a TV stand or a different furniture category.
Do not reject a painting, board, door/window, transparent or wall-mounted object merely
for being flat, thin or incomplete. Judge a neutralized screen by its physical display/frame.
Return one JSON object with instance_id, category, decision (accept|reject|uncertain),
observation, reason, confidence (0..1), and evidence (list containing the supplied sheet path).
Exact instance_id: {instance_id}. Exact category: {item['category']}.
Evidence sheet: {image_path}
"""
        last_error = "No valid direct decision"
        for attempt in range(max_attempts):
            try:
                payload = client.complete_json(
                    "You are an evidence-based indoor segmentation reviewer. Return precise non-sensitive JSON only.",
                    user, images=[image], max_tokens=1200, task="instance_review",
                )
                entry = payload.get("assessment") or payload
                if isinstance(entry, dict) and isinstance(entry.get("decisions"), list):
                    entry = entry["decisions"][0]
                if not isinstance(entry, dict):
                    raise ValueError("Direct review response is not an object")
                entry["instance_id"] = instance_id
                entry["category"] = item["category"]
                entry["evidence"] = [image_path]
                validated, validation_errors = validate_review_decisions(
                    {"decisions": [entry]}, [item],
                )
                if validation_errors or instance_id not in validated:
                    raise ValueError("; ".join(validation_errors))
                decisions[instance_id] = validated[instance_id]
                attempts.append({"instance_id": instance_id, "attempt": attempt, "evidence": [image_path]})
                last_error = None
                break
            except Exception as error:
                last_error = repr(error)
        if last_error is not None:
            errors[instance_id] = last_error
            attempts.append({"instance_id": instance_id, "error": last_error, "evidence": [image_path]})
    return decisions, errors, attempts


def run_prepared_review(items, review_root, dsh_runner, max_attempts=3):
    """Review an existing evidence index, retrying transient agent/API failures."""
    if max_attempts < 1:
        raise ValueError("Review max_attempts must be positive")
    review_root = Path(review_root).resolve()
    index_path = review_root / "review_index.json"
    agent_dir = review_root / "agent"
    decisions_path = agent_dir / "decisions.json"
    report = {
        "enabled": True,
        "status": "failed",
        "ok": False,
        "candidate_count": len(items),
        "index_path": str(index_path),
        "decisions_path": str(decisions_path),
        "validation_errors": [],
        "attempts": [],
        "instances": {},
    }
    if not items:
        report.update({"status": "applied", "ok": True,
                       "dsh": {"skipped": "no candidates"}})
        return report, {}

    decisions = {}
    for attempt in range(max_attempts):
        if decisions_path.exists():
            decisions_path.unlink()
        result = None
        try:
            result = dsh_runner.run(
                agent_dir,
                _review_prompt(index_path, decisions_path, len(items)),
                tag=f"instance_review_attempt{attempt}",
            )
        except Exception as error:
            exception = repr(error)
        else:
            exception = None
        payload = None
        parse_error = None
        if decisions_path.is_file():
            try:
                payload = json.loads(decisions_path.read_text())
            except (OSError, json.JSONDecodeError) as error:
                parse_error = f"invalid decisions JSON: {error}"
        else:
            parse_error = "decisions.json was not written"
        decisions, errors = validate_review_decisions(payload, items)
        if parse_error:
            errors.append(parse_error)
        if exception:
            errors.append(exception)
        if result is not None and not result.get("completed"):
            errors.append("DSH review did not complete successfully")
        attempt_record = {
            "attempt": attempt,
            "dsh": _dsh_summary(result) if result is not None else None,
            "validation_errors": errors,
        }
        report["attempts"].append(attempt_record)
        if result is not None and result.get("completed") and not errors \
                and len(decisions) == len(items):
            report.update({
                "status": "applied",
                "ok": True,
                "dsh": attempt_record["dsh"],
                "validation_errors": [],
            })
            break
        decisions = {}
        report["validation_errors"] = errors
        if result is not None:
            report["dsh"] = attempt_record["dsh"]
    if not report["ok"]:
        from src.agent_backend import make_json_client

        backend = getattr(dsh_runner, "backend", "deepseek")
        client = make_json_client(
            backend, review_root / "direct_calls", codex_bin=getattr(dsh_runner, "executable", "codex"),
            timeout=300, max_retries=2,
        )
        direct_decisions, direct_errors, direct_attempts = run_direct_review(items, client=client)
        complete = len(direct_decisions) == len(items)
        report["direct_fallback"] = {
            "used": True, "complete": complete,
            "errors": direct_errors, "attempts": direct_attempts,
        }
        if complete:
            decisions = direct_decisions
            report.update({
                "status": "applied", "ok": True, "validation_errors": [],
                "method": f"per_instance_{backend}_json_fallback",
            })
        else:
            report["validation_errors"].append(
                f"Direct per-instance fallback left {len(items) - len(direct_decisions)} candidates without valid decisions"
            )
    return report, decisions


def run_instance_review(all_instances, all_masks, all_optimal,
                        structure_instances, structure_masks, structure_optimal,
                        vggt_results, output_path, dsh_runner, max_attempts=3):
    """Run one agent review, then synchronously filter every instance collection."""
    review_root = Path(output_path).resolve() / "instance_review"
    review_root.mkdir(parents=True, exist_ok=True)
    items = []
    for kind, instances, masks, optimal in (
        ("furniture", all_instances, all_masks, all_optimal),
        ("structure", structure_instances, structure_masks, structure_optimal),
    ):
        for category, category_instances in instances.items():
            for index, info in enumerate(category_instances):
                instance_id = f"{category}:{index}"
                items.append(prepare_instance_evidence(
                    instance_id, kind, category, info, masks[category][index],
                    optimal[category][index], vggt_results["colors"], review_root,
                ))
    index_path = review_root / "review_index.json"
    index_path.write_text(json.dumps({
        "method": "one_agent_per_scene_with_per_instance_evidence",
        "instances": items,
    }, indent=2, ensure_ascii=False))

    report, decisions = run_prepared_review(
        items, review_root, dsh_runner, max_attempts=max_attempts
    )

    removed = {
        instance_id for instance_id, decision in decisions.items()
        if decision["decision"] == "reject"
    }
    filtered = filter_reviewed_scene(
        all_instances, all_masks, all_optimal,
        structure_instances, structure_masks, structure_optimal, removed,
    )
    mappings = filtered[-1]
    for item in items:
        instance_id = item["instance_id"]
        decision = decisions.get(instance_id) or {
            "instance_id": instance_id,
            "category": item["category"],
            "kind": item["kind"],
            "decision": "uncertain",
            "observation": "No trustworthy agent decision",
            "reason": "Review failed validation; candidate conservatively retained",
            "confidence": 0.0,
            "evidence": [],
        }
        report["instances"][instance_id] = {
            **decision,
            "evidence_sheet": item["evidence_sheet"],
            "metadata": item["metadata"],
            "removed": instance_id in removed,
            "final_id": mappings[item["kind"]].get(instance_id),
        }
    report["kept_id_mapping"] = mappings
    report["removed_instance_ids"] = sorted(removed)
    report["summary"] = {
        "total": len(items),
        "accepted": sum(d["decision"] == "accept" for d in decisions.values()),
        "rejected": len(removed),
        "uncertain": sum(d["decision"] == "uncertain" for d in decisions.values()),
        "kept": len(items) - len(removed),
    }
    report_path = review_root / "review_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Instance review] {report['status']}: {report['summary']}", flush=True)
    return *filtered[:-1], report


def write_disabled_review(output_path):
    review_root = Path(output_path) / "instance_review"
    review_root.mkdir(parents=True, exist_ok=True)
    report = {
        "enabled": False,
        "status": "disabled",
        "ok": True,
        "summary": {"total": 0, "accepted": 0, "rejected": 0, "uncertain": 0, "kept": 0},
        "instances": {},
        "removed_instance_ids": [],
        "kept_id_mapping": {"furniture": {}, "structure": {}},
    }
    (review_root / "review_report.json").write_text(json.dumps(report, indent=2))
    return report
