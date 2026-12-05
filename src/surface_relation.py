"""Choose the supporting *surface* for every object-support relationship.

The user selected DSH as the Stage 5 backend: one headless agent receives the
scene catalogs (parts, support-surface candidates, relationships, annotated
view images and generated sand3d programs) and returns one surface id per
target.  Everything the agent says is validated against the deterministic
candidate list before it is used; if the agent fails or returns an unusable
answer, the geometric ranking in ``support_surfaces`` is the fallback.
"""

import json
import os
import re
from pathlib import Path

from src.support_surfaces import bottom_footprint, extract_surfaces, scored_candidates


def _safe_id(instance_id):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", instance_id)


def _replacement_program(info):
    replacement = info.get("replacement") or {}
    record = replacement.get("record") or {}
    accepted = record.get("accepted") or {}
    artifacts = accepted.get("artifacts") or {}
    return artifacts.get("program_path"), artifacts.get("catalog_path")


def build_assignment_context(all_instances, relationships, optimal_frame_ids, output_path):
    """Build the scene/candidate JSON handed to the DSH agent."""
    instance_lookup = {}
    for category, category_instances in all_instances.items():
        for index, info in enumerate(category_instances):
            from src.relation_utils import make_instance_id
            instance_id = make_instance_id(category, index)
            instance_lookup[instance_id] = (category, index, info)

    scene = {"instances": [], "targets": []}
    for instance_id, (category, index, info) in sorted(instance_lookup.items()):
        program_path, catalog_path = _replacement_program(info)
        scene["instances"].append({
            "instance_id": instance_id,
            "category": category,
            "index": index,
            "relationship": (relationships.get(instance_id) or {}).get("relationship"),
            "support_instance_id": (relationships.get(instance_id) or {}).get("support_instance_id"),
            "replacement": bool(info.get("parts")),
            "program_path": program_path,
            "catalog_path": catalog_path,
            "annotated_image": os.path.join(output_path, "relations", f"{_safe_id(instance_id)}.jpg"),
        })

    for instance_id, (category, index, info) in sorted(instance_lookup.items()):
        relationship = relationships.get(instance_id) or {}
        if relationship.get("relationship") != "supported_by_other_objects":
            continue
        support_id = relationship.get("support_instance_id")
        if support_id not in instance_lookup:
            continue
        support_category, _, support_info = instance_lookup[support_id]
        support_surfaces = extract_surfaces(support_info)
        target = bottom_footprint(info)
        candidates = scored_candidates(target, support_surfaces)
        scene["targets"].append({
            "instance_id": instance_id,
            "category": category,
            "support_instance_id": support_id,
            "support_category": support_category,
            "proposed_support_component_id": relationship.get("proposed_support_component_id"),
            "confidence": relationship.get("confidence"),
            "annotated_image": os.path.join(output_path, "relations", f"{_safe_id(instance_id)}.jpg"),
            "support_program_path": _replacement_program(support_info)[0],
            "support_catalog_path": _replacement_program(support_info)[1],
            "target_bottom_z": round(float(target["z_min"]), 6),
            "target_footprint_area": round(float(target["area"]), 6),
            "candidates": [
                {
                    "surface_id": candidate["id"],
                    "component_id": f"{support_id}/{candidate['part']}",
                    "part": candidate["part"],
                    "z": candidate["z_use"],
                    "area": candidate["area"],
                    "compactness": candidate["compactness"],
                    "overlap_ratio": candidate["overlap_ratio"],
                    "height_gap": candidate["height_gap"],
                    "score": candidate["score"],
                    "footprint": candidate["footprint"],
                }
                for candidate in candidates
            ],
        })
    return scene


def _prompt(scene_path, assignments_path, scene):
    return f"""# Task: choose the physical supporting surface for each object

The pipeline reconstructed a room. For every "target" object it already knows
which other object supports it. Each supporting object has been rebuilt as a
procedural model with named parts, and the pipeline extracted horizontal
support-surface candidates from it (part name + height + footprint). Your job is
to choose the ONE surface on which each target physically rests.

## Inputs
- Scene + candidate JSON (read it first): {scene_path}
- Each target entry contains:
  - `instance_id`, `category`
  - `support_instance_id`, `support_category`
  - `proposed_support_component_id`: optional part proposed from the original photo.
    Check it against the current surface candidates, footprint and height before selecting a surface.
  - `target_bottom_z` (current bottom height in the room, metres) and target footprint area
  - `candidates`, each with `surface_id`, `part`, height `z`, footprint `area`,
    `compactness`, `overlap_ratio` with the target's bottom footprint,
    `height_gap` and a heuristic `score`
  - paths to the support object's generated program and part/surface catalog
  - an annotated image path (red box = target, white boxes = other instances)
- You may read the annotated images with `read_image` and the program/catalog files
  with `read`, when the part names are ambiguous. The procedural model is not the
  real object; use the part names/geometry together with the image as evidence.

## Rules
- Choose exactly one primary `supported_by` surface per target from its own `candidates` list; never invent ids.
- `component_id` identifies the exact sand3d component that owns the surface. The scene graph uses this component, not merely the supporting object, as the support target.
- Prefer the surface that visibly supports the target: highest overlap, a plausible
  height (support surface below the target bottom), and a large/compact horizontal
  surface (e.g. a sofa seat cushion, not a thin backrest edge or an armrest strip).
- If the target clearly rests on the floor/wall rather than the given support object,
  you may return `support_surface_id: null` with low confidence.
- Use the annotated image to sanity-check which side/part of the support the target
  sits on. A target entirely outside the support's footprint can still be assigned
  (the pipeline will snap it), but use lower confidence.
- Do not modify files outside this working directory; no network.

## Output
Write a JSON file at `{assignments_path}` with exactly this shape:
{{"assignments": [{{"instance_id": "...", "support_instance_id": "...", "support_surface_id": "...", "support_component_id": "...", "confidence": 0.0, "reason": "..."}}], "notes": "..."}}
Include one entry for every target in the input. Use the exact ids from the input.
After writing it, re-read it to verify it is valid JSON, then finish with a one-sentence summary.
"""


def run_dsh_surface_assignment(all_instances, relationships, optimal_frame_ids,
                               output_path, dsh_runner):
    """Run the Stage 5 DSH selection and return validated assignments."""
    stage_dir = Path(output_path) / "stage5_surface_dsh"
    stage_dir.mkdir(parents=True, exist_ok=True)
    scene = build_assignment_context(all_instances, relationships, optimal_frame_ids, output_path)
    scene_path = stage_dir / "surface_candidates.json"
    scene_path.write_text(json.dumps(scene, indent=2, ensure_ascii=False))
    assignments_path = stage_dir / "assignments.json"
    assignments_path.unlink(missing_ok=True)
    prompt = _prompt(scene_path, assignments_path, scene)
    result = dsh_runner.run(stage_dir, prompt, tag="surface_selection")
    payload = {"ok": False, "dsh": {key: result.get(key) for key in (
        "returncode", "completed", "timed_out", "elapsed_seconds", "session_id",
        "tool_calls", "tool_errors", "events_path", "stderr_path", "backend", "model", "reasoning_effort")},
        "assignments": {}, "rejected": {}}
    if assignments_path.is_file():
        try:
            loaded = json.loads(assignments_path.read_text())
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("assignments"), list):
            by_target = {entry["instance_id"]: entry for entry in scene["targets"]}
            valid = {}
            rejected = {}
            for entry in loaded["assignments"]:
                target_id = entry.get("instance_id")
                surface_id = entry.get("support_surface_id")
                target = by_target.get(target_id)
                if target is None:
                    rejected[str(target_id)] = "unknown target"
                    continue
                candidate_ids = {candidate["surface_id"] for candidate in target["candidates"]}
                if surface_id is not None and surface_id not in candidate_ids:
                    rejected[target_id] = f"unknown surface id {surface_id}"
                    continue
                if entry.get("support_instance_id") != target["support_instance_id"]:
                    rejected[target_id] = "support instance mismatch"
                    continue
                selected_candidate = next(
                    (candidate for candidate in target["candidates"] if candidate["surface_id"] == surface_id),
                    None,
                )
                component_id = selected_candidate.get("component_id") if selected_candidate else None
                if entry.get("support_component_id") not in {None, component_id}:
                    rejected[target_id] = "support component mismatch"
                    continue
                valid[target_id] = {
                    "support_instance_id": target["support_instance_id"],
                    "support_surface_id": surface_id,
                    "support_component_id": component_id,
                    "confidence": entry.get("confidence"),
                    "reason": entry.get("reason", "")[:1000],
                }
            payload.update({"ok": True, "assignments": valid, "rejected": rejected,
                            "notes": loaded.get("notes")})
    payload_path = stage_dir / "validated_assignments.json"
    payload_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    label = "Codex" if result.get("backend") == "codex" else "DSH"
    print(f"[Stage 5] {label} surface assignments: {len(payload['assignments'])} accepted, "
          f"{len(payload['rejected'])} rejected")
    return payload["assignments"]
