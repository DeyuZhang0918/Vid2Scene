"""Coordinator, parallel critics/modelers and independent visual verification."""

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import count
from pathlib import Path

from PIL import Image

from src.agent_backend import make_json_client, make_runner
from src.physical_contacts import contact_target_parts
from src.room_wall_segments import wall_segments
from src.replacement.instance_replacer import (
    _summarize_agent_artifacts,
    _validate_glb_against_target,
    _write_run_wrapper,
)
from src.scene_agent.evaluate import _frame_for_object, has_current_physics, validate_revision
from src.scene_agent.evidence import (
    candidate_structure_frames,
    candidate_views,
    floor_contact_views,
    original_track,
    write_candidate_evidence,
)
from src.scene_agent.placement import (
    FLOOR_RELATIONSHIPS,
    FLOOR_SUPPORT_TOLERANCE_M,
    UNRESOLVED_RELATIONSHIPS,
    floor_support_gap,
    placement_operation,
)
from src.scene_agent.removal import removal_evidence, removal_retained_evidence, run_removal_verifier
from src.scene_agent.revisions import RevisionOperationError, SceneRevisionStore
from src.scene_agent.state import read_json, referenced_path, safe_id, secondary_contact_candidates, write_json_atomic
from src.scene_agent.swarm import AgentBudget, AgentBudgetExhausted, BudgetedRunner, HandoffLedger, ROUTES, handoff_prompt
from src.scene_agent.texturing import TEXTURE_CATEGORIES
from src.scene_structure_graph import build_scene_structure_graph, scene_structure_for_object


ROOT = Path(__file__).resolve().parents[2]
PHYSICS_REVIEW = """Use physics_comparisons to distinguish blocking regressions from inherited,
improved or resolved violations. Improved and inherited entries can remain in physics_after.
Record remaining penetration or wall overlap as a residual issue. Its presence alone is
compatible with accepting an overall improvement that fits the captures.
Check primary support and any visually evidenced lean against the before/after views.
For a floor_support change, inspect the cited real views and corresponding before/after
comparisons. Confirm floor support fits the captured object and set placement_improved only
if the new relation and placement are supported by the images."""


@dataclass
class SceneAgentConfig:
    workers: int = 3
    max_rounds: int | None = 3
    max_assets_per_round: int | None = 6
    timeout: int = 1200
    model_timeout: int = 1320
    modeling_effort: str = "max"
    critic_effort: str = "high"
    verifier_effort: str = "high"
    agent_backend: str = "deepseek"
    codex_bin: str = "codex"
    dsh_bin: str = "dsh"
    dsh_permission_mode: str = "workspace-write"
    sand3d_root: str = "/mnt/d/sand3d"
    render_samples: int = 16
    render_width: int = 640
    render_height: int = 480
    render_device: str = "auto"
    instances: tuple = ()
    reuse_assessments: str = ""
    routing: str = "fixed"
    max_agent_calls: int | None = 0
    max_metered_tokens: int = 0
    max_handoffs: int = 48
    max_handoffs_per_object: int = 4


def _absolute(path):
    return str(Path(path).resolve()) if path else None


def _object_brief(scene_dir, state, instance_id, render_manifest=None):
    record = state["objects"][instance_id]
    asset = record.get("asset") or {}
    evidence = record.get("evidence") or {}
    images = evidence.get("images") or {}
    provenance = original_track(scene_dir, record)
    frame_id = provenance["optimal_frame"]
    rendered = None
    if render_manifest and frame_id is not None:
        rendered = next((entry for entry in render_manifest.get("frames") or [] if entry["frame_id"] == frame_id), None)
    structure_graph = state.get("scene_structure_graph") or build_scene_structure_graph(state)
    contact_proposals = []
    for edge in secondary_contact_candidates(scene_dir, state):
        source_id, target_id = (edge[field].split("/", 1)[0] for field in ("source", "target"))
        if instance_id not in {source_id, target_id} or edge["type"] != "leans_against":
            continue
        target = state["objects"].get(target_id)
        parts = []
        if target:
            _, _, part_name = edge["target"].partition("/")
            if part_name or edge.get("target_part_hint"):
                parts = contact_target_parts(target, part_name or edge["target_part_hint"])
        frame = (edge.get("evidence") or {}).get("frame_id")
        real = Path(scene_dir) / "color" / f"{frame}.jpg"
        contact_proposals.append({
            **edge, "captured_evidence": str(real.resolve()) if real.is_file() else None,
            "target_parts": [{"name": part["name"], "world_bounds": part["world_bounds"]} for part in parts],
        })
    return {
        "instance_id": instance_id,
        "uuid": record["uuid"],
        "kind": record["kind"],
        "category": record["category"],
        "world_bounds": record["world_bounds"],
        "structure": record.get("structure"),
        "support": {
            key: value for key, value in (record.get("support") or {}).items()
            if key in {
                "relationship", "support_instance_id", "support_surface_id",
                "support_surface_part", "support_component_id", "attachment_part_hint",
            }
        },
        "scene_structure": scene_structure_for_object(structure_graph, instance_id),
        "lean_evidence": contact_proposals,
        "target": asset.get("target"),
        "reference_texture": asset.get("reference_texture"),
        "program": _absolute(referenced_path(scene_dir, asset.get("program"))),
        "asset_views": [_absolute(referenced_path(scene_dir, path)) for path in asset.get("views") or []],
        "candidate_views": candidate_views(scene_dir, state, instance_id, render_manifest) if record["kind"] == "structure" else [],
        "evidence": {
            "review_sheet": _absolute(referenced_path(scene_dir, images.get("review_sheet"))),
            "reference_crop": _absolute(referenced_path(scene_dir, evidence.get("reference_crop"))),
            "reference_cutout": _absolute(referenced_path(scene_dir, evidence.get("reference_cutout"))),
            "front_view": _absolute(referenced_path(scene_dir, evidence.get("front_view"))),
            "front_view_candidates": [
                _absolute(referenced_path(scene_dir, path))
                for path in images.get("front_view_candidates") or []
            ],
            "mask_overlay": _absolute(referenced_path(scene_dir, images.get("sam3_mask_overlay"))),
            "optimal_frame_id": frame_id,
            "captured_comparison": rendered.get("comparison") if rendered else None,
            "original_track_id": provenance["original_track_id"],
            "original_track_metadata": provenance["metadata"],
            "legacy_frame_id": provenance["legacy_frame"],
        },
    }


def _runner(config, effort, timeout=None, *, role):
    runner = make_runner(
        config.agent_backend, codex_bin=config.codex_bin,
        dsh_bin=config.dsh_bin,
        permission_mode=config.dsh_permission_mode,
        reasoning_effort=effort,
        timeout=timeout or config.timeout,
    )
    budget = getattr(config, "_budget", None)
    return BudgetedRunner(runner, budget, role) if budget else runner


def _json_client(config, directory, role):
    client = make_json_client(config.agent_backend, directory, codex_bin=config.codex_bin,
                              timeout=300, max_retries=2)
    if budget := getattr(config, "_budget", None):
        if client.backend == "codex":
            client.runner = BudgetedRunner(client.runner, budget, role)
        else:
            client.before_request = lambda: budget.start(role)
            client.after_request = budget.finish
    return client


def _chunks(items, count):
    if not items:
        return []
    count = max(1, min(count, len(items)))
    return [items[index::count] for index in range(count) if items[index::count]]


def _critic_prompt(payload_path, output_path, instance_ids):
    return f"""You are a visual reconstruction critic in a larger scene-optimization team.
Read {payload_path}. Assess only these object ids: {json.dumps(instance_ids)}.
For each object, inspect its own real evidence sheet/crop and its captured-camera
real-vs-reconstruction comparison. Inspect an asset preview only when needed.
Do not load every object's images and do not modify any asset.

Identify concrete, visible reconstruction errors in silhouette, proportions,
construction, color, material/roughness and texture impression. Distinguish
segmentation/localization uncertainty from asset modeling errors. Use each object's
scene_structure.primary_relation to check its supported_by/attached_to target at the
named component, but do not invent a relation for unresolved or object_fallback evidence.
Incomplete SAM3
masks, glass and occlusion are limitations to record, not proof that the object is false.
For furniture with visible evidence of a duplicate track or false detection, use
segmentation_review and describe the physical object or surface actually visible.
Use transform_review when a distinct real object has the wrong position or orientation.
For doors/windows also inspect closed-frame construction, sill, wall relationship and
whether exterior scenery has been turned into excessive solid depth. For every structure,
inspect multiview_evidence.contact_sheet and all candidate_views comparisons, not only the
SAM-optimal view. complete_projected_geometry means the current model box fits the image,
not that the real object is necessarily unclipped. A missing SAM observation is not evidence
that the object is absent. Reconcile shape, color and glazing across full-box, distant and
original optimal views before recommending a rebuild.

Write valid JSON to {output_path}:
{{"assessments":[{{"instance_id":"...","severity":0,"issues":[{{"code":"...","description":"specific visible issue"}}],"recommended_action":"none|rebuild_asset|rebuild_asset_with_depth|segmentation_review|transform_review","confidence":0.0,"evidence":["absolute image paths actually inspected"]}}]}}
Severity: 0 good, 1 minor, 2 clearly visible quality problem, 3 severe/structural.
Include exactly one assessment per requested id. Cite only that object's own images.
Do not use pixel/PSNR/SSIM guesses. Finish only after re-reading valid JSON.
"""


def _validate_assessments(payload, expected, *, require_handoff=False):
    if not isinstance(payload, dict) or not isinstance(payload.get("assessments"), list):
        raise ValueError("Critic output has no assessments list")
    by_id = {}
    allowed = set(expected)
    for entry in payload["assessments"]:
        if not isinstance(entry, dict):
            raise ValueError("Each Critic assessment must be an object")
        instance_id = entry.get("instance_id")
        if instance_id not in allowed or instance_id in by_id:
            raise ValueError(f"Unknown or duplicate critic id: {instance_id}")
        if not isinstance(entry.get("severity"), int) or not 0 <= entry["severity"] <= 3:
            raise ValueError(f"Invalid severity for {instance_id}")
        if entry.get("recommended_action") not in {
            "none", "rebuild_asset", "rebuild_asset_with_depth", "segmentation_review", "transform_review",
        }:
            raise ValueError(f"Invalid critic action for {instance_id}")
        if not entry.get("issues") or not entry.get("evidence"):
            if entry["severity"] >= 2:
                raise ValueError(f"High-severity criticism needs issues/evidence: {instance_id}")
        if require_handoff:
            request = entry.get("handoff")
            if (not isinstance(request, dict) or not isinstance(request.get("to"), str)
                    or request["to"] not in ROUTES["critic"]
                    or not isinstance(request.get("reason"), str) or not request["reason"].strip()):
                raise ValueError(f"Critic handoff needs a destination and reason: {instance_id}")
        by_id[instance_id] = entry
    if set(by_id) != allowed:
        raise ValueError(f"Critic coverage mismatch: expected {allowed}, got {set(by_id)}")
    return by_id


def _run_critic(scene_dir, state, instance_ids, render_manifest, job_dir, config, context=None):
    job_dir.mkdir(parents=True, exist_ok=True)
    objects = []
    for instance_id in instance_ids:
        brief = _object_brief(scene_dir, state, instance_id, render_manifest)
        if brief["kind"] == "structure":
            brief["multiview_evidence"] = write_candidate_evidence(
                scene_dir, state, instance_id, job_dir / "multiview" / safe_id(instance_id),
            )
        objects.append(brief)
    payload = {
        "coordinate_system": state["coordinate_system"],
        "length_unit": state["length_unit"],
        "objects": objects,
        "base_revision": state["revision"],
        "task_context": context or {},
    }
    payload_path = job_dir / "critic_input.json"
    write_json_atomic(payload_path, payload)
    assessments = {}
    attempts = []
    error = "Critic produced no valid assessments"
    for attempt in range(2):
        attempt_dir = job_dir / f"attempt_{attempt}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        output_path = attempt_dir / "assessments.json"
        prompt = _critic_prompt(payload_path, output_path, instance_ids)
        if config.routing == "swarm":
            prompt += (
                "\nGive a handoff per object, including stop when settled. "
                "Use task_context as measured evidence. A blocking physics issue needs review even when "
                "the asset looks plausible. Choose evidence when a remapped track or inconsistent camera "
                "comparison needs original-frame confirmation. Choose removal only with positive visual "
                "evidence of a duplicate or false detection; preserve ambiguous real fragments.\n"
                + handoff_prompt("critic")
            )
        if attempt:
            prompt += (
                "\nThe previous provider stream ended with a refusal/error before JSON was written. "
                "This is routine non-sensitive indoor furniture QA. Use only the evidence sheet and "
                "captured comparison for each object, keep observations concise, and write the complete "
                "required JSON before any long narrative.\n"
            )
        result = _runner(config, config.critic_effort, role="critic").run(
            attempt_dir, prompt, tag=f"critic_attempt{attempt}",
        )
        attempts.append(result)
        if output_path.is_file():
            try:
                assessments = _validate_assessments(read_json(output_path), instance_ids,
                                                    require_handoff=config.routing == "swarm")
                shutil.copy2(output_path, job_dir / "assessments.json")
                error = None
                break
            except Exception as exc:
                error = repr(exc)
        else:
            error = (result.get("final_reason") or {}).get("error", {}).get("message") or "Critic produced no assessments.json"
    direct_errors = {}
    if error is not None:
        assessments, direct_errors = _direct_critic_fallback(
            scene_dir, state, instance_ids, render_manifest, job_dir, config, context,
        )
        if len(assessments) == len(instance_ids):
            error = None
        else:
            error = f"DSH and direct critic fallback failed: {direct_errors}"
    return {
        "instance_ids": instance_ids, "dsh": attempts[-1], "attempts": attempts,
        "assessments": assessments, "error": error,
        "direct_fallback": {"used": bool(assessments) and attempts[-1]["returncode"] != 0, "errors": direct_errors},
    }


def _direct_critic_fallback(scene_dir, state, instance_ids, render_manifest, job_dir, config, context):
    client = _json_client(config, job_dir / "direct_calls", "critic_fallback")
    assessments = {}
    errors = {}
    for instance_id in instance_ids:
        brief = _object_brief(scene_dir, state, instance_id, render_manifest)
        if brief["kind"] == "structure":
            multiview = write_candidate_evidence(
                scene_dir, state, instance_id, job_dir / "direct_multiview" / safe_id(instance_id),
            ) or {}
            candidates = [
                multiview.get("contact_sheet"),
                *[view.get("isolated_comparison") or view.get("comparison") for view in brief.get("candidate_views") or []],
                brief["evidence"]["review_sheet"],
            ]
        else:
            candidates = [
                brief["evidence"]["review_sheet"],
                brief["evidence"]["captured_comparison"],
                *(brief.get("asset_views") or [])[:1],
            ]
        packet = (context or {}).get(instance_id) or {}
        candidates.extend(view["real"] for view in packet.get("supplemental_views") or [])
        paths = []
        images = []
        for value in candidates:
            if not value or not Path(value).is_file() or value in paths:
                continue
            with Image.open(value) as source:
                image = source.convert("RGB")
                image.thumbnail((1280, 720), Image.LANCZOS)
                images.append(image.copy())
            paths.append(value)
        if not images:
            errors[instance_id] = "No readable evidence images"
            continue
        target = brief.get("target") or {}
        metadata = {
            "instance_id": instance_id,
            "category": brief["category"],
            "kind": brief["kind"],
            "target_canonical_dimensions": {
                key: target.get(key) for key in ("width", "depth", "height")
            },
            "structure": brief.get("structure"),
            "candidate_frames": [
                {key: view.get(key) for key in ("frame_id", "complete_projected_geometry", "view_cos", "selection_reason")}
                for view in brief.get("candidate_views") or []
            ],
        }
        system = "You are a visual QA critic for ordinary non-sensitive indoor 3D reconstruction. Return precise evidence-based JSON."
        user = f"""Assess this reconstructed object against the attached real evidence and real-vs-render comparison.
For structures, the first image is the real multiview contact sheet and following comparisons correspond to candidate_frames; reconcile all of them rather than relying on the SAM-optimal frame.
{json.dumps(metadata, ensure_ascii=False)}
Severity 0 good, 1 minor, 2 visible quality problem, 3 severe/structural.
Use recommended_action none, rebuild_asset, rebuild_asset_with_depth, segmentation_review, or transform_review.
Distinguish incomplete SAM3 evidence from procedural shape/material errors. Do not reject glass, occlusion or partial masks by themselves.
Use segmentation_review for furniture with positive evidence of a duplicate or false detection.
Return one JSON object with keys instance_id, severity (integer), issues (list of {{code,description}}),
recommended_action, confidence (0..1), observation. For severity 0, issues may be empty.
Do not include evidence paths; the caller records exactly which images were supplied.
"""
        try:
            task = "critic"
            if config.routing == "swarm":
                task = "swarm_critic"
                user += "\n" + handoff_prompt("critic") + "\n" + json.dumps(packet, ensure_ascii=False)
            payload = client.complete_json(system, user, images=images, max_tokens=2200, task=task)
            entry = payload.get("assessment") or payload
            if isinstance(entry, dict) and isinstance(entry.get("assessments"), list):
                entry = entry["assessments"][0]
            entry["instance_id"] = instance_id
            entry["evidence"] = paths
            validated = _validate_assessments({"assessments": [entry]}, [instance_id],
                                              require_handoff=config.routing == "swarm")
            assessments.update(validated)
        except AgentBudgetExhausted:
            raise
        except Exception as exc:
            errors[instance_id] = repr(exc)
    write_json_atomic(job_dir / "direct_assessments.json", assessments)
    write_json_atomic(job_dir / "direct_errors.json", errors)
    if assessments:
        write_json_atomic(job_dir / "assessments.json", {"assessments": list(assessments.values())})
    return assessments, errors


def _geometry_assessments(scene_dir, state, validation):
    result = {}
    for warning in validation.get("warnings") or []:
        if warning.get("code") == "excessive_window_depth":
            instance_id = warning["instance_id"]
            result[instance_id] = {
                "instance_id": instance_id,
                "severity": 3,
                "issues": [{"code": "excessive_window_depth", "description": warning["detail"]}],
                "recommended_action": "rebuild_asset_with_depth",
                "confidence": 1.0,
                "evidence": ["deterministic_geometry_validation"],
            }
    source_report = read_json(Path(scene_dir) / "room_bounds_estimate.json", {}) or {}
    sources = {} if (state.get("room") or {}).get("footprint_xy") else (source_report.get("sides") or {})
    for issue in (validation.get("physics") or {}).get("issues") or []:
        blocking = bool(issue.get("blocking"))
        if not blocking and issue.get("code") != "physics_object_interpenetration":
            continue
        instance_ids = [issue["instance_id"]]
        if issue.get("other_instance_id"):
            instance_ids.append(issue["other_instance_id"])
        for instance_id in instance_ids:
            action = "transform_review"
            if issue["code"] == "physics_room_violation":
                boundaries = {witness.get("boundary") for witness in issue.get("witnesses") or []}
                if any((sources.get(side) or {}).get("source") == "floor_fallback" for side in boundaries):
                    action = "room_review"
            if state["objects"][instance_id].get("kind") == "structure":
                action = "structure_review"
            entry = {
                "instance_id": instance_id, "severity": 3 if blocking else 2,
                "issues": [{
                    "code": issue["code"],
                    "description": "Actual mesh diagnostic. Distinguish transform, asset size, canonical axis mapping and room-boundary error; open-mesh estimates require visual review.",
                }],
                "recommended_action": action, "confidence": 0.95 if blocking else 0.65,
                "evidence": ["deterministic_mesh_physics"],
                "physics": issue,
            }
            previous = result.get(instance_id)
            if previous:
                entry["issues"] = previous["issues"] + entry["issues"]
                entry["evidence"] = previous["evidence"] + [
                    value for value in entry["evidence"] if value not in previous["evidence"]
                ]
                entry["confidence"] = max(previous["confidence"], entry["confidence"])
                if previous.get("physics") and float(previous["physics"].get("max_depth") or 0.0) >= float(issue.get("max_depth") or 0.0):
                    entry["physics"] = previous["physics"]
                    entry["recommended_action"] = previous["recommended_action"]
            result[instance_id] = entry
    placement_evidence = {}
    for instance_id, record in state["objects"].items():
        gap = floor_support_gap(state, record)
        relationship = (record.get("support") or {}).get("relationship")
        if (gap is not None and FLOOR_SUPPORT_TOLERANCE_M < abs(gap)
                and relationship in UNRESOLVED_RELATIONSHIPS | FLOOR_RELATIONSHIPS):
            placement_evidence[instance_id] = [{
                "code": "review_floor_support", "floor_gap_m": gap,
                "description": "Review the captured object base and the proposed floor support.",
            }]
    verified_leans = {
        (edge["source"], edge["target"].split("/", 1)[0])
        for edge in state.get("secondary_contacts") or []
        if edge["type"] == "leans_against" and edge.get("resolution") == "verified"
        and edge.get("enforcement") != "required"
    }
    for edge in secondary_contact_candidates(scene_dir, state):
        source = edge["source"]
        if (edge["type"] != "leans_against" or edge.get("enforcement") != "observed"
                or source not in state["objects"]
                or (source, edge["target"].split("/", 1)[0]) in verified_leans):
            continue
        placement_evidence.setdefault(source, []).append({
            "code": "review_leaning_contact",
            "description": "Review the captured evidence for lateral contact while preserving primary support.",
            "target": edge["target"], "target_part_hint": edge.get("target_part_hint"),
        })
    for instance_id, issues in placement_evidence.items():
        entry = result.setdefault(instance_id, {
            "instance_id": instance_id, "severity": 2, "issues": [],
            "recommended_action": "transform_review", "confidence": 0.7,
            "evidence": ["deterministic_geometry_validation"],
        })
        entry["placement_diagnostics"] = True
        entry["issues"].extend(issues)
    return result


def _merge_assessment(geometric, visual, *, allow_removal=False):
    """Preserve physics priority and review suspected false furniture detections."""
    merged = dict(geometric)
    merged["issues"] = list(visual.get("issues") or []) + [
        issue for issue in geometric.get("issues") or []
        if issue not in (visual.get("issues") or [])
    ]
    merged["evidence"] = list(visual.get("evidence") or []) + [
        evidence for evidence in geometric.get("evidence") or []
        if evidence not in (visual.get("evidence") or [])
    ]
    merged["severity"] = max(
        int(geometric.get("severity", 0)), int(visual.get("severity", 0)),
    )
    if allow_removal and visual.get("recommended_action") == "segmentation_review" and visual.get("severity", 0) >= 2:
        merged["recommended_action"] = "segmentation_review"
        merged["confidence"] = visual.get("confidence", 0.0)
    elif geometric.get("physics") or geometric.get("placement_diagnostics"):
        merged["recommended_action"] = geometric["recommended_action"]
        merged["confidence"] = max(
            float(geometric.get("confidence", 0.0)), float(visual.get("confidence", 0.0)),
        )
    elif int(visual.get("severity", 0)) >= int(geometric.get("severity", 0)):
        merged["recommended_action"] = visual.get("recommended_action")
        merged["confidence"] = visual.get("confidence")
    merged["visual_severity"] = visual.get("severity")
    merged["visual_recommended_action"] = visual.get("recommended_action")
    if "handoff" in visual:
        merged["handoff"] = visual["handoff"]
    return merged


def _assessment_priority(assessment):
    """Blocking room/mesh issues precede appearance work, with deepest first."""
    physics = assessment.get("physics") or {}
    blocking = physics.get("blocking") is True
    depth = float(physics.get("max_depth") or 0.0) if blocking else 0.0
    return (
        0 if blocking else 1,
        -depth,
        0 if blocking and physics.get("code") == "physics_room_violation" else 1,
        -int(assessment.get("severity", 0)),
        assessment.get("recommended_action") != "rebuild_asset_with_depth",
        assessment.get("instance_id") or "",
    )


def _priority_summary(assessment):
    physics = assessment.get("physics") or {}
    return {
        "instance_id": assessment.get("instance_id"),
        "priority_class": "blocking_physics" if physics.get("blocking") else "estimated_physics" if physics else "visual_or_other",
        "physics_code": physics.get("code"),
        "max_depth": physics.get("max_depth"),
        "severity": assessment.get("severity"),
        "recommended_action": assessment.get("recommended_action"),
        "visual_recommended_action": assessment.get("visual_recommended_action"),
    }


def _copy_artifact(destination, path):
    if path and Path(path).is_file():
        shutil.copy2(path, destination / Path(path).name)
        return str(destination / Path(path).name)
    return None


def _modeler_prompt(workspace, category, target, issue_path, slug):
    dims = [float(target[key]) * 1000.0 for key in ("width", "depth", "height")]
    artwork_note = (
        "For this flat artwork, focus on the sand3d frame, mat, backing and thickness. "
        "Keep the picture surface simple: a separate audited front-reference texture will "
        "supply the actual artwork after your build. Do not create geometric trees, "
        "mountains, brush strokes or other guessed picture content."
        if category.strip().lower() in TEXTURE_CATEGORIES else ""
    )
    return f"""You are the object-modeling specialist for {category}. Improve an existing
sand3d asset; this is a supervised revision, not a one-shot rebuild.
Work only in {workspace}. Read issues.json, target.json, the real reference images,
captured_comparison.jpg when present, and current asset previews. Start from the
existing model_program.py rather than discarding all working geometry. When
multiview/candidate_frames.jpg exists, inspect it, its per-frame projections and every
candidate_*_comparison.jpg before editing. Reconcile the asset across those views; the
original SAM-optimal frame is only one evidence source, and projected model boxes do
not prove that the real structure is unclipped.
If floor_contact_*.jpg is present, inspect those real views and the floor repair in
issues.json. The Coordinator seats the rebuilt asset using its actual bottom.
Keep the ground contact credible and preserve the parts whose height already matches
the captured views. Use the named assembly and the reviewed target size.

The canonical target is Z-up, front -Y, millimetres:
W x D x H = {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f}.
The bbox is a hard gate: every axis within 5%, bbox_ok true. Width/height normally
come from complete SAM3D geometry. If dimension_correction.json exists, its reviewed
absolute target is intentional: rebuild the sand3d proportions to that target rather
than stretching a final mesh, and retain the original crop/cutout as visual evidence.
If target.json contains a corrected structure depth, keep width, height and wall pose
unchanged and simplify unobservable jamb/exterior depth instead of a deep outdoor diorama.
The original generated alternatives are front_candidate_*.png when present; compare them
with the selected front_view.png and original crop/cutout instead of assuming the SAM mask
is a complete silhouette.

Use sand3d and retain semantic named parts. Preserve or improve upward support
surfaces on seats, tabletops, shelves and other support objects; do not remove or
rename away a used top surface. issues.json.scene_structure records the exact
supported_by/attached_to components and assembly relations that must remain valid.
For windows, keep a closed assembly with separate
frame/jamb/sash/sill and independently transparent glass. Do not make the window
opaque and do not use hundreds of solid leaves as a substitute for material quality.
{artwork_note}
{"For a pillow/cushion with dimension_correction.json, rebuild it upright: broad fabric faces lie on vertical X-Z planes, thickness is along Y, and the bottom rests at Z=0. Do not keep the old horizontal cushion shells or merely rotate the exported mesh. Retain soft loft, fabric and sewn seams." if category.strip().lower() in {"pillow", "cushion", "throw pillow", "throw cushion"} else ""}
Improve observable shape, bevels, seams, palette, roughness/metallic and small details.
Use PBR material kinds/colors; avoid flat toy-like default colors. No network.

Tools:
- Read /mnt/d/sand3d/docs/api.md and guidelines.md only as needed.
- Build: ./run_sand3d.sh {ROOT / 'src/sand3d_tools/build_asset.py'} model_program.py out/asset --name {slug} --target-size {dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f} --views "0,8;-35,15" --res 480x640 --samples 16
- Inspect both out/asset/{slug}_view*.png after each build.
Perform 2-3 focused build/render/visual-edit iterations, not just one bbox fix.
Keep at most 60 tool calls: make the first build by call 8, then prioritize the most
visible differences and simplify secondary details before the timeout.
Keep the final model_program.py, out/asset/{slug}.glb, catalog, summary and previews.
Report remaining differences honestly. Do not edit pipeline/state/revision files.
"""


def _run_modeler(scene_dir, state, assessment, run_workspace, render_manifest, config,
                 depth=None, target_override=None, *, floor_contact_images=()):
    instance_id = assessment["instance_id"]
    record = state["objects"][instance_id]
    asset = record.get("asset") or {}
    if not asset.get("program"):
        return {"instance_id": instance_id, "status": "skipped", "reason": "No editable sand3d program"}
    workspace = run_workspace / safe_id(instance_id)
    workspace.mkdir(parents=True, exist_ok=True)
    shutil.copy2(referenced_path(scene_dir, asset["program"]), workspace / "model_program.py")
    brief = _object_brief(scene_dir, state, instance_id, render_manifest)
    for source, name in (
        (brief["evidence"]["reference_crop"], "reference_crop.jpg"),
        (brief["evidence"]["reference_cutout"], "reference_cutout.jpg"),
        (brief["evidence"]["front_view"], "front_view.png"),
        (brief["evidence"]["review_sheet"], "evidence_sheet.jpg"),
        (brief["evidence"]["captured_comparison"], "captured_comparison.jpg"),
    ):
        if source and Path(source).is_file():
            shutil.copy2(source, workspace / name)
    for index, source in enumerate(brief["evidence"].get("front_view_candidates") or []):
        if source and Path(source).is_file():
            shutil.copy2(source, workspace / f"front_candidate_{index}.png")
    for index, source in enumerate(brief["asset_views"]):
        if Path(source).is_file():
            shutil.copy2(source, workspace / f"current_view{index}.png")
    for source in floor_contact_images:
        path = Path(source)
        shutil.copy2(path, workspace / f"floor_contact_{path.name}")
    if record["kind"] == "structure":
        write_candidate_evidence(scene_dir, state, instance_id, workspace / "multiview")
        for view in brief.get("candidate_views") or []:
            source = view.get("comparison")
            if source and Path(source).is_file():
                shutil.copy2(source, workspace / f"candidate_{view['frame_id']:04d}_comparison.jpg")
    target = copy.deepcopy(asset["target"])
    if depth is not None:
        target["depth"] = float(depth)
    if target_override is not None:
        target.update(copy.deepcopy(target_override))
        write_json_atomic(workspace / "dimension_correction.json", {
            "previous": asset["target"], "requested": target,
            "reason": "Planner size correction using rebuilt sand3d proportions.",
        })
    write_json_atomic(workspace / "target.json", target)
    write_json_atomic(workspace / "issues.json", assessment)
    _write_run_wrapper(workspace, config.sand3d_root)
    slug = re.sub(r"[^a-z0-9]+", "_", record["category"].lower()).strip("_") or "object"
    prompt = _modeler_prompt(workspace, record["category"], target, workspace / "issues.json", slug)
    if config.routing == "swarm":
        prompt += ("\nIf no repair is justified, you may write handoff.json with to and reason. "
                   "Use handoff_context in issues.json when supplied. " + handoff_prompt("modeler"))
    result = _runner(config, config.modeling_effort, config.model_timeout, role="modeler").run(
        workspace, prompt, tag="modeler",
    )
    artifacts = _summarize_agent_artifacts(workspace, slug)
    validation = None
    if artifacts["glb_exists"] and artifacts["program_exists"]:
        try:
            validation, _ = _validate_glb_against_target(artifacts["glb_path"], target, 0.10)
        except Exception as exc:
            validation = {"ok": False, "error": repr(exc)}
    artifact_complete = bool(
        artifacts["glb_exists"] and artifacts["program_exists"]
        and artifacts["catalog_path"] and Path(artifacts["catalog_path"]).is_file()
        and validation and validation.get("ok")
    )
    success = artifact_complete and (result["completed"] or result["timed_out"])
    completion_mode = "completed" if result["completed"] else "timeout_artifact_audit" if success else "failed"
    return {
        "instance_id": instance_id,
        "status": "asset_ready" if success else "failed",
        "completion_mode": completion_mode,
        "workspace": str(workspace),
        "dsh": result,
        "artifacts": artifacts,
        "glb_validation": validation,
        "corrected_depth": depth,
        "corrected_dimensions": target_override,
        "target": target,
        "assessment": assessment,
        "reference_texture": (
            str(workspace / "front_view.png")
            if record["category"].strip().lower() in TEXTURE_CATEGORIES and (workspace / "front_view.png").is_file()
            else None
        ),
    }


def _operation_for_model(result):
    artifacts = result["artifacts"]
    return {
        "op": "set_asset",
        "instance_id": result["instance_id"],
        "glb": artifacts["glb_path"],
        "program": artifacts["program_path"],
        "catalog": artifacts["catalog_path"],
        "summary": artifacts["summary_path"],
        "reference_texture": result.get("reference_texture"),
        "views": artifacts.get("views") or [],
    }


def _placement_prompt(payload_path, output_path):
    return f"""You are a physical-placement Planner in a scene reconstruction team.
Read {payload_path}, inspect the listed real/captured comparison images for this object,
and diagnose the reported actual-mesh physics issue. An AABB broad-phase hit is not the
final collision result; use the supplied depth, witnesses, support and mesh limitations.
Distinguish a wrong or unresolved support relation, object transform error, wrong asset size,
wrong fallback room boundary, legitimate contact, and insufficient evidence.
For a possible floor support repair, inspect floor_contact_views, including the actual base,
where possible. Projected points locate the area to inspect. A small gap in the reconstruction
does not establish what supports the real object.
Review lean_evidence when present. The primary support still carries the object. Check whether
the named side/back component actually braces it above the base. Plan a translation,
rotation or asset repair with visual evidence. Preserve a valid primary support and leave
unconfirmed contact as a hypothesis. Deep interpenetration is a separate defect.
For structures inspect the real multiview images, not just the current model box or
SAM-optimal crop. Occlusion may truncate a window, but wood trim and outdoor scenery
must not become a deep solid box. Work in the supplied metric Z-up coordinate system.

Write {output_path} with one JSON object:
{{"action":"floor_support|transform|resize|axis_permutation|room|structure|none","translation":[0.0,0.0,0.0],"roll_degrees":0.0,"pitch_degrees":0.0,"yaw_degrees":0.0,"target":{{"width":0.0,"depth":0.0,"height":0.0}},"wall_side":"x_min|x_max|y_min|y_max","move_attached_structures":false,"opening":{{"world_width":0.0,"world_height":0.0,"center_u":0.0,"bottom_z":0.0,"top_z":0.0}},"depth":0.12,"interior_projection":0.04,"allow_occluded_completion":false,"rationale":"cause and evidence for the repair","evidence":["absolute image paths actually inspected"]}}
Choose only one action and fill fields relevant to it.
- floor_support: for an unresolved or existing floor relation. Cite a listed real color
  frame and explain why it supports a floor relation. The tool moves the actual mesh bottom
  to the floor. Leave horizontal position and rotation for a separate repair.
  If a rigid snap would displace parts that already align in the captured views, you may
  also supply a valid resize target for a sand3d rebuild in the same candidate. Describe
  what to extend or shorten so the rebuilt object keeps those parts at the observed height.
  Otherwise omit target. Use the current metric world bounds and canonical target to
  account for the object's scale.
  Use none when the object's identity or support is still uncertain.
- transform: finite XYZ displacement in world metres. Roll, pitch and yaw rotate about
  world X, Y and Z in that order around the object's center before translation. Include
  tilt when the captured relation supports it. Objects on a named surface are reseated.
- resize: positive absolute canonical dimensions in metres. The Modeler rebuilds the
  sand3d proportions. Use the captured views and room geometry to justify the size.
- axis_permutation: only for a pillow/cushion whose canonical up-axis is demonstrably
  wrong. Swap depth and height while preserving width and every dimension's magnitude.
- room: only a wall side explicitly marked floor_fallback in room_sides can move outward.
  A SAM-supported wall cannot move merely to accommodate an object. If attached structures
  are listed, move_attached_structures=true explicitly requests equal wall-normal relocation
  with preserved projection and rebuilt openings.
- structure: for doors/windows only. Give absolute world opening width, height, tangent
  center_u, bottom_z and top_z, plus total depth and interior_projection. center_u is X
  for a y-wall and Y for an x-wall. For occluded-window completion use
  allow_occluded_completion=true, explicit top_z and at least two distinct color/<id>.jpg
  views showing the more complete outline. The opening must fit its wall. Use the observed
  jamb and the wall thickness to choose depth and interior_projection so the assembly spans
  the wall. The Coordinator rebuilds the asset and the opening together.
- none: use when contact is legitimate, evidence is contradictory, a SAM wall would need
  unsupported movement, or no repair is justified. Never invent a repair to pass.
Cite only real paths from the payload and actually inspect them. Do not edit scene state,
assets, GLBs or any file other than the requested decision JSON.
"""


def _run_placement_task(scene_dir, state, assessment, run_workspace, render_manifest, config, *, follow=None):
    instance_id = assessment["instance_id"]
    record = state["objects"][instance_id]
    workspace = run_workspace / safe_id(instance_id) / "placement"
    workspace.mkdir(parents=True, exist_ok=True)
    source_report = read_json(Path(scene_dir) / "room_bounds_estimate.json", {}) or {}
    room = state.get("room") or {}
    attached = {side: [] for side in wall_segments(room)}
    for object_id, item in state["objects"].items():
        side = (item.get("structure") or {}).get("wall_id")
        if side in attached:
            attached[side].append(object_id)
    payload = {
        "object": _object_brief(scene_dir, state, instance_id, render_manifest),
        "assessment": assessment,
        "room": room, "room_sides": {} if room.get("footprint_xy") else (source_report.get("sides") or {}),
        "support_graph": state.get("support_graph"),
        "attached_structures_by_side": attached,
        "base_revision": state["revision"],
        "coordinate_system": state.get("coordinate_system"),
        "length_unit": state.get("length_unit"),
    }
    gap = floor_support_gap(state, record)
    if gap is not None and (record.get("support") or {}).get("relationship") in (
        UNRESOLVED_RELATIONSHIPS | FLOOR_RELATIONSHIPS
    ):
        payload["floor_contact_views"] = floor_contact_views(scene_dir, record, gap)
        frame_id = _frame_for_object(scene_dir, record)
        original = Path(scene_dir) / "color" / f"{frame_id}.jpg"
        if original.is_file() and all(view["frame_id"] != frame_id for view in payload["floor_contact_views"]):
            payload["floor_contact_views"].append({"frame_id": frame_id, "real": str(original.resolve())})
    payload_path = workspace / "planner_input.json"
    output_path = workspace / "placement_decision.json"
    write_json_atomic(payload_path, payload)
    prompt = _placement_prompt(payload_path, output_path)
    if follow:
        prompt += ("\nUse assessment.handoff_context when supplied. Include a modeler handoff when a resize, "
                   "axis correction or structure repair needs a new asset. If action is none you may request "
                   "a different specialist or more evidence. " + handoff_prompt("planner"))
    dsh = _runner(config, config.critic_effort, role="planner").run(workspace, prompt, tag="planner")
    if not dsh.get("completed"):
        return {"instance_id": instance_id, "status": "failed", "reason": "Placement Planner did not complete", "dsh": dsh}
    decision = read_json(output_path)
    if not isinstance(decision, dict):
        return {"instance_id": instance_id, "status": "failed", "reason": "Missing placement_decision.json", "dsh": dsh}
    evidence = decision.get("evidence")
    scene_root = Path(scene_dir).resolve()
    if decision.get("action") != "none" and (
        not isinstance(evidence, list) or not evidence
        or any(
            not isinstance(path, str) or not Path(path).is_file()
            or not Path(path).resolve().is_relative_to(scene_root)
            for path in evidence
        )
    ):
        raise ValueError("Planner repair must cite existing evidence images inside this scene")
    if decision.get("action") == "floor_support" and not (
        {str(Path(path).resolve()) for path in evidence}
        & {view["real"] for view in payload.get("floor_contact_views") or []}
    ):
        raise ValueError("Planner floor repair must cite a listed captured view")
    operation = placement_operation(scene_dir, state, assessment, decision, source_report)
    if operation is None:
        return {
            "instance_id": instance_id, "status": "skipped", "reason": decision.get("rationale"),
            "dsh": dsh, "planner_decision": decision,
        }
    operations = [operation]
    model_operation = operation
    if operation["op"] == "set_floor_support" and decision.get("target") is not None:
        model_operation = placement_operation(scene_dir, state, assessment, {**decision, "action": "resize"}, source_report)
        operations.append(model_operation)
    if model_operation["op"] in {"set_asset_dimensions", "set_asset_axis_permutation", "set_structure_geometry"}:
        if follow:
            request = decision.get("handoff")
            if not isinstance(request, dict) or request.get("to") != "modeler":
                return {"instance_id": instance_id, "status": "skipped", "reason": "Asset repair needs a Modeler handoff",
                        "planner_decision": decision, "dsh": dsh}
            if follow("planner", request) != "modeler":
                return {"instance_id": instance_id, "status": "skipped", "reason": "Modeler handoff was denied",
                        "dsh": dsh}
        model_assessment = copy.deepcopy(assessment)
        model_assessment["planner_decision"] = decision
        model_assessment["recommended_action"] = "rebuild_asset"
        floor_images = []
        if operation["op"] == "set_floor_support":
            allowed = {view["real"] for view in payload["floor_contact_views"]}
            floor_images = sorted(allowed & {str(Path(path).resolve()) for path in evidence})
            model_assessment["floor_support_gap_m"] = gap
        result = _run_modeler(
            scene_dir, state, model_assessment, run_workspace / "asset", render_manifest,
            config, depth=model_operation.get("depth"),
            target_override=model_operation.get("target") or model_operation.get("asset_target"),
            floor_contact_images=floor_images,
        )
        if result.get("status") == "asset_ready":
            result["operations"] = [*operations, _operation_for_model(result)]
        result["planner"] = dsh
        result["planner_decision"] = decision
        result["placement_changed"] = True
        return result
    return {
        "instance_id": instance_id, "status": "asset_ready", "operations": [operation],
        "dsh": dsh, "planner_decision": decision, "artifacts": {},
        "assessment": assessment, "placement_changed": True,
    }


def _render_environment():
    env = dict(os.environ)
    conda_prefix = env.get("CONDA_PREFIX") or str(Path(sys.executable).resolve().parents[1])
    env["PATH"] = str(Path(conda_prefix) / "bin") + ":" + env.get("PATH", "")
    env["CONDA_PREFIX"] = conda_prefix
    env["LD_LIBRARY_PATH"] = str(Path(conda_prefix) / "lib")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run_logged(command, log_path, timeout=7200, environment=None):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [str(value) for value in command], cwd=ROOT, env=environment,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, 15)
            code = process.wait(timeout=30)
            if code == 0:
                code = -1
    if code != 0:
        raise RuntimeError(f"Command failed ({code}); see {log_path}")


def _render_revision(store, revision, output_dir, instance_ids, config, extra_frames=()):
    state = read_json(store.revision_path(revision) / "scene_state.json")
    instance_ids = [instance_id for instance_id in instance_ids if instance_id in state["objects"]]
    frames = set(extra_frames)
    for instance_id in instance_ids:
        record = state["objects"][instance_id]
        if record["kind"] == "structure":
            frames.update(
                item["frame_id"] for item in candidate_structure_frames(
                    store.scene_dir, state, instance_id,
                )
            )
        else:
            frame_id = _frame_for_object(store.scene_dir, record)
            if frame_id is not None:
                frames.add(frame_id)
    frames = sorted(frames)
    if not frames:
        raise ValueError("No captured evidence frames selected for agent rendering")
    _run_logged([
        sys.executable,
        ROOT / "outputs/render_agent_views.py", store.scene_dir, output_dir,
        "--revision", revision, "--frames", ",".join(map(str, frames)),
        *(["--instances", ",".join(instance_ids), "--isolate"] if instance_ids else []),
        "--width", config.render_width, "--height", config.render_height,
        "--samples", config.render_samples, "--device", config.render_device,
    ], Path(output_dir) / "render.log", environment=_render_environment())
    return read_json(Path(output_dir) / "render_manifest.json")


def _frame_entry(manifest, frame_id):
    return next((entry for entry in manifest.get("frames") or [] if entry["frame_id"] == frame_id), None)


ROOM_REPAIR_REVIEW = (
    "Judge the fallback wall and floor adjustment at the captured viewpoints. Compare the "
    "before and after room corners, wall spans, and the object's placement relative to the wall. "
    "Require a reduction of the targeted room violation and visual support for the changed boundary. "
    "An inherited object collision outside this room edit belongs to a separate review. "
    "Cite at least one full comparison on each side."
)


def _verifier_prompt(payload_path, output_path, instance_id, *, room_repair=False):
    if room_repair:
        return f"""You are an independent verifier for a room boundary repair requested by {instance_id}.
Read {payload_path} and its full captured-camera comparisons. {ROOM_REPAIR_REVIEW}
Use deterministic_validation to check the result. Set placement_improved for the room edit
and structure_ok for preserved room and structural geometry. Accept only an overall improvement.
Write {output_path}:
{{"instance_id":"{instance_id}","decision":"accept|reject","overall":"better|worse|unchanged","shape_improved":false,"material_improved":false,"placement_improved":false,"structure_ok":false,"observation":"specific comparison","remaining_issues":[],"evidence":["absolute image paths actually inspected"]}}
Re-read the JSON before finishing. Do not modify assets.
"""
    return f"""You are an independent visual/physical verifier. You did not propose this edit.
Read {payload_path} and judge only {instance_id}. Compare real evidence, before/after
captured-camera images and asset previews, using isolated comparisons when available.
Check shape, proportions, colors, material/roughness, construction and texture. For windows
also require closed framing, transparent glass and plausible jamb/sill depth. For every
structure inspect multiview_evidence.contact_sheet and all before/after candidate_views,
not only the SAM-optimal view. Furniture structure_ok requires coherent assembly and
preserved support surfaces.

Read deterministic_validation including physics_before/physics_after. Never override a
hard deterministic error. {PHYSICS_REVIEW}
For transform, size or room repair, placement_improved is true
only when the reported physical problem decreased or, for a visual-only pose issue, the
new position or yaw clearly fits the real views better. Reject new important physical
problems or a placement that conflicts with the real views.
A wall expansion is not automatically the right repair. For appearance-only edits,
placement_improved may be false. A bbox pass alone is not improvement.

Accept only an overall improvement without an important visual or physical regression.
If mask_iou_review_required is present, explicitly explain it against the real crop:
incomplete SAM evidence can favor the old shape, so review it rather than ignoring it or
mechanically rejecting. Reject insufficient evidence or a result that is merely different.
Write {output_path}:
{{"instance_id":"{instance_id}","decision":"accept|reject","overall":"better|worse|unchanged","shape_improved":false,"material_improved":false,"placement_improved":false,"structure_ok":false,"observation":"specific visual/physical comparison","remaining_issues":["..."],"evidence":["absolute image paths actually inspected"]}}
Cite only paths from the payload. Re-read the JSON before finishing. Do not modify assets.
"""


def _direct_verifier_fallback(payload, job_dir, config):
    instance_id = payload["instance_id"]
    room_repair = payload.get("room_repair")
    paths = []
    def add(path):
        if path and Path(path).is_file() and path not in paths:
            paths.append(path)
    if room_repair:
        for before, after in zip(payload["before"]["candidate_views"], payload["after"]["candidate_views"]):
            add(before["comparison"])
            add(after["comparison"])
    else:
        for path in (payload.get("floor_support_change") or {}).get("evidence") or []:
            add(path)
        add((payload.get("multiview_evidence") or {}).get("contact_sheet"))
        for side in ("before", "after"):
            for view in (payload.get(side) or {}).get("candidate_views") or []:
                add(view.get("isolated_comparison") or view.get("comparison"))
        for side in ("before", "after"):
            add((payload.get(side) or {}).get("isolated_comparison") or (payload.get(side) or {}).get("captured_comparison"))
            if payload.get("kind") != "structure":
                for path in (payload.get(side) or {}).get("asset_views") or []:
                    add(path)
    paths = paths[:12]
    if not paths:
        raise ValueError("No readable before/after evidence for direct verifier")
    images = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((1120, 720), Image.LANCZOS)
            images.append(image.copy())
    context = {
        "instance_id": instance_id, "category": payload.get("category"), "kind": payload.get("kind"),
        "corrected_depth": payload.get("corrected_depth"),
        "corrected_dimensions": payload.get("corrected_dimensions"),
        "planner_decision": payload.get("planner_decision"),
        "room_repair": room_repair,
        "floor_support_change": payload.get("floor_support_change"),
        "opening_correction": (payload.get("structure") or {}).get("opening_correction"),
        "deterministic_validation": payload.get("deterministic_validation"),
        "reference_texture_applied": bool(payload.get("reference_texture")),
        "image_order": paths,
    }
    system = "You are an independent visual/physical QA verifier for ordinary indoor reconstruction. Return only evidence-based JSON."
    review_rules = ROOM_REPAIR_REVIEW if room_repair else """The first image may be a real multiview contact sheet. Subsequent images follow image_order.
Require overall improvement without important regression. Check shape, materials, construction,
support, and the supplied before/after physics. Set placement_improved only when a transform,
size or room edit reduces the physical issue, or when a visual-only pose repair fits the
real views better. Require visual support and no important new physical issue. Windows
need transparent glass and plausible depth. A bbox pass is insufficient; incomplete masks are
not automatic proof for either side. Reject insufficient evidence or merely different output.
"""
    user = f"""Compare the attached real evidence and BEFORE/AFTER reconstruction images for {instance_id}.
{json.dumps(context, ensure_ascii=False)}
{review_rules}
{PHYSICS_REVIEW if not room_repair else ""}
Return JSON with decision (accept|reject), overall (better|worse|unchanged), shape_improved,
material_improved, placement_improved, structure_ok (booleans), observation, remaining_issues.
"""
    client = _json_client(config, job_dir / "direct_calls", "verifier_fallback")
    verdict = client.complete_json(system, user, images=images, max_tokens=2000, task="verifier")
    verdict["instance_id"] = instance_id
    verdict["evidence"] = paths
    return verdict


def _run_verifier(scene_dir, state, parent_state, instance_id, parent_manifest,
                  candidate_manifest, model_result, validation, job_dir, config, *, extra_evidence=None):
    job_dir.mkdir(parents=True, exist_ok=True)
    room_repair = model_result.get("room_repair")
    floor_repair = next((operation for operation in model_result.get("operations") or []
                         if operation.get("op") == "set_floor_support"), None)
    brief = _object_brief(scene_dir, state, instance_id, candidate_manifest)
    added_object = instance_id not in (parent_state.get("objects") or {})
    previous = (
        {"asset_views": [], "candidate_views": []} if added_object
        else _object_brief(scene_dir, parent_state, instance_id, parent_manifest)
    )
    frame_id = brief["evidence"]["optimal_frame_id"]
    before_frame = _frame_entry(parent_manifest, frame_id)
    after_frame = _frame_entry(candidate_manifest, frame_id)
    relevant_errors = [
        item for item in (validation.get("new_errors") or []) + (validation.get("changed_instance_errors") or [])
        if item.get("instance_id") == instance_id
    ]
    relevant_warnings = [
        item for item in validation.get("warnings") or [] if item.get("instance_id") == instance_id
    ]
    parent_validation = read_json(
        Path(scene_dir) / "scene_revisions" / parent_state["revision"] / "validation.json", {},
    ) or {}
    def physics_issues(report):
        return [
            issue for issue in (report.get("physics") or {}).get("issues") or []
            if instance_id in {issue.get("instance_id"), issue.get("other_instance_id")}
        ]
    def relates_to_object(change):
        issue = change["after"] or change["before"]
        return instance_id in {issue.get("instance_id"), issue.get("other_instance_id")}
    payload = {
        **brief,
        "base_revision": parent_state["revision"],
        "candidate_revision": state["revision"],
        "handoff_evidence": extra_evidence,
        "added_object": added_object,
        "multiview_evidence": write_candidate_evidence(
            scene_dir, state, instance_id, job_dir / "multiview",
        ) if state["objects"][instance_id]["kind"] == "structure" else None,
        "before": {
            "asset_views": previous["asset_views"],
            "candidate_views": previous.get("candidate_views") or [],
            "captured_comparison": before_frame.get("comparison") if before_frame else None,
            "isolated_comparison": ((before_frame.get("isolated") or {}).get(instance_id) or {}).get("comparison") if before_frame else None,
        },
        "after": {
            "asset_views": (model_result.get("artifacts") or {}).get("views") or brief["asset_views"],
            "candidate_views": brief.get("candidate_views") or [],
            "captured_comparison": after_frame.get("comparison") if after_frame else None,
            "isolated_comparison": ((after_frame.get("isolated") or {}).get(instance_id) or {}).get("comparison") if after_frame else None,
        },
        "corrected_depth": model_result.get("corrected_depth"),
        "corrected_dimensions": model_result.get("corrected_dimensions"),
        "planner_decision": model_result.get("planner_decision"),
        "secondary_contacts_before": (previous.get("scene_structure") or {}).get("secondary_contacts"),
        "deterministic_validation": {
            "errors": relevant_errors,
            "warnings": relevant_warnings,
            "physics_before": physics_issues(parent_validation),
            "physics_after": physics_issues(validation),
            "physics_comparisons": [change for change in validation.get("physics_comparisons") or []
                                    if relates_to_object(change)],
            "mask_iou_review_required": [
                item for item in validation.get("mask_iou_review_required") or []
                if item.get("instance_id") == instance_id
            ],
        },
        "modeler_self_report_not_evidence": (model_result.get("dsh") or {}).get("final_text"),
    }
    if floor_repair:
        raw_views = [path for path in floor_repair["evidence"]
                     if Path(path).parent.name == "color" and Path(path).stem.isdecimal()]
        payload["floor_support_change"] = {
            "before": previous.get("support"), "after": state["objects"][instance_id]["support"],
            "evidence": raw_views,
        }
        frame_ids = sorted({int(Path(path).stem) for path in raw_views})
        for side, manifest in (("before", parent_manifest), ("after", candidate_manifest)):
            payload[side]["candidate_views"] = [
                entry for frame in frame_ids if (entry := _frame_entry(manifest, frame)) and entry.get("comparison")
            ]
    if room_repair:
        payload["room_repair"] = room_repair
        before_views = {entry["frame_id"]: entry["comparison"] for entry in parent_manifest["frames"] if entry.get("comparison")}
        after_views = {entry["frame_id"]: entry["comparison"] for entry in candidate_manifest["frames"] if entry.get("comparison")}
        shared = before_views.keys() & after_views.keys()
        frames = sorted(shared, key=lambda frame: (frame not in room_repair["evidence_frame_ids"], frame))
        for side, views in (("before", before_views), ("after", after_views)):
            payload[side]["candidate_views"] = [{"frame_id": frame, "comparison": views[frame]} for frame in frames]
    payload_path = job_dir / "verifier_input.json"
    output_path = job_dir / "verdict.json"
    write_json_atomic(payload_path, payload)
    prompt = _verifier_prompt(payload_path, output_path, instance_id, room_repair=bool(room_repair))
    if config.routing == "swarm":
        prompt += ("\nIf another original view can resolve uncertainty, request evidence and return a reject "
                   "verdict for now. Inspect handoff_evidence if supplied. " + handoff_prompt("verifier"))
    if added_object:
        prompt += (
            "\nThis is an add_object revision: the before scene intentionally lacks this object. "
            "Confirm the object is genuinely visible in the real evidence, is not a duplicate, "
            "and has plausible appearance, placement and attachment. Do not treat the missing "
            "before asset as an error or the mere presence of a new mesh as sufficient proof.\n"
        )
    result = _runner(config, config.verifier_effort, role="verifier").run(
        job_dir, prompt, tag="verifier",
    )
    verdict = read_json(output_path, {}) or {}
    direct_used = False
    if not (
        verdict.get("decision") in {"accept", "reject"}
        and verdict.get("overall") in {"better", "worse", "unchanged"}
        and verdict.get("observation")
    ):
        try:
            verdict = _direct_verifier_fallback(payload, job_dir, config)
            direct_used = True
            write_json_atomic(job_dir / "direct_verdict.json", verdict)
        except AgentBudgetExhausted:
            raise
        except Exception as error:
            verdict["direct_fallback_error"] = repr(error)
    def evidence_paths(value):
        found = set()
        if isinstance(value, dict):
            for item in value.values():
                found.update(evidence_paths(item))
        elif isinstance(value, list):
            for item in value:
                found.update(evidence_paths(item))
        elif isinstance(value, str) and Path(value).suffix.lower() in {".jpg", ".jpeg", ".png"}:
            path = Path(value)
            if path.is_file():
                found.add(str(path.resolve()))
        return found
    allowed_evidence = evidence_paths(payload)
    cited_evidence = verdict.get("evidence")
    evidence_ok = isinstance(cited_evidence, list) and bool(cited_evidence) and all(
        isinstance(path, str) and str(Path(path).resolve()) in allowed_evidence
        for path in cited_evidence
    )
    if room_repair and evidence_ok:
        cited = {str(Path(path).resolve()) for path in cited_evidence}
        evidence_ok = all(cited & evidence_paths(payload[side]["candidate_views"]) for side in ("before", "after"))
    if floor_repair and evidence_ok:
        cited = {str(Path(path).resolve()) for path in cited_evidence}
        evidence_ok = bool(cited & evidence_paths(raw_views)) and all(
            cited & evidence_paths(payload[side]["candidate_views"]) for side in ("before", "after")
        )
    valid = (
        verdict.get("instance_id") == instance_id
        and verdict.get("decision") in {"accept", "reject"}
        and verdict.get("overall") in {"better", "worse", "unchanged"}
        and evidence_ok
        and bool(verdict.get("observation"))
    )
    placement_edit = bool(
        model_result.get("placement_changed") or model_result.get("corrected_dimensions")
        or model_result.get("corrected_depth") is not None
    )
    improvement = verdict.get("placement_improved") is True if room_repair or floor_repair else (
        verdict.get("shape_improved") is True or verdict.get("material_improved") is True
        or (placement_edit and verdict.get("placement_improved") is True)
        or model_result.get("corrected_depth") is not None
    )
    accepted = bool(
        valid and verdict["decision"] == "accept" and verdict["overall"] == "better"
        and verdict.get("structure_ok") is True and improvement
    )
    return {"instance_id": instance_id, "accepted": accepted, "valid": valid, "verdict": verdict, "dsh": result, "direct_fallback_used": direct_used}


def _execute_assessment(scene_dir, state, assessment, run_workspace, render_manifest, config):
    action = assessment.get("recommended_action")
    record = state["objects"][assessment["instance_id"]]
    if action == "segmentation_review":
        return {
            "instance_id": assessment["instance_id"], "status": "operation_ready",
            "operations": [{
                "op": "remove_object", "instance_id": assessment["instance_id"],
                "reason": " ".join(issue["description"] for issue in assessment["issues"]),
                "evidence": assessment["evidence"],
            }],
        }
    if action in {"transform_review", "resize_review", "room_review", "structure_review"} or (
        record.get("kind") == "structure" and action == "rebuild_asset_with_depth"
    ):
        return _run_placement_task(
            scene_dir, state, assessment, run_workspace, render_manifest, config,
        )
    return _run_modeler(
        scene_dir, state, assessment, run_workspace, render_manifest, config,
    )


class SceneAgentCoordinator:
    def __init__(self, scene_dir, config, run_id=None):
        self.scene_dir = Path(scene_dir).resolve()
        self.config = copy.copy(config)
        self.store = SceneRevisionStore(scene_dir)
        self.store.initialize()
        self.run_id = run_id or datetime.now().strftime("agent_%Y%m%d_%H%M%S")
        self.run_dir = self.scene_dir / "agent_optimization" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = self.store.root / "_workspaces" / self.run_id
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.report_path = self.run_dir / "run_report.json"
        if config.routing == "swarm" and self.report_path.exists():
            raise ValueError("Swarm runs must use a fresh run id")
        if config.routing == "swarm" and config.max_agent_calls == 0:
            self.config.max_agent_calls = 100
        self.budget = AgentBudget(self.run_dir / "agent_budget.json", self.config.max_agent_calls,
                                  config.max_metered_tokens)
        self.config._budget = self.budget
        self.handoffs = HandoffLedger(self.run_dir / "handoffs.json", config.max_handoffs,
                                      config.max_handoffs_per_object) if config.routing == "swarm" else None
        self.report = {
            "run_id": self.run_id,
            "scene_dir": str(self.scene_dir),
            "config": asdict(self.config),
            "initial_revision": self.store.current()["revision"],
            "rounds": [],
            "status": "running",
        }
        self.save()

    def save(self):
        self.report["current_revision"] = self.store.current()["revision"]
        self.report["agent_budget"] = self.budget.snapshot()
        write_json_atomic(self.report_path, self.report)

    def _ensure_baseline_render(self, state, instance_ids):
        path = self.run_dir / f"{state['revision']}_baseline_render" / "render_manifest.json"
        if path.is_file():
            return read_json(path)
        return self._render_state(state["revision"], path.parent, instance_ids)

    def _render_state(self, revision, output_dir, instance_ids, extra_frames=()):
        return _render_revision(self.store, revision, output_dir, instance_ids, self.config, extra_frames)

    def _case(self, state, instance_id, round_index, *, candidate_revision=None):
        track = original_track(self.scene_dir, state["objects"][instance_id])
        return {
            "round": round_index, "base_revision": state["revision"], "candidate_revision": candidate_revision,
            "instance_id": instance_id, "original_track_id": track["original_track_id"],
            "optimal_frame": track["optimal_frame"], "legacy_frame": track["legacy_frame"],
            "track_metadata": track["metadata"], "track_ids": track["track_ids"],
        }

    def _additional_evidence(self, state, case, exclude=(), *, nearby=False):
        record = state["objects"][case["instance_id"]]
        track = original_track(self.scene_dir, record)
        frames = sorted(track["supplemental"])
        if record["kind"] == "structure":
            frames.extend(item["frame_id"] for item in candidate_structure_frames(self.scene_dir, state, case["instance_id"]))
        if nearby and track["optimal_frame"] is not None:
            frames.extend(track["optimal_frame"] + offset for offset in (-2, 2, -3, 3, -4, 4))
        views = []
        for frame in dict.fromkeys(frames):
            real = self.scene_dir / "color" / f"{frame}.jpg"
            if frame not in exclude and real.is_file():
                overlay = track["supplemental"].get(frame)
                views.append({"frame_id": frame, "real": str(real), "mask_overlay": overlay,
                              "source": "original_track" if overlay else "nearby_or_projected_unmasked"})
        return {**case, "supplemental_views": views[:4]}

    def _execute_swarm(self, state, assessment, workspace, manifest, round_index):
        instance_id = assessment["instance_id"]
        record = state["objects"][instance_id]
        case = self._case(state, instance_id, round_index)
        context = dict(case)
        geometric = assessment.get("measured_diagnostics")
        action = assessment.get("recommended_action")
        current = dict(assessment)
        role, request = "critic", current.get("handoff")
        history = []
        case_dir = workspace / safe_id(instance_id) / "handoffs"

        def follow(sender, proposal, denied=None):
            packet = {**case, "frame_ids": [v["frame_id"] for v in context.get("supplemental_views", [])]}
            next_role = self.handoffs.record(packet, sender, proposal, denied=denied)
            if next_role:
                history.append({"from": sender, "to": next_role, "reason": proposal["reason"]})
            return next_role

        result = {"instance_id": instance_id, "status": "skipped"}
        while request:
            requested = request.get("to") if isinstance(request, dict) else None
            denial = None
            if requested == "removal" and (record["kind"] != "furniture" or action != "segmentation_review"):
                denial = "removal_requires_furniture_segmentation_review"
            elif requested == "modeler" and not (record.get("asset") or {}).get("program"):
                denial = "asset_is_not_editable"
            elif requested == "evidence" and "supplemental_views" in context:
                denial = "original_track_already_checked"
            destination = follow(role, request, denial)
            if destination in {None, "stop"}:
                break
            task_dir = case_dir / f"{len(history):02d}_{destination}"
            context["history"] = list(history)
            current["handoff_context"] = dict(context)
            write_json_atomic(task_dir / "case.json", current["handoff_context"])
            if destination == "removal":
                result = _execute_assessment(self.scene_dir, state, current, task_dir, manifest, self.config)
                break
            if destination in {"evidence", "critic"}:
                if destination == "evidence":
                    context.update(self._additional_evidence(state, case, exclude=(case["optimal_frame"],)))
                    write_json_atomic(task_dir / "evidence.json", context)
                job = _run_critic(self.scene_dir, state, [instance_id], manifest, task_dir / "critic",
                                  self.config, {instance_id: {**context, "measured_diagnostics": geometric}})
                next_assessment = job["assessments"].get(instance_id)
                if not next_assessment:
                    result = {**result, "status": "failed", "reason": job["error"]}
                    break
                current = (_merge_assessment(geometric, next_assessment, allow_removal=record["kind"] == "furniture")
                           if geometric else next_assessment)
                action = current["recommended_action"]
                role, request = "critic", current.get("handoff")
                continue
            if destination == "planner":
                result = _run_placement_task(self.scene_dir, state, current, task_dir, manifest, self.config,
                                             follow=follow)
                role = "planner"
                followup = (result.get("planner_decision") or {}).get("handoff")
                request = followup if not result.get("workspace") and (
                    (result.get("planner_decision") or {}).get("action") == "none"
                ) else None
            else:
                result = _run_modeler(self.scene_dir, state, current, task_dir, manifest, self.config)
                role, request = "modeler", None
            if result.get("status") in {"asset_ready", "operation_ready"}:
                break
            if result.get("workspace"):
                role, request = "modeler", read_json(Path(result["workspace"]) / "handoff.json")
        return {**result, "handoff_context": context, "handoff_history": history}

    def criticize(self, state, instance_ids, round_dir):
        manifest = self._ensure_baseline_render(state, instance_ids)
        validation_path = self.store.revision_path(state["revision"]) / "validation.json"
        validation = read_json(validation_path)
        if not has_current_physics(validation):
            validation = validate_revision(self.scene_dir, state["revision"], mask_iou=False)
        assessments = _geometry_assessments(self.scene_dir, state, validation)
        jobs = []
        groups = [instance_ids[index:index + 3] for index in range(0, len(instance_ids), 3)]
        with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
            futures = [
                pool.submit(
                    _run_critic, self.scene_dir, state, group, manifest,
                    round_dir / "critics" / f"group_{index}", self.config,
                    {k: {"measured_diagnostics": assessments[k]} for k in group if k in assessments}
                    if self.handoffs else None,
                )
                for index, group in enumerate(groups)
            ]
            for future in as_completed(futures):
                jobs.append(future.result())
        for job in jobs:
            for instance_id, assessment in job["assessments"].items():
                if instance_id not in assessments:
                    assessments[instance_id] = assessment
                    continue
                geometric = assessments[instance_id]
                assessments[instance_id] = _merge_assessment(
                    geometric, assessment,
                    allow_removal=state["objects"][instance_id]["kind"] == "furniture",
                )
                if self.handoffs:
                    assessments[instance_id]["measured_diagnostics"] = geometric
        assessments = {
            instance_id: assessment for instance_id, assessment in assessments.items()
            if instance_id in set(instance_ids)
        }
        return assessments, jobs, manifest

    def optimize(self):
        selected_filter = set(self.config.instances)
        cooldown = self.report.setdefault("cooldown_until", {})
        rounds = count() if self.config.max_rounds is None else range(self.config.max_rounds)
        for round_index in rounds:
            if reason := self.budget.snapshot()["exhausted"]:
                self.report["stop_reason"] = reason
                break
            if (self.handoffs and self.handoffs.max_total
                    and self.handoffs.counts.total() >= self.handoffs.max_total):
                self.report["stop_reason"] = "run_handoff_limit"
                break
            state = self.store.current()
            instance_ids = [
                instance_id for instance_id, record in state["objects"].items()
                if (not selected_filter or instance_id in selected_filter) and (
                    record.get("asset") or (
                        record.get("kind") == "furniture" and _frame_for_object(self.scene_dir, record) is not None
                    )
                )
            ]
            if not instance_ids:
                break
            round_dir = self.run_dir / f"round_{round_index:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            round_report = {"round": round_index, "base_revision": state["revision"]}
            self.report["rounds"].append(round_report)
            self.save()
            if round_index == 0 and self.config.reuse_assessments:
                reused = read_json(self.config.reuse_assessments)
                assessments = reused.get("assessments") or reused
                assessments = {
                    instance_id: value for instance_id, value in assessments.items()
                    if instance_id in instance_ids
                }
                critic_jobs = []
                parent_manifest = self._ensure_baseline_render(state, instance_ids)
                round_report["reused_assessments"] = str(Path(self.config.reuse_assessments).resolve())
                validation_path = self.store.revision_path(state["revision"]) / "validation.json"
                validation = read_json(validation_path)
                if not has_current_physics(validation):
                    validation = validate_revision(self.scene_dir, state["revision"], mask_iou=False)
                geometric_assessments = _geometry_assessments(self.scene_dir, state, validation)
                for instance_id, geometric in geometric_assessments.items():
                    if instance_id not in instance_ids:
                        continue
                    visual = assessments.get(instance_id) or {
                        "instance_id": instance_id, "severity": 0,
                        "recommended_action": "none", "issues": [], "evidence": [],
                    }
                    assessments[instance_id] = _merge_assessment(
                        geometric, visual, allow_removal=state["objects"][instance_id]["kind"] == "furniture",
                    )
            else:
                try:
                    assessments, critic_jobs, parent_manifest = self.criticize(state, instance_ids, round_dir)
                except AgentBudgetExhausted:
                    self.report["stop_reason"] = self.budget.snapshot()["exhausted"]
                    round_report["stop"] = "Agent budget reached during diagnosis"
                    break
            structure_graph = state.get("scene_structure_graph") or build_scene_structure_graph(state)
            for instance_id, assessment in assessments.items():
                assessment["scene_structure"] = scene_structure_for_object(structure_graph, instance_id)
            round_report["critic_jobs"] = critic_jobs
            round_report["assessments"] = assessments
            critic_failures = [job for job in critic_jobs if job.get("error")]
            if critic_failures:
                round_report["stop"] = "One or more critic groups failed after retry"
                self.report["status"] = "critic_failed"
                self.save()
                return self.report
            actionable = {
                instance_id for instance_id, value in assessments.items()
                if value.get("severity", 0) >= 2 and (
                    (value.get("recommended_action") == "segmentation_review"
                     and state["objects"][instance_id]["kind"] == "furniture")
                    or value.get("recommended_action") == "transform_review"
                    or (state["objects"][instance_id].get("asset") and value.get("recommended_action") in {
                        "rebuild_asset", "rebuild_asset_with_depth", "resize_review", "room_review", "structure_review",
                    })
                )
            }
            if self.handoffs:
                actionable = {
                    instance_id for instance_id, value in assessments.items()
                    if isinstance(request := value.get("handoff"), dict)
                    and (request.get("to") == "evidence" or (
                        instance_id in actionable and request.get("to") in {"planner", "modeler", "removal"}
                    ))
                }
            deferred = sorted(
                instance_id for instance_id in actionable if int(cooldown.get(instance_id, -1)) >= round_index
            )
            candidates = [
                assessments[instance_id] for instance_id in actionable
                if int(cooldown.get(instance_id, -1)) < round_index
            ]
            prioritized = sorted(candidates, key=_assessment_priority)
            candidates = prioritized[:self.config.max_assets_per_round]
            round_report["selected"] = [value["instance_id"] for value in candidates]
            round_report["priority_order"] = [_priority_summary(value) for value in prioritized]
            round_report["deferred_by_budget"] = [
                value["instance_id"] for value in prioritized[len(candidates):]
            ]
            round_report["cooldown_deferred"] = deferred
            self.save()
            if not candidates:
                round_report["stop"] = "No actionable asset, placement or removal issue outside cooldown"
                self.save()
                break
            model_results = []
            with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
                workspace = self.workspace / f"round_{round_index:02d}"
                if self.handoffs:
                    futures = {pool.submit(self._execute_swarm, state, value, workspace, parent_manifest,
                                           round_index): value["instance_id"] for value in candidates}
                else:
                    futures = {pool.submit(_execute_assessment, self.scene_dir, state, value, workspace,
                                           parent_manifest, self.config): value["instance_id"] for value in candidates}
                for future in as_completed(futures):
                    try:
                        model_results.append(future.result())
                    except Exception as exc:
                        model_results.append({"instance_id": futures[future], "status": "failed", "reason": repr(exc)})
                    round_report["model_results"] = model_results
                    self.save()
            ready = [result for result in model_results if result.get("status") in {"asset_ready", "operation_ready"}]
            if not ready:
                for assessment in candidates:
                    cooldown[assessment["instance_id"]] = round_index + 1
                round_report["stop"] = "No candidate operation was produced"
                self.save()
                continue
            operations = []
            for result in ready:
                if result.get("operations"):
                    operations.extend(result["operations"])
                    continue
                if result.get("corrected_depth") is not None:
                    operations.append({
                        "op": "set_structure_depth", "instance_id": result["instance_id"],
                        "depth": result["corrected_depth"], "reason": "Remove implausible SAM3D exterior/jamb depth; preserve width, height and sill.",
                    })
                    operations.append({
                        "op": "set_structure_projection", "instance_id": result["instance_id"],
                        "interior_projection": 0.04,
                        "reason": "Embed the completed frame through the wall while retaining a modest interior sill/casing projection.",
                    })
                operations.append(_operation_for_model(result))
            accepted_revision = self._build_verify_accept(
                state, operations, ready, parent_manifest, round_dir, round_report,
            )
            round_report["accepted_revision"] = accepted_revision
            if accepted_revision is None:
                for assessment in candidates:
                    cooldown[assessment["instance_id"]] = round_index + 1
            else:
                accepted_ids = set()
                accepted_revisions = {accepted_revision} | {
                    result["accepted_revision"]
                    for key in ("room_repairs", "object_removals")
                    for result in round_report.get(key, [])
                    if result["accepted_revision"]
                }
                for revision in sorted(accepted_revisions):
                    accepted_patch = read_json(self.store.revision_path(revision) / "patch.json", {}) or {}
                    accepted_ids.update(accepted_patch.get("changed_instances") or [])
                    accepted_ids.update(
                        operation["instance_id"] for operation in accepted_patch.get("operations") or []
                        if operation.get("instance_id")
                    )
                for assessment in candidates:
                    instance_id = assessment["instance_id"]
                    if instance_id in accepted_ids:
                        cooldown.pop(instance_id, None)
                    else:
                        cooldown[instance_id] = round_index + 1
            self.save()
            if accepted_revision is None:
                round_report["stop"] = "No candidate passed deterministic physics and independent visual verification"
                self.save()
                continue
        self.report["status"] = "finished"
        self.report.setdefault("stop_reason", self.budget.snapshot()["exhausted"] or "completed")
        self.report["final_revision"] = self.store.current()["revision"]
        self.save()
        return self.report

    def _build_verify_accept(self, state, operations, model_results, parent_manifest, round_dir, round_report):
        # A wall repair changes the room, even when its requesting asset and
        # every attached structure keep their transforms. Give it a separate
        # transaction so that a failed asset review cannot roll it back.
        room_operations = [op for op in operations if op["op"] == "repair_fallback_room_bounds"]
        removals = sorted(
            (op for op in operations if op["op"] == "remove_object"), key=lambda op: op["instance_id"],
        )
        object_operations = [
            op for op in operations if op["op"] not in {"repair_fallback_room_bounds", "remove_object"}
        ]
        accepted_revision = None
        for operation in room_operations:
            revision = self._verify_operations(
                state, [operation], model_results, parent_manifest, round_dir, round_report,
                room_operation=operation,
            )
            round_report.setdefault("room_repairs", []).append({
                "instance_id": operation["instance_id"], "accepted_revision": revision,
            })
            if revision:
                accepted_revision = revision
                state = self.store.current()
            self.save()
        # Verify removals individually against the latest scene so a retained
        # duplicate can be checked in the actual candidate render.
        for operation in removals:
            revision = self._verify_operations(
                state, [operation], model_results, None if accepted_revision else parent_manifest,
                round_dir, round_report, removal_operation=operation,
            )
            round_report.setdefault("object_removals", []).append({
                "instance_id": operation["instance_id"], "accepted_revision": revision,
            })
            if revision:
                accepted_revision = revision
                state = self.store.current()
            self.save()
        if not object_operations:
            return accepted_revision
        if accepted_revision:
            parent_manifest = self._ensure_baseline_render(state, list(state["objects"]))
        accepted_objects = self._verify_operations(
            state, object_operations, model_results, parent_manifest, round_dir, round_report,
        )
        return accepted_objects or accepted_revision

    def _review_removal(self, parent, candidate, operation, parent_manifest, attempt_dir, round_index):
        instance_id = operation["instance_id"]
        review = read_json(self.scene_dir / "instance_review" / "review_report.json", {}) or {}
        removed = parent["objects"][instance_id]
        evidence = removal_evidence(self.scene_dir, removed, review)
        if not evidence["frames"] or not evidence["images"]:
            raise ValueError(f"{instance_id}: no real frames and original mask evidence for removal")
        retained, peer_frames = removal_retained_evidence(self.scene_dir, removed, candidate["objects"], review)
        frames = sorted(set(evidence["frames"]) | peer_frames)
        base = parent_manifest or {}
        if any(_frame_entry(base, frame) is None for frame in frames):
            base = self._render_state(parent["revision"], attempt_dir / "before_render", [], frames)
        after = self._render_state(candidate["revision"], attempt_dir / "after_render", [], frames)
        directory = attempt_dir / "removal_verifier"
        runner = _runner(self.config, self.config.verifier_effort, role="removal_verifier")
        packet = self._case(parent, instance_id, round_index, candidate_revision=candidate["revision"]) if self.handoffs else None
        verdict = run_removal_verifier(instance_id, evidence, retained, base, after, directory, runner,
                                       more_evidence=packet)
        extra = self._verifier_handoff(parent, packet, verdict, exclude=frames)
        if extra:
            checked = run_removal_verifier(instance_id, evidence, retained, base, after, directory / "recheck",
                                           runner, more_evidence=extra)
            return {**checked, "initial_verdict": verdict}
        return verdict

    def _verifier_handoff(self, state, packet, verdict, exclude):
        if packet is None or verdict.get("accepted") or not isinstance(verdict.get("verdict"), dict):
            return None
        request = verdict["verdict"].get("handoff")
        if not request:
            return None
        extra = self._additional_evidence(state, packet, exclude, nearby=True)
        denial = "no_additional_evidence" if not extra["supplemental_views"] else None
        if self.handoffs.record(extra, "verifier", request, denied=denial) == "evidence":
            return extra
        return None

    def _verify_object(self, candidate, parent, instance_id, base_manifest, candidate_manifest,
                       model_result, validation, directory, round_index):
        verdict = _run_verifier(self.scene_dir, candidate, parent, instance_id, base_manifest,
                                candidate_manifest, model_result, validation, directory, self.config)
        if self.config.routing != "swarm" or instance_id not in parent["objects"]:
            return verdict
        packet = self._case(parent, instance_id, round_index, candidate_revision=candidate["revision"])
        extra = self._verifier_handoff(parent, packet, verdict, exclude=(packet["optimal_frame"],))
        if extra:
            checked = _run_verifier(self.scene_dir, candidate, parent, instance_id, base_manifest,
                                    candidate_manifest, model_result, validation, directory / "recheck",
                                    self.config, extra_evidence=extra)
            return {**checked, "initial_verdict": verdict}
        return verdict

    def _verify_operations(self, state, operations, model_results, parent_manifest, round_dir, round_report,
                           *, room_operation=None, removal_operation=None):
        by_id = {result["instance_id"]: result for result in model_results}
        support_of = (state.get("support_graph") or {}).get("effective_support_of") or {}
        linked = list(support_of.items())
        for edge in state.get("secondary_contacts") or []:
            if edge.get("enforcement") == "required":
                source, target = (edge[field].split("/", 1)[0] for field in ("source", "target"))
                if source in state["objects"] and target in state["objects"]:
                    linked.append((source, target))

        def support_closure(instance_ids):
            closure = set(instance_ids)
            changed_group = True
            while changed_group:
                changed_group = False
                for target, support in linked:
                    if (target in closure or support in closure) and not {target, support}.issubset(closure):
                        closure.update({target, support})
                        changed_group = True
            return closure
        active_operations = list(operations)
        while active_operations:
            try:
                candidate = self.store.create({
                    "base_revision": state["revision"], "operations": active_operations,
                    "author": "scene_agent_coordinator", "run_id": self.run_id,
                })
            except Exception as error:
                attempt = {
                    "operations": active_operations, "validation_ok": False,
                    "build_error": repr(error),
                }
                remaining = active_operations
                if isinstance(error, RevisionOperationError) and error.instance_id and not (room_operation or removal_operation):
                    rejected = support_closure({error.instance_id})
                    remaining = [op for op in active_operations if op["instance_id"] not in rejected]
                    attempt["rejected"] = sorted(rejected)
                round_report.setdefault("candidate_attempts", []).append(attempt)
                self.save()
                if len(remaining) == len(active_operations):
                    return None
                active_operations = remaining
                continue
            revision = candidate["revision"]
            validation = validate_revision(self.scene_dir, revision, mask_iou=True)
            attempt_dir = round_dir / revision
            changed = sorted(validation.get("changed_instances") or {operation["instance_id"] for operation in active_operations})
            if not validation["ok"]:
                if room_operation or removal_operation:
                    round_report.setdefault("candidate_attempts", []).append({
                        "revision": revision, "validation_ok": False, "room_repair": bool(room_operation),
                        "removal": (removal_operation or {}).get("instance_id"),
                    })
                    self.save()
                    return None
                rejected = {
                    instance_id
                    for key in ("new_errors", "changed_instance_errors", "mask_iou_blocking_regressions",
                                "physics_blocking_regressions")
                    for item in validation.get(key) or []
                    for instance_id in (item.get("instance_id"), item.get("other_instance_id"))
                    if instance_id
                }
                rejected = support_closure(rejected)
                previous_count = len(active_operations)
                active_operations = [operation for operation in active_operations if operation["instance_id"] not in rejected]
                round_report.setdefault("candidate_attempts", []).append({
                    "revision": revision, "validation_ok": False, "rejected": sorted(rejected),
                })
                self.save()
                if not rejected or len(active_operations) == previous_count:
                    return None
                continue
            if removal_operation:
                try:
                    verdict = self._review_removal(state, candidate, removal_operation, parent_manifest,
                                                   attempt_dir, round_report["round"])
                except Exception as error:
                    verdict = {"instance_id": removal_operation["instance_id"], "accepted": False, "error": repr(error)}
                round_report.setdefault("candidate_attempts", []).append({
                    "revision": revision, "validation_ok": True, "changed": changed, "verdicts": [verdict],
                })
                self.save()
                if verdict["accepted"]:
                    self.store.accept(revision, validation)
                    return revision
                return None
            room_repair = None
            room_frames = set()
            if room_operation:
                changed = sorted(set(changed) | {room_operation["instance_id"]})
                for evidence in room_operation.get("evidence") or []:
                    match = re.match(r"(?:frame_)?([0-9]+)(?:_|$)", Path(evidence).stem)
                    if match and (self.scene_dir / "extrinsics" / f"{int(match[1])}.txt").is_file():
                        room_frames.add(int(match[1]))
                room_repair = {
                    "requested_by": room_operation["instance_id"],
                    "reason": room_operation.get("reason"),
                    "before_xy_bounds": state["room"]["floor_xy_bounds"],
                    "after_xy_bounds": candidate["room"]["floor_xy_bounds"],
                    "fallback_sides": room_operation.get("fallback_sides"),
                    "camera_containment": validation.get("room_camera_containment"),
                    "evidence_frame_ids": sorted(room_frames),
                }
            floor_frames = {
                int(Path(path).stem)
                for operation in active_operations if operation.get("op") == "set_floor_support"
                for path in operation["evidence"] if Path(path).parent.name == "color" and Path(path).stem.isdecimal()
                and (self.scene_dir / "extrinsics" / f"{int(Path(path).stem)}.txt").is_file()
            }
            candidate_manifest = self._render_state(revision, attempt_dir / "after_render", changed, room_frames | floor_frames)
            base_manifest = parent_manifest
            added_ids = set(changed) - set(state["objects"])
            extra_frames = {
                _frame_for_object(self.scene_dir, candidate["objects"][instance_id])
                for instance_id in added_ids
            }
            extra_frames.discard(None)
            if room_operation or floor_frames or added_ids or any(
                _frame_entry(parent_manifest, _frame_for_object(self.scene_dir, state["objects"][instance_id])) is None
                for instance_id in changed if instance_id in state["objects"]
            ):
                base_manifest = self._render_state(
                    state["revision"], attempt_dir / "before_render", changed, extra_frames | room_frames | floor_frames,
                )
            placement_ids = {
                operation["instance_id"] for operation in active_operations
                if operation.get("op") in {"add_object", "set_floor_support", "update_transform", "set_asset_dimensions", "set_asset_axis_permutation", "set_structure_geometry", "repair_fallback_room_bounds"}
            }
            if room_operation:
                placement_ids.update(changed)
            placement_ids.update(((candidate.get("history") or [{}])[-1].get("support_repairs") or {}).keys())
            verdicts = []
            with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
                futures = {
                    pool.submit(
                        self._verify_object, candidate, state, instance_id,
                        base_manifest, candidate_manifest,
                        {"room_repair": room_repair} if room_operation else by_id.get(instance_id, {
                            "instance_id": instance_id, "artifacts": {}, "dsh": {},
                            "placement_changed": instance_id in placement_ids,
                        }),
                        validation,
                        attempt_dir / "verifiers" / safe_id(instance_id), round_report.get("round", 0),
                    ): instance_id
                    for instance_id in changed
                }
                for future in as_completed(futures):
                    try:
                        verdicts.append(future.result())
                    except Exception as exc:
                        verdicts.append({"instance_id": futures[future], "accepted": False, "error": repr(exc)})
            accepted_ids = {verdict["instance_id"] for verdict in verdicts if verdict.get("accepted")}
            round_report.setdefault("candidate_attempts", []).append({
                "revision": revision, "validation_ok": True, "changed": changed,
                "verdicts": verdicts, "visually_accepted": sorted(accepted_ids),
                "room_repair": bool(room_operation),
            })
            self.save()
            if accepted_ids == set(changed):
                self.store.accept(revision, validation)
                return revision
            if room_operation:
                return None
            blocked = support_closure(set(changed) - accepted_ids)
            remaining = [
                operation for operation in active_operations
                if operation["instance_id"] in accepted_ids and operation["instance_id"] not in blocked
            ]
            if len(remaining) == len(active_operations):
                return None
            active_operations = remaining
        return None
