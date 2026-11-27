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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

from src.deepseek_client import DeepSeekClient
from src.replacement.dsh_runner import DshRunner
from src.replacement.instance_replacer import (
    _summarize_agent_artifacts,
    _validate_glb_against_target,
    _write_run_wrapper,
)
from src.scene_agent.evaluate import _frame_for_object, validate_revision
from src.scene_agent.evidence import (
    candidate_structure_frames,
    candidate_views,
    write_candidate_evidence,
)
from src.scene_agent.revisions import SceneRevisionStore
from src.scene_agent.placement import placement_operation
from src.scene_agent.state import read_json, referenced_path, safe_id, write_json_atomic
from src.scene_agent.texturing import TEXTURE_CATEGORIES
from src.scene_structure_graph import build_scene_structure_graph, scene_structure_for_object


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class SceneAgentConfig:
    workers: int = 3
    max_rounds: int = 3
    max_assets_per_round: int = 6
    timeout: int = 1200
    model_timeout: int = 1320
    modeling_effort: str = "max"
    critic_effort: str = "high"
    verifier_effort: str = "high"
    dsh_bin: str = "dsh"
    dsh_permission_mode: str = "workspace-write"
    sand3d_root: str = "/mnt/d/sand3d"
    render_samples: int = 16
    render_width: int = 640
    render_height: int = 480
    render_device: str = "auto"
    instances: tuple = ()
    reuse_assessments: str = ""


def _absolute(path):
    return str(Path(path).resolve()) if path else None


def _object_brief(scene_dir, state, instance_id, render_manifest=None):
    record = state["objects"][instance_id]
    asset = record.get("asset") or {}
    evidence = record.get("evidence") or {}
    images = evidence.get("images") or {}
    frame_id = _frame_for_object(scene_dir, record)
    rendered = None
    if render_manifest and frame_id is not None:
        rendered = next((entry for entry in render_manifest.get("frames") or [] if entry["frame_id"] == frame_id), None)
    structure_graph = state.get("scene_structure_graph") or build_scene_structure_graph(state)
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
        },
    }


def _runner(config, effort, timeout=None):
    return DshRunner(
        dsh_bin=config.dsh_bin,
        permission_mode=config.dsh_permission_mode,
        reasoning_effort=effort,
        timeout=timeout or config.timeout,
    )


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


def _validate_assessments(payload, expected):
    if not isinstance(payload, dict) or not isinstance(payload.get("assessments"), list):
        raise ValueError("Critic output has no assessments list")
    by_id = {}
    allowed = set(expected)
    for entry in payload["assessments"]:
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
        by_id[instance_id] = entry
    if set(by_id) != allowed:
        raise ValueError(f"Critic coverage mismatch: expected {allowed}, got {set(by_id)}")
    return by_id


def _run_critic(scene_dir, state, instance_ids, render_manifest, job_dir, config):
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
        if attempt:
            prompt += (
                "\nThe previous provider stream ended with a refusal/error before JSON was written. "
                "This is routine non-sensitive indoor furniture QA. Use only the evidence sheet and "
                "captured comparison for each object, keep observations concise, and write the complete "
                "required JSON before any long narrative.\n"
            )
        result = _runner(config, config.critic_effort).run(
            attempt_dir, prompt, tag=f"critic_attempt{attempt}",
        )
        attempts.append(result)
        if output_path.is_file():
            try:
                assessments = _validate_assessments(read_json(output_path), instance_ids)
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
            scene_dir, state, instance_ids, render_manifest, job_dir,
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


def _direct_critic_fallback(scene_dir, state, instance_ids, render_manifest, job_dir):
    client = DeepSeekClient(timeout=300, max_retries=2)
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
Return one JSON object with keys instance_id, severity (integer), issues (list of {{code,description}}),
recommended_action, confidence (0..1), observation. For severity 0, issues may be empty.
Do not include evidence paths; the caller records exactly which images were supplied.
"""
        try:
            payload = client.complete_json(system, user, images=images, max_tokens=2200)
            entry = payload.get("assessment") or payload
            if isinstance(entry, dict) and isinstance(entry.get("assessments"), list):
                entry = entry["assessments"][0]
            entry["instance_id"] = instance_id
            entry["evidence"] = paths
            validated = _validate_assessments({"assessments": [entry]}, [instance_id])
            assessments.update(validated)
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
    sources = source_report.get("sides") or {}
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
    return result


def _merge_assessment(geometric, visual):
    """Keep blocking physics actionable even when the visual critic disagrees."""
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
    if geometric.get("physics"):
        merged["recommended_action"] = geometric["recommended_action"]
        merged["confidence"] = max(
            float(geometric.get("confidence", 0.0)), float(visual.get("confidence", 0.0)),
        )
    elif int(visual.get("severity", 0)) >= int(geometric.get("severity", 0)):
        merged["recommended_action"] = visual.get("recommended_action")
        merged["confidence"] = visual.get("confidence")
    merged["visual_severity"] = visual.get("severity")
    merged["visual_recommended_action"] = visual.get("recommended_action")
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
                 depth=None, target_override=None):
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
            "reason": "Bounded Planner size correction; rebuild proportions in sand3d rather than stretching the final mesh.",
        })
    write_json_atomic(workspace / "target.json", target)
    write_json_atomic(workspace / "issues.json", assessment)
    _write_run_wrapper(workspace, config.sand3d_root)
    slug = re.sub(r"[^a-z0-9]+", "_", record["category"].lower()).strip("_") or "object"
    result = _runner(config, config.modeling_effort, config.model_timeout).run(
        workspace,
        _modeler_prompt(workspace, record["category"], target, workspace / "issues.json", slug),
        tag="modeler",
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
    return f"""You are a bounded physical-placement Planner in a scene reconstruction team.
Read {payload_path}, inspect the listed real/captured comparison images for this object,
and diagnose the reported actual-mesh physics issue. An AABB broad-phase hit is not the
final collision result; use the supplied depth, witnesses, support and mesh limitations.
Distinguish object transform error, wrong asset size, wrong fallback room boundary,
legitimate contact, and insufficient evidence. Do not assume the object must be moved.
For structures inspect the real multiview images, not just the current model box or
SAM-optimal crop. Occlusion may truncate a window, but wood trim and outdoor scenery
must not become a deep solid box. Work in the supplied metric Z-up coordinate system.

Write {output_path} with one JSON object:
{{"action":"transform|resize|axis_permutation|room|structure|none","translation":[0.0,0.0,0.0],"yaw_degrees":0.0,"target":{{"width":0.0,"depth":0.0,"height":0.0}},"wall_side":"x_min|x_max|y_min|y_max","move_attached_structures":false,"opening":{{"world_width":0.0,"world_height":0.0,"center_u":0.0,"bottom_z":0.0,"top_z":0.0}},"depth":0.12,"interior_projection":0.04,"allow_occluded_completion":false,"rationale":"cause and why this bounded repair is supported","evidence":["absolute image paths actually inspected"]}}
Choose only one action and fill fields relevant to it.
- transform: at most 0.5 m XY, 0.15 m free Z and +/-30 degrees yaw. Floor/supported
  objects must keep Z=0 in this proposal; support tools will restore their contact.
- resize: absolute canonical metres, each axis within 0.70..1.30 of the current target.
  The Modeler will rebuild sand3d proportions; never recommend arbitrary mesh stretching.
- axis_permutation: only for a pillow/cushion whose canonical up-axis is demonstrably
  wrong. Swap depth and height while preserving width and every dimension's magnitude.
- room: only a wall side explicitly marked floor_fallback in room_sides can move outward.
  A SAM-supported wall cannot move merely to accommodate an object. If attached structures
  are listed, move_attached_structures=true explicitly requests equal wall-normal relocation
  with preserved projection and rebuilt openings.
- structure: for doors/windows only. Give absolute world opening width, height, tangent
  center_u, bottom_z and top_z, plus total depth and interior_projection. center_u is X
  for a y-wall and Y for an x-wall. Ordinary width/height ratios are bounded to 0.50..1.50
  and 0.60..1.50. A visibly occluded window may use height ratio up to 3.0 only with
  allow_occluded_completion=true, explicit top_z and at least two distinct color/<id>.jpg
  evidence frames showing the more complete outline. Keep the opening inside its wall.
  Use a thin frame/jamb depth (normally 0.10..0.16 for a window), not exterior scenery.
  interior_projection is normally 0.04. The Coordinator rebuilds the sand3d asset and
  the wall opening; do not recommend unsupported free transforms or opaque geometry.
- none: use when contact is legitimate, evidence is contradictory, a SAM wall would need
  unsupported movement, or no bounded repair is justified. Never invent a repair to pass.
Cite only real paths from the payload and actually inspect them. Do not edit scene state,
assets, GLBs or any file other than the requested decision JSON.
"""


def _run_placement_task(scene_dir, state, assessment, run_workspace, render_manifest, config):
    instance_id = assessment["instance_id"]
    record = state["objects"][instance_id]
    workspace = run_workspace / safe_id(instance_id) / "placement"
    workspace.mkdir(parents=True, exist_ok=True)
    source_report = read_json(Path(scene_dir) / "room_bounds_estimate.json", {}) or {}
    attached = {side: [] for side in ("x_min", "x_max", "y_min", "y_max")}
    for object_id, item in state["objects"].items():
        side = (item.get("structure") or {}).get("wall_id")
        if side in attached:
            attached[side].append(object_id)
    payload = {
        "object": _object_brief(scene_dir, state, instance_id, render_manifest),
        "assessment": assessment,
        "room": state.get("room"), "room_sides": source_report.get("sides") or {},
        "support_graph": state.get("support_graph"),
        "attached_structures_by_side": attached,
        "coordinate_system": state.get("coordinate_system"),
        "length_unit": state.get("length_unit"),
    }
    payload_path = workspace / "planner_input.json"
    output_path = workspace / "placement_decision.json"
    write_json_atomic(payload_path, payload)
    dsh = _runner(config, config.critic_effort).run(
        workspace, _placement_prompt(payload_path, output_path), tag="planner",
    )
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
    operation = placement_operation(scene_dir, state, assessment, decision, source_report)
    if operation is None:
        return {
            "instance_id": instance_id, "status": "skipped", "reason": decision.get("rationale"),
            "dsh": dsh, "planner_decision": decision,
        }
    if operation["op"] in {"set_asset_dimensions", "set_asset_axis_permutation", "set_structure_geometry"}:
        model_assessment = copy.deepcopy(assessment)
        model_assessment["planner_decision"] = decision
        model_assessment["recommended_action"] = "rebuild_asset"
        result = _run_modeler(
            scene_dir, state, model_assessment, run_workspace / "asset", render_manifest,
            config, depth=operation.get("depth"),
            target_override=operation.get("target") or operation.get("asset_target"),
        )
        if result.get("status") == "asset_ready":
            result["operations"] = [operation, _operation_for_model(result)]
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
        "--instances", ",".join(instance_ids), "--isolate",
        "--width", config.render_width, "--height", config.render_height,
        "--samples", config.render_samples, "--device", config.render_device,
    ], Path(output_dir) / "render.log", environment=_render_environment())
    return read_json(Path(output_dir) / "render_manifest.json")


def _frame_entry(manifest, frame_id):
    return next((entry for entry in manifest.get("frames") or [] if entry["frame_id"] == frame_id), None)


def _verifier_prompt(payload_path, output_path, instance_id):
    return f"""You are an independent visual/physical verifier. You did not propose this edit.
Read {payload_path} and judge only {instance_id}. Compare real evidence, before/after
captured-camera images and asset previews, using isolated comparisons when available.
Check shape, proportions, colors, material/roughness, construction and texture. For windows
also require closed framing, transparent glass and plausible jamb/sill depth. For every
structure inspect multiview_evidence.contact_sheet and all before/after candidate_views,
not only the SAM-optimal view. Furniture structure_ok requires coherent assembly and
preserved support surfaces.

Read deterministic_validation including physics_before/physics_after. Never override a
hard deterministic error. For transform, size or room repair, placement_improved is true
only when the reported penetration/out-of-room problem actually decreased without a new
important physical problem, while the object remains visually supported by the real views.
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


def _direct_verifier_fallback(payload):
    instance_id = payload["instance_id"]
    paths = []
    def add(path):
        if path and Path(path).is_file() and path not in paths:
            paths.append(path)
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
        "opening_correction": (payload.get("structure") or {}).get("opening_correction"),
        "deterministic_validation": payload.get("deterministic_validation"),
        "reference_texture_applied": bool(payload.get("reference_texture")),
        "image_order": paths,
    }
    system = "You are an independent visual/physical QA verifier for ordinary indoor reconstruction. Return only evidence-based JSON."
    user = f"""Compare the attached real evidence and BEFORE/AFTER reconstruction images for {instance_id}.
{json.dumps(context, ensure_ascii=False)}
The first image may be a real multiview contact sheet. Subsequent pairs follow image_order.
Require overall improvement without important regression. Check shape, materials, construction,
support, and the supplied before/after physics. Set placement_improved only when a transform,
size or room edit reduces the physical issue while remaining supported by real views. Windows
need transparent glass and plausible depth. A bbox pass is insufficient; incomplete masks are
not automatic proof for either side. Reject insufficient evidence or merely different output.
Return JSON with decision (accept|reject), overall (better|worse|unchanged), shape_improved,
material_improved, placement_improved, structure_ok (booleans), observation, remaining_issues.
"""
    verdict = DeepSeekClient(timeout=300, max_retries=2).complete_json(
        system, user, images=images, max_tokens=2000,
    )
    verdict["instance_id"] = instance_id
    verdict["evidence"] = paths
    return verdict


def _run_verifier(scene_dir, state, parent_state, instance_id, parent_manifest,
                  candidate_manifest, model_result, validation, job_dir, config):
    job_dir.mkdir(parents=True, exist_ok=True)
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
        item for item in validation.get("errors") or [] if item.get("instance_id") == instance_id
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
    payload = {
        **brief,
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
        "deterministic_validation": {
            "errors": relevant_errors,
            "warnings": relevant_warnings,
            "physics_before": physics_issues(parent_validation),
            "physics_after": physics_issues(validation),
            "mask_iou_review_required": [
                item for item in validation.get("mask_iou_review_required") or []
                if item.get("instance_id") == instance_id
            ],
        },
        "modeler_self_report_not_evidence": (model_result.get("dsh") or {}).get("final_text"),
    }
    payload_path = job_dir / "verifier_input.json"
    output_path = job_dir / "verdict.json"
    write_json_atomic(payload_path, payload)
    prompt = _verifier_prompt(payload_path, output_path, instance_id)
    if added_object:
        prompt += (
            "\nThis is an add_object revision: the before scene intentionally lacks this object. "
            "Confirm the object is genuinely visible in the real evidence, is not a duplicate, "
            "and has plausible appearance, placement and attachment. Do not treat the missing "
            "before asset as an error or the mere presence of a new mesh as sufficient proof.\n"
        )
    result = _runner(config, config.verifier_effort).run(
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
            verdict = _direct_verifier_fallback(payload)
            direct_used = True
            write_json_atomic(job_dir / "direct_verdict.json", verdict)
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
    accepted = bool(
        valid and verdict["decision"] == "accept" and verdict["overall"] == "better"
        and verdict.get("structure_ok") is True
        and (
            verdict.get("shape_improved") is True
            or verdict.get("material_improved") is True
            or (placement_edit and verdict.get("placement_improved") is True)
            or model_result.get("corrected_depth") is not None
        )
    )
    return {"instance_id": instance_id, "accepted": accepted, "valid": valid, "verdict": verdict, "dsh": result, "direct_fallback_used": direct_used}


def _execute_assessment(scene_dir, state, assessment, run_workspace, render_manifest, config):
    action = assessment.get("recommended_action")
    record = state["objects"][assessment["instance_id"]]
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
        self.config = config
        self.store = SceneRevisionStore(scene_dir)
        self.store.initialize()
        self.run_id = run_id or datetime.now().strftime("agent_%Y%m%d_%H%M%S")
        self.run_dir = self.scene_dir / "agent_optimization" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = self.store.root / "_workspaces" / self.run_id
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.report_path = self.run_dir / "run_report.json"
        self.report = {
            "run_id": self.run_id,
            "scene_dir": str(self.scene_dir),
            "config": dict(config.__dict__),
            "initial_revision": self.store.current()["revision"],
            "rounds": [],
            "status": "running",
        }
        self.save()

    def save(self):
        self.report["current_revision"] = self.store.current()["revision"]
        write_json_atomic(self.report_path, self.report)

    def _ensure_baseline_render(self, state, instance_ids):
        path = self.run_dir / f"{state['revision']}_baseline_render" / "render_manifest.json"
        if path.is_file():
            return read_json(path)
        return self._render_state(state["revision"], path.parent, instance_ids)

    def _render_state(self, revision, output_dir, instance_ids, extra_frames=()):
        return _render_revision(self.store, revision, output_dir, instance_ids, self.config, extra_frames)

    def criticize(self, state, instance_ids, round_dir):
        manifest = self._ensure_baseline_render(state, instance_ids)
        jobs = []
        groups = [instance_ids[index:index + 3] for index in range(0, len(instance_ids), 3)]
        with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
            futures = [
                pool.submit(
                    _run_critic, self.scene_dir, state, group, manifest,
                    round_dir / "critics" / f"group_{index}", self.config,
                )
                for index, group in enumerate(groups)
            ]
            for future in as_completed(futures):
                jobs.append(future.result())
        validation_path = self.store.revision_path(state["revision"]) / "validation.json"
        validation = read_json(validation_path)
        if not validation or "physics" not in validation:
            validation = validate_revision(self.scene_dir, state["revision"], mask_iou=False)
        assessments = _geometry_assessments(self.scene_dir, state, validation)
        for job in jobs:
            for instance_id, assessment in job["assessments"].items():
                if instance_id not in assessments:
                    assessments[instance_id] = assessment
                    continue
                assessments[instance_id] = _merge_assessment(
                    assessments[instance_id], assessment,
                )
        assessments = {
            instance_id: assessment for instance_id, assessment in assessments.items()
            if instance_id in set(instance_ids)
        }
        return assessments, jobs, manifest

    def optimize(self):
        selected_filter = set(self.config.instances)
        cooldown = self.report.setdefault("cooldown_until", {})
        for round_index in range(self.config.max_rounds):
            state = self.store.current()
            instance_ids = [
                instance_id for instance_id, record in state["objects"].items()
                if record.get("asset") and (not selected_filter or instance_id in selected_filter)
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
                if not validation or "physics" not in validation:
                    validation = validate_revision(self.scene_dir, state["revision"], mask_iou=False)
                geometric_assessments = _geometry_assessments(self.scene_dir, state, validation)
                for instance_id, geometric in geometric_assessments.items():
                    if instance_id not in instance_ids:
                        continue
                    visual = assessments.get(instance_id) or {
                        "instance_id": instance_id, "severity": 0,
                        "recommended_action": "none", "issues": [], "evidence": [],
                    }
                    assessments[instance_id] = _merge_assessment(geometric, visual)
            else:
                assessments, critic_jobs, parent_manifest = self.criticize(state, instance_ids, round_dir)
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
            actionable = {"rebuild_asset", "rebuild_asset_with_depth", "transform_review", "resize_review", "room_review", "structure_review"}
            deferred = sorted(
                instance_id for instance_id, value in assessments.items()
                if value.get("severity", 0) >= 2 and value.get("recommended_action") in actionable
                and int(cooldown.get(instance_id, -1)) >= round_index
            )
            candidates = [
                value for value in assessments.values()
                if value["severity"] >= 2 and value["recommended_action"] in actionable
                and int(cooldown.get(value["instance_id"], -1)) < round_index
            ]
            prioritized = sorted(candidates, key=_assessment_priority)
            candidates = prioritized[:self.config.max_assets_per_round]
            round_report["selected"] = [value["instance_id"] for value in candidates]
            round_report["priority_order"] = [_priority_summary(value) for value in prioritized]
            round_report["deferred_by_budget"] = [
                value["instance_id"] for value in prioritized[self.config.max_assets_per_round:]
            ]
            round_report["cooldown_deferred"] = deferred
            self.save()
            if not candidates:
                round_report["stop"] = "No actionable asset/placement issue outside cooldown"
                self.save()
                break
            model_results = []
            with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
                futures = {
                    pool.submit(
                        _execute_assessment, self.scene_dir, state, assessment,
                        self.workspace / f"round_{round_index:02d}", parent_manifest, self.config,
                    ): assessment["instance_id"]
                    for assessment in candidates
                }
                for future in as_completed(futures):
                    try:
                        model_results.append(future.result())
                    except Exception as exc:
                        model_results.append({"instance_id": futures[future], "status": "failed", "reason": repr(exc)})
                    round_report["model_results"] = model_results
                    self.save()
            ready = [result for result in model_results if result.get("status") == "asset_ready"]
            if not ready:
                for assessment in candidates:
                    cooldown[assessment["instance_id"]] = round_index + 1
                round_report["stop"] = "No Modeler/Planner produced a valid bounded candidate"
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
                accepted_patch = read_json(
                    self.store.revision_path(accepted_revision) / "patch.json", {},
                ) or {}
                accepted_ids = set(accepted_patch.get("changed_instances") or [])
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
        self.report["final_revision"] = self.store.current()["revision"]
        self.save()
        return self.report

    def _build_verify_accept(self, state, operations, model_results, parent_manifest, round_dir, round_report):
        by_id = {result["instance_id"]: result for result in model_results}
        support_of = (state.get("support_graph") or {}).get("effective_support_of") or {}
        def support_closure(instance_ids):
            closure = set(instance_ids)
            changed_group = True
            while changed_group:
                changed_group = False
                for target, support in support_of.items():
                    if (target in closure or support in closure) and not {target, support}.issubset(closure):
                        closure.update({target, support})
                        changed_group = True
            return closure
        active_operations = list(operations)
        for attempt in range(2):
            if not active_operations:
                return None
            try:
                candidate = self.store.create({
                    "base_revision": state["revision"], "operations": active_operations,
                    "author": "scene_agent_coordinator", "run_id": self.run_id,
                })
            except Exception as error:
                round_report.setdefault("candidate_attempts", []).append({
                    "operations": active_operations, "validation_ok": False,
                    "build_error": repr(error),
                })
                self.save()
                return None
            revision = candidate["revision"]
            validation = validate_revision(self.scene_dir, revision, mask_iou=True)
            attempt_dir = round_dir / revision
            changed = sorted(validation.get("changed_instances") or {operation["instance_id"] for operation in active_operations})
            if not validation["ok"]:
                rejected = {
                    item["instance_id"] for item in validation.get("new_errors") + validation.get("changed_instance_errors") + validation.get("mask_iou_regressions") + validation.get("physics_blocking_regressions", [])
                    if item.get("instance_id")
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
            candidate_manifest = self._render_state(revision, attempt_dir / "after_render", changed)
            base_manifest = parent_manifest
            added_ids = set(changed) - set(state["objects"])
            extra_frames = {
                _frame_for_object(self.scene_dir, candidate["objects"][instance_id])
                for instance_id in added_ids
            }
            extra_frames.discard(None)
            if added_ids or any(
                _frame_entry(parent_manifest, _frame_for_object(self.scene_dir, state["objects"][instance_id])) is None
                for instance_id in changed if instance_id in state["objects"]
            ):
                base_manifest = self._render_state(
                    state["revision"], attempt_dir / "before_render", changed, extra_frames,
                )
            placement_ids = {
                operation["instance_id"] for operation in active_operations
                if operation.get("op") in {"add_object", "update_transform", "set_asset_dimensions", "set_asset_axis_permutation", "set_structure_geometry", "repair_fallback_room_bounds"}
            }
            if any(operation.get("op") == "repair_fallback_room_bounds" for operation in active_operations):
                placement_ids.update(changed)
            placement_ids.update(((candidate.get("history") or [{}])[-1].get("support_repairs") or {}).keys())
            verdicts = []
            with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
                futures = {
                    pool.submit(
                        _run_verifier, self.scene_dir, candidate, state, instance_id,
                        base_manifest, candidate_manifest,
                        by_id.get(instance_id, {
                            "instance_id": instance_id, "artifacts": {}, "dsh": {},
                            "placement_changed": instance_id in placement_ids,
                        }),
                        validation,
                        attempt_dir / "verifiers" / safe_id(instance_id), self.config,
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
            })
            self.save()
            if accepted_ids == set(changed):
                self.store.accept(revision, validation)
                return revision
            blocked = support_closure(set(changed) - accepted_ids)
            active_operations = [
                operation for operation in active_operations
                if operation["instance_id"] in accepted_ids and operation["instance_id"] not in blocked
            ]
        return None
