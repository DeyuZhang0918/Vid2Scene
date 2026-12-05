"""Inspect, evaluate and transactionally revise a reconstructed scene."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scene_agent.evaluate import selected_evidence_frames, validate_revision  # noqa: E402
from src.scene_agent.revisions import SceneRevisionStore  # noqa: E402
from src.scene_agent.state import read_json  # noqa: E402


TOOL_MANIFEST = {
    "get_scene_state": "scene_agent_tool.py status SCENE_DIR",
    "get_object_evidence": "scene_agent_tool.py show SCENE_DIR INSTANCE_ID",
    "get_scene_structure_graph": "scene_structure_graph_tool.py SCENE_DIR --check; use --instance ID for primary/dependent relations, --output-dir DIR for offline analysis, or --write to install",
    "get_asset_program": "Read the asset.program path returned by show; program/catalog/GLB hashes are retained per revision.",
    "render_views": "render_agent_views.py SCENE_DIR OUTPUT_DIR --revision REVISION --instances ID --isolate",
    "render_trajectory": "render_cycles_trajectory.py SCENE_DIR OUTPUT.mp4 after accepting a revision",
    "evaluate_revision": "scene_agent_tool.py validate SCENE_DIR REVISION; includes actual-mesh physics and writes physics_report.json",
    "repair_fallback_room_bounds": "repair_room_camera_bounds.py SCENE_DIR; unsupported wall sides move outward only with validated camera/object evidence; attached structures require explicit relocation",
    "update_transform": "create patch op update_transform with finite XYZ translation and roll_degrees, pitch_degrees and yaw_degrees about world X, Y and Z",
    "set_asset_dimensions": "create patch op set_asset_dimensions with positive canonical dimensions and a matching sand3d rebuild",
    "set_asset_axis_permutation": "pillow/cushion-only depth-height swap with unchanged dimension magnitudes; rebuild upright sand3d geometry, preserve anchors and reseat on the named support surface",
    "set_structure_depth": "create patch op set_structure_depth; width/height/sill remain unchanged",
    "set_structure_projection": "create patch op set_structure_projection to set interior projection while the assembly spans its wall",
    "set_structure_opening": "create patch op set_structure_opening with metric width, height and location inside the assigned wall",
    "set_structure_geometry": "revise a door or window opening, depth and wall projection with a matching sand3d rebuild and multiview verification",
    "add_object": "create patch op add_object with a new category:index, isolated sand3d asset, finite pose, explicit wall/floor relation and retained real-image mask/metadata; before/after verification is mandatory",
    "remove_object": "create patch op remove_object with an existing furniture instance_id and reason. The automatic Coordinator also proposes this operation for suspected duplicates and false detections and verifies them with captured views. Accepted revisions retain the previous GLB for rollback.",
    "rebuild_sand3d_asset": "run_scene_agents.py isolated modeler workspace plus deterministic build_asset.py",
    "apply_patch": "scene_agent_tool.py create SCENE_DIR patch.json; base_revision is mandatory",
    "accept_revision": "scene_agent_tool.py accept SCENE_DIR REVISION after validation.ok",
    "rollback_revision": "scene_agent_tool.py rollback SCENE_DIR REVISION",
}


def summary(state):
    objects = list(state.get("objects") or {})
    return {
        "scene_id": state.get("scene_id"),
        "revision": state.get("revision"),
        "parent_revision": state.get("parent_revision"),
        "coordinate_system": state.get("coordinate_system"),
        "length_unit": state.get("length_unit"),
        "objects": len(objects),
        "furniture": sum(state["objects"][key]["kind"] == "furniture" for key in objects),
        "structures": [key for key in objects if state["objects"][key]["kind"] == "structure"],
        "editable_sand3d_assets": sum(bool(state["objects"][key].get("asset")) for key in objects),
        "missing_world_matrices": [key for key in objects if state["objects"][key].get("canonical_to_world") is None],
        "support_edges": (state.get("support_graph") or {}).get("effective_support_of") or {},
        "scene_structure_graph": (state.get("scene_structure_graph") or {}).get("summary"),
    }


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "status", "show", "evidence", "create", "validate", "accept", "rollback", "tools"):
        sub = subparsers.add_parser(name)
        sub.add_argument("scene_dir")
        if name in {"show", "evidence"}:
            sub.add_argument("instance_id")
        if name == "create":
            sub.add_argument("patch")
            sub.add_argument("--validate", action="store_true")
            sub.add_argument("--device", default="cuda")
        if name == "validate":
            sub.add_argument("revision")
            sub.add_argument("--device", default="cuda")
            sub.add_argument("--no-mask-iou", action="store_true")
        if name in {"accept", "rollback"}:
            sub.add_argument("revision")
    args = parser.parse_args()
    store = SceneRevisionStore(args.scene_dir)
    if args.command == "tools":
        result = TOOL_MANIFEST
    elif args.command == "init":
        result = summary(store.initialize())
    elif args.command == "status":
        result = summary(store.current())
    elif args.command == "show":
        state = store.current()
        if args.instance_id not in state["objects"]:
            raise KeyError(args.instance_id)
        result = state["objects"][args.instance_id]
    elif args.command == "evidence":
        state = store.current()
        if args.instance_id not in state["objects"]:
            raise KeyError(args.instance_id)
        result = {
            "evidence": state["objects"][args.instance_id]["evidence"],
            "frames": selected_evidence_frames(store.scene_dir, state, [args.instance_id]),
            "asset_views": (state["objects"][args.instance_id].get("asset") or {}).get("views") or [],
        }
    elif args.command == "create":
        state = store.create(read_json(args.patch))
        result = summary(state)
        if args.validate:
            result["validation"] = validate_revision(store.scene_dir, state["revision"], device=args.device)
    elif args.command == "validate":
        result = validate_revision(store.scene_dir, args.revision, device=args.device, mask_iou=not args.no_mask_iou)
    elif args.command == "accept":
        result = summary(store.accept(args.revision))
    else:
        result = summary(store.rollback(args.revision))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
