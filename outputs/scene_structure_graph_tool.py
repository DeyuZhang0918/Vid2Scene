"""Build and validate a component-level scene graph without rerunning the pipeline."""

import argparse
import json
import sys
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scene_agent.state import (  # noqa: E402
    apply_room_layout,
    build_scene_state,
    read_json,
    write_json_atomic,
)
from src.physical_contacts import assess_secondary_contacts, world_meshes  # noqa: E402
from src.scene_structure_graph import (  # noqa: E402
    build_scene_structure_graph,
    scene_structure_for_object,
    validate_scene_structure_graph,
    write_scene_structure_graph,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir")
    parser.add_argument("--instance", action="append", default=[], help="Show one object's primary and dependent relations; repeatable")
    parser.add_argument("--write", action="store_true", help="Install the graph in the scene and update scene_state.json when present")
    parser.add_argument("--room-layout", type=Path, help="Use an offline room_layout.json and its sibling combined GLB")
    parser.add_argument("--contacts", type=Path, help="Replace the secondary-contact set with a reviewed JSON array")
    parser.add_argument("--output-dir", help="Write graph and validation to a separate analysis directory")
    parser.add_argument("--check", action="store_true", help="Return a nonzero exit code when graph validation fails")
    args = parser.parse_args()
    scene_dir = Path(args.scene_dir).resolve()
    state_path = scene_dir / "scene_state.json"
    state = read_json(state_path)
    if state is None:
        state = build_scene_state(scene_dir)
    glb_path = scene_dir / "final_scene.glb"
    graph_dir = scene_dir
    scene = None
    if args.room_layout:
        graph_dir = args.room_layout.resolve().parent
        glb_path = graph_dir / "room_shell_with_objects.glb"
        scene = trimesh.load(glb_path, force="scene", process=False)
        apply_room_layout(state, read_json(args.room_layout), scene)
    contacts = read_json(args.contacts) if args.contacts else state.get("secondary_contacts") or []
    if not isinstance(contacts, list) or not all(isinstance(edge, dict) for edge in contacts):
        parser.error("--contacts must be a JSON array of contact objects")
    issues = []
    if contacts or args.contacts:
        if scene is None:
            scene = trimesh.load(glb_path, force="scene", process=False)
        verified, issues = assess_secondary_contacts(state, world_meshes(scene), contacts)
        state["secondary_contacts"] = verified
        state["secondary_contact_issues"] = issues
    graph = build_scene_structure_graph(state)
    report = validate_scene_structure_graph(graph, state)
    invalid = issues if args.contacts else [issue for issue in issues if issue.get("enforcement") == "required"]
    if invalid:
        report["ok"] = False
        report["errors"].extend(f"{item['reason']}:{item['source']}->{item['target']}" for item in invalid)
    unknown_instances = set(args.instance) - set(state.get("objects") or {})
    if unknown_instances:
        raise ValueError(f"Unknown instances: {sorted(unknown_instances)}")
    result = {
        "scene_dir": str(scene_dir),
        "revision": state.get("revision"),
        "root_id": graph["root_id"],
        "edge_types": graph["edge_types"],
        "summary": graph["summary"],
        "validation": report,
        "verified_contacts": state.get("secondary_contacts") or [],
        "contact_issues": issues,
        "instances": {
            instance_id: scene_structure_for_object(graph, instance_id)
            for instance_id in args.instance
        },
    }
    written = []
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        written.append(str(write_scene_structure_graph(output_dir, graph)))
        write_json_atomic(output_dir / "validation.json", result)
        written.append(str(output_dir / "validation.json"))
    if args.write and report["ok"]:
        written.append(str(write_scene_structure_graph(graph_dir, graph)))
        if args.room_layout is None and (state_path.is_file() or args.contacts):
            if not state_path.is_file():
                from src.scene_agent.revisions import SceneRevisionStore

                baseline = SceneRevisionStore(scene_dir).initialize()
                state["source"] = baseline["source"]
            state["scene_structure_graph"] = graph
            write_json_atomic(state_path, state)
            written.append(str(state_path))
    result["written"] = written
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if (args.check or args.write) and not report["ok"] else 0


if __name__ == "__main__":
    sys.exit(main())
