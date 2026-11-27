"""Render captured-view evidence for scene agents without producing a full video."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs"))

from render_cycles_orbit import add_area_light, configure_cycles, ensure_vertex_color_materials  # noqa: E402
from render_cycles_trajectory import _camera_matrix  # noqa: E402
from src.scene_agent.evaluate import _frame_for_object, selected_evidence_frames  # noqa: E402
from src.scene_agent.evidence import candidate_structure_frames  # noqa: E402
from src.scene_agent.revisions import SceneRevisionStore  # noqa: E402
from src.scene_agent.state import read_json, safe_id  # noqa: E402


def comparison(real_path, rendered_path, output_path, title):
    real = Image.open(real_path).convert("RGB")
    rendered = Image.open(rendered_path).convert("RGB").resize(real.size, Image.LANCZOS)
    width, height = real.size
    canvas = Image.new("RGB", (width * 2, height + 28), "white")
    canvas.paste(real, (0, 28))
    canvas.paste(rendered, (width, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "Captured video", fill="black")
    draw.text((width + 8, 7), title, fill="black")
    canvas.save(output_path, quality=92)


def object_objects(objects, record):
    prefix = f"object_{record['uuid'][:8]}_"
    roots = [obj for obj in objects if obj.name.startswith(prefix)]
    if roots:
        result = []
        stack = list(roots)
        while stack:
            obj = stack.pop()
            result.append(obj)
            stack.extend(obj.children)
        return {obj for obj in result if obj.type == "MESH"}
    node_names = {part["source_node"] for part in record.get("parts") or []}
    return {
        obj for obj in objects if obj.type == "MESH"
        and (obj.name in node_names or obj.name.startswith(record["node_prefix"] + "_p"))
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--frames", default=None)
    parser.add_argument("--instances", default=None)
    parser.add_argument("--frame-limit", type=int, default=6)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu", "cuda", "optix"], default="auto")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--isolate", action="store_true")
    args = parser.parse_args(argv)
    store = SceneRevisionStore(args.scene_dir)
    state = store.current() if args.revision is None else read_json(store.revision_path(args.revision) / "scene_state.json")
    glb = store.glb_path(state["revision"])
    instance_ids = args.instances.split(",") if args.instances else list(state["objects"])
    if args.frames:
        frame_ids = [int(value) for value in args.frames.split(",")]
    else:
        frame_ids = [entry["frame_id"] for entry in selected_evidence_frames(
            store.scene_dir, state, instance_ids=instance_ids, limit=args.frame_limit,
        )]
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    meshes = [obj for obj in scene.objects if obj.type == "MESH"]
    ensure_vertex_color_materials(meshes)
    bounds = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    lo = Vector(tuple(min(point[axis] for point in bounds) for axis in range(3)))
    hi = Vector(tuple(max(point[axis] for point in bounds) for axis in range(3)))
    center = (lo + hi) / 2
    target = Vector((center.x, center.y, lo.z + (hi.z - lo.z) * 0.42))
    radius = np.hypot(hi.x - lo.x, hi.y - lo.y) * 0.95
    light_scale = (radius / 3) ** 2
    add_area_light(scene, "Key", (center.x - radius, center.y - radius, hi.z + 1.8 * radius), target, 700 * light_scale, 1.8 * radius)
    add_area_light(scene, "Fill", (center.x + radius, center.y + 0.5 * radius, hi.z + 1.3 * radius), target, 400 * light_scale, 1.5 * radius)
    add_area_light(scene, "Top", (center.x, center.y, hi.z + 2 * radius), target, 300 * light_scale, 1.5 * radius)
    world = bpy.data.worlds.new("AgentEvidenceWorld")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.62, 0.64, 0.68, 1.0)
    background.inputs["Strength"].default_value = 0.7
    scene.world = world
    scene.view_settings.view_transform = "AgX"
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = args.threads
    configure_cycles(scene, args.device)
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.max_bounces = 6
    scene.cycles.transmission_bounces = 4
    camera_data = bpy.data.cameras.new("AgentEvidenceCamera")
    camera = bpy.data.objects.new("AgentEvidenceCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = 36.0
    camera_data.clip_start = 0.01
    camera_data.clip_end = max(100.0, radius * 20.0)
    source = Image.open(store.scene_dir / "color" / "0.jpg")
    source_width, source_height = source.size
    source.close()
    manifest = {"revision": state["revision"], "glb": str(glb), "frames": []}
    for frame_id in frame_ids:
        extrinsic = np.loadtxt(store.scene_dir / "extrinsics" / f"{frame_id}.txt")
        intrinsic = np.loadtxt(store.scene_dir / "intrinsics" / f"{frame_id}.txt")
        camera.matrix_world, _ = _camera_matrix(extrinsic)
        camera_data.lens = float(intrinsic[0, 0]) * camera_data.sensor_width / source_width
        full_path = output_dir / f"frame_{frame_id:04d}_full.png"
        scene.render.filepath = str(full_path)
        bpy.ops.render.render(write_still=True)
        real_path = store.scene_dir / "color" / f"{frame_id}.jpg"
        pair_path = output_dir / f"frame_{frame_id:04d}_comparison.jpg"
        comparison(real_path, full_path, pair_path, f"Revision {state['revision']} | frame {frame_id}")
        record = {"frame_id": frame_id, "real": str(real_path), "full": str(full_path), "comparison": str(pair_path), "isolated": {}}
        if args.isolate:
            scene_objects = list(scene.objects)
            ownership = {
                owned_id: object_objects(scene_objects, owned_record)
                for owned_id, owned_record in state["objects"].items()
            }
            object_meshes = set().union(*ownership.values()) if ownership else set()
            for instance_id in instance_ids:
                owned_record = state["objects"].get(instance_id)
                if owned_record is None:
                    continue
                if owned_record["kind"] == "structure":
                    allowed_frames = set(frame_ids) if args.frames else {
                        item["frame_id"] for item in candidate_structure_frames(
                            store.scene_dir, state, instance_id,
                        )
                    }
                else:
                    allowed_frames = {_frame_for_object(store.scene_dir, owned_record)}
                if frame_id not in allowed_frames:
                    continue
                selected = ownership.get(instance_id) or set()
                if not selected:
                    continue
                for obj in object_meshes:
                    obj.hide_render = obj not in selected
                isolated_path = output_dir / f"frame_{frame_id:04d}_{safe_id(instance_id)}.png"
                scene.render.filepath = str(isolated_path)
                bpy.ops.render.render(write_still=True)
                isolated_pair = output_dir / f"frame_{frame_id:04d}_{safe_id(instance_id)}_comparison.jpg"
                comparison(real_path, isolated_path, isolated_pair, f"{instance_id} isolated | {state['revision']}")
                record["isolated"][instance_id] = {"render": str(isolated_path), "comparison": str(isolated_pair)}
                for obj in object_meshes:
                    obj.hide_render = False
        manifest["frames"].append(record)
    (output_dir / "render_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
