"""Headless render of a sand3d program: build it, frame it, render PNG views.

    cd /tmp/s3d_probe && /mnt/d/sand3d/s3d render_views.py sofa.py out/sofa \
        --views "35,18;-45,12" --res 640x480 --samples 24

Uses Cycles on CPU (no GPU/display needed). Emits one PNG per view and a JSON
timing block on stdout. The "program" argument is imported like inspect_parts.py.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

import sand3d as s3d
import inspect_parts as probe


def scene_bbox(root):
    """Bounds in Blender units: a sand3d program builds in its program unit (mm)."""
    pts = [o.matrix_world @ v.co for o in probe.walk(root) if o.type == "MESH"
           for v in o.data.vertices]
    lo = [min(p[k] for p in pts) for k in range(3)]
    hi = [max(p[k] for p in pts) for k in range(3)]
    return Vector(lo), Vector(hi)


def add_ground(lo, hi):
    size = max(hi.x - lo.x, hi.y - lo.y) * 3.0
    me = bpy.data.meshes.new("ground")
    z = lo.z - 0.002
    me.from_pydata([(-size, -size, z), (size, -size, z), (size, size, z), (-size, size, z)], [], [(0, 1, 2, 3)])
    me.update()
    ob = bpy.data.objects.new("ground", me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("ground")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.30, 0.30, 0.32, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    me.materials.append(mat)
    return ob


def add_lights():
    sun = bpy.data.lights.new("key", "SUN")
    sun.energy = 3.5
    sun.angle = math.radians(8)
    ob = bpy.data.objects.new("key", sun)
    ob.rotation_euler = (math.radians(50), 0.0, math.radians(-35))
    bpy.context.scene.collection.objects.link(ob)
    fill = bpy.data.lights.new("fill", "SUN")
    fill.energy = 1.0
    ob2 = bpy.data.objects.new("fill", fill)
    ob2.rotation_euler = (math.radians(65), 0.0, math.radians(140))
    bpy.context.scene.collection.objects.link(ob2)


def add_world():
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.62, 0.68, 0.75, 1.0)
        bg.inputs[1].default_value = 0.6


def make_camera():
    cam = bpy.data.cameras.new("camera")
    cam.lens = 50
    cam.sensor_width = 36
    ob = bpy.data.objects.new("camera", cam)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("program")
    parser.add_argument("out_prefix")
    parser.add_argument("--function", default=None)
    parser.add_argument("--kwargs", default="{}")
    parser.add_argument("--views", default="35,18", help='azimuth,elevation pairs, ";" separated')
    parser.add_argument("--res", default="640x480")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--no-ground", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.perf_counter()

    module = probe.load_program(os.path.abspath(args.program))
    fn = probe.pick_function(module, args.function)
    result, root = probe.build(fn, json.loads(args.kwargs))
    t_build = time.perf_counter() - t0

    scale = probe.UNIT_TO_M[s3d.units()]
    lo, hi = scene_bbox(root)
    centre = (lo + hi) / 2
    radius = max((hi - lo).length / 2, 0.05)
    if not args.no_ground:
        add_ground(lo, hi)
    add_lights()
    add_world()
    cam = make_camera()
    cam.data.clip_start = max(radius * 0.001, 0.01)
    cam.data.clip_end = radius * 200
    width, height = (int(v) for v in args.res.lower().split("x"))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    fov = 2 * math.atan(cam.data.sensor_width / 2 / cam.data.lens)
    distance = radius / math.tan(fov / 2) * 1.15

    timings = []
    for i, pair in enumerate(args.views.split(";")):
        az, el = (math.radians(float(v)) for v in pair.split(","))
        direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = centre + direction * distance
        cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
        path = f"{args.out_prefix}_view{i}.png"
        t = time.perf_counter()
        scene.render.filepath = os.path.abspath(path)
        bpy.ops.render.render(write_still=True)
        timings.append({"view": i, "azimuth_deg": round(math.degrees(az), 2),
                        "elevation_deg": round(math.degrees(el), 2),
                        "png": path, "render_s": round(time.perf_counter() - t, 3)})
    print(json.dumps({"program": args.program, "function": fn.__name__,
                      "sand3d": {"version": s3d.__version__, "fingerprint": s3d.fingerprint(),
                                 "unit": s3d.units()},
                      "bbox_m": {"min": [round(v * scale, 4) for v in lo],
                                 "max": [round(v * scale, 4) for v in hi]},
                      "build_s": round(t_build, 3), "views": timings,
                      "total_s": round(time.perf_counter() - t0, 3)}, indent=2))


if __name__ == "__main__":
    main()
