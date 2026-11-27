"""One subprocess per generated object: build, catalog, export GLB+OBJ, render 2 PNGs.

    cd /tmp/s3d_probe && /mnt/d/sand3d/s3d make_asset.py sofa.py out/asset/sofa \
        --views "35,18;-45,12" --res 640x480 --samples 24

Writes <out>/<name>.glb, .obj, <name>_catalog.json and <name>_view{0,1}.png, then prints a
JSON summary with timings. This is the recommended shape for the Python 3.11 pipeline:
one bpy startup (~3.5 s) amortised over build + inspect + export + render.
"""
import argparse
import json
import math
import os
import time

import bpy
from mathutils import Vector

import sand3d as s3d
import inspect_parts as probe
import render_views as view


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("program")
    parser.add_argument("out_dir")
    parser.add_argument("--name", default=None)
    parser.add_argument("--function", default=None)
    parser.add_argument("--kwargs", default="{}")
    parser.add_argument("--views", default="35,18;-45,12")
    parser.add_argument("--res", default="640x480")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--no-ground", action="store_true")
    parser.add_argument("--target-size", default=None,
                        help="target canonical bbox in mm as WxDxH (X width, Y depth, Z height)")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="relative per-axis tolerance used for the bbox_ok report")
    args = parser.parse_args(argv)

    name = args.name or os.path.splitext(os.path.basename(args.program))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, name)
    t0 = time.perf_counter()

    module = probe.load_program(os.path.abspath(args.program))
    fn = probe.pick_function(module, args.function)
    result, root = probe.build(fn, json.loads(args.kwargs))
    t_build = time.perf_counter() - t0

    data = probe.catalog(result, root, os.path.abspath(args.program), fn.__name__)
    catalog_path = stem + "_catalog.json"
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    t_catalog = time.perf_counter() - t0

    glb, obj = stem + ".glb", stem + ".obj"
    s3d.export(result, glb)
    s3d.export(result, obj)
    t_export = time.perf_counter() - t0

    scale = probe.UNIT_TO_M[s3d.units()]
    lo, hi = view.scene_bbox(root)
    centre, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.05)
    if not args.no_ground:
        view.add_ground(lo, hi)
    view.add_lights()
    view.add_world()
    cam = view.make_camera()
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
    fov = 2 * math.atan(cam.data.sensor_width / 2 / cam.data.lens)
    distance = radius / math.tan(fov / 2) * 1.15

    views = []
    for i, pair in enumerate(args.views.split(";")):
        az, el = (math.radians(float(v)) for v in pair.split(","))
        direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = centre + direction * distance
        cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
        png = f"{stem}_view{i}.png"
        t = time.perf_counter()
        scene.render.filepath = os.path.abspath(png)
        bpy.ops.render.render(write_still=True)
        views.append({"png": png, "render_s": round(time.perf_counter() - t, 3)})

    summary = {
        "name": name, "program": os.path.abspath(args.program), "function": fn.__name__,
        "sand3d": {"version": s3d.__version__, "fingerprint": s3d.fingerprint(), "unit": s3d.units()},
        "bbox_m": {"min": [round(v * scale, 5) for v in lo], "max": [round(v * scale, 5) for v in hi]},
        "counts": data["counts"],
        "files": {"glb": glb, "obj": obj, "catalog": catalog_path,
                  "views": [v["png"] for v in views]},
        "timings_s": {"build": round(t_build, 3), "with_catalog": round(t_catalog, 3),
                      "with_export": round(t_export, 3), "views": views,
                      "total_in_process": round(time.perf_counter() - t0, 3)},
    }
    target_m = None
    if args.target_size:
        try:
            target_m = [float(v) / 1000.0 for v in args.target_size.lower().split("x")]
        except ValueError:
            target_m = None
        if target_m is not None and len(target_m) != 3:
            target_m = None
        if target_m is not None:
            size_m = [(hi[i] - lo[i]) * scale for i in range(3)]
            errors = [(size_m[i] - target_m[i]) / target_m[i] for i in range(3)]
            summary["target"] = {
                "size_m": [round(v, 5) for v in target_m],
                "achieved_m": [round(v, 5) for v in size_m],
                "relative_error": [round(v, 5) for v in errors],
                "tolerance": args.tolerance,
                "bbox_ok": all(abs(v) <= args.tolerance for v in errors),
            }
            summary["bbox_ok"] = summary["target"]["bbox_ok"]
    summary["files"]["summary"] = stem + "_summary.json"
    with open(stem + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
