"""Compare matched held-out renders against the source or another material rebuild."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.room_preview_lighting import build_capture_rig  # noqa: E402


def _render(source, glb, frames, size, output, samples, device, light_rig=None):
    renderer = Path(__file__).with_name("render_cycles_trajectory.py")
    command = [
        sys.executable, str(renderer), str(source), str(output), "--glb", str(glb),
        "--width", str(size[0]), "--height", str(size[1]), "--samples", str(samples), "--device", device,
        "--keep_frames", "--frames", *map(str, frames),
    ]
    if light_rig:
        command.extend(["--light-rig", str(light_rig)])
    env = os.environ.copy()
    prefix = Path(sys.executable).resolve().parent.parent
    env["LD_LIBRARY_PATH"] = str(prefix / "lib") + (
        os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    with output.with_suffix(".log").open("w") as log:
        subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return output.parent / f".trajectory_frames_{output.stem}"


def _lab(image):
    return cv2.cvtColor(np.asarray(image, dtype=np.float32) / 255., cv2.COLOR_RGB2LAB)


def _material_label(recipe, fallback):
    used = set(recipe.get("material_libraries_used", []))
    if not used:
        for material in recipe["surfaces"].values():
            location = material.get("source", "")
            if location.startswith("https://ambientcg.com/"):
                used.add("ambientcg")
            elif location.startswith("https://polyhaven.com/"):
                used.add("polyhaven")
    labels = {"ambientcg": "ambientCG", "polyhaven": "Poly Haven", "local": "Local"}
    return " / ".join(labels.get(name, name) for name in sorted(used)) or fallback


def compare(destination, width=640, samples=16, device="auto", reference_run=None, capture_lighting=False):
    recipe = json.loads((destination / "room_material_report.json").read_text())
    source = Path(recipe["source_scene"])
    render_source = Path(recipe.get("render_source", source))
    output = destination
    light_rig = None
    before_label = "Original material"
    before_glb = Path(recipe["source_glb"]) if "source_glb" in recipe else source / "final_scene.glb"
    if reference_run is not None:
        reference = json.loads((reference_run / "room_material_report.json").read_text())
        if (Path(reference["source_scene"]).resolve() != source.resolve()
                or reference["source_revision"] != recipe["source_revision"]):
            raise ValueError("Both material runs must use the same source scene and revision")
        before_glb = reference_run / "final_scene.glb"
        before_label = _material_label(reference, "Reference material")
    after_label = _material_label(recipe, "Fitted material")
    if capture_lighting:
        rig = build_capture_rig(source)
        if not rig["lights"]:
            raise ValueError(f"No measured window or supported light fixture in {source}")
        output = destination / "lighting_preview"
        output.mkdir(exist_ok=True)
        light_rig = output / "capture_light_rig.json"
        light_rig.write_text(json.dumps(rig, indent=2))
        before_glb = destination / "final_scene.glb"
        before_label, after_label = "Studio light", rig["label"]
    frames = recipe["comparison_frames"]
    if not frames:
        raise ValueError("No held-out comparison frames")
    with Image.open(source / "color" / "0.jpg") as image:
        height = max(2, 2 * round(width * image.height / image.width / 2))
    size = (width, height)
    original = _render(render_source, before_glb, frames, size, output / "before_materials.mp4", samples, device)
    rebuilt = _render(render_source, destination / "final_scene.glb", frames, size,
                      output / "after_materials.mp4", samples, device, light_rig=light_rig)
    width_small = min(width, 420)
    height_small = round(width_small * height / width)
    scores = defaultdict(lambda: {"before": [], "after": []})
    page_rows = 4
    for idx, frame in enumerate(frames):
        if idx % page_rows == 0:
            rows = min(page_rows, len(frames) - idx)
            sheet = Image.new("RGB", (3 * width_small, 32 + (height_small + 20) * rows), "#f2f3f5")
            draw = ImageDraw.Draw(sheet)
            for i, title in enumerate(("Source capture", before_label, after_label)):
                draw.text((8 + i * width_small, 9), title, fill="black")
        paths = [source / "color" / f"{frame}.jpg",
                 original / f"{idx:04d}.png", rebuilt / f"{idx:04d}.png"]
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        row = 32 + (idx % page_rows) * (height_small + 20)
        draw.text((8, row + 3), f"Held-out frame {frame:03}", fill="black")
        for i, image in enumerate(images):
            sheet.paste(image.resize((width_small, height_small), Image.Resampling.LANCZOS),
                        (i * width_small, row + 20))
        if idx % page_rows == rows - 1:
            sheet.save(output / f"material_comparison_{idx // page_rows + 1}.jpg", quality=93)
        fit_size = images[0].size
        ref = _lab(images[0])
        errors = [np.linalg.norm(ref - _lab(image.resize(fit_size, Image.Resampling.BILINEAR)), axis=2)
                  for image in images[1:]]
        with np.load(destination / "evidence" / f"heldout_{frame:04d}.npz") as masks:
            for kind in ("floor", "wall", "ceiling"):
                group = np.zeros(ref.shape[:2], bool)
                for name in masks.files:
                    if recipe["surfaces"][name]["kind"] == kind and recipe["surfaces"][name]["status"] == "applied":
                        group |= masks[name].astype(bool)
                if group.sum() >= 200:
                    for key, error in zip(("before", "after"), errors):
                        scores[kind][key].append(float(np.median(error[group])))
    report = {
        "heldout_frames": frames,
        "before": {"label": before_label, "glb": str(before_glb)},
        "after": {"label": after_label, "glb": str(destination / "final_scene.glb")},
        "render": {"size": size, "samples": samples, "device": device},
        "light_rig": str(light_rig) if light_rig else None,
        "metric": "Median per-frame visible-shell CIE76 delta E, then median across frames. Includes lighting mismatch.",
        "surfaces": {kind: {"frame_count": len(values["before"]),
                             **{key: round(float(np.median(v)), 3) for key, v in values.items()}}
                     for kind, values in scores.items()},
    }
    (output / "material_comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-run", type=Path,
                      help="Compare against another material output for the same source revision")
    mode.add_argument("--capture-lighting", action="store_true",
                      help="Compare studio and capture-inspired lighting on the same fitted GLB")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu", "cuda", "optix"], default="auto")
    args = parser.parse_args()
    if args.width < 2 or args.width % 2 or args.samples < 1:
        parser.error("Width must be positive and even, and samples must be positive")
    compare(args.output_dir.resolve(), args.width, args.samples, args.device,
            args.reference_run.resolve() if args.reference_run else None, args.capture_lighting)
