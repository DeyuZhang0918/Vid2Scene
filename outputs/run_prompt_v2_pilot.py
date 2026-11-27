"""Pilot: upgraded appearance-focused DSH prompt on 2-3 hallway objects.

The bbox is the only machine-checked acceptance gate. Appearance is evaluated by
visual comparison (front view and 3/4 view) and by the program's material/detail
structure, not by a numeric image score.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.replacement.dsh_runner import DshRunner  # noqa: E402
from src.replacement.instance_replacer import _dsh_prompt, _write_run_wrapper  # noqa: E402

SOURCE = ROOT / "outputs" / "new_batch_stage35_v3" / "hallway" / "replacements"
OUTPUT = ROOT / "outputs" / "prompt_v2_pilot"
SAND3D_ROOT = "/mnt/d/sand3d"
BUILDER = ROOT / "src" / "sand3d_tools" / "build_asset.py"
PILOTS = ["bench_0", "desk_0", "office_chair_2"]
VIEWS = "0,8;-35,15"


def slugify(category):
    return re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_") or "object"


def category_map():
    manifest = json.loads((SOURCE / "replacement_manifest.json").read_text())
    mapping = {}
    for instance_id, entry in manifest["instances"].items():
        directory = f"{slugify(entry['category'])}_{entry['index']}"
        mapping[directory] = (instance_id, entry["category"])
    return mapping


def build(job_dir, program, out_subdir, name, target_mm):
    command = [
        str(Path(job_dir) / "run_sand3d.sh"), str(BUILDER), str(program),
        str(Path(job_dir) / out_subdir), "--name", name,
        "--target-size", "x".join(str(v) for v in target_mm),
        "--views", VIEWS, "--res", "480x640", "--samples", "16",
    ]
    subprocess.run(command, capture_output=True, text=True)
    summary_path = Path(job_dir) / out_subdir / f"{name}_summary.json"
    if not summary_path.is_file():
        return {"ok": False}
    payload = json.loads(summary_path.read_text())
    payload["ok"] = True
    return payload


def program_stats(path):
    if not Path(path).is_file():
        return {}
    text = Path(path).read_text()
    return {
        "lines": len(text.splitlines()),
        "material_calls": len(re.findall(r"s3d\.material\(", text)),
        "hex_colours": sorted(set(re.findall(r"#[0-9a-fA-F]{6}", text))),
        "detail_calls": {
            verb: len(re.findall(rf"s3d\.{verb}\(", text))
            for verb in ("fillet", "chamfer", "soften", "shell", "pocket", "dent", "sweep", "loft")
        },
        "part_functions": len(re.findall(r"^def [a-z_0-9]+\(", text, re.MULTILINE)),
    }


def compose_sheet(job_dir, name):
    panels = [
        ("front view (Seedream)", job_dir / "front_view.png"),
        ("baseline front", job_dir / "out" / "baseline_asset" / f"{name}_view0.png"),
        ("new prompt front", job_dir / "out" / "asset" / f"{name}_view0.png"),
        ("room crop", job_dir / "reference_crop.jpg"),
        ("baseline 3/4", job_dir / "out" / "baseline_asset" / f"{name}_view1.png"),
        ("new prompt 3/4", job_dir / "out" / "asset" / f"{name}_view1.png"),
    ]
    height = 420
    loaded = []
    for label, path in panels:
        if not Path(path).is_file():
            continue
        image = Image.open(path).convert("RGB")
        width = max(1, int(image.width * height / image.height))
        loaded.append((label, image.resize((width, height), Image.LANCZOS)))
    if not loaded:
        return None
    gap, label_height = 8, 22
    columns = 3
    rows = (len(loaded) + columns - 1) // columns
    col_width = max(image.width for _, image in loaded)
    canvas = Image.new("RGB", (columns * col_width + (columns + 1) * gap,
                               rows * (height + label_height + gap) + gap), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(loaded):
        row, column = divmod(index, columns)
        x = gap + column * (col_width + gap) + (col_width - image.width) // 2
        y = gap + row * (height + label_height + gap)
        draw.text((x, y), label, fill="black")
        canvas.paste(image, (x, y + label_height))
    path = job_dir / "comparison.jpg"
    canvas.save(path, quality=92)
    return str(path)


def run_one(instance_dir_name, workers_semaphore=None):
    mapping = category_map()
    instance_id, category = mapping[instance_dir_name]
    source = SOURCE / instance_dir_name
    job_dir = OUTPUT / instance_dir_name
    if job_dir.exists():
        shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True)
    for name in ("front_view.png", "reference_crop.jpg", "reference_cutout.jpg",
                 "sam3_optimal_view.jpg", "sam3_mask_overlay.jpg", "target.json"):
        shutil.copy2(source / name, job_dir / name)
    shutil.copy2(source / "model_program.py", job_dir / "baseline_program.py")
    _write_run_wrapper(job_dir, SAND3D_ROOT)
    target = json.loads((source / "target.json").read_text())
    target_mm = [round(float(target["width"]) * 1000, 1),
                 round(float(target["depth"]) * 1000, 1),
                 round(float(target["height"]) * 1000, 1)]
    name = slugify(category)

    baseline_build = build(job_dir, job_dir / "baseline_program.py", "out/baseline_asset", name, target_mm)
    prompt = _dsh_prompt(category, target, job_dir, SAND3D_ROOT)
    (job_dir / "prompt.txt").write_text(prompt)
    runner = DshRunner(permission_mode="workspace-write", reasoning_effort="max", timeout=1200)
    started = time.time()
    dsh = runner.run(job_dir, prompt, tag="prompt_v2")
    elapsed = time.time() - started
    (job_dir / "dsh_meta.json").write_text(json.dumps(dsh, indent=2, ensure_ascii=False))

    program = job_dir / "model_program.py"
    used_fallback = not program.is_file()
    if used_fallback:
        program = job_dir / "baseline_program.py"
    final_build = build(job_dir, program, "out/asset", name, target_mm)
    (job_dir / "final_build.json").write_text(json.dumps(final_build, indent=2))
    sheet = compose_sheet(job_dir, name)
    if program.is_file():
        shutil.copy2(program, job_dir / "final_program.py")
    return {
        "instance": instance_id,
        "directory": instance_dir_name,
        "category": category,
        "target_mm": target_mm,
        "used_fallback_program": used_fallback,
        "baseline_build": {k: baseline_build.get(k) for k in ("ok", "bbox_ok")},
        "final_build": {k: final_build.get(k) for k in ("ok", "bbox_ok", "target")},
        "baseline_stats": program_stats(job_dir / "baseline_program.py"),
        "final_stats": program_stats(job_dir / "final_program.py"),
        "dsh": {k: dsh.get(k) for k in (
            "completed", "timed_out", "elapsed_seconds", "tool_calls", "tool_errors",
            "returncode", "final_reason", "final_text") if k in dsh},
        "wall_seconds": round(elapsed, 1),
        "comparison": sheet,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilots", nargs="*", default=PILOTS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_one, name): name for name in args.pilots}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as exc:  # noqa: BLE001
                results[name] = {"directory": name, "error": repr(exc)}
            print(json.dumps(results[name], indent=1)[:1500], flush=True)
    (OUTPUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("wrote", OUTPUT / "results.json")


if __name__ == "__main__":
    main()
