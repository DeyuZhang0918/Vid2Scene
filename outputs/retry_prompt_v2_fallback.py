"""Retry one appearance-prompt pilot with timeout -> lower reasoning effort fallback."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.replacement.dsh_runner import DshRunner  # noqa: E402
from src.replacement.instance_replacer import (  # noqa: E402
    _dsh_prompt, _write_run_wrapper, lower_reasoning_effort,
)
from outputs.run_prompt_v2_pilot import (  # noqa: E402
    BUILDER, OUTPUT, SAND3D_ROOT, category_map, compose_sheet, program_stats, slugify,
)


def build_retry(job_dir, program, name, target_mm):
    command = [
        str(Path(job_dir) / "run_sand3d.sh"), str(BUILDER), str(program),
        str(Path(job_dir) / "out" / "asset"), "--name", name,
        "--target-size", "x".join(str(v) for v in target_mm),
        "--views", "0,8;-35,15", "--res", "480x640", "--samples", "16",
    ]
    import subprocess
    subprocess.run(command, capture_output=True, text=True)
    summary = Path(job_dir) / "out" / "asset" / f"{name}_summary.json"
    if not summary.is_file():
        return {"ok": False}
    payload = json.loads(summary.read_text())
    payload["ok"] = True
    return payload


def make_sheet(top, best_dir, name):
    panels = [
        ("front view (Seedream)", top / "front_view.png"),
        ("baseline front", top / "out" / "baseline_asset" / f"{name}_view0.png"),
        (f"new prompt front ({best_dir.name})", best_dir / "out" / "asset" / f"{name}_view0.png"),
        ("room crop", top / "reference_crop.jpg"),
        ("baseline 3/4", top / "out" / "baseline_asset" / f"{name}_view1.png"),
        (f"new prompt 3/4 ({best_dir.name})", best_dir / "out" / "asset" / f"{name}_view1.png"),
    ]
    height = 420
    loaded = []
    for label, path in panels:
        if Path(path).is_file():
            image = Image.open(path).convert("RGB")
            width = max(1, int(image.width * height / image.height))
            loaded.append((label, image.resize((width, height), Image.LANCZOS)))
    if not loaded:
        return None
    gap, label_height, columns = 8, 22, 3
    rows = (len(loaded) + columns - 1) // columns
    width = max(image.width for _, image in loaded)
    canvas = Image.new("RGB", (columns * width + (columns + 1) * gap,
                               rows * (height + label_height + gap) + gap), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(loaded):
        row, column = divmod(index, columns)
        x = gap + column * (width + gap) + (width - image.width) // 2
        y = gap + row * (height + label_height + gap)
        draw.text((x, y), label, fill="black")
        canvas.paste(image, (x, y + label_height))
    path = top / "comparison.jpg"
    canvas.save(path, quality=92)
    return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="office_chair_2")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--out-root", default=str(OUTPUT.parent / "prompt_v2_fallback"))
    args = parser.parse_args()
    mapping = category_map()
    instance_id, category = mapping[args.instance]
    source = ROOT / "outputs" / "new_batch_stage35_v3" / "hallway" / "replacements" / args.instance
    top = Path(args.out_root) / args.instance
    if top.exists():
        shutil.rmtree(top)
    top.mkdir(parents=True)
    for name in ("front_view.png", "reference_crop.jpg", "reference_cutout.jpg",
                 "sam3_optimal_view.jpg", "sam3_mask_overlay.jpg", "target.json"):
        shutil.copy2(source / name, top / name)
    shutil.copy2(source / "model_program.py", top / "baseline_program.py")
    _write_run_wrapper(top, SAND3D_ROOT)
    target = json.loads((source / "target.json").read_text())
    target_mm = [round(float(target["width"]) * 1000, 1),
                 round(float(target["depth"]) * 1000, 1),
                 round(float(target["height"]) * 1000, 1)]
    name = slugify(category)
    baseline_build = build_retry(top, top / "baseline_program.py", name, target_mm)
    # keep baseline assets under the expected path for the sheet
    baseline_asset = top / "out" / "baseline_asset"
    (top / "out").mkdir(exist_ok=True)
    if (top / "out" / "asset").exists() and not baseline_asset.exists():
        shutil.move(str(top / "out" / "asset"), str(baseline_asset))
    (top / "baseline_build.json").write_text(json.dumps(baseline_build, indent=2))

    results = {
        "instance": instance_id,
        "category": category,
        "target_mm": target_mm,
        "baseline_build": {k: baseline_build.get(k) for k in ("ok", "bbox_ok")},
        "baseline_stats": program_stats(top / "baseline_program.py"),
        "attempts": [],
    }
    effort = "max"
    retry_hint = None
    best_dir = top
    best_program = -1
    accepted = False
    for attempt in range(max(1, args.attempts)):
        job = top / f"attempt{attempt}"
        job.mkdir(parents=True)
        for name_file in ("front_view.png", "reference_crop.jpg", "reference_cutout.jpg",
                          "sam3_optimal_view.jpg", "sam3_mask_overlay.jpg", "target.json",
                          "baseline_program.py", "run_sand3d.sh"):
            shutil.copy2(top / name_file, job / name_file)
        prompt = _dsh_prompt(category, target, job, SAND3D_ROOT, retry_hint=retry_hint)
        (job / "prompt.txt").write_text(prompt)
        runner = DshRunner(permission_mode="workspace-write", reasoning_effort=effort,
                           timeout=args.timeout)
        started = time.time()
        meta = runner.run(job, prompt, tag="retry")
        elapsed = time.time() - started
        (job / "dsh_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        build_result = ({"ok": False} if not (job / "model_program.py").is_file()
                        else build_retry(job, job / "model_program.py", name, target_mm))
        (job / "build.json").write_text(json.dumps(build_result, indent=2))
        record = {
            "attempt": attempt,
            "effort": effort,
            "dsh": {k: meta.get(k) for k in (
                "completed", "timed_out", "elapsed_seconds", "tool_calls", "tool_errors",
                "returncode", "final_reason")},
            "bbox_ok": build_result.get("bbox_ok"),
            "program_exists": (job / "model_program.py").is_file(),
            "wall_seconds": round(elapsed, 1),
        }
        if (job / "model_program.py").is_file():
            record["stats"] = program_stats(job / "model_program.py")
        results["attempts"].append(record)
        print(json.dumps(record, indent=1)[:1000], flush=True)
        if build_result.get("bbox_ok") and (job / "model_program.py").is_file():
            if best_program < 0 or attempt >= best_program:
                best_program = attempt
                best_dir = job
        if meta.get("completed") and build_result.get("bbox_ok"):
            accepted = True
            break
        if meta.get("timed_out"):
            next_effort = lower_reasoning_effort(effort)
            effort = next_effort
            retry_hint = (
                "The previous attempt timed out. Work much more efficiently: write "
                "model_program.py within the first 6-8 tool calls, do not read sand3d "
                "source, do not run image-statistics scripts, and secure the bbox gate first."
            )
        else:
            retry_hint = "The previous attempt did not finish. Write a simple robust model and build it quickly."
    results["accepted"] = accepted
    results["best_attempt"] = best_program
    results["best_stats"] = program_stats(best_dir / "model_program.py") if (best_dir / "model_program.py").is_file() else {}
    results["comparison"] = make_sheet(top, best_dir, name)
    (top / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("wrote", top / "results.json")


if __name__ == "__main__":
    main()
