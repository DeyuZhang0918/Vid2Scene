"""Build/compare the appearance-prompt pilot jobs that already finished DSH."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outputs.run_prompt_v2_pilot import (  # noqa: E402
    OUTPUT, build, category_map, compose_sheet, program_stats, slugify,
)


def main():
    mapping = category_map()
    results = {}
    for job_dir in sorted(path for path in OUTPUT.iterdir() if path.is_dir()):
        name = job_dir.name
        if name not in mapping:
            continue
        instance_id, category = mapping[name]
        slug = slugify(category)
        entry = {"instance": instance_id, "directory": name, "category": category}
        target = json.loads((job_dir / "target.json").read_text())
        target_mm = [round(float(target["width"]) * 1000, 1),
                     round(float(target["depth"]) * 1000, 1),
                     round(float(target["height"]) * 1000, 1)]
        entry["target_mm"] = target_mm

        baseline_dir = job_dir / "out" / "baseline_asset"
        if not (baseline_dir / f"{slug}_summary.json").is_file():
            entry["baseline_build"] = build(job_dir, job_dir / "baseline_program.py",
                                            "out/baseline_asset", slug, target_mm)
        baseline_summary = baseline_dir / f"{slug}_summary.json"
        entry["baseline_build"] = json.loads(baseline_summary.read_text()) if baseline_summary.is_file() else {"ok": False}
        entry["baseline_stats"] = program_stats(job_dir / "baseline_program.py")

        program = job_dir / "model_program.py"
        if not program.is_file() and (job_dir / "final_program.py").is_file():
            program = job_dir / "final_program.py"
        if program.is_file():
            final_dir = job_dir / "out" / "asset"
            if not (final_dir / f"{slug}_summary.json").is_file():
                entry["final_build"] = build(job_dir, program, "out/asset", slug, target_mm)
            summary = final_dir / f"{slug}_summary.json"
            entry["final_build"] = json.loads(summary.read_text()) if summary.is_file() else {"ok": False}
            entry["final_stats"] = program_stats(program)
            if program.name == "model_program.py":
                (job_dir / "final_program.py").write_text(program.read_text())
        else:
            entry["final_build"] = {"ok": False, "error": "no model_program.py"}
            entry["final_stats"] = {}

        meta_path = job_dir / "dsh_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            entry["dsh"] = {key: meta.get(key) for key in (
                "completed", "timed_out", "elapsed_seconds", "tool_calls", "tool_errors",
                "returncode", "final_reason", "final_text") if key in meta}
        else:
            entry["dsh"] = {"completed": None}
        entry["comparison"] = compose_sheet(job_dir, slug)
        results[name] = entry
        print(json.dumps(entry, indent=1)[:1200], flush=True)
    (OUTPUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("wrote", OUTPUT / "results.json")


if __name__ == "__main__":
    main()
