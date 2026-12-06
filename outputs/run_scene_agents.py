"""Run the evidence-guided scene agent team on an existing pipeline output."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scene_agent.evaluate import validate_revision  # noqa: E402
from src.scene_agent.state import write_json_atomic  # noqa: E402
from src.agent_backend import add_backend_arguments  # noqa: E402
from src.scene_agent.workflow import SceneAgentConfig, SceneAgentCoordinator  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--instances", default=None, help="Optional comma-separated object ids for a focused run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-assets-per-round", type=int, default=6)
    parser.add_argument("--routing", choices=("fixed", "swarm"), default="fixed")
    parser.add_argument("--max-agent-calls", type=int, default=None,
                        help="Hard cap on model job starts including retry attempts (swarm default: 100)")
    parser.add_argument("--max-metered-tokens", type=int, default=0,
                        help="Stop issuing jobs at this reported uncached-input plus output count; 0 disables")
    parser.add_argument("--max-handoffs", type=int, default=60)
    parser.add_argument("--max-handoffs-per-object", type=int, default=4,
                        help="Maximum Agent handoffs per object in one round")
    parser.add_argument("--no-work-caps", action="store_true",
                        help="Disable round, per-round asset, model call, token and handoff caps; use an external wall-time limit")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--model-timeout", type=int, default=1320)
    parser.add_argument("--modeling-effort", choices=["off", "low", "high", "max"], default="max")
    parser.add_argument("--critic-effort", choices=["off", "low", "high", "max"], default="high")
    parser.add_argument("--verifier-effort", choices=["off", "low", "high", "max"], default="high")
    parser.add_argument("--dsh-bin", default="dsh")
    parser.add_argument("--sand3d-root", default="/mnt/d/sand3d")
    parser.add_argument("--render-device", choices=["auto", "cpu", "gpu", "cuda", "optix"], default="auto")
    parser.add_argument("--render-samples", type=int, default=16)
    parser.add_argument("--reuse-assessments", default=None, help="Existing critic_report.json for the first optimization round")
    parser.add_argument("--critic-only", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    add_backend_arguments(parser)
    args = parser.parse_args()
    if args.workers < 1 or args.max_rounds < 0 or args.max_assets_per_round < 1:
        parser.error("Workers/max-assets must be positive and max-rounds nonnegative")
    if (args.max_agent_calls is not None and args.max_agent_calls < 1) or args.max_metered_tokens < 0:
        parser.error("Agent calls must be positive and metered tokens nonnegative")
    if args.max_handoffs < 1 or args.max_handoffs_per_object < 1:
        parser.error("Handoff limits must be positive")
    if args.routing == "swarm" and args.reuse_assessments:
        parser.error("Swarm routing needs current handoff decisions and cannot reuse fixed assessments")
    config = SceneAgentConfig(
        workers=args.workers,
        max_rounds=None if args.no_work_caps else args.max_rounds,
        max_assets_per_round=None if args.no_work_caps else args.max_assets_per_round,
        timeout=args.timeout,
        model_timeout=args.model_timeout,
        modeling_effort=args.modeling_effort,
        critic_effort=args.critic_effort,
        verifier_effort=args.verifier_effort,
        agent_backend=args.agent_backend,
        codex_bin=args.codex_bin,
        dsh_bin=args.dsh_bin,
        sand3d_root=args.sand3d_root,
        render_device=args.render_device,
        render_samples=args.render_samples,
        instances=tuple(args.instances.split(",")) if args.instances else (),
        reuse_assessments=args.reuse_assessments or "",
        routing=args.routing,
        max_agent_calls=None if args.no_work_caps else (args.max_agent_calls or 0),
        max_metered_tokens=0 if args.no_work_caps else args.max_metered_tokens,
        max_handoffs=0 if args.no_work_caps else args.max_handoffs,
        max_handoffs_per_object=0 if args.no_work_caps else args.max_handoffs_per_object,
    )
    coordinator = SceneAgentCoordinator(args.scene_dir, config, run_id=args.run_id)
    state = coordinator.store.current()
    instance_ids = list(config.instances) or [
        instance_id for instance_id, record in state["objects"].items() if record.get("asset")
    ]
    if args.baseline_only:
        report = validate_revision(args.scene_dir, state["revision"], mask_iou=True)
        manifest = coordinator._ensure_baseline_render(state, instance_ids)
        result = {"validation": report, "render_manifest": str(coordinator.run_dir / f"{state['revision']}_baseline_render" / "render_manifest.json")}
        write_json_atomic(coordinator.run_dir / "baseline_report.json", result)
        coordinator.report["status"] = "baseline_validated"
        coordinator.save()
    elif args.critic_only:
        round_dir = coordinator.run_dir / "critic_only"
        round_dir.mkdir(parents=True, exist_ok=True)
        assessments, jobs, manifest = coordinator.criticize(state, instance_ids, round_dir)
        result = {"assessments": assessments, "jobs": jobs}
        write_json_atomic(round_dir / "critic_report.json", result)
        failed = any(job.get("error") for job in jobs) or any(
            instance_id not in assessments for instance_id in instance_ids
        )
        coordinator.report["status"] = "critic_failed" if failed else "critic_only_finished"
        coordinator.report["assessments"] = assessments
        coordinator.save()
    else:
        result = coordinator.optimize()
    print(json.dumps({
        "run_dir": str(coordinator.run_dir),
        "initial_revision": coordinator.report["initial_revision"],
        "current_revision": coordinator.store.current()["revision"],
        "status": coordinator.report["status"],
        "stop_reason": coordinator.report.get("stop_reason"),
        "agent_budget": coordinator.budget.snapshot(),
        "rounds": [
            {key: value for key, value in round_report.items() if key in {"round", "base_revision", "selected", "accepted_revision", "stop"}}
            for round_report in coordinator.report.get("rounds") or []
        ],
    }, indent=2, ensure_ascii=False))
    return 0 if coordinator.report["status"] in {"finished", "baseline_validated", "critic_only_finished"} else 1


if __name__ == "__main__":
    sys.exit(main())
