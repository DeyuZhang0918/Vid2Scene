"""Exercise autonomous handoffs, renumbered evidence, and shared call limits."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.scene_agent.evaluate import _frame_for_object
from src.scene_agent.revisions import SceneRevisionStore
from src.scene_agent.state import read_json, write_json_atomic
from src.scene_agent.swarm import AgentBudget, AgentBudgetExhausted, BudgetedRunner, HandoffLedger
from src.scene_agent.workflow import SceneAgentConfig, SceneAgentCoordinator, _validate_assessments


class SceneAgentSwarmTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_concurrent_jobs_share_a_hard_cap_and_count_only_started_attempts(self):
        budget = AgentBudget(self.root / "budget.json", max_calls=3, max_metered_tokens=0)
        runner = BudgetedRunner(Mock(), budget, "critic")
        runner.runner.run.return_value = {"usage": {"inputTokens": 120, "cacheReadTokens": 100, "outputTokens": 5}}

        def call(index):
            try:
                runner.run(index)
                return True
            except AgentBudgetExhausted:
                return False

        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(sum(pool.map(call, range(12))), 3)
        self.assertEqual(runner.runner.run.call_count, 3)
        self.assertEqual(read_json(budget.path)["metered_tokens"], 75)
        self.assertEqual(read_json(budget.path)["in_flight"], 0)

    def test_reported_token_cap_blocks_new_starts_but_settles_in_flight_work(self):
        budget = AgentBudget(self.root / "budget.json", max_calls=10, max_metered_tokens=25)
        budget.start("planner")
        budget.start("modeler")
        budget.finish({"inputTokens": 80, "cacheReadTokens": 60, "outputTokens": 10})
        with self.assertRaisesRegex(AgentBudgetExhausted, "metered_tokens"):
            budget.start("verifier")
        budget.finish({"inputTokens": 100, "cacheReadTokens": 95, "outputTokens": 5})
        self.assertEqual(budget.snapshot()["metered_tokens"], 40)
        self.assertEqual(budget.snapshot()["calls"], 2)

    def renumbered_object(self):
        instance = "tv stand:1"
        reviews = self.root / "instance_review"
        legacy = reviews / "evidence/tv_stand_1/metadata.json"
        original = reviews / "evidence/tv_stand_2/metadata.json"
        write_json_atomic(reviews / "review_report.json", {"kept_id_mapping": {"furniture": {"tv stand:2": instance}}})
        write_json_atomic(legacy, {"instance_id": instance, "optimal_frame_id": 98})
        write_json_atomic(original, {"instance_id": "tv stand:2", "optimal_frame_id": 199})
        (original.parent / "supplemental_frame_198.jpg").touch()
        (self.root / "color").mkdir()
        (self.root / "color/198.jpg").touch()
        return {"instance_id": instance, "kind": "furniture",
                "evidence": {"review_metadata": str(legacy)}, "asset": {"program": "chair.py"}}

    def test_critic_can_request_original_evidence_then_route_to_a_different_specialist(self):
        record = self.renumbered_object()
        instance = record["instance_id"]
        coordinator = SceneAgentCoordinator.__new__(SceneAgentCoordinator)
        coordinator.scene_dir = self.root
        coordinator.config = SceneAgentConfig(routing="swarm")
        coordinator.handoffs = HandoffLedger(self.root / "handoffs.json", 5, 3)
        state = {"revision": "r000008", "objects": {instance: record}}
        initial = {"instance_id": instance, "recommended_action": "rebuild_asset",
                   "handoff": {"to": "evidence", "reason": "Verify the marked edge at the true capture frame."}}
        second = {**initial, "recommended_action": "transform_review",
                  "handoff": {"to": "planner", "reason": "The recovered frame points to a pose issue."}}
        operation = {"instance_id": instance, "status": "operation_ready",
                     "operations": [{"op": "update_transform", "instance_id": instance}]}
        with (
            patch("src.scene_agent.workflow._run_critic", return_value={"assessments": {instance: second}}) as critic,
            patch("src.scene_agent.workflow._run_placement_task", return_value=operation) as planner,
            patch("src.scene_agent.workflow._run_modeler") as modeler,
        ):
            result = coordinator._execute_swarm(state, initial, self.root / "jobs", {"frames": []}, 2)
        self.assertEqual(_frame_for_object(self.root, record), 199)
        self.assertEqual(result["operations"], operation["operations"])
        self.assertEqual(critic.call_args.args[-1][instance]["supplemental_views"][0]["frame_id"], 198)
        self.assertEqual(planner.call_args.args[2]["handoff_context"]["original_track_id"], "tv stand:2")
        modeler.assert_not_called()
        events = read_json(coordinator.handoffs.path)["events"]
        self.assertEqual([(e["from"], e["to"]) for e in events], [("critic", "evidence"), ("critic", "planner")])
        self.assertTrue(all(e["base_revision"] == "r000008" and e["legacy_frame"] == 98 for e in events))

    def test_verifier_recheck_retains_the_candidate_and_parent_ids(self):
        record = self.renumbered_object()
        instance = record["instance_id"]
        coordinator = SceneAgentCoordinator.__new__(SceneAgentCoordinator)
        coordinator.scene_dir = self.root
        coordinator.config = SceneAgentConfig(routing="swarm")
        coordinator.handoffs = HandoffLedger(self.root / "handoffs.json", 5, 2)
        parent = {"revision": "r000008", "objects": {instance: record}}
        candidate = {**parent, "revision": "r000009"}
        first = {"accepted": False, "verdict": {"handoff": {"to": "evidence", "reason": "Check the adjacent frame."}}}
        second = {"accepted": False, "verdict": {"decision": "reject"}}
        with patch("src.scene_agent.workflow._run_verifier", side_effect=[first, second]) as verify:
            verdict = coordinator._verify_object(candidate, parent, instance, {}, {}, {}, {}, self.root / "verify", 3)
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["initial_verdict"], first)
        extra = verify.call_args.kwargs["extra_evidence"]
        self.assertEqual([extra[key] for key in ("base_revision", "candidate_revision")], ["r000008", "r000009"])
        self.assertEqual(extra["supplemental_views"][0]["frame_id"], 198)
        denied = coordinator.handoffs.record(extra, "verifier", {"to": "modeler", "reason": "Try again"})
        self.assertIsNone(denied)

    def test_swarm_critic_cannot_nominate_an_unregistered_role(self):
        assessment = {"instance_id": "chair:0", "severity": 0, "recommended_action": "none",
                      "handoff": {"to": "unregistered", "reason": "Attempt a forbidden transition."}}
        with self.assertRaisesRegex(ValueError, "handoff"):
            _validate_assessments({"assessments": [assessment]}, ["chair:0"], require_handoff=True)

    def test_handoffs_stop_at_the_object_and_run_limits(self):
        ledger = HandoffLedger(self.root / "handoffs.json", 2, 1)
        request = {"to": "evidence", "reason": "Inspect the original view."}
        packet = {"round": 0, "base_revision": "r000000", "instance_id": "chair:0"}
        self.assertEqual(ledger.record(packet, "critic", request), "evidence")
        self.assertIsNone(ledger.record(packet, "critic", request))
        self.assertEqual(ledger.record({**packet, "round": 1}, "critic", request), "evidence")
        self.assertIsNone(ledger.record({**packet, "instance_id": "chair:1"}, "critic", request))
        denied = [row["denied_reason"] for row in read_json(ledger.path)["events"] if row["status"] == "denied"]
        self.assertEqual(denied, ["object_handoff_limit", "run_handoff_limit"])

    def test_stale_candidate_cannot_replace_the_current_scene(self):
        store = SceneRevisionStore(self.root)
        current = {"revision": "r000002"}
        stale = {"revision": "r000003", "parent_revision": "r000001"}
        write_json_atomic(store.state_path, current)
        write_json_atomic(store.revision_path(stale["revision"]) / "scene_state.json", stale)
        (self.root / "final_scene.glb").write_bytes(b"accepted geometry")
        store.glb_path(stale["revision"]).write_bytes(b"stale geometry")
        with self.assertRaisesRegex(ValueError, "Stale revision"):
            store.accept(stale["revision"], {"ok": True})
        self.assertEqual(store.current(), current)
        self.assertEqual((self.root / "final_scene.glb").read_bytes(), b"accepted geometry")
