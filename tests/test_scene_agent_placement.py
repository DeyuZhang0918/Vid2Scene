from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import trimesh

from src.replacement.sand3d_asset import GLB_TO_ZUP
from src.scene_agent.placement import placement_operation
from src.scene_agent.revisions import RevisionOperationError, SceneRevisionStore, repair_support_chain
from src.scene_agent.workflow import SceneAgentConfig, SceneAgentCoordinator


class SceneAgentPlacementTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = SceneRevisionStore(self.root)
        self.state = {
            "length_unit": "meter",
            "room": {
                "floor_xy_bounds": [[0., 0.], [5., 5.]], "height": 3.,
                "wall_thickness": 0.1,
                "nodes": {"floor": {"world_bounds": [[0., 0., -0.1], [5., 5., 0.]]}},
            },
            "objects": {
                "pillow:0": {
                    "instance_id": "pillow:0", "kind": "furniture", "category": "pillow",
                    "support": {"relationship": "unknown"},
                    "world_bounds": [[1., 1., 0.8], [2., 2., 1.8]],
                    "canonical_to_world": np.eye(4).tolist(),
                    "asset": {"target": {"width": 1., "depth": 1., "height": 1.}},
                },
            },
        }

    def propose(self, instance_id, decision):
        return placement_operation(
            self.root, self.state, {"instance_id": instance_id},
            {"rationale": "Captured evidence for a revision", **decision}, {},
        )

    def test_large_translation_and_tilt_reach_revision(self):
        instance_id = "pillow:0"
        operation = self.propose(instance_id, {
            "action": "transform", "translation": [4., 0., 3.], "roll_degrees": 90.,
        })
        self.store._apply_operation(self.state, operation, self.root)
        delta = np.asarray(self.state["objects"][instance_id]["world_delta"])
        center = np.array([1.5, 1.5, 1.3])
        np.testing.assert_allclose(delta[:3, :3] @ [0., 0., 1.], [0., -1., 0.], atol=1e-10)
        np.testing.assert_allclose(delta[:3, :3] @ center + delta[:3, 3], center + [4., 0., 3.])
        with self.assertRaisesRegex(ValueError, "finite"):
            self.propose(instance_id, {"action": "transform", "pitch_degrees": float("inf")})

    def test_resize_uses_absolute_dimensions(self):
        instance_id = "pillow:0"
        target = {"width": 1.7, "depth": 0.3, "height": 1.45}
        operation = self.propose(instance_id, {"action": "resize", "target": target})
        with patch("src.scene_agent.revisions._load_parts", return_value=[{"mesh": trimesh.creation.box()}]):
            self.store._apply_operation(self.state, operation, self.root)
        self.assertEqual(self.state["objects"][instance_id]["asset"]["target"], target)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.propose(instance_id, {"action": "resize", "target": {**target, "height": 0.}})

    def test_floor_support_can_close_gap_larger_than_30_cm(self):
        instance_id = "pillow:0"
        captured = self.root / "color" / "0.jpg"
        captured.parent.mkdir()
        captured.touch()
        operation = self.propose(instance_id, {"action": "floor_support", "evidence": [str(captured)]})
        self.store._apply_operation(self.state, operation, self.root)
        floor = trimesh.creation.box(extents=[5., 5., 0.1])
        floor.apply_translation([2.5, 2.5, -0.05])
        baseline = trimesh.Scene()
        baseline.add_geometry(floor, node_name="floor", transform=GLB_TO_ZUP.T)
        body = trimesh.creation.box()
        body.apply_translation([1.5, 1.5, 1.3])
        info = {"original_mesh": body, "T": np.eye(4)}
        with patch("src.scene_agent.revisions._support_info", return_value=(info, "world_delta", np.eye(4))):
            repaired = repair_support_chain(self.root, self.state, {instance_id}, baseline)
        self.assertAlmostEqual(repaired[instance_id]["translation"][2], -0.8)

    def test_structure_can_change_size_and_position_within_its_wall(self):
        instance_id = "window:0"
        self.state["objects"][instance_id] = {
            "kind": "structure", "category": "window", "structure": {"wall_id": "y_max"},
            "world_bounds": [[0.5, 4.9, 0.5], [1.5, 5.1, 1.5]],
            "canonical_to_world": np.eye(4).tolist(),
            "asset": {"target": {"width": 1., "depth": 0.2, "height": 1.}},
        }
        operation = self.propose(instance_id, {
            "action": "structure", "depth": 0.6, "interior_projection": 0.25,
            "opening": {"world_width": 2., "center_u": 2.8, "bottom_z": 0.02, "top_z": 2.52},
        })
        self.store._apply_operation(self.state, operation, self.root)
        structure = self.state["objects"][instance_id]["structure"]
        self.assertEqual(structure["opening_correction"]["center_u"], 2.8)
        self.assertEqual(structure["depth_correction"]["depth"], 0.6)

    def test_one_failed_operation_allows_unrelated_candidate_to_continue(self):
        coordinator = SceneAgentCoordinator.__new__(SceneAgentCoordinator)
        coordinator.scene_dir = self.root
        coordinator.config = SceneAgentConfig(workers=1)
        coordinator.run_id = "placement-test"
        coordinator.store = Mock()
        coordinator.save = Mock()
        manifest = {"frames": [{"frame_id": 0}]}
        coordinator._render_state = Mock(return_value=manifest)
        state = {**self.state, "revision": "r000000"}
        bad = {"op": "set_structure_projection", "instance_id": "door:0"}
        good = {"op": "update_transform", "instance_id": "pillow:0"}
        coordinator.store.create.side_effect = [
            RevisionOperationError(bad, ValueError("Opening geometry cannot be built")),
            {**state, "revision": "r000002"},
        ]
        report = {}
        validation = {"ok": True, "changed_instances": ["pillow:0"]}
        with (
            patch("src.scene_agent.workflow.validate_revision", return_value=validation),
            patch("src.scene_agent.workflow._frame_for_object", return_value=0),
            patch("src.scene_agent.workflow._run_verifier", return_value={"instance_id": "pillow:0", "accepted": True}),
        ):
            accepted = coordinator._verify_operations(state, [bad, good], [], manifest, self.root, report)
        self.assertEqual(accepted, "r000002")
        self.assertEqual(report["candidate_attempts"][0]["rejected"], ["door:0"])
        self.assertEqual(coordinator.store.create.call_args.args[0]["operations"], [good])
        coordinator.store.accept.assert_called_once_with("r000002", validation)
