import unittest

import numpy as np
import trimesh

from src.scene_agent.physics import PhysicsConfig, _geometry, analyze_scene_physics, physics_regressions


def _box(center):
    mesh = trimesh.creation.box(extents=[0.30, 0.40, 0.25])
    mesh.apply_translation(center)
    return {"mesh": mesh}


def _permuted(mesh):
    rng = np.random.default_rng(4824)
    vertex_order = rng.permutation(len(mesh.vertices))
    face_order = rng.permutation(len(mesh.faces))
    vertex_ids = np.argsort(vertex_order)
    return {"mesh": trimesh.Trimesh(
        vertices=mesh.vertices[vertex_order],
        faces=vertex_ids[mesh.faces[face_order][:, [2, 0, 1]]],
        process=False,
    )}


class PhysicsSamplingTest(unittest.TestCase):
    def test_parts_and_glb_element_order_do_not_change_samples(self):
        # Both parts supply the same corners where they meet.
        nodes = {"left": _box([0.0, 0.0, 0.4]), "right": _box([0.3, 0.0, 0.4])}
        reordered_nodes = {name: _permuted(node["mesh"]) for name, node in nodes.items()}
        parts = [{"source_node": "left"}, {"source_node": "right"}]
        config = PhysicsConfig()
        before = _geometry("sofa", {"parts": parts}, nodes, config)
        after = _geometry("sofa", {"parts": parts[::-1]}, reordered_nodes, config)

        np.testing.assert_array_equal(before["points"], after["points"])
        np.testing.assert_array_equal(before["room_points"], after["room_points"])
        self.assertEqual(before["point_area"], after["point_area"])

    def test_stronger_interpenetration_still_blocks(self):
        state = {
            "length_unit": "meter",
            "room": {"floor_xy_bounds": [[-3, -3], [3, 3]], "height": 2.5},
            "objects": {
                "sofa": {"parts": [{"source_node": "sofa"}]},
                "pillow": {"parts": [{"source_node": "pillow"}]},
            },
        }
        nodes = {"sofa": _box([0.0, 0.0, 0.4]), "pillow": _box([0.0, 0.34, 0.4])}
        before = analyze_scene_physics(state, nodes)
        after = analyze_scene_physics(state, {**nodes, "pillow": _box([0.0, 0.19, 0.4])})

        self.assertEqual(len(before["issues"]), 1)
        regressions = physics_regressions(after, before)
        self.assertEqual(len(regressions), 1)
        self.assertEqual(regressions[0]["code"], "physics_object_interpenetration")
        self.assertGreater(regressions[0]["max_depth"], before["issues"][0]["max_depth"])
