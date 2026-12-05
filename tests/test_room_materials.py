from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from src.room_material_evidence import Surface, _observe
from src.room_material_glb import ShellGLB, validate_and_extract


class RoomMaterialTest(unittest.TestCase):
    def test_depth_rejects_foreground_before_tint_sampling(self):
        points = np.array([[-.4, 0, 2], [.4, 0, 2], [.8, 0, 2]], dtype=np.float32)
        intrinsic = np.array([[10, 0, 10], [0, 10, 10], [0, 0, 1]], dtype=np.float32)
        rgb = np.full((20, 20, 3), 130, np.uint8)
        depth = np.full((20, 20), 2., np.float32)
        depth[10, 8] = 1.5
        mask = np.ones((20, 20), bool)
        mask[10, 14] = False

        ids, values, _, _, _ = _observe(points, [0, 0, -1], rgb, depth, intrinsic, np.eye(4), mask)
        np.testing.assert_array_equal(ids, [1])
        np.testing.assert_array_equal(values, [[130, 130, 130]])

    def test_shared_object_mesh_keeps_its_original_material_and_geometry(self):
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=mesh.vertices[:, [0, 2]],
            material=trimesh.visual.material.PBRMaterial(name="original"),
        )
        scene = trimesh.Scene()
        scene.add_geometry(mesh, node_name="wall_0", geom_name="shared")
        scene.graph.update(frame_to="furniture", geometry="shared", matrix=np.eye(4))
        wall = Surface("wall", "wall", ("wall_0",), np.zeros(3),
                       np.array([1, 0, 0]), np.array([0, 0, -1]), np.array([0, 1, 0]), 2., 2.)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            source, result = out / "original.glb", out / "fitted.glb"
            scene.export(source)
            glb = ShellGLB(source)
            original_mesh_count = len(glb.doc["meshes"])
            treatment = {"asset": "test", "roughness": .9, "base_color": np.full((4, 4, 3), 150, np.uint8),
                         "normal": np.full((4, 4, 3), [128, 128, 255], np.uint8),
                         "normal_scale": .14, "clamp_uv": True}
            glb.apply_surface(wall, treatment, lambda xyz: xyz[:, [0, 2]])
            glb.write(result)

            emitted = ShellGLB(result)
            nodes = {node.get("name"): node for node in emitted.doc["nodes"]}
            self.assertLess(nodes["furniture"]["mesh"], original_mesh_count)
            self.assertGreaterEqual(nodes["wall_0"]["mesh"], original_mesh_count)
            self.assertEqual(emitted.scene.geometry[emitted.scene.graph["furniture"][1]].visual.material.name,
                             "original")
            verified = validate_and_extract(source, result, {"wall_0"}, out / "shell.glb")
            self.assertEqual(verified["geometry_nodes_verified"], 2)
            self.assertEqual(verified["shell_nodes"], 1)
            shell = ShellGLB(out / "shell.glb").doc
            normal = shell["materials"][0]["normalTexture"]
            self.assertEqual(normal["scale"], .14)
            self.assertEqual(shell["samplers"][shell["textures"][normal["index"]]["sampler"]]["wrapS"], 33071)


if __name__ == "__main__":
    unittest.main()
