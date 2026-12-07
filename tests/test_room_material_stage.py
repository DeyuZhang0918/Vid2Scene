from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from outputs.rebuild_room_materials import write_fitted_materials
from src.replacement.sand3d_asset import GLB_TO_ZUP
from src.room_material_evidence import Surface
from src.room_material_glb import ShellGLB
from src.room_material_stage import apply_shell_fit, load_shell_fit, save_shell_fit
from src.scene_scale import write_metric_glb


class RoomMaterialStageTest(unittest.TestCase):
    def test_fit_keeps_metric_uv_and_material_controls_on_final_wall_pieces(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            provisional, final, scaled = (output / f"{name}.glb" for name in ("provisional", "final", "scaled"))
            mesh = trimesh.creation.box(extents=(1., .02, 1.))
            mesh.apply_translation((.5, -.01, .5))
            for path, node in ((provisional, "wall_0"), (final, "wall_0_piece_000")):
                scene = trimesh.Scene()
                scene.add_geometry(mesh, node_name=node, geom_name=node, transform=GLB_TO_ZUP.T)
                scene.export(path)

            surface = Surface("y_min", "wall", ("wall_0",), np.array([0., 0., 3.]),
                              np.array([1., 0., 0.]), np.array([0., 0., -1.]), np.array([0., 1., 0.]), 3., 3.)
            image = np.full((8, 8, 3), 160, dtype=np.uint8)
            treatment = {"asset": "test_finish", "base_color": image, "normal": image, "roughness": .8,
                         "clamp_uv": True, "normal_scale": .22}
            selected = {"y_min": (treatment, {})}
            write_fitted_materials(provisional, provisional, [surface], selected, fitting_scale=3.)
            before = trimesh.load(final, force="scene", process=False)
            pieces = {"walls": [{"wall_id": "y_min", "pieces": [{"name": "wall_0_piece_000"}]}]}
            save_shell_fit(output, ([surface], selected, {"fitting_scale": 3.}))
            fit = load_shell_fit(output)
            apply_shell_fit(str(final), pieces, fit)
            fitted = trimesh.load(final, force="scene", process=False)
            transform, geometry = fitted.graph["wall_0_piece_000"]
            fitted_mesh = fitted.geometry[geometry]
            original_transform, original_geometry = before.graph["wall_0_piece_000"]
            np.testing.assert_array_equal(transform, original_transform)
            np.testing.assert_array_equal(fitted_mesh.vertices, before.geometry[original_geometry].vertices)
            np.testing.assert_array_equal(fitted_mesh.faces, before.geometry[original_geometry].faces)
            world = trimesh.transform_points(fitted_mesh.vertices, GLB_TO_ZUP @ transform)
            np.testing.assert_allclose(fitted_mesh.visual.uv, world[:, [0, 2]])
            write_metric_glb(final, scaled, 3.)
            gltf = ShellGLB(scaled).doc
            material = next(item for item in gltf["materials"] if item["name"] == "room/y_min/test_finish")
            normal = material["normalTexture"]
            self.assertEqual(normal["scale"], .22)
            self.assertEqual(gltf["samplers"][gltf["textures"][normal["index"]]["sampler"]]["wrapS"], 33071)

            apply_shell_fit(str(scaled), pieces, fit, applied_metric_scale=3.)
            rebuilt = trimesh.load(scaled, force="scene", process=False)
            rebuilt_mesh = rebuilt.geometry[rebuilt.graph["wall_0_piece_000"][1]]
            np.testing.assert_allclose(rebuilt_mesh.visual.uv, fitted_mesh.visual.uv)
