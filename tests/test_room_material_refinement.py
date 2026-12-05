import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from outputs.review_room_materials import validate_choices
from src.room_material_evidence import Surface
from src.room_material_trim import detect_trim
from src.room_preview_lighting import build_capture_rig
from src.room_surface_pattern import measure_seams


class RoomMaterialRefinementTest(unittest.TestCase):
    def test_square_carpet_uses_seam_axes_instead_of_diagonal_checker_harmonic(self):
        x, y = np.meshgrid((np.arange(320) + .5) / 80, (np.arange(240) + .5) / 80)
        squares = (np.floor((x - .11) / .43) + np.floor((y - .19) / .43)) % 2
        known = (y > .5) | (x < 3)
        measured = measure_seams(65. + 45. * squares, known, (4., 3.), "carpet_tiles", angles=(0, 45))
        self.assertEqual(measured["status"], "measured")
        self.assertEqual(measured["angle_degrees"], 0)
        self.assertAlmostEqual(measured["spacing_m"], .43, delta=.02)
        np.testing.assert_allclose(measured["seam_offset_m"], [.11, .19], atol=.03)

    def test_wood_trim_needs_repeated_observations_and_preserves_distinct_zones(self):
        def wall(name, origin, axis):
            return Surface(name, "wall", (name,), np.asarray(origin),
                           np.asarray(axis), np.array([0., 0., -1.]),
                           np.array([0., 1., 0.]), 3., 2.5)

        rows, columns = 250, 300
        z = 2.5 - (np.arange(rows) + .5) * .01
        rgb = np.full((rows, columns, 3), 180, np.uint8)
        rgb[(z >= .71) & (z <= .93)] = [115, 78, 48]
        rgb[z <= .11] = [101, 69, 40]
        known = np.broadcast_to((z < 1.3)[:, None], (rows, columns))
        walls = [wall("first", [0., 0., 2.5], [1., 0., 0.]),
                 wall("second", [3., 0., 2.5], [0., 1., 0.]),
                 wall("unseen", [3., 3., 2.5], [-1., 0., 0.])]
        neighbor_rgb = np.roll(rgb, -3, axis=0)
        evidence = {
            "first": {"trim": (rgb, known, 3 * known)},
            "second": {"trim": (neighbor_rgb, known, 4 * known)},
            "unseen": {"trim": (rgb, known, 0 * known)},
        }
        accepted, _ = detect_trim(walls, evidence)
        self.assertEqual(set(accepted), {"first", "second"})
        self.assertEqual({item["kind"] for item in accepted["first"]}, {"rail", "skirting"})
        rail = next(item for item in accepted["first"] if item["kind"] == "rail")
        neighbor_rail = next(item for item in accepted["second"] if item["kind"] == "rail")
        np.testing.assert_allclose(rail["local_z_m"], [.71, .93], atol=.02)
        self.assertNotEqual(rail["local_z_m"], neighbor_rail["local_z_m"])
        self.assertEqual(rail["z_m"], neighbor_rail["z_m"])
        self.assertIn("second", rail["corroborating_walls"])

    def test_review_cannot_request_an_unrendered_variant_or_an_unknown_surface(self):
        choices = {"floor": [{}, {}]}
        self.assertEqual(validate_choices({"choices": [
            {"surface": "floor", "variant": 1, "reason": "Visible seams match."}
        ]}, choices)["floor"]["variant"], 1)
        for name, variant in [("furniture", 0), ("floor", 2), ("floor", True)]:
            with self.assertRaises(ValueError):
                validate_choices({"choices": [
                    {"surface": name, "variant": variant, "reason": "Invalid selection."}
                ]}, choices)

    def test_painted_skirting_can_be_found_by_a_low_contrast_continuous_edge(self):
        walls = [Surface(name, "wall", (name,), np.array([0., 0., 2.5]),
                         np.array([1., 0., 0.]), np.array([0., 0., -1.]),
                         np.array([0., 1., 0.]), 3., 2.5)
                 for name in ("first", "second")]
        z = 2.5 - (np.arange(250) + .5) * .01
        rgb = np.full((250, 300, 3), 135, np.uint8)
        rgb[z <= .15] = 143
        known = (z[:, None] < 1.3) & (np.arange(300)[None, :] < 95)
        evidence = {name: {"trim": (rgb, known, 4 * known)} for name in ("first", "second")}
        observed, _ = detect_trim(walls, evidence)
        for wall in walls:
            zone, = observed[wall.name]
            self.assertEqual((zone["kind"], zone["style"]), ("skirting", "paint"))
            np.testing.assert_allclose(zone["z_m"], [0., .15], atol=.025)

    def test_preview_lights_follow_measured_fixture_and_window(self):
        source = {
            "room": {"floor_xy_bounds": [[0., 0.], [4., 4.]], "height": 2.5},
            "objects": {
                "window:0": {"category": "window", "world_bounds": [[-.1, 1., 1.], [.1, 2., 2.]]},
                "floor lamp:0": {"category": "floor lamp", "world_bounds": [[3.4, 2.4, 0.], [3.8, 2.8, 1.5]]},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory)
            (scene / "scene_state.json").write_text(json.dumps(source))
            rig = build_capture_rig(scene)
        self.assertEqual([item["type"] for item in rig["lights"]], ["AREA", "SPOT", "SPOT"])
        self.assertGreater(rig["lights"][0]["position"][0], 0.)
        self.assertGreater(rig["lights"][0]["kelvin"], rig["lights"][1]["kelvin"])
        self.assertAlmostEqual(rig["lights"][1]["position"][2], 1.535)
