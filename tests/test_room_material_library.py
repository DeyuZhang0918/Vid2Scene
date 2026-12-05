from hashlib import md5
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.room_material_library import (
    LIBRARIES, POLYHAVEN_API, POLYHAVEN_HEADERS, load_candidate, query_materials,
)


class RoomMaterialLibraryTest(unittest.TestCase):
    def test_polyhaven_loads_opengl_maps_and_caches_downloads(self):
        with BytesIO() as stream:
            Image.new("RGB", (4, 4), (110, 120, 130)).save(stream, "PNG")
            image = stream.getvalue()
        asset = "short_carpet"
        catalog = {
            asset: {"name": "Blue Carpet", "dimensions": [500, 600],
                    "tags": ["blue"], "categories": ["floor", "carpet"]},
            "bluegum_bark": {"name": "Bluegum Bark", "tags": ["blue"], "categories": ["bark"]},
        }
        maps = {
            key: {"1k": {"png": {"url": f"https://example.com/{key}.png",
                                 "md5": md5(image, usedforsecurity=False).hexdigest()}}}
            for key in ("Diffuse", "Rough", "nor_gl")
        }

        def get(url, **kwargs):
            self.assertEqual(kwargs["headers"], POLYHAVEN_HEADERS)
            if url == f"{POLYHAVEN_API}/assets":
                return Mock(json=lambda: catalog)
            if url == f"{POLYHAVEN_API}/files/{asset}":
                return Mock(json=lambda: maps)
            return Mock(content=image)

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch("src.room_material_library.requests.get", side_effect=get) as http:
                self.assertEqual(query_materials("polyhaven", cache, "blue carpet floor", 3), [asset])
                candidate = load_candidate(f"polyhaven:{asset}", cache, 1.)
                self.assertEqual(candidate["nominal_m"], [.5, .6])
                self.assertEqual(candidate["provider"], "polyhaven")
                self.assertEqual(candidate["normal"].shape, (4, 4, 3))
                self.assertNotIn("ao", candidate)
                fetched = [call.args[0] for call in http.call_args_list]
                self.assertIn("https://example.com/nor_gl.png", fetched)
                load_candidate(asset, cache, 1., library="polyhaven")
                self.assertEqual(len(http.call_args_list), 5)

    def test_unqualified_ids_default_to_ambientcg_with_local_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "wood_floor_1k"
            local.mkdir()
            for map_name in ("diff", "rough", "nor_gl"):
                Image.new("RGB", (4, 4)).save(local / f"wood_floor_{map_name}_1k.png")
            ambient = root / "WoodFloor046_1K-PNG"
            ambient.mkdir()
            for map_name in ("Color", "Roughness", "NormalGL"):
                Image.new("RGB", (4, 4)).save(ambient / f"WoodFloor046_{map_name}.png")
            download = Mock(return_value=(ambient, [1.3, 1.3]))
            with patch.dict(LIBRARIES, {"ambientcg": (Mock(), download, "https://ambientcg.com/a/")}):
                candidate = load_candidate("WoodFloor046", root, 1.)
                local_candidate = load_candidate(local, root, 1., library="polyhaven")
            download.assert_called_once_with("WoodFloor046", root)
            self.assertEqual(candidate["provider"], "ambientcg")
            self.assertEqual(candidate["source"], "https://ambientcg.com/a/WoodFloor046")
            self.assertEqual(local_candidate["provider"], "local")
            self.assertEqual(local_candidate["asset"], "wood_floor")
