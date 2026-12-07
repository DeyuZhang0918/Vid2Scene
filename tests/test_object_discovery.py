import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent_backend import SCHEMAS
from src.object_discovery import discover_categories


class ObjectDiscoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "output"

    def test_video_is_staged_and_invalid_json_is_retried(self):
        source = self.root / "my original video.MP4"
        source.write_bytes(b"source video bytes")
        workspaces = []

        def run(workspace, prompt, *, tag, schema, output_dir):
            workspaces.append(workspace)
            self.assertIn("./clip.mp4", prompt)
            self.assertEqual((workspace / "clip.mp4").read_bytes(), source.read_bytes())
            self.assertEqual(schema, SCHEMAS["discovery"])
            self.assertEqual(tag, "discovery")
            self.assertTrue(output_dir.is_relative_to(self.output / "agent_calls"))
            output_dir.mkdir()
            final = output_dir / "final.txt"
            categories = [1] if len(workspaces) == 1 else [" TV stand ", "tv  stand", "window frame", "poster"]
            final.write_text(json.dumps({"new_categories": categories}))
            return {"completed": True, "final_message_path": str(final)}

        with patch("src.object_discovery.CodexRunner") as codex:
            codex.return_value.configure_mock(backend="codex", model="gpt-6.2-sol", **{"run.side_effect": run})
            self.assertEqual(discover_categories(source, self.output, codex_bin="custom-codex"), ["tv stand", "poster"])
            codex.assert_called_once_with("custom-codex")

        report = json.loads((self.output / "discovered_categories.json").read_text())
        self.assertEqual(report["input_kind"], "video")
        self.assertEqual(report["categories"], ["tv stand", "poster"])
        self.assertTrue((self.output / report["logs"] / "attempt1/final.txt").is_file())
        self.assertEqual(len(workspaces), 2)
        self.assertTrue(all(not workspace.exists() for workspace in workspaces))

    def test_frame_directory_supplies_all_supported_source_images(self):
        source = self.root / "input frames"
        source.mkdir()
        for filename in ("0.jpg", "23.jpeg", "80.png", "notes.txt"):
            (source / filename).write_bytes(filename.encode())

        def run(workspace, prompt, *, tag, schema, output_dir):
            self.assertIn("./frames, containing 3 source images", prompt)
            self.assertEqual(
                {path.name: path.read_bytes() for path in (workspace / "frames").iterdir()},
                {name: name.encode() for name in ("0.jpg", "23.jpeg", "80.png")},
            )
            output_dir.mkdir()
            final = output_dir / "final.txt"
            final.write_text('{"new_categories": ["chair"]}')
            return {"completed": True, "final_message_path": str(final)}

        with patch("src.object_discovery.CodexRunner") as codex:
            codex.return_value.configure_mock(backend="codex", model="gpt-6.2-sol", **{"run.side_effect": run})
            self.assertEqual(discover_categories(source, self.output), ["chair"])
            codex.return_value.run.assert_called_once()

        report = json.loads((self.output / "discovered_categories.json").read_text())
        self.assertEqual(report["input_kind"], "frame_directory")
