import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from src.instance_review import run_direct_review, run_instance_review, validate_review_decisions


class InstanceReviewTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def candidate(self, category, index):
        path = str(self.root / f"{category}_{index}.jpg")
        Image.new("RGB", (8, 8)).save(path)
        return {
            "instance_id": f"{category}:{index}",
            "kind": "furniture",
            "category": category,
            "evidence_sheet": path,
            "evidence_paths": [path],
            "metadata": path,
        }

    def finding(self, candidate, finding, observed_category=None, retained=None):
        return {
            "instance_id": candidate["instance_id"],
            "category": candidate["category"],
            "finding": finding,
            "observed_category": observed_category,
            "retained_instance_id": retained["instance_id"] if retained else None,
            "observation": "Observed mask in the captured image.",
            "reason": "Reviewed the masked item's visible boundaries.",
            "confidence": 0.96,
            "evidence": candidate["evidence_paths"] + (retained["evidence_paths"] if retained else []),
        }

    def test_scene_keeps_desk_with_table_id_and_removes_only_supported_rejections(self):
        desk, wall, duplicate, table = [self.candidate("table", i) for i in range(4)]
        findings = [
            self.finding(desk, "object", "pedestal desk"),
            self.finding(wall, "false_detection"),
            self.finding(duplicate, "duplicate", "pedestal desk", retained=desk),
            self.finding(table, "category_mismatch", "cabinet"),
        ]

        def review(job_dir, prompt, *, tag):
            self.assertIn("table covers desk", prompt)
            job_dir.mkdir(parents=True)
            (job_dir / "decisions.json").write_text(json.dumps({"decisions": findings}))
            return {"completed": True}

        runner = Mock()
        runner.run.side_effect = review
        with patch("src.instance_review.prepare_instance_evidence", side_effect=[desk, wall, duplicate, table]):
            instances, masks, optimal, _, _, _, report = run_instance_review(
                {"table": ["desk mesh", "wall mesh", "duplicate mesh", "cabinet mesh"]},
                {"table": ["desk mask", "wall mask", "duplicate mask", "cabinet mask"]},
                {"table": [138, 9, 27, 42]}, {}, {}, {}, {"colors": []}, self.root, runner,
            )
        self.assertEqual(instances["table"], ["desk mesh", "cabinet mesh"])
        self.assertEqual(masks["table"], ["desk mask", "cabinet mask"])
        self.assertEqual(optimal["table"], [138, 42])
        self.assertEqual(report["removed_instance_ids"], ["table:1", "table:2"])
        self.assertEqual(report["instances"]["table:0"]["observed_category"], "pedestal desk")
        self.assertEqual(report["instances"]["table:0"]["final_id"], "table:0")
        self.assertEqual(report["instances"]["table:3"]["decision"], "uncertain")
        self.assertEqual(report["instances"]["table:3"]["final_id"], "table:1")

    def test_deletion_requires_compatible_finding_and_retained_duplicate_evidence(self):
        desk, duplicate = self.candidate("table", 0), self.candidate("table", 1)
        invalid = self.finding(desk, "false_detection", "desk")
        _, errors = validate_review_decisions({"decisions": [invalid]}, [desk])
        self.assertTrue(any("independent observed object" in error for error in errors))

        uncertain = self.finding(desk, "uncertain")
        removal = self.finding(duplicate, "duplicate", "desk", retained=desk)
        _, errors = validate_review_decisions({"decisions": [uncertain, removal]}, [desk, duplicate])
        self.assertTrue(any("valid accept decision" in error for error in errors))

        accepted = self.finding(desk, "object", "desk")
        removal["evidence"] = duplicate["evidence_paths"]
        _, errors = validate_review_decisions({"decisions": [accepted, removal]}, [desk, duplicate])
        self.assertTrue(any("retained instance's evidence" in error for error in errors))

    def test_direct_fallback_uses_shared_category_rules(self):
        desk = self.candidate("table", 0)
        client = Mock()
        client.complete_json.return_value = self.finding(desk, "object", "desk")
        decisions, errors, _ = run_direct_review([desk], client=client)
        self.assertFalse(errors)
        self.assertIn("table covers desk", client.complete_json.call_args.args[1])
        self.assertEqual(decisions["table:0"]["decision"], "accept")
        self.assertEqual(decisions["table:0"]["category"], "table")
        self.assertEqual(decisions["table:0"]["observed_category"], "desk")
