#!/usr/bin/env python3
"""Contract tests for label-blind salient turn selection."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "24_select_evidence.py"
SPEC = importlib.util.spec_from_file_location("select_evidence", SCRIPT)
SELECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SELECTOR)


def segment(index, text):
    return {
        "participant_id": "305",
        "seg_id": f"SEG_{index:03d}",
        "start_s": float(index * 10),
        "end_s": float(index * 10 + 5),
        "text": text,
        "acoustic": "E=0.1/0.01; P=10/1; H=2/0.2",
    }


class EvidenceSelectionTests(unittest.TestCase):
    def test_selection_is_label_blind_deterministic_and_bounded(self):
        segments = [
            segment(0, "neutral greeting"),
            segment(1, "I have nightmares and flashbacks after the trauma"),
            segment(2, "I feel hopeless and cannot enjoy anything"),
            segment(3, "neutral work history"),
            segment(4, "I am tired and have trouble concentrating"),
            segment(5, "neutral closing"),
        ]

        selected_a, audit_a = SELECTOR.select_segments(segments, max_segments=4, coverage_bins=4)
        selected_b, audit_b = SELECTOR.select_segments(segments, max_segments=4, coverage_bins=4)

        self.assertEqual([row["seg_id"] for row in selected_a], [row["seg_id"] for row in selected_b])
        self.assertEqual(audit_a, audit_b)
        self.assertLessEqual(len(selected_a), 4)
        self.assertTrue({"SEG_001", "SEG_002", "SEG_004"}.issubset({row["seg_id"] for row in selected_a}))
        self.assertNotIn("official_labels", audit_a)

    def test_short_participant_keeps_all_segments(self):
        segments = [segment(0, "one"), segment(1, "two")]

        selected, audit = SELECTOR.select_segments(segments, max_segments=4)

        self.assertEqual(len(selected), 2)
        self.assertEqual(audit["selected_segment_count"], 2)
        self.assertFalse(audit["truncated"])

    def test_cli_writes_selected_segments_and_label_free_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "segments.jsonl"
            output = root / "selected.jsonl"
            audit = root / "audit.jsonl"
            rows = [segment(index, "I feel hopeless" if index == 2 else "neutral") for index in range(6)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--segments",
                    str(source),
                    "--output",
                    str(output),
                    "--audit-output",
                    str(audit),
                    "--max-segments",
                    "3",
                ],
                check=False,
                text=True,
                capture_output=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            selected_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            audit_rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(selected_rows), 3)
        self.assertEqual(len(audit_rows), 1)
        self.assertEqual(audit_rows[0]["selected_segment_count"], 3)
        self.assertNotIn("official_labels", audit_rows[0])


if __name__ == "__main__":
    unittest.main()
