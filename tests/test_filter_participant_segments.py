#!/usr/bin/env python3
"""Contract tests for transcript speaker filtering."""

import importlib.util
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "27_filter_participant_segments.py"
SPEC = importlib.util.spec_from_file_location("filter_participant", SCRIPT)
FILTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FILTER)


class FakeClassifier:
    def predict_proba(self, rows):
        return [[0.1, 0.9] if row[1] == 0 else [0.9, 0.1] for row in rows]


class SpeakerFilterTests(unittest.TestCase):
    def test_keeps_only_participant_rows_and_records_probabilities(self):
        rows = [
            {"participant_id": "305", "seg_id": "SEG_000", "text": "long answer", "start_s": 0, "end_s": 1},
            {"participant_id": "305", "seg_id": "SEG_001", "text": "question?", "start_s": 1, "end_s": 2},
        ]

        kept, audit = FILTER.filter_segments(rows, FakeClassifier(), threshold=0.5)

        self.assertEqual([row["seg_id"] for row in kept], ["SEG_000"])
        self.assertEqual(kept[0]["speaker"], "participant")
        self.assertAlmostEqual(kept[0]["participant_probability"], 0.9)
        self.assertEqual(audit["source_segment_count"], 2)
        self.assertEqual(audit["participant_segment_count"], 1)


if __name__ == "__main__":
    unittest.main()
