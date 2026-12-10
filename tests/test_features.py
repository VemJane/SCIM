#!/usr/bin/env python3
"""Contract tests for per-segment acoustic & visual feature aggregation."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "16_features.py"
SPEC = importlib.util.spec_from_file_location("build_features", SCRIPT)
FEATURES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FEATURES)


class FeatureBuilderTests(unittest.TestCase):
    def test_indexed_aggregation_preserves_inclusive_mean_and_std(self):
        header = ["frame", "time", "Loudness_sma3", "F0semitoneFrom27.5Hz_sma3nz"]
        rows = [
            ["0", "0.0", "1.0", "10.0"],
            ["1", "1.0", "2.0", "-201"],
            ["2", "2.0", "3.0", "14.0"],
            ["3", "3.0", "100.0", "100.0"],
        ]

        feature_index = FEATURES.build_feature_index(header, rows)
        result = FEATURES.agg_segment(feature_index, 0.0, 2.0)

        self.assertEqual(
            result,
            "Loudness=2.000(std0.82); F0semitoneFrom27.5Hz=12.000(std2.00)",
        )

    def test_numeric_vectors_match_scim_dimensions(self):
        header = ["frame", "time", "Loudness_sma3", "F0semitoneFrom27.5Hz_sma3nz"]
        rows = [["0", "1.0", "2.0", "12.0"], ["1", "2.0", "4.0", "16.0"]]
        idx = FEATURES.build_feature_index(header, rows)
        avec = FEATURES.agg_numeric_vector(idx, 0.0, 3.0, FEATURES.SCIM_AUDIO_FEATS)
        vvec = FEATURES.agg_numeric_vector(None, 0.0, 3.0, FEATURES.SCIM_VISUAL_FEATS)

        self.assertEqual(len(avec), 8)
        self.assertEqual(len(vvec), 12)
        self.assertAlmostEqual(avec[0], 3.0)
        self.assertAlmostEqual(avec[1], 1.0)

    def test_cli_writes_to_explicit_output_without_feature_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            segments = root / "segments.jsonl"
            output = root / "segments_features.jsonl"
            data_root = root / "empty_data"
            data_root.mkdir()
            segments.write_text(
                json.dumps(
                    {
                        "participant_id": "305",
                        "seg_id": "SEG_000",
                        "start_s": 10.0,
                        "end_s": 14.0,
                        "text": "a valid interview response",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--segments",
                    str(segments),
                    "--output",
                    str(output),
                    "--data-root",
                    str(data_root),
                ],
                check=False,
                text=True,
                capture_output=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["acoustic"], "no_feature")
        self.assertEqual(len(rows[0]["audio_vec"]), 8)
        self.assertEqual(len(rows[0]["visual_vec"]), 12)


if __name__ == "__main__":
    unittest.main()
