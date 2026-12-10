#!/usr/bin/env python3
"""Contract tests for transcript segmentation."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "15_segment.py"
SPEC = importlib.util.spec_from_file_location("segment_transcript", SCRIPT)
SEGMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SEGMENT)


class SegmentTranscriptTests(unittest.TestCase):
    def test_session_spanning_sparse_row_is_not_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "transcript.csv"
            transcript.write_text(
                "Start_Time,End_Time,Text,Confidence\n"
                "10.0,14.0,a valid interview response,0.99\n"
                "0.6,1703.9,we just have a quick postcode for you,0.89\n",
                encoding="utf-8",
            )

            segments = SEGMENT.segment_transcript(transcript)

        self.assertEqual(segments, [(10.0, 14.0, "a valid interview response")])

    def test_long_dense_row_splits_without_copying_text(self):
        words = [f"word{index}" for index in range(30)]
        text = " ".join(words)
        with tempfile.TemporaryDirectory() as tmp:
            transcript = Path(tmp) / "transcript.csv"
            transcript.write_text(
                "Start_Time,End_Time,Text,Confidence\n"
                f"0.0,30.0,{text},0.99\n",
                encoding="utf-8",
            )

            segments = SEGMENT.segment_transcript(transcript)

        self.assertEqual([(start, end) for start, end, _ in segments], [(0.0, 15.0), (15.0, 30.0)])
        self.assertEqual(" ".join(segment_text for _, _, segment_text in segments), text)

    def test_cli_writes_new_output_and_exclusion_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcript = root / "transcript.csv"
            manifest = root / "manifest.jsonl"
            output = root / "segments.jsonl"
            audit = root / "segment_audit.jsonl"
            transcript.write_text(
                "Start_Time,End_Time,Text,Confidence\n"
                "10.0,14.0,a valid interview response,0.99\n"
                "0.6,1703.9,we just have a quick postcode for you,0.89\n",
                encoding="utf-8",
            )
            manifest.write_text(
                json.dumps({"participant_id": "305", "transcript_path": str(transcript)}) + "\n",
                encoding="utf-8",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(output),
                    "--audit-output",
                    str(audit),
                ],
                check=False,
                text=True,
                capture_output=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)

            segments = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            exclusions = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]

        self.assertEqual([row["text"] for row in segments], ["a valid interview response"])
        self.assertEqual(len(exclusions), 1)
        self.assertEqual(exclusions[0]["participant_id"], "305")
        self.assertEqual(exclusions[0]["reason"], "session_spanning_sparse_transcript_row")


if __name__ == "__main__":
    unittest.main()
