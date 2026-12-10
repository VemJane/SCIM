#!/usr/bin/env python3
"""Build participant-level E-DAIC manifest for SCIM.

Enumerates all E-DAIC participants, validates audio/transcript/features/labels,
and writes a participant-level JSONL manifest (train/dev/test, dual labels, paths).
Pure stdlib.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import wave
from collections import Counter
from pathlib import Path


DEFAULT_DATA_ROOT = os.environ.get("SCIM_EDAIC_ROOT", "data/E-DAIC")
DEFAULT_OUT = "outputs/manifest.jsonl"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--labels", type=Path, default=None, help="Path to detailed_lables.csv")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUT))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    labels_path = args.labels or (args.data_root / "labels" / "detailed_lables.csv")
    data_dir = args.data_root / "data"

    with labels_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"labeled participants: {len(rows)}")

    manifest = []
    missing = Counter()

    for r in rows:
        pid = r["Participant"].strip()
        dep = int(r.get("Depression_label", "0"))
        ptsd = int(r.get("PTSD_label", "0"))
        split = r.get("split", "unknown").strip()
        gender = r.get("gender", "").strip()
        age = r.get("age", "").strip()

        pdir = data_dir / f"{pid}_P"
        audio = pdir / f"{pid}_AUDIO.wav"
        transcript = pdir / f"{pid}_Transcript.csv"
        egemaps = sorted(glob.glob(str(pdir / "features" / f"{pid}_*egemaps*")))
        openface = sorted(glob.glob(str(pdir / "features" / f"{pid}_*OpenFace*")))

        has_audio = audio.exists()
        has_transcript = transcript.exists()
        has_features = len(egemaps) > 0

        if not has_audio:
            missing["audio"] += 1
        if not has_transcript:
            missing["transcript"] += 1
        if not has_features:
            missing["features"] += 1

        rate = dur = None
        if has_audio:
            try:
                with wave.open(str(audio)) as w:
                    rate = w.getframerate()
                    dur = round(w.getnframes() / w.getframerate())
            except Exception:
                missing["wave_read"] += 1

        manifest.append(
            {
                "participant_id": pid,
                "split": split,
                "gender": gender,
                "age": age,
                "depression_label": dep,
                "ptsd_label": ptsd,
                "audio_path": str(audio) if has_audio else None,
                "audio_rate": rate,
                "audio_dur_s": dur,
                "transcript_path": str(transcript) if has_transcript else None,
                "features_path": egemaps[0] if has_features else None,
                "visual_features_path": openface[0] if openface else None,
                "complete": has_audio and has_transcript and has_features,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item) + "\n")

    complete = sum(1 for m in manifest if m["complete"])
    print(f"manifest written: {args.output} ({len(manifest)} rows, {complete} complete)")
    print("missing:", dict(missing))

    for sp in ("train", "dev", "test"):
        sp_rows = [m for m in manifest if m["split"] == sp]
        dep_p = sum(1 for m in sp_rows if m["depression_label"] == 1)
        ptsd_p = sum(1 for m in sp_rows if m["ptsd_label"] == 1)
        both = sum(1 for m in sp_rows if m["depression_label"] == 1 and m["ptsd_label"] == 1)
        print(f"{sp}: n={len(sp_rows)} dep+={dep_p} ptsd+={ptsd_p} both+={both}")


if __name__ == "__main__":
    main()
