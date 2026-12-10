#!/usr/bin/env python3
"""Segment interview transcripts into aligned participant turns with stable SEG_IDs.

- Uses aligned transcript timestamps to define interview turns.
- Segments >15s are split evenly without duplicating text; adjacent short turns (<2s gap) merge.
- Filters pathological session-spanning sparse transcript rows and logs them to an audit file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


OUT = "outputs/segments.jsonl"
MANIFEST = "outputs/manifest.jsonl"
MAX_SPARSE_ROW_SECONDS = 60.0
MIN_WORDS_PER_SECOND = 0.5


def is_pathological_transcript_row(start_s: float, end_s: float, text: str) -> bool:
    """Identify session-spanning transcript artifacts with implausibly sparse text."""
    duration_s = end_s - start_s
    if duration_s <= MAX_SPARSE_ROW_SECONDS:
        return False
    word_count = len(text.split())
    return word_count / duration_s < MIN_WORDS_PER_SECOND


def split_text_evenly(text: str, chunk_count: int) -> list[str]:
    """Partition transcript words across time chunks without duplicating content."""
    words = text.split()
    base_size, remainder = divmod(len(words), chunk_count)
    chunks = []
    offset = 0
    for index in range(chunk_count):
        size = base_size + (1 if index < remainder else 0)
        chunks.append(" ".join(words[offset : offset + size]))
        offset += size
    return chunks


def segment_transcript(tpath, excluded_rows=None):
    """Split transcript into segments: >15s split, short adjacent turns merged."""
    rows = []
    with open(tpath, encoding="utf-8") as f:
        for line_number, r in enumerate(csv.DictReader(f), start=2):
            try:
                start_s = float(r["Start_Time"])
                end_s = float(r["End_Time"])
                text = (r.get("Text") or "").strip()
            except (ValueError, KeyError):
                continue
            if is_pathological_transcript_row(start_s, end_s, text):
                if excluded_rows is not None:
                    duration_s = end_s - start_s
                    excluded_rows.append(
                        {
                            "source": str(tpath),
                            "line_number": line_number,
                            "start_s": start_s,
                            "end_s": end_s,
                            "duration_s": round(duration_s, 6),
                            "word_count": len(text.split()),
                            "words_per_second": round(len(text.split()) / duration_s, 6),
                            "text": text,
                            "reason": "session_spanning_sparse_transcript_row",
                        }
                    )
                continue
            rows.append((start_s, end_s, text))
    if not rows:
        return []

    merged = []
    cur = list(rows[0])
    for nxt in rows[1:]:
        if nxt[0] - cur[1] < 2.0 and cur[1] - cur[0] < 15.0 and nxt[1] - nxt[0] < 15.0:
            cur = [cur[0], nxt[1], cur[2] + " " + nxt[2]]
        else:
            merged.append(tuple(cur))
            cur = list(nxt)
    merged.append(tuple(cur))

    final = []
    for s, e, t in merged:
        if e - s <= 15.0:
            final.append((s, e, t))
        else:
            n = math.ceil((e - s) / 15.0)
            text_chunks = split_text_evenly(t, n)
            for i in range(n):
                a = s + i * 15
                b = min(e, a + 15)
                final.append((a, b, text_chunks[i]))
    return final


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(MANIFEST))
    parser.add_argument("--output", type=Path, default=Path(OUT))
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_total = 0
    exclusions = []
    with args.output.open("w", encoding="utf-8") as out:
        for line in args.manifest.open(encoding="utf-8"):
            m = json.loads(line)
            pid = m["participant_id"]
            tpath = m["transcript_path"]
            if not tpath:
                continue
            participant_exclusions = []
            segs = segment_transcript(tpath, participant_exclusions)
            for exclusion in participant_exclusions:
                exclusions.append({"participant_id": str(pid), **exclusion})
            for i, (s, e, t) in enumerate(segs):
                out.write(
                    json.dumps(
                        {
                            "participant_id": pid,
                            "seg_id": f"SEG_{i:03d}",
                            "start_s": round(s, 1),
                            "end_s": round(e, 1),
                            "text": t,
                        }
                    )
                    + "\n"
                )
                n_total += 1
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("w", encoding="utf-8") as audit:
            for exclusion in exclusions:
                audit.write(json.dumps(exclusion, ensure_ascii=False) + "\n")
    print(f"segments written: {args.output} ({n_total} total; excluded={len(exclusions)})")


if __name__ == "__main__":
    main()
