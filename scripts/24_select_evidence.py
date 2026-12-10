#!/usr/bin/env python3
"""Select a bounded, label-blind salient turn pack for each interview (Section 3.5).

Stage 1 of SCIM's two-stage weak grounding: selects candidate salient turns from
interview transcripts using fixed symptom-query relevance and deterministic temporal
coverage, without reading clinical labels.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


POLICY_VERSION = "scim_label_blind_salient_turns_v1"
DEFAULT_MAX_SEGMENTS = 48
DEFAULT_COVERAGE_BINS = 12

QUERY_GROUPS = {
    "depression_screening": (
        "depress", "hopeless", "sad", "down", "worthless", "guilt", "suicid",
        "die", "death", "interest", "enjoy", "pleasure", "sleep", "tired",
        "energy", "appetite", "eating", "weight", "concentrat", "focus",
        "restless", "slowed", "withdraw", "lonely",
    ),
    "ptsd_screening": (
        "trauma", "traumatic", "nightmare", "flashback", "intrus", "memory",
        "memories", "avoid", "numb", "detached", "hypervigil", "alert",
        "startle", "irritable", "irritab", "anger", "angry", "fear",
    ),
    "counterevidence_context": (
        "happy", "hopeful", "enjoy", "friend", "family", "support", "exercise",
        "work", "hobby",
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--max-segments", type=int, default=DEFAULT_MAX_SEGMENTS)
    parser.add_argument("--coverage-bins", type=int, default=DEFAULT_COVERAGE_BINS)
    return parser.parse_args(argv)


def normalize_text(value):
    return " ".join(str(value or "").split())


def query_hits(text):
    """Return fixed-query matches for one segment without using labels."""
    normalized = normalize_text(text).lower()
    return {
        group: sorted({term for term in terms if term in normalized})
        for group, terms in QUERY_GROUPS.items()
        if any(term in normalized for term in terms)
    }


def score_segment(segment):
    """Score label-blind relevance and return an auditable score record."""
    text = normalize_text(segment.get("text"))
    hits = query_hits(text)
    query_score = sum(4.0 if group != "counterevidence_context" else 2.0 for group in hits)
    word_count = len(text.split())
    substantive_score = min(word_count, 40) / 40.0
    score = query_score + substantive_score
    return {
        "score": round(score, 6),
        "word_count": word_count,
        "query_hits": hits,
    }


def _rank_key(segment, scored, center=None):
    distance = abs(((segment["start_s"] + segment["end_s"]) / 2.0) - center) if center is not None else 0.0
    return (
        -scored[segment["seg_id"]]["score"],
        -scored[segment["seg_id"]]["word_count"],
        distance,
        segment["start_s"],
        segment["seg_id"],
    )


def select_segments(
    participant_segments,
    max_segments=DEFAULT_MAX_SEGMENTS,
    coverage_bins=DEFAULT_COVERAGE_BINS,
):
    """Select at most `max_segments` in deterministic chronological order."""
    if max_segments <= 0:
        raise ValueError("max_segments must be positive")
    if coverage_bins <= 0:
        raise ValueError("coverage_bins must be positive")
    segments = sorted(
        participant_segments,
        key=lambda row: (float(row["start_s"]), float(row["end_s"]), str(row["seg_id"])),
    )
    seen = set()
    for segment in segments:
        seg_id = str(segment["seg_id"])
        if seg_id in seen:
            raise ValueError(f"duplicate segment id: {seg_id}")
        seen.add(seg_id)
    scored = {str(segment["seg_id"]): score_segment(segment) for segment in segments}
    selected_ids = set()
    reasons = defaultdict(list)

    def add(segment, reason):
        seg_id = str(segment["seg_id"])
        if len(selected_ids) >= max_segments or seg_id in selected_ids:
            return False
        selected_ids.add(seg_id)
        reasons[seg_id].append(reason)
        return True

    if len(segments) <= max_segments:
        for segment in segments:
            add(segment, "all_segments")
    elif segments:
        start = float(segments[0]["start_s"])
        end = max(float(segment["end_s"]) for segment in segments)
        span = max(end - start, 1e-9)

        for bin_index in range(coverage_bins):
            center = start + (bin_index + 0.5) * span / coverage_bins
            candidates = [
                segment
                for segment in segments
                if str(segment["seg_id"]) not in selected_ids
            ]
            if not candidates:
                break
            candidate = min(
                candidates,
                key=lambda segment: _rank_key(segment, scored, center=center),
            )
            add(candidate, f"temporal_bin_{bin_index:02d}")

        for segment in sorted(segments, key=lambda row: _rank_key(row, scored)):
            if scored[str(segment["seg_id"])]["score"] <= 0:
                break
            if not add(segment, "query_relevance"):
                if len(selected_ids) >= max_segments:
                    break

        for segment in sorted(
            segments,
            key=lambda row: (
                -scored[str(row["seg_id"])]["word_count"],
                float(row["start_s"]),
                str(row["seg_id"]),
            ),
        ):
            if not add(segment, "substantive_fill") and len(selected_ids) >= max_segments:
                break

    selected = [segment for segment in segments if str(segment["seg_id"]) in selected_ids]
    selected_id_list = [str(segment["seg_id"]) for segment in selected]
    audit = {
        "participant_id": str(segments[0].get("participant_id")) if segments else None,
        "policy_version": POLICY_VERSION,
        "source_segment_count": len(segments),
        "selected_segment_count": len(selected),
        "max_segments": max_segments,
        "coverage_bins": coverage_bins,
        "selected_segment_ids": selected_id_list,
        "selection_reasons": {seg_id: reasons[seg_id] for seg_id in selected_id_list},
        "query_hits": {seg_id: scored[seg_id]["query_hits"] for seg_id in selected_id_list},
        "truncated": len(selected) < len(segments),
    }
    return selected, audit


def read_segments(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            if not row.get("participant_id") or not row.get("seg_id"):
                raise ValueError(f"{path}:{line_number}: missing participant_id or seg_id")
            grouped[str(row["participant_id"])].append(row)
    return grouped


def main(argv=None):
    args = parse_args(argv)
    grouped = read_segments(args.segments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    audits = []
    with args.output.open("w", encoding="utf-8") as output:
        for pid in sorted(grouped):
            selected, audit = select_segments(
                grouped[pid],
                max_segments=args.max_segments,
                coverage_bins=args.coverage_bins,
            )
            audits.append(audit)
            for row in selected:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += 1
    with args.audit_output.open("w", encoding="utf-8") as audit_output:
        for row in audits:
            audit_output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"selected segments: {args.output} ({total} rows; participants={len(audits)}; "
        f"max_segments={args.max_segments})"
    )
    print(f"selection audit: {args.audit_output}")


if __name__ == "__main__":
    main()
