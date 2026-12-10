#!/usr/bin/env python3
"""Separate Participant turns from E-DAIC segment manifests.

Applies the DAIC-WOZ logistic speaker classifier to restrict transcripts and
nonverbal features strictly to participant responses, preventing interviewer
prompt leakage. Uses no E-DAIC clinical labels.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
CLASSIFIER_SCRIPT = SCRIPT_DIR / "09_speaker_sep_classifier.py"
SPEC = importlib.util.spec_from_file_location("speaker_classifier", CLASSIFIER_SCRIPT)
SPEAKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SPEAKER)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--daic-dir", type=Path, default=Path(SPEAKER.DAIC_DIR))
    return parser.parse_args(argv)


def filter_segments(segments, classifier, threshold=0.5):
    """Keep rows classified as Participant and return an auditable summary."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    kept = []
    probabilities = []
    for row in segments:
        features = SPEAKER.featurize(row.get("text", ""))
        probability = float(classifier.predict_proba([features])[0][1])
        probabilities.append(probability)
        if probability >= threshold:
            kept_row = dict(row)
            kept_row["speaker"] = "participant"
            kept_row["participant_probability"] = round(probability, 6)
            kept.append(kept_row)
    audit = {
        "participant_id": str(segments[0]["participant_id"]) if segments else None,
        "policy_version": "daic_woz_logistic_speaker_filter_v1",
        "threshold": threshold,
        "source_segment_count": len(segments),
        "participant_segment_count": len(kept),
        "participant_ratio": round(len(kept) / len(segments), 6) if segments else 0.0,
        "min_probability": round(min(probabilities), 6) if probabilities else None,
        "max_probability": round(max(probabilities), 6) if probabilities else None,
    }
    return kept, audit


def read_grouped(path):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            grouped[str(row["participant_id"])].append(row)
    return grouped


def main(argv=None):
    args = parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    X, y = SPEAKER.load_daic_woz(str(args.daic_dir))
    if len(X) < 100:
        raise ValueError(f"speaker training set is too small: {len(X)}")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    classifier = LogisticRegression(max_iter=1000, C=1.0)
    cv_scores = cross_val_score(classifier, X, y, cv=5)
    classifier.fit(X, y)
    grouped = read_grouped(args.segments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    audits = []
    total = kept_total = 0
    with args.output.open("w", encoding="utf-8") as output:
        for pid in sorted(grouped):
            kept, audit = filter_segments(grouped[pid], classifier, args.threshold)
            audit["classifier_cv_accuracy_mean"] = round(float(cv_scores.mean()), 6)
            audit["classifier_cv_accuracy_std"] = round(float(cv_scores.std()), 6)
            audits.append(audit)
            total += len(grouped[pid])
            kept_total += len(kept)
            for row in kept:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    with args.audit_output.open("w", encoding="utf-8") as audit_output:
        for audit in audits:
            audit_output.write(json.dumps(audit, ensure_ascii=False) + "\n")
    print(
        f"participant segments: {args.output} ({kept_total}/{total}; "
        f"ratio={kept_total / max(total, 1):.3f}; cv={cv_scores.mean():.3f}±{cv_scores.std():.3f})"
    )
    print(f"speaker audit: {args.audit_output}")


if __name__ == "__main__":
    main()
