#!/usr/bin/env python3
"""Aggregate turn-level acoustic prosody (eGeMAPS) and facial/head kinematics (OpenFace).

Matches SCIM Section 3.2:
  - Acoustic prosody vector x_t^A in R^8: mean & std of 4 eGeMAPS descriptors
    (loudness, F0, jitter, shimmer).
  - Visual kinematic vector x_t^V in R^12: mean & std of 6 OpenFace channels
    (AU4, AU6, AU12, horizontal gaze, head pitch R_x, head yaw R_y).
Also preserves compact text summaries for backward compatibility.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
from pathlib import Path


E_DAIC = os.environ.get("SCIM_EDAIC_DATA", "data/E-DAIC/data")
SEG = "outputs/segments.jsonl"
OUT = "outputs/segments_features.jsonl"

# Full acoustic text-summary descriptors (preserved from prior pipeline)
FEATS = [
    "Loudness_sma3",
    "F0semitoneFrom27.5Hz_sma3nz",
    "jitterLocal_sma3nz",
    "shimmerLocaldB_sma3nz",
    "HNRdBACF_sma3nz",
    "spectralFlux_sma3",
    "mfcc1_sma3",
    "mfcc2_sma3",
    "mfcc3_sma3",
    "mfcc4_sma3",
]

# SCIM 4 prosodic descriptors -> 8D (mean, std)
SCIM_AUDIO_FEATS = [
    "Loudness_sma3",
    "F0semitoneFrom27.5Hz_sma3nz",
    "jitterLocal_sma3nz",
    "shimmerLocaldB_sma3nz",
]

# SCIM 6 facial/head kinematic channels -> 12D (mean, std)
SCIM_VISUAL_FEATS = [
    "AU04_r",
    "AU06_r",
    "AU12_r",
    "gaze_angle_x",
    "pose_Rx",
    "pose_Ry",
]


def load_egemaps(pid, data_root=E_DAIC):
    p = Path(data_root) / f"{pid}_P" / "features" / f"{pid}_OpenSMILE2.3.0_egemaps.csv"
    if not p.exists():
        return None
    rows = []
    with p.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip().split(";")
        for line in handle:
            v = line.rstrip().split(";")
            if len(v) == len(header):
                rows.append(v)
    return build_feature_index(header, rows, cols=FEATS, time_col_idx=1)


def load_openface(pid, data_root=E_DAIC):
    feat_dir = Path(data_root) / f"{pid}_P" / "features"
    candidates = sorted(feat_dir.glob(f"{pid}_*OpenFace*.csv")) if feat_dir.exists() else []
    if not candidates:
        return None
    rows = []
    with candidates[0].open(encoding="utf-8") as handle:
        header = [h.strip() for h in handle.readline().rstrip().split(",")]
        for line in handle:
            v = [x.strip() for x in line.rstrip().split(",")]
            if len(v) == len(header):
                rows.append(v)
    time_idx = header.index("timestamp") if "timestamp" in header else 2
    return build_feature_index(header, rows, cols=SCIM_VISUAL_FEATS, time_col_idx=time_idx)


def build_feature_index(header, frame_rows, cols=FEATS, time_col_idx=1):
    """Index valid feature values by timestamp with prefix sums for fast intervals."""
    idx = {h.strip(): i for i, h in enumerate(header)}
    feature_index = {}
    for col in cols:
        if col not in idx:
            continue
        ci = idx[col]
        samples = []
        for v in frame_rows:
            try:
                t = float(v[time_col_idx])
                x = float(v[ci])
            except (ValueError, IndexError):
                continue
            if x != -201:
                samples.append((t, x))
        samples.sort()
        times = []
        prefix_sum = [0.0]
        prefix_square_sum = [0.0]
        for timestamp, value in samples:
            times.append(timestamp)
            prefix_sum.append(prefix_sum[-1] + value)
            prefix_square_sum.append(prefix_square_sum[-1] + value * value)
        feature_index[col] = (times, prefix_sum, prefix_square_sum)
    return feature_index


def agg_segment(feature_index, s, e):
    out = []
    for col in FEATS:
        series = feature_index.get(col)
        if series is None:
            continue
        times, prefix_sum, prefix_square_sum = series
        left = bisect.bisect_left(times, s)
        right = bisect.bisect_right(times, e)
        count = right - left
        if count:
            total = prefix_sum[right] - prefix_sum[left]
            square_total = prefix_square_sum[right] - prefix_square_sum[left]
            mean = total / count
            variance = max(0.0, square_total / count - mean * mean)
            std = variance ** 0.5
            out.append(f"{col.split('_')[0]}={mean:.3f}(std{std:.2f})")
    return "; ".join(out)


def agg_numeric_vector(feature_index, s, e, cols):
    """Return fixed-width [mean_1, std_1, ..., mean_c, std_c] vector for SCIM."""
    vec = []
    for col in cols:
        series = feature_index.get(col) if feature_index else None
        if series is None:
            vec.extend([0.0, 0.0])
            continue
        times, prefix_sum, prefix_square_sum = series
        left = bisect.bisect_left(times, s)
        right = bisect.bisect_right(times, e)
        count = right - left
        if count:
            total = prefix_sum[right] - prefix_sum[left]
            square_total = prefix_square_sum[right] - prefix_square_sum[left]
            mean = total / count
            variance = max(0.0, square_total / count - mean * mean)
            std = variance ** 0.5
            vec.extend([round(mean, 6), round(std, 6)])
        else:
            vec.extend([0.0, 0.0])
    return vec


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, default=Path(SEG))
    parser.add_argument("--output", type=Path, default=Path(OUT))
    parser.add_argument("--data-root", type=Path, default=Path(E_DAIC))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cached_pid = None
    audio_index = None
    visual_index = None
    n = 0
    with args.output.open("w", encoding="utf-8") as out:
        for line in args.segments.open(encoding="utf-8"):
            seg = json.loads(line)
            pid = seg["participant_id"]
            if pid != cached_pid:
                audio_index = load_egemaps(pid, args.data_root)
                visual_index = load_openface(pid, args.data_root)
                cached_pid = pid
            seg["acoustic"] = (
                agg_segment(audio_index, seg["start_s"], seg["end_s"])
                if audio_index
                else "no_feature"
            )
            seg["audio_vec"] = agg_numeric_vector(audio_index, seg["start_s"], seg["end_s"], SCIM_AUDIO_FEATS)
            seg["visual_vec"] = agg_numeric_vector(visual_index, seg["start_s"], seg["end_s"], SCIM_VISUAL_FEATS)
            out.write(json.dumps(seg, ensure_ascii=False) + "\n")
            n += 1
            if n % 5000 == 0:
                print(f"  {n}")
    print(f"segments+features: {args.output} ({n})")


if __name__ == "__main__":
    main()
