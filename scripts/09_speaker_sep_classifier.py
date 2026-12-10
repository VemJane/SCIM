#!/usr/bin/env python3
"""Train a speaker classifier on DAIC-WOZ (has speaker labels) to isolate Participant turns.

DAIC-WOZ transcripts provide speaker labels (Ellie/Participant), whereas E-DAIC omits them.
A lightweight logistic regression classifier on surface utterance features separates
participant responses from interviewer prompts without external APIs or clinical labels.
"""

from __future__ import annotations

import csv
import glob
import io
import os
import re
import zipfile


DAIC_DIR = os.environ.get("SCIM_DAIC_ROOT", "data/DAIC-WOZ")

GREETINGS = re.compile(r"\b(hi|hello|thanks for coming|nice to meet|welcome)\b", re.I)
FILLERS = re.compile(r"\b(um|uh|hmm|like|you know|i mean)\b", re.I)
FIRST_PERSON = re.compile(r"\b(i|me|my|mine|i'm|i've|i'd|i'll|we|our)\b", re.I)
SECOND_PERSON = re.compile(r"\b(you|your|you're|you've|you'd|you'll)\b", re.I)
EMOTION = re.compile(
    r"\b(happy|sad|angry|afraid|scared|nervous|worried|depress|anxious|tired|"
    r"excited|frustrated|upset|lonely|love|hate|enjoy|like|dislike)\b",
    re.I,
)


def featurize(text: str) -> list[float]:
    text = (text or "").strip().lower()
    words = re.findall(r"\b[a-z']+\b", text)
    n = len(words)
    return [
        n,
        1 if text.endswith("?") else 0,
        1 if n <= 3 else 0,
        1 if n <= 8 else 0,
        1 if GREETINGS.search(text) else 0,
        1 if FILLERS.search(text) else 0,
        len(FIRST_PERSON.findall(text)) / max(1, n),
        len(SECOND_PERSON.findall(text)) / max(1, n),
        1 if EMOTION.search(text) else 0,
    ]


def load_daic_woz(daic_dir: str = DAIC_DIR):
    X, y = [], []
    zip_files = sorted(glob.glob(os.path.join(str(daic_dir), "*_P.zip")))
    print(f"DAIC-WOZ zips: {len(zip_files)}")
    for zf in zip_files:
        try:
            with zipfile.ZipFile(zf) as z:
                names = [n for n in z.namelist() if n.endswith("_TRANSCRIPT.csv")]
                if not names:
                    continue
                with z.open(names[0]) as f:
                    reader = csv.reader(
                        io.TextIOWrapper(f, encoding="utf-8", errors="ignore"),
                        delimiter="\t",
                    )
                    next(reader, None)
                    for row in reader:
                        if len(row) < 4:
                            continue
                        sp, val = row[2].strip(), row[3].strip()
                        if sp not in ("Ellie", "Participant") or not val:
                            continue
                        X.append(featurize(val))
                        y.append(1 if sp == "Participant" else 0)
        except Exception as e:
            print(f"  skip {zf}: {e}")
    return X, y
