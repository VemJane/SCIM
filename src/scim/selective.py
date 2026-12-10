"""Selective prediction ({+, -, abstention}) parsing and evaluation utilities (Section 3.5)."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import numpy as np


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)

# Canonical decision states in Y = {+, -, \varnothing}
STATE_POSITIVE = "elevated"
STATE_NEGATIVE = "low"
STATE_ABSTAIN = "insufficient_evidence"

SYSTEM_PROMPT = (
    "You are a clinical screening assistant. Based on the participant interview "
    "transcript and behavioural context, assess depression and PTSD risk separately. "
    "Return a JSON object inside <answer>...</answer> with keys 'depression' and 'ptsd', "
    "each containing 'status' ('elevated', 'low', or 'insufficient_evidence') and "
    "'risk_score' in [0, 1]."
)

CORE_QUESTION = (
    "Based on the verbal, vocal prosody, and facial/head movement evidence in this "
    "de-identified clinical interview, assess the screening risk for depression and "
    "PTSD separately. Output 'insufficient_evidence' when behavioural cues are "
    "ambiguous or sparse."
)


def parse_answer(text: str) -> Optional[dict[str, Any]]:
    """Extract structured depression/PTSD JSON block from model output."""
    match = ANSWER_RE.search(text or "")
    body = match.group(1) if match else (text or "")
    json_match = re.search(r"\{.*\}", body, re.DOTALL)
    if not json_match:
        return None
    try:
        ans = json.loads(json_match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(ans, dict) or "depression" not in ans or "ptsd" not in ans:
        return None
    return ans


def status_to_binary(status: Optional[str]) -> Optional[int]:
    """Map selective state in {+, -, abstain} to {1, 0, None}."""
    if not isinstance(status, str):
        return None
    norm = status.strip().lower()
    if norm in (STATE_POSITIVE, "positive", "high", "+"):
        return 1
    if norm in (STATE_NEGATIVE, "negative", "none", "-"):
        return 0
    if norm in (STATE_ABSTAIN, "abstain", "uncertain", "null"):
        return None
    return None


def select_youden_threshold(y_true: list[int], scores: list[float]) -> float:
    """Freeze binary decision threshold on dev via Youden's J statistic (TPR - FPR)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    candidates = np.unique(s)
    best_j = -2.0
    best_thr = 0.5
    pos = np.sum(y == 1)
    neg = np.sum(y == 0)
    for thr in candidates:
        pred = (s >= thr).astype(np.int64)
        tp = np.sum((pred == 1) & (y == 1))
        fp = np.sum((pred == 1) & (y == 0))
        tpr = tp / max(pos, 1)
        fpr = fp / max(neg, 1)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_thr = float(thr)
    return best_thr


def compute_binary_metrics(
    y_true: list[int],
    scores: list[float],
    statuses: Optional[list[Optional[int]]] = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, and thresholded F1/Precision/Recall + selective coverage."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    out: dict[str, Any] = {
        "count": int(len(y)),
        "positive": int(np.sum(y == 1)),
    }

    if len(np.unique(y)) > 1:
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score

            out["auroc"] = float(roc_auc_score(y, s))
            out["auprc"] = float(average_precision_score(y, s))
        except ImportError:
            out["auroc"] = float(_auroc_np(y, s))

    # Thresholded predictions from continuous score
    preds = (s >= threshold).astype(np.int64)
    out.update(_prf_dict(y, preds, prefix="score_"))

    # Selective predictions (only determinate non-abstain cases)
    if statuses is not None:
        det = [(int(yy), int(ss)) for yy, ss in zip(y_true, statuses) if ss is not None]
        out["coverage"] = float(len(det) / max(len(y_true), 1))
        if det:
            yd = np.asarray([a for a, _ in det], dtype=np.int64)
            sd = np.asarray([b for _, b in det], dtype=np.int64)
            out.update(_prf_dict(yd, sd, prefix="status_"))

    return out


def _prf_dict(y: np.ndarray, pred: np.ndarray, prefix: str = "") -> dict[str, float]:
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        f"{prefix}f1": float(f1),
        f"{prefix}precision": float(prec),
        f"{prefix}recall": float(rec),
    }


def _auroc_np(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUROC fallback when scikit-learn is unavailable."""
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))
