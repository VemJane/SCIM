#!/usr/bin/env python3
"""Unit tests for SCIM mathematical invariants, config, and selective evaluation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scim.config import SCIMConfig
from scim.selective import (
    compute_binary_metrics,
    parse_answer,
    select_youden_threshold,
    status_to_binary,
)
from scim.sparsemax import sparsemax_np

try:
    import torch
    from scim.model import SCIMModule
    from scim.wrapper import apply_visual_perturbation

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class SCIMCoreMathTests(unittest.TestCase):
    def test_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            cfg = SCIMConfig(d_model=128, num_prior_tokens=16, routing_mode="diff_sparsemax")
            cfg.save_json(p)
            loaded = SCIMConfig.from_json(p)
        self.assertEqual(cfg, loaded)

    def test_proposition_2_null_slot_truncation(self):
        """Proposition 2: All data weights vanish iff max_i g_i <= kappa - tau."""
        kappa, tau = 1.5, 0.5
        # Below threshold: max(g) = 0.9 <= kappa - tau = 1.0 -> exact zero data weights
        g_below = np.array([0.0, 0.3, 0.9])
        probs_below = sparsemax_np(np.append(g_below, kappa) / tau)
        self.assertTrue(np.allclose(probs_below[:-1], 0.0, atol=1e-12))
        self.assertAlmostEqual(float(probs_below[-1]), 1.0, places=12)

        # Above threshold: max(g) = 1.2 > kappa - tau = 1.0 -> positive active weight
        g_above = np.array([0.0, 0.3, 1.2])
        probs_above = sparsemax_np(np.append(g_above, kappa) / tau)
        self.assertGreater(float(probs_above[2]), 0.0)
        self.assertAlmostEqual(float(probs_above.sum()), 1.0, places=12)
        self.assertEqual(float(probs_above[0]), 0.0)

    def test_selective_parsing_and_metrics(self):
        raw = (
            "<answer>{\"depression\": {\"status\": \"elevated\", \"risk_score\": 0.82}, "
            "\"ptsd\": {\"status\": \"insufficient_evidence\", \"risk_score\": 0.45}}</answer>"
        )
        ans = parse_answer(raw)
        self.assertIsNotNone(ans)
        self.assertEqual(status_to_binary(ans["depression"]["status"]), 1)
        self.assertIsNone(status_to_binary(ans["ptsd"]["status"]))

        y = [1, 1, 0, 0]
        scores = [0.9, 0.7, 0.3, 0.1]
        statuses = [1, None, 0, 0]
        thr = select_youden_threshold(y, scores)
        metrics = compute_binary_metrics(y, scores, statuses=statuses, threshold=thr)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["coverage"], 0.75)
        self.assertAlmostEqual(metrics["status_f1"], 1.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class SCIMTorchModuleTests(unittest.TestCase):
    def test_forward_and_ccal_quadratic_shift(self):
        cfg = SCIMConfig(d_model=16, qwen_hidden=32, num_prior_tokens=4)
        mod = SCIMModule(cfg).eval()
        h_t = torch.randn(1, 5, 16)
        h_a = torch.randn(1, 5, 16)
        h_v = torch.randn(1, 5, 16)

        out = mod(h_t, h_a, h_v)
        self.assertEqual(tuple(out["e_dep"].shape), (1, 4, 32))
        self.assertEqual(tuple(out["e_ptsd"].shape), (1, 4, 32))
        self.assertEqual(tuple(out["a_dep"].shape), (1, 15))

        # Test-time visual perturbation checks
        vis = torch.arange(5 * 12, dtype=torch.float32).view(1, 5, 12)
        shifted = apply_visual_perturbation(vis, mode="shift", shift_steps=1)
        removed = apply_visual_perturbation(vis, mode="remove")
        self.assertTrue(torch.allclose(shifted[:, 1:, :], vis[:, :-1, :]))
        self.assertTrue(torch.allclose(removed, torch.zeros_like(vis)))


if __name__ == "__main__":
    unittest.main()
