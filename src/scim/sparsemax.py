"""Euclidean simplex projection (sparsemax) for differential routing (Eq. 5).

Provides both a pure-NumPy implementation (for lightweight verification and
CPU probing) and a PyTorch implementation (for differentiable training).
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional when running CPU-only tests without torch
    torch = None


def sparsemax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Project `logits` onto the probability simplex along `axis` (Martins & Astudillo, 2016)."""
    z = np.asarray(logits, dtype=np.float64)
    z = np.moveaxis(z, axis, -1)
    z_shifted = z - np.max(z, axis=-1, keepdims=True)
    z_sorted = np.sort(z_shifted, axis=-1)[..., ::-1]
    k = np.arange(1, z.shape[-1] + 1, dtype=np.float64)
    cumsum = np.cumsum(z_sorted, axis=-1)
    support = 1.0 + k * z_sorted > cumsum
    k_z = np.sum(support, axis=-1, keepdims=True)
    # Gather cumulative sum at the support boundary k_z - 1
    idx = np.clip(k_z - 1, 0, z.shape[-1] - 1)
    cumsum_k = np.take_along_axis(cumsum, idx, axis=-1)
    tau = (cumsum_k - 1.0) / np.maximum(k_z, 1.0)
    probs = np.maximum(z_shifted - tau, 0.0)
    return np.moveaxis(probs, -1, axis)


def sparsemax_torch(logits: "torch.Tensor", dim: int = -1) -> "torch.Tensor":
    """Differentiable Euclidean projection onto the probability simplex in PyTorch."""
    if torch is None:  # pragma: no cover
        raise ImportError("PyTorch is required for sparsemax_torch")

    orig_dtype = logits.dtype
    z = logits.float()
    if dim < 0:
        dim = z.dim() + dim
    z = z.transpose(dim, -1)
    z_shifted = z - z.max(dim=-1, keepdim=True).values
    z_sorted, _ = torch.sort(z_shifted, dim=-1, descending=True)
    k = torch.arange(1, z.size(-1) + 1, device=z.device, dtype=z.dtype)
    cumsum = torch.cumsum(z_sorted, dim=-1)
    support = (1.0 + k * z_sorted) > cumsum
    k_z = support.sum(dim=-1, keepdim=True).clamp(min=1)
    cumsum_k = cumsum.gather(dim=-1, index=(k_z - 1).long())
    tau = (cumsum_k - 1.0) / k_z.to(z.dtype)
    probs = torch.clamp(z_shifted - tau, min=0.0)
    probs = probs.transpose(dim, -1)
    return probs.to(orig_dtype)
