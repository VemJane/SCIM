"""Core SCIM neural module (Sections 3.2–3.5).

Implements:
  1. Turn-level unimodal encoders f_T, f_A, f_V.
  2. Bilinear co-speech kinematic modulation (Eq. 2).
  3. Differential sparsemax routing with learnable null threshold kappa & tau (Eqs. 3–6),
     plus ablation modes (uniform, shared, indep_softmax, indep_sparsemax).
  4. Counterfactual Consistency Alignment (CCAL) soft-mask intervention & specificity
     cone loss (Eqs. 7–12).
  5. Continuous behavioural prior embedding projection E_d (Eq. 13).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SCIMConfig
from .sparsemax import sparsemax_torch


class _TurnMLP(nn.Module):
    """Two-layer MLP with LayerNorm and GELU for turn-level A/V encoding."""

    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SCIMModule(nn.Module):
    """Spoken-Context Interpretation of Movements (SCIM) routing & alignment module.

    Unit axis order across the 3T multimodal bank: [text (0:T) | audio (T:2T) | visual (2T:3T)].
    """

    def __init__(self, config: SCIMConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        # Unimodal turn encoders
        self.text_proj = nn.Sequential(
            nn.Linear(config.qwen_hidden, d),
            nn.LayerNorm(d),
        )
        self.audio_enc = _TurnMLP(config.audio_dim, d, dropout=config.dropout)
        self.visual_enc = _TurnMLP(config.visual_dim, d, dropout=config.dropout)

        # Bilinear co-speech kinematic modulation (Eq. 2):
        #   h_tilde_t^V = h_t^V + phi_V((U_V h_t^V) * (U_T h_t^T))
        self.u_visual = nn.Linear(d, d, bias=False)
        self.u_text = nn.Linear(d, d, bias=False)
        self.phi_visual = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, d),
        )
        self.mod_norm = nn.LayerNorm(d)

        # Modality projections W_m before routing & pooling
        self.w_text = nn.Linear(d, d, bias=False)
        self.w_audio = nn.Linear(d, d, bias=False)
        self.w_visual = nn.Linear(d, d, bias=False)

        # Condition-specific query prototypes q_dep, q_ptsd (Eq. 3)
        self.q_dep = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.q_ptsd = nn.Parameter(torch.randn(d) / math.sqrt(d))

        # Learnable null-slot threshold kappa and temperature tau (Eq. 5; init 1.0)
        self.kappa = nn.Parameter(torch.tensor(float(config.kappa_init)))
        self.tau = nn.Parameter(torch.tensor(float(config.tau_init)))

        # Learnable neutral vector h_null for CCAL soft-mask intervention (Eq. 7; init 0)
        self.h_null = nn.Parameter(torch.zeros(d))

        # Prior embedding projector phi_prior(z_d) + positional offsets P_d (Eq. 13)
        self.prior_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, config.qwen_hidden),
            nn.GELU(),
            nn.Linear(config.qwen_hidden, config.qwen_hidden),
        )
        self.pos_dep = nn.Parameter(
            torch.randn(1, config.num_prior_tokens, config.qwen_hidden) * 0.02
        )
        self.pos_ptsd = nn.Parameter(
            torch.randn(1, config.num_prior_tokens, config.qwen_hidden) * 0.02
        )

    def modulate_visual(self, h_visual: torch.Tensor, h_text: torch.Tensor) -> torch.Tensor:
        """Condition turn-level facial/head kinematics on concurrent speech (Eq. 2)."""
        if not self.config.use_modulation:
            # Parameter-matched "No modulation" ablation: bypass spoken-context gating
            return self.mod_norm(h_visual + self.phi_visual(self.u_visual(h_visual)))
        gated = self.u_visual(h_visual) * self.u_text(h_text)
        return self.mod_norm(h_visual + self.phi_visual(gated))

    def _unit_stack(
        self,
        h_text: torch.Tensor,
        h_audio: torch.Tensor,
        h_visual: torch.Tensor,
        mask_modalities: Optional[set[str]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Build raw modulated units H_all and projected units W_all in [T | A | V] order."""
        mask_modalities = mask_modalities or set()
        t_len = h_text.size(1)

        h_vis_mod = self.modulate_visual(h_visual, h_text)

        ht = torch.zeros_like(h_text) if "text" in mask_modalities else h_text
        ha = torch.zeros_like(h_audio) if "audio" in mask_modalities else h_audio
        hv = torch.zeros_like(h_vis_mod) if "visual" in mask_modalities else h_vis_mod

        h_all = torch.cat([ht, ha, hv], dim=1)  # [B, 3T, d]
        w_all = torch.cat(
            [self.w_text(ht), self.w_audio(ha), self.w_visual(hv)],
            dim=1,
        )  # [B, 3T, d]
        return h_all, w_all, t_len

    def _route_weights(
        self,
        w_all: torch.Tensor,
        unit_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute routing weights (a_dep, a_ptsd) over the 3T multimodal units (Eqs. 3–5).

        Returns tensors of shape [B, 3T]; the remaining mass (1 - sum(a_d)) sits on the null slot.
        """
        bsz, n_units, _ = w_all.shape
        tau = F.softplus(self.tau).clamp(min=1e-4)
        mode = self.config.routing_mode

        if mode == "uniform":
            if unit_mask is not None:
                m = unit_mask.to(w_all.dtype)
                w = m / m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            else:
                w = torch.full((bsz, n_units), 1.0 / max(n_units, 1), device=w_all.device, dtype=w_all.dtype)
            return w, w

        s_dep = torch.einsum("btd,d->bt", w_all, self.q_dep)
        s_ptsd = torch.einsum("btd,d->bt", w_all, self.q_ptsd)

        if mode == "shared":
            if unit_mask is not None:
                s_dep = s_dep.masked_fill(~unit_mask, -1e9)
            w = torch.softmax(s_dep / tau, dim=-1)
            return w, w

        if mode == "indep_softmax":
            if unit_mask is not None:
                s_dep = s_dep.masked_fill(~unit_mask, -1e9)
                s_ptsd = s_ptsd.masked_fill(~unit_mask, -1e9)
            return torch.softmax(s_dep / tau, dim=-1), torch.softmax(s_ptsd / tau, dim=-1)

        if mode == "indep_sparsemax":
            g_dep = F.relu(s_dep)
            g_ptsd = F.relu(s_ptsd)
        else:
            # Default: Differential sparsemax routing (Eqs. 4–5)
            # g_dep = s_dep - s_ptsd = <W_m h_tilde_t^m, q_dep - q_ptsd>
            g_dep = F.relu(s_dep - s_ptsd)
            g_ptsd = F.relu(s_ptsd - s_dep)

        if unit_mask is not None:
            g_dep = g_dep.masked_fill(~unit_mask, -1e9)
            g_ptsd = g_ptsd.masked_fill(~unit_mask, -1e9)

        kappa_col = self.kappa.to(w_all.dtype).view(1, 1).expand(bsz, 1)
        logits_dep = torch.cat([g_dep, kappa_col], dim=-1) / tau
        logits_ptsd = torch.cat([g_ptsd, kappa_col], dim=-1) / tau

        p_dep = sparsemax_torch(logits_dep, dim=-1)
        p_ptsd = sparsemax_torch(logits_ptsd, dim=-1)
        return p_dep[:, :-1], p_ptsd[:, :-1]

    def _pool_units(self, w_all: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Normalised active-unit pooling (Eq. 6)."""
        denom = weights.sum(dim=-1, keepdim=True).clamp(min=self.config.eps)
        return torch.einsum("bt,btd->bd", weights, w_all) / denom

    def soft_mask_pool(
        self,
        h_all: torch.Tensor,
        weights: torch.Tensor,
        t_len: int,
    ) -> torch.Tensor:
        """Compute CCAL soft-masked summary z_d^{(-d)} (Eqs. 7–8)."""
        a = weights.unsqueeze(-1)  # [B, 3T, 1]
        h_null = self.h_null.to(h_all.dtype).view(1, 1, -1)
        h_masked = (1.0 - a) * h_all + a * h_null

        w_masked = torch.cat(
            [
                self.w_text(h_masked[:, :t_len]),
                self.w_audio(h_masked[:, t_len : 2 * t_len]),
                self.w_visual(h_masked[:, 2 * t_len :]),
            ],
            dim=1,
        )
        return self._pool_units(w_masked, weights)

    def to_prior_tokens(self, z_dep: torch.Tensor, z_ptsd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map summaries z_d -> k continuous prior embeddings E_d (Eq. 13)."""
        k = self.config.num_prior_tokens
        e_dep = self.prior_proj(z_dep).unsqueeze(1).expand(-1, k, -1) + self.pos_dep.to(z_dep.dtype)
        e_ptsd = self.prior_proj(z_ptsd).unsqueeze(1).expand(-1, k, -1) + self.pos_ptsd.to(z_ptsd.dtype)
        return e_dep, e_ptsd

    def forward(
        self,
        h_text: torch.Tensor,
        h_audio: torch.Tensor,
        h_visual: torch.Tensor,
        mask_disorder: Optional[str] = None,
        mask_modalities: Optional[set[str]] = None,
        unit_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Run modulation, routing, optional CCAL soft-mask intervention, and prior projection."""
        h_all, w_all, t_len = self._unit_stack(h_text, h_audio, h_visual, mask_modalities=mask_modalities)
        a_dep, a_ptsd = self._route_weights(w_all, unit_mask=unit_mask)

        z_dep = (
            self.soft_mask_pool(h_all, a_dep, t_len)
            if mask_disorder == "depression"
            else self._pool_units(w_all, a_dep)
        )
        z_ptsd = (
            self.soft_mask_pool(h_all, a_ptsd, t_len)
            if mask_disorder == "ptsd"
            else self._pool_units(w_all, a_ptsd)
        )

        e_dep, e_ptsd = self.to_prior_tokens(z_dep, z_ptsd)
        return {
            "e_dep": e_dep,
            "e_ptsd": e_ptsd,
            "z_dep": z_dep,
            "z_ptsd": z_ptsd,
            "a_dep": a_dep,
            "a_ptsd": a_ptsd,
        }

    @staticmethod
    def symmetric_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Symmetric KL divergence D(p, q) = 0.5 * [KL(p || q) + KL(q || p)] (Eq. 10)."""
        p_safe = p.clamp(min=eps)
        q_safe = q.clamp(min=eps)
        kl_pq = (p_safe * (p_safe.log() - q_safe.log())).sum(dim=-1)
        kl_qp = (q_safe * (q_safe.log() - p_safe.log())).sum(dim=-1)
        return 0.5 * (kl_pq + kl_qp)

    def ccal_loss(
        self,
        r_own: torch.Tensor,
        r_own_cf: torch.Tensor,
        r_cross: torch.Tensor,
        r_cross_cf: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute CCAL specificity cone hinge loss & cross-drift penalty (Eqs. 10–12)."""
        eps = self.config.eps
        eta = self.config.ccal_margin

        delta_own = self.symmetric_kl(r_own, r_own_cf, eps=eps)
        delta_cross = self.symmetric_kl(r_cross, r_cross_cf, eps=eps)
        rho = (delta_own - delta_cross) / (delta_own + delta_cross + eps)

        # Linear hinge form of rho_d >= eta (Eq. 12):
        #   max(0, (1 + eta) * delta_cross + eta * eps - (1 - eta) * delta_own)
        l_spec = F.relu((1.0 + eta) * delta_cross + eta * eps - (1.0 - eta) * delta_own).mean()
        l_cross = delta_cross.mean()
        total = self.config.lambda_spec * l_spec + self.config.lambda_cross * l_cross
        return {
            "loss": total,
            "l_spec": l_spec,
            "l_cross": l_cross,
            "delta_own": delta_own.mean(),
            "delta_cross": delta_cross.mean(),
            "rho": rho.mean(),
        }
