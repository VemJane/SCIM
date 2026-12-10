"""LLM wrapper injecting SCIM behavioural prior tokens into Qwen2.5-3B-Instruct.

Supports optional modality inputs (A+V+T, V+T, T+A, T-only), test-time synchrony
perturbations (cyclic shift, within-interview permutation, visual removal), and
pathway masking.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .model import SCIMModule


def apply_visual_perturbation(
    visual: torch.Tensor,
    mode: Optional[str] = None,
    shift_steps: int = 1,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply test-time synchrony perturbation to turn-level visual features [1, T, d_v].

    Supported modes (Section 4.3 & Table 3):
      - None / "intact": no perturbation.
      - "shift": cyclic temporal shift along the turn axis.
      - "permute": random within-interview turn permutation (preserves session marginals).
      - "remove": zero out visual channels completely.
    """
    if mode is None or mode == "intact":
        return visual
    t_len = visual.size(1)
    if mode == "shift":
        if t_len <= 1:
            return visual
        return torch.roll(visual, shifts=shift_steps, dims=1)
    if mode == "permute":
        if t_len <= 1:
            return visual
        perm = torch.randperm(t_len, device=visual.device, generator=generator)
        return visual[:, perm, :]
    if mode == "remove":
        return torch.zeros_like(visual)
    raise ValueError(f"Unsupported visual perturbation mode: {mode}")


class SCIMForCausalLM(nn.Module):
    """Wraps a causal LLM (Qwen2.5-3B-Instruct + LoRA) with SCIM prefix prior injection."""

    def __init__(
        self,
        llm: nn.Module,
        scim: SCIMModule,
        visual_perturbation: Optional[str] = None,
        mask_modalities: Optional[set[str]] = None,
        shift_steps: int = 1,
    ) -> None:
        super().__init__()
        self.llm = llm
        self.scim = scim
        self.visual_perturbation = visual_perturbation
        self.mask_modalities = set(mask_modalities) if mask_modalities else set()
        self.shift_steps = shift_steps

    def _embed_tokens(self) -> nn.Embedding:
        return self.llm.get_input_embeddings()

    def _text_pool(self, seg_token_ids: list[list[int]]) -> torch.Tensor:
        """Mean-pool frozen backbone token embeddings per turn and project to d_e."""
        embed = self._embed_tokens()
        ref = next(self.scim.parameters())
        turn_vecs = []
        for ids in seg_token_ids:
            idx = torch.tensor(ids, dtype=torch.long, device=embed.weight.device)
            mean_emb = embed(idx).mean(dim=0).to(device=ref.device, dtype=ref.dtype)
            turn_vecs.append(self.scim.text_proj(mean_emb))
        if not turn_vecs:
            return torch.zeros(1, 1, self.scim.config.d_model, device=ref.device, dtype=ref.dtype)
        return torch.stack(turn_vecs, dim=0).unsqueeze(0)  # [1, T, d_e]

    def _row_evidence(
        self,
        row: dict[str, Any],
        mask_disorder: Optional[str] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute prefix prior token sequences (E_dep, E_ptsd) of shape [1, k, qwen_hidden]."""
        ref = next(self.scim.parameters())
        h_text = self._text_pool(row["seg_token_ids"])
        t_text = h_text.size(1)

        if "audio" in row and row["audio"] is not None:
            audio = row["audio"].unsqueeze(0).to(device=ref.device, dtype=ref.dtype)
            h_audio = self.scim.audio_enc(audio)
        else:
            h_audio = torch.zeros(1, t_text, self.scim.config.d_model, device=ref.device, dtype=ref.dtype)

        if "visual" in row and row["visual"] is not None:
            visual = row["visual"].unsqueeze(0).to(device=ref.device, dtype=ref.dtype)
            visual = apply_visual_perturbation(
                visual,
                mode=self.visual_perturbation,
                shift_steps=self.shift_steps,
                generator=generator,
            )
            h_visual = self.scim.visual_enc(visual)
        else:
            h_visual = torch.zeros(1, t_text, self.scim.config.d_model, device=ref.device, dtype=ref.dtype)

        # Align turn counts across T / A / V by padding shorter tensors with zeros
        t_max = max(h_text.size(1), h_audio.size(1), h_visual.size(1))

        def _pad_t(x: torch.Tensor) -> torch.Tensor:
            if x.size(1) == t_max:
                return x
            pad = torch.zeros(1, t_max - x.size(1), x.size(2), device=x.device, dtype=x.dtype)
            return torch.cat([x, pad], dim=1)

        h_text, h_audio, h_visual = _pad_t(h_text), _pad_t(h_audio), _pad_t(h_visual)

        return self.scim(
            h_text,
            h_audio,
            h_visual,
            mask_disorder=mask_disorder if mask_disorder is not None else row.get("mask_disorder"),
            mask_modalities=self.mask_modalities,
        )

    def build_prefix_embeds(
        self,
        scim_rows: list[dict[str, Any]],
        mask_disorder: Optional[str] = None,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Stack [E_dep ; E_ptsd] prefix embeddings for a batch: [B, 2k, qwen_hidden]."""
        prefixes = []
        outputs = []
        for row in scim_rows:
            out = self._row_evidence(row, mask_disorder=mask_disorder)
            prefixes.append(torch.cat([out["e_dep"], out["e_ptsd"]], dim=1))
            outputs.append(out)
        return torch.cat(prefixes, dim=0), outputs

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        scim_rows: list[dict[str, Any]],
        labels: Optional[torch.Tensor] = None,
        mask_disorder: Optional[str] = None,
    ):
        """Forward pass prepending [E_dep ; E_ptsd] continuous prior tokens to input embeddings."""
        embed = self._embed_tokens()
        tok_embeds = embed(input_ids)
        prefix_embeds, _ = self.build_prefix_embeds(scim_rows, mask_disorder=mask_disorder)
        prefix_embeds = prefix_embeds.to(device=tok_embeds.device, dtype=tok_embeds.dtype)

        bsz, n_prefix, _ = prefix_embeds.shape
        inputs_embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)
        prefix_mask = torch.ones((bsz, n_prefix), device=attention_mask.device, dtype=attention_mask.dtype)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        full_labels = None
        if labels is not None:
            ignore_prefix = torch.full((bsz, n_prefix), -100, device=labels.device, dtype=labels.dtype)
            full_labels = torch.cat([ignore_prefix, labels], dim=1)

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=full_labels,
        )
