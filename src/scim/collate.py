"""Turn-aligned collator for SCIM training and evaluation.

Supports optional audio/visual modalities for A+V+T, V+T, T+A, and spoken-text-only T runs.
"""

from __future__ import annotations

from typing import Any

import torch


class SCIMCollator:
    """Collate JSONL records into padded token tensors + turn-level SCIM payloads."""

    def __init__(
        self,
        tokenizer: Any,
        max_segs: int = 40,
        max_seg_tokens: int = 256,
        max_seq_len: int = 4096,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_segs = max_segs
        self.max_seg_tokens = max_seg_tokens
        self.max_seq_len = max_seq_len

    def build_scim_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Extract turn-level transcripts and optional audio/visual feature tensors."""
        payload = row.get("scim") or {}
        segs = list(payload.get("seg_transcripts", []))[: self.max_segs]
        eos = self.tokenizer.eos_token_id or 0
        seg_token_ids = []
        for seg in segs:
            ids = self.tokenizer(
                seg,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_seg_tokens,
            )["input_ids"]
            seg_token_ids.append(ids if ids else [eos])

        row_data: dict[str, Any] = {
            "seg_token_ids": seg_token_ids,
            "mask_disorder": None,
        }
        if "audio" in payload and payload["audio"] is not None:
            row_data["audio"] = torch.tensor(payload["audio"][: self.max_segs], dtype=torch.float32)
        if "visual" in payload and payload["visual"] is not None:
            row_data["visual"] = torch.tensor(payload["visual"][: self.max_segs], dtype=torch.float32)
        return row_data

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        input_ids_list = []
        labels_list = []
        scim_rows = []
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        for row in batch:
            ids = row["input_ids"][: self.max_seq_len]
            labs = row.get("labels", ids)[: self.max_seq_len]
            input_ids_list.append(torch.tensor(ids, dtype=torch.long))
            labels_list.append(torch.tensor(labs, dtype=torch.long))
            scim_rows.append(self.build_scim_row(row))

        max_len = max(x.size(0) for x in input_ids_list)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

        for i, (ids, labs) in enumerate(zip(input_ids_list, labels_list)):
            seq_len = ids.size(0)
            input_ids[i, :seq_len] = ids
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = labs

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "scim_rows": scim_rows,
        }
