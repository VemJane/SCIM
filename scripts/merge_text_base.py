#!/usr/bin/env python3
"""Merge the spoken-text reference LoRA adapter into Qwen2.5-3B-Instruct.

Produces a merged text-only checkpoint used as the shared starting point for
controlled cross-modal transfer experiments (Section 4.3, Table 3, Fig. 4).
CPU-only.
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="outputs/text_ref_r16")
    ap.add_argument("--out", default="outputs/merged_text_base")
    args = ap.parse_args()

    print(f"[merge] base={args.base} adapter={args.adapter} -> {args.out}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, use_fast=True)
    tok.save_pretrained(args.out)
    print("[merge] done")


if __name__ == "__main__":
    main()
