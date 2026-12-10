#!/usr/bin/env python3
"""Unified evaluation for SCIM (Tables 1–5, Figs. 4–6).

Supports:
  - Selective abstention {+, -, abstain} vs. forced binary {+, -} decoding (--forced-binary).
  - Test-time synchrony perturbations: intact, shift, permute, remove (--visual-perturbation).
  - Test-time pathway masking: text, audio, visual (--mask-modalities).
  - Dev-frozen Youden's J threshold selection (--freeze-threshold / --threshold-json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scim.collate import SCIMCollator
from scim.config import SCIMConfig
from scim.model import SCIMModule
from scim.selective import (
    SYSTEM_PROMPT,
    compute_binary_metrics,
    parse_answer,
    select_youden_threshold,
    status_to_binary,
)
from scim.wrapper import SCIMForCausalLM


def load_rows(dataset_path: str) -> list[dict]:
    path = dataset_path
    if path.endswith(".yaml") or path.endswith(".yml"):
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        path = cfg["datasets"][0]["json_path"]
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--model", required=True, help="LoRA adapter dir or full checkpoint")
    ap.add_argument("--scim", default=None, help="Directory with SCIM config.json and model.pt")
    ap.add_argument("--dataset", required=True, help="JSONL or YAML dataset")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--max-segs", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--visual-perturbation",
        choices=("intact", "shift", "permute", "remove"),
        default="intact",
    )
    ap.add_argument("--shift-steps", type=int, default=1)
    ap.add_argument(
        "--mask-modalities",
        nargs="*",
        choices=("text", "audio", "visual"),
        default=(),
        help="Test-time pathway masking (Fig. 6a)",
    )
    ap.add_argument(
        "--forced-binary",
        action="store_true",
        help="Suppress abstention state to evaluate forced binary {+, -} decoding (Table 5, Fig. 5b)",
    )
    ap.add_argument("--freeze-threshold", action="store_true", help="Select thresholds on dev via Youden's J")
    ap.add_argument("--threshold-json", type=Path, default=None, help="Load frozen dev thresholds for test")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    print(f"loaded {len(rows)} rows from {args.dataset}")

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if (Path(args.model) / "adapter_config.json").exists():
        llm = PeftModel.from_pretrained(llm, args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = None
    collator = SCIMCollator(tok, max_segs=args.max_segs)

    if args.scim is not None:
        scim_cfg = SCIMConfig.from_json(Path(args.scim) / "config.json")
        scim_mod = SCIMModule(scim_cfg)
        scim_mod.load_state_dict(torch.load(Path(args.scim) / "model.pt", map_location="cpu"))
        wrapper = SCIMForCausalLM(
            llm=llm,
            scim=scim_mod.to(dtype=torch.bfloat16),
            visual_perturbation=args.visual_perturbation,
            mask_modalities=set(args.mask_modalities),
            shift_steps=args.shift_steps,
        ).to(device).eval()
    else:
        llm = llm.to(device).eval()

    system_prompt = SYSTEM_PROMPT
    if args.forced_binary:
        system_prompt += " You must choose strictly 'elevated' or 'low'; do not output 'insufficient_evidence'."

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    preds_out = []
    parsed_ok = 0
    per_dis = {
        "depression": {"y": [], "s": [], "st": []},
        "ptsd": {"y": [], "s": [], "st": []},
    }

    with torch.no_grad():
        for row in rows:
            prompt = tok.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row["problem"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tok(prompt, return_tensors="pt").to(device)
            if wrapper is not None:
                scim_row = collator.build_scim_row(row)
                prefix, _ = wrapper.build_prefix_embeds([scim_row])
                tok_emb = wrapper.llm.get_input_embeddings()(enc["input_ids"])
                inputs_embeds = torch.cat([prefix.to(tok_emb.dtype), tok_emb], dim=1)
                attn = torch.cat(
                    [torch.ones((1, prefix.size(1)), device=device, dtype=enc["attention_mask"].dtype), enc["attention_mask"]],
                    dim=1,
                )
                gen = wrapper.llm.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
                text = tok.decode(gen[0], skip_special_tokens=True)
            else:
                gen = llm.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
                text = tok.decode(gen[0][enc["input_ids"].size(1) :], skip_special_tokens=True)

            ans = parse_answer(text)
            if ans is not None:
                parsed_ok += 1

            labels = row.get("labels_dict") or row.get("meta") or {}
            for dis, key in (("depression", "depression_label"), ("ptsd", "ptsd_label")):
                if key in labels and labels[key] is not None:
                    per_dis[dis]["y"].append(int(labels[key]))
                    block = (ans or {}).get(dis, {})
                    score = float(block.get("risk_score", 0.5)) if isinstance(block, dict) else 0.5
                    status = status_to_binary(block.get("status")) if isinstance(block, dict) else None
                    if args.forced_binary and status is None:
                        status = 1 if score >= 0.5 else 0
                    per_dis[dis]["s"].append(score)
                    per_dis[dis]["st"].append(status)

            preds_out.append({"participant_id": row.get("participant_id"), "raw": text, "parsed": ans})

    with args.output.open("w", encoding="utf-8") as f:
        for item in preds_out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    thresholds = {"depression": 0.5, "ptsd": 0.5}
    if args.threshold_json and args.threshold_json.exists():
        loaded = json.loads(args.threshold_json.read_text(encoding="utf-8"))
        thresholds.update(loaded.get("thresholds", loaded))

    report = {
        "n_rows": len(rows),
        "parse_rate": parsed_ok / max(len(rows), 1),
        "visual_perturbation": args.visual_perturbation,
        "mask_modalities": list(args.mask_modalities),
        "forced_binary": args.forced_binary,
        "thresholds": {},
    }
    for dis in ("depression", "ptsd"):
        y = per_dis[dis]["y"]
        s = per_dis[dis]["s"]
        st = per_dis[dis]["st"]
        if not y:
            continue
        thr = select_youden_threshold(y, s) if args.freeze_threshold else thresholds[dis]
        report["thresholds"][dis] = thr
        report[dis] = compute_binary_metrics(y, s, statuses=st, threshold=thr)

    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
