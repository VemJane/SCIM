#!/usr/bin/env python3
"""Train SCIM (Spoken-Context Interpretation of Movements) on clinical interviews.

Supports both controlled cross-modal transfer (from a merged spoken-text base)
and end-to-end joint training with all routing and CCAL ablations (Tables 3–4).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from scim.collate import SCIMCollator
from scim.config import SCIMConfig
from scim.model import SCIMModule
from scim.selective import SYSTEM_PROMPT
from scim.wrapper import SCIMForCausalLM


def load_rows(dataset_path: str) -> list[dict]:
    path = dataset_path
    if path.endswith(".yaml") or path.endswith(".yml"):
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        path = cfg["datasets"][0]["json_path"]
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SCIMDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_seq_len: int = 4096) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["problem"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        answer = row["solution"]
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(
            answer + (self.tokenizer.eos_token or ""),
            add_special_tokens=False,
        )["input_ids"]

        input_ids = (prompt_ids + answer_ids)[: self.max_seq_len]
        # Assistant-only supervised loss
        labels = ([-100] * len(prompt_ids) + answer_ids)[: self.max_seq_len]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "scim": row.get("scim") or {},
        }


def state_posterior(
    wrapper: SCIMForCausalLM,
    tokenizer,
    base_batch: dict,
    state_tokens: dict[str, list[int]],
    mask_disorder: str | None = None,
) -> torch.Tensor:
    """Length-normalised posterior r_j(v) over {+, -, abstain} (Eq. 9)."""
    scores = []
    for _, tok_ids in state_tokens.items():
        ids = base_batch["input_ids"]
        attn = base_batch["attention_mask"]
        bsz = ids.size(0)
        suffix = torch.tensor(tok_ids, dtype=torch.long, device=ids.device).unsqueeze(0).expand(bsz, -1)
        full_ids = torch.cat([ids, suffix], dim=1)
        full_attn = torch.cat([attn, torch.ones_like(suffix)], dim=1)
        out = wrapper(
            input_ids=full_ids,
            attention_mask=full_attn,
            scim_rows=base_batch["scim_rows"],
            mask_disorder=mask_disorder,
        )
        # Extract log-probs for appended state tokens
        logits = out.logits[:, -(len(tok_ids) + 1) : -1, :]
        logp = torch.log_softmax(logits.float(), dim=-1)
        gathered = logp.gather(dim=-1, index=suffix.unsqueeze(-1)).squeeze(-1)
        scores.append(gathered.mean(dim=-1))
    return torch.softmax(torch.stack(scores, dim=-1), dim=-1)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--train-dataset", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-segs", type=int, default=40)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument(
        "--routing-mode",
        choices=("uniform", "shared", "indep_softmax", "indep_sparsemax", "diff_sparsemax"),
        default="diff_sparsemax",
    )
    ap.add_argument("--no-modulation", action="store_true", help="Parameter-matched No modulation ablation")
    ap.add_argument("--no-ccal", action="store_true", help="Disable Counterfactual Consistency Alignment")
    ap.add_argument("--ccal-margin", type=float, default=0.25)
    ap.add_argument("--lambda-spec", type=float, default=0.1)
    ap.add_argument("--lambda-cross", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(llm, lora_cfg)

    scim_cfg = SCIMConfig(
        qwen_hidden=int(llm.config.hidden_size),
        use_modulation=not args.no_modulation,
        routing_mode=args.routing_mode,
        ccal_margin=args.ccal_margin,
        lambda_spec=0.0 if args.no_ccal else args.lambda_spec,
        lambda_cross=0.0 if args.no_ccal else args.lambda_cross,
    )
    scim_mod = SCIMModule(scim_cfg).to(dtype=torch.bfloat16)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = SCIMForCausalLM(llm=llm, scim=scim_mod).to(device)

    train_rows = load_rows(args.train_dataset)
    dataset = SCIMDataset(train_rows, tokenizer, max_seq_len=args.max_seq_len)
    collator = SCIMCollator(tokenizer, max_segs=args.max_segs, max_seq_len=args.max_seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * args.epochs) // max(args.grad_accum, 1))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    state_tokens = {
        s: tokenizer(s, add_special_tokens=False)["input_ids"]
        for s in ("elevated", "low", "insufficient_evidence")
    }

    wrapper.train()
    optimizer.zero_grad()
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            sup_out = wrapper(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                scim_rows=batch["scim_rows"],
            )
            loss = sup_out.loss

            if not args.no_ccal:
                target_d = random.choice(["depression", "ptsd"])
                base_batch = {
                    "input_ids": input_ids[:, : min(input_ids.size(1), 512)],
                    "attention_mask": attention_mask[:, : min(attention_mask.size(1), 512)],
                    "scim_rows": batch["scim_rows"],
                }
                r_own = state_posterior(wrapper, tokenizer, base_batch, state_tokens, mask_disorder=None)
                r_own_cf = state_posterior(wrapper, tokenizer, base_batch, state_tokens, mask_disorder=target_d)
                other_d = "ptsd" if target_d == "depression" else "depression"
                r_cross_cf = state_posterior(wrapper, tokenizer, base_batch, state_tokens, mask_disorder=other_d)
                ccal = wrapper.scim.ccal_loss(r_own, r_own_cf, r_own, r_cross_cf)
                loss = loss + ccal["loss"]

            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach().cpu())

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

        print(f"[epoch {epoch}/{args.epochs}] mean_loss={running_loss / max(len(loader), 1):.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "adapter").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "scim").mkdir(parents=True, exist_ok=True)
    wrapper.llm.save_pretrained(args.output_dir / "adapter")
    scim_cfg.save_json(args.output_dir / "scim" / "config.json")
    torch.save(wrapper.scim.state_dict(), args.output_dir / "scim" / "model.pt")
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "routing_mode": args.routing_mode,
                "use_modulation": not args.no_modulation,
                "use_ccal": not args.no_ccal,
                "seed": args.seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved SCIM checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
