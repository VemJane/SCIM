#!/usr/bin/env python3
"""CPU routing-mass & sparsity probe for SCIM (Section 4.5, Fig. 6b–d).

Computes:
  - Per-disorder simplex routing mass over [text | audio | visual | null]
  - Active acoustic/nonverbal mass M_i across sessions
  - Cumulative top-k active-mass concentration S_i(k)
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from scim.config import SCIMConfig
from scim.model import SCIMModule


def load_embed(base: str) -> torch.Tensor:
    for f in sorted(glob.glob(str(Path(base) / "*.safetensors"))):
        with safe_open(f, framework="pt") as so:
            for k in so.keys():
                if "embed_tokens.weight" in k:
                    return so.get_tensor(k).float()
    raise RuntimeError(f"embed_tokens.weight not found in {base}")


def probe_run(
    run_dir: str,
    rows: list[dict],
    tok,
    embed: torch.Tensor,
    max_segs: int,
    random_init: bool = False,
) -> dict:
    scim_dir = Path(run_dir) / "scim"
    cfg = SCIMConfig.from_json(scim_dir / "config.json")
    mod = SCIMModule(cfg)
    if not random_init:
        mod.load_state_dict(torch.load(scim_dir / "model.pt", map_location="cpu"))
    mod.eval()
    dt = next(mod.parameters()).dtype

    acc = {"dep": torch.zeros(3), "ptsd": torch.zeros(3)}
    active_masses = []
    topk_curves = []
    n = 0

    with torch.no_grad():
        for row in rows:
            d = row.get("scim") or {}
            segs = d.get("seg_transcripts", [])[:max_segs]
            if len(segs) < 2:
                continue
            t_len = len(segs)
            ht = []
            for s in segs:
                ids = tok(s, add_special_tokens=False, truncation=True, max_length=256)["input_ids"]
                if not ids:
                    ids = [tok.eos_token_id or 0]
                e = embed[torch.tensor(ids, dtype=torch.long)].mean(0)
                ht.append(mod.text_proj(e.to(dt)))
            h_text = torch.stack(ht, 0).unsqueeze(0)

            def enc(key: str, enc_mod):
                v = d.get(key)
                if v is None:
                    return torch.zeros(1, t_len, cfg.d_model, dtype=dt)
                t = torch.tensor(v, dtype=torch.float32)[:t_len]
                if t.shape[0] < t_len:
                    t = torch.cat([t, torch.zeros(t_len - t.shape[0], t.shape[1])], 0)
                return enc_mod(t.unsqueeze(0).to(dt))

            h_aud = enc("audio", mod.audio_enc)
            h_vis = enc("visual", mod.visual_enc)
            _, w_all, tt = mod._unit_stack(h_text, h_aud, h_vis)
            a_dep, a_ptsd = mod._route_weights(w_all)

            for dis, a in (("dep", a_dep), ("ptsd", a_ptsd)):
                acc[dis] += torch.stack(
                    [a[0, :tt].sum(), a[0, tt : 2 * tt].sum(), a[0, 2 * tt :].sum()]
                ).float().cpu()

            # Active acoustic mass M_i and top-k share S_i(k) for depression routing
            aud_w = a_dep[0, tt : 2 * tt].float().cpu().numpy()
            m_i = float(aud_w.sum())
            active_masses.append(m_i)
            if m_i > 1e-8:
                sorted_w = np.sort(aud_w)[::-1]
                curve = [float(sorted_w[:k].sum() / m_i) for k in range(1, 16)]
                topk_curves.append(curve)
            n += 1

    out: dict = {
        "run": run_dir,
        "n": n,
        "max_segs": max_segs,
        "kappa": round(float(mod.kappa), 3),
        "tau": round(float(mod.tau), 3),
    }
    for dis in ("dep", "ptsd"):
        m = acc[dis] / max(n, 1)
        null_mass = max(0.0, 1.0 - float(m.sum().item()))
        out[dis] = {
            "lexical": round(m[0].item(), 3),
            "prosody": round(m[1].item(), 3),
            "kinematics": round(m[2].item(), 3),
            "null": round(null_mass, 3),
        }
    if active_masses:
        arr = np.asarray(active_masses)
        out["active_acoustic_mass"] = {
            "mean": round(float(arr.mean()), 3),
            "median": round(float(np.median(arr)), 3),
            "iqr": [round(float(np.percentile(arr, 25)), 3), round(float(np.percentile(arr, 75)), 3)],
        }
    if topk_curves:
        out["mean_topk_share"] = [round(float(x), 4) for x in np.mean(topk_curves, axis=0)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--embed-base", required=True)
    ap.add_argument("--max-rows", type=int, default=56)
    ap.add_argument("--max-segs", type=int, default=40)
    ap.add_argument("--random-init", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, use_fast=True)
    embed = load_embed(args.embed_base)
    with open(args.jsonl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][: args.max_rows]
    print(json.dumps(probe_run(args.run, rows, tok, embed, args.max_segs, args.random_init), indent=2))


if __name__ == "__main__":
    main()
