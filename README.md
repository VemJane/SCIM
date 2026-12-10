# SCIM: Spoken Context for Interpreting Facial and Head Movements in Clinical Interviews

Official PyTorch implementation of **SCIM** (*Spoken-Context Interpretation of Movements*), accompanying the paper:

> **SCIM: Spoken Context for Interpreting Facial and Head Movements in Clinical Interviews**  
> Mingwen Zhang, Jisheng Dang\*, Minqiang Yang\*, Bimei Wang, Jingwen Zhao, Wenjun Ma, Hong Peng, Wei-Shi Zheng, Qi Tian, Bin Hu\*, and Tat-Seng Chua  
> *International Journal of Computer Vision (IJCV) — Special Issue: Social, Emotional, and Cognitive Visual Intelligence*

---

## Overview

In natural clinical interviews, facial muscle actions ($\mathrm{AU4}, \mathrm{AU6}, \mathrm{AU12}$), gaze shifts, and head pose ($R_x, R_y$) cannot be interpreted in isolation from what the speaker is saying. Encoding visual turns independently of concurrent speech makes any symmetric pooling operator invariant to turn permutations (Proposition 1), turning spontaneous facial dynamics into an unordered bag of movements where routine speech motion and polite smiles dilute brief diagnostic cues.

**SCIM** resolves cross-modal negative transfer and comorbidity confounding through four components:

1. **Co-Speech Kinematic Modulation** (Eq. 2): Conditions six continuous turn-level facial and head movement channels ($\mathbf{x}_t^V \in \mathbb{R}^{12}$, within-turn mean and standard deviation) on concurrent spoken-turn representations via a bilinear FiLM-style block before pooling, alongside turn-level eGeMAPS vocal prosody ($\mathbf{x}_t^A \in \mathbb{R}^{8}$).
2. **Differential Sparse Routing** (Eqs. 3–6, Proposition 2): Scores multimodal units along the inter-disorder query difference $\Delta\mathbf{q} = \mathbf{q}_{\mathrm{dep}} - \mathbf{q}_{\mathrm{ptsd}}$ and projects onto the $(3T)$-simplex with sparsemax and a learnable null threshold $\kappa$, cancelling shared distress arousal and setting routine turns to exact zero.
3. **Counterfactual Consistency Alignment (CCAL)** (Eqs. 7–12): Applies squared-weight soft-mask interventions $\mathbf{z}_d^{(-d)}$ toward a learnable neutral vector $\mathbf{h}_{\mathrm{null}}$ during training to maximise direct target sensitivity $\delta_{\mathrm{own}}$ while suppressing cross-disorder drift $\delta_{\mathrm{cross}}$ ($\rho_d \ge \eta$).
4. **Prior Alignment and Selective Prediction** (Eq. 13): Maps deconfounded behavioural summaries into $k=16$ continuous prior embeddings alongside the participant transcript $\mathcal{U}$ for `Qwen2.5-3B-Instruct` with LoRA ($r=16, \alpha=32$), predicting a continuous severity score $\hat{s}_d \in [0, 1]$ and selective decision $\hat{y}_d \in \{+, -, \varnothing\}$ with an abstain option.

---

## Main Results

### Depression Detection Benchmarks (Tables 1–2)

| Benchmark | Modalities | F1 | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: |
| **DAIC-WOZ** (test, $n=47$) | V + T | 0.769 | 0.833 | 0.714 |
| **DAIC-WOZ** (test, $n=47$) | A + V + T | **0.800** | 0.750 | 0.857 |
| **E-DAIC** (test, $n=56$) | V + T | 0.588 | 0.588 | 0.588 |
| **E-DAIC** (test, $n=56$) | A + V + T | **0.632** | 0.571 | 0.706 |
| **D-Vlog** (held-out, $n=148$) | A + V + T | **0.9174** | 0.8772 | 0.9615 |

### Controlled E-DAIC Transfer, Ablations, and Synchrony Perturbations (Tables 3–5)

| Setting | Depression AUROC (Mean ± SD) | PTSD AUROC (Mean ± SD) |
| :--- | :---: | :---: |
| Spoken text reference (T) | 0.671 ± 0.013 | 0.616 ± 0.011 |
| Unconditioned fusion (T + A + V) | 0.629 ± 0.052 | 0.717 ± 0.009 |
| No modulation (param-matched) | 0.631 ± 0.048 | 0.714 ± 0.012 |
| **SCIM (aligned, A + V + T)** | **0.687 ± 0.022** | **0.729 ± 0.014** |
| SCIM w/o CCAL | 0.675 ± 0.023 | 0.723 ± 0.016 |
| Test-time cyclic temporal shift | 0.641 ± 0.041 | 0.715 ± 0.012 |
| Test-time visual permutation | 0.635 ± 0.044 | 0.712 ± 0.013 |
| Test-time visual removal | 0.612 ± 0.049 | 0.705 ± 0.016 |
| Forced binary decoding $\{+, -\}$ | 0.639 ± 0.031 | — |

---

## Repository Structure

```text
SCIM/
├── configs/
│   ├── edaic_train.yaml                # E-DAIC training manifest config
│   ├── edaic_dev.yaml                  # E-DAIC dev manifest config
│   ├── edaic_test.yaml                 # E-DAIC test manifest config
│   ├── daicwoz_test.yaml               # DAIC-WOZ test manifest config
│   └── dvlog_test.yaml                 # D-Vlog held-out manifest config
├── src/scim/
│   ├── config.py                       # SCIMConfig (hyperparameters matching Section 4.1)
│   ├── sparsemax.py                    # Euclidean simplex projection & null-slot truncation
│   ├── model.py                        # SCIMModule: co-speech modulation, differential routing, CCAL, prior projector
│   ├── wrapper.py                      # SCIMForCausalLM: Qwen2.5-3B-Instruct + LoRA + prior injection & perturbations
│   ├── collate.py                      # Turn-aligned batch collator (A+V+T, V+T, T+A, T-only)
│   ├── selective.py                    # Selective {+,-,∅} vs. forced binary {+,-} decoding & evaluation metrics
│   └── adapter_source.py               # Local PEFT adapter / base checkpoint resolution
├── scripts/
│   ├── 01_build_manifest.py            # Build participant manifest from E-DAIC / DAIC-WOZ
│   ├── 09_speaker_sep_classifier.py    # DAIC-WOZ logistic speaker separator
│   ├── 15_segment.py                   # Turn segmentation & sparse artifact filtering
│   ├── 16_features.py                  # Turn-level eGeMAPS prosody (8D) & facial kinematics (12D) aggregation
│   ├── 24_select_evidence.py           # Label-blind candidate salient turn selection (two-stage weak grounding)
│   ├── 27_filter_participant_segments.py # Restrict sessions to participant turns only
│   ├── merge_text_base.py              # Merge text-only LoRA into Qwen2.5-3B-Instruct for cross-modal transfer
│   ├── train_scim.py                   # SCIM training (cross-modal transfer & end-to-end joint training)
│   ├── evaluate_scim.py                # Unified evaluation, selective/forced decoding, synchrony & masking tests
│   ├── probe_routing.py                # Simplex routing mass allocation & horizon sparsity (M_i, S_i(k))
│   ├── run_transfer.sh                 # Reproduce cross-modal transfer & 3-seed runs (Table 3, Fig. 4)
│   ├── run_ablations.sh                # Reproduce end-to-end routing & CCAL ablations (Table 4, Fig. 5)
│   └── run_perturbations.sh            # Reproduce synchrony, pathway masking & selective decoding (Tables 3, 5, Fig. 6)
├── tests/
│   ├── test_adapter_source.py
│   ├── test_features.py
│   ├── test_filter_participant_segments.py
│   ├── test_scim_core.py               # Mathematical & contract tests for SCIM modules
│   ├── test_segment.py
│   └── test_select_evidence.py
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
conda create -n scim python=3.10 -y
conda activate scim
pip install -r requirements.txt
```

Set `PYTHONPATH` so the `scim` package is importable from the repository root:

```bash
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
```

---

## Data Preparation

Access to **DAIC-WOZ**, **E-DAIC**, and **D-Vlog** is governed by their respective academic data-use agreements. After downloading the official splits, place or symlink them under `data/` (or set `SCIM_DATA_ROOT`) and run the participant-only preprocessing pipeline:

```bash
# 1. Build participant manifest (train / dev / test)
python scripts/01_build_manifest.py \
    --data-root data/E-DAIC \
    --output outputs/manifest.jsonl

# 2. Segment transcripts into aligned interview turns
python scripts/15_segment.py \
    --manifest outputs/manifest.jsonl \
    --output outputs/segments.jsonl \
    --audit-output outputs/segment_audit.jsonl

# 3. Aggregate turn-level vocal prosody (8D) and facial/head kinematics (12D)
python scripts/16_features.py \
    --segments outputs/segments.jsonl \
    --data-root data/E-DAIC/data \
    --output outputs/segments_features.jsonl

# 4. Restrict interviews to participant turns (prevents interviewer prompt leakage)
python scripts/27_filter_participant_segments.py \
    --segments outputs/segments_features.jsonl \
    --daic-dir data/DAIC-WOZ \
    --output outputs/participant_segments.jsonl \
    --audit-output outputs/speaker_audit.jsonl

# 5. Label-blind salient turn selection (stage 1 of weak grounding)
python scripts/24_select_evidence.py \
    --segments outputs/participant_segments.jsonl \
    --output outputs/selected_segments.jsonl \
    --audit-output outputs/selection_audit.jsonl
```

Each JSONL training/evaluation record stores a `scim` dictionary containing turn-aligned fields:
- `seg_transcripts`: list of $T$ participant spoken turns $\mathbf{u}_t$,
- `audio`: $[T, 8]$ turn-level prosody means & standard deviations (loudness, $F_0$, jitter, shimmer),
- `visual`: $[T, 12]$ turn-level facial/head kinematic means & standard deviations ($\mathrm{AU4}, \mathrm{AU6}, \mathrm{AU12}$, horizontal gaze, $R_x, R_y$).

---

## Training and Evaluation

All experiments use `Qwen/Qwen2.5-3B-Instruct` with LoRA ($r=16, \alpha=32$) and AdamW ($\text{lr}=2\times 10^{-5}$). Architectural hyperparameters remain fixed across benchmarks: $d_e=128$, $k=16$, $\epsilon=10^{-6}$, $\eta=0.25$, $\lambda_{\mathrm{spec}}=\lambda_{\mathrm{cross}}=0.1$, $\kappa_0=\tau_0=1.0$.

### 1. Cross-Modal Transfer (Table 3, Fig. 4)

```bash
# Merge the spoken-text reference LoRA adapter into Qwen2.5-3B-Instruct
python scripts/merge_text_base.py \
    --base Qwen/Qwen2.5-3B-Instruct \
    --adapter outputs/text_ref_r16 \
    --out outputs/merged_text_base

# Train SCIM across 3 seeds (supports A+V+T, V+T, T+A, or --no-modulation)
bash scripts/run_transfer.sh
```

### 2. End-to-End Routing & CCAL Ablations (Table 4, Fig. 5a)

```bash
# Sweeps: uniform -> shared -> indep_softmax -> indep_sparsemax -> diff_sparsemax -> SCIM (+ CCAL)
bash scripts/run_ablations.sh
```

### 3. Synchrony Perturbations, Pathway Masking & Selective Decoding (Tables 3 & 5, Figs. 5b & 6)

```bash
# Evaluate aligned SCIM, cyclic temporal shift, within-interview permutation,
# visual/prosody/lexical pathway masking, and forced binary {+,-} vs selective {+,-,∅}
bash scripts/run_perturbations.sh
```

### 4. Routing Sparsity & Horizon Concentration Probe (Fig. 6b–d)

```bash
python scripts/probe_routing.py \
    --run outputs/scim_runs/scim_tav_s1 \
    --jsonl outputs/scim/dev.jsonl \
    --tokenizer outputs/merged_text_base \
    --embed-base outputs/merged_text_base \
    --max-segs 120
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{zhang2026scim,
  title   = {SCIM: Spoken Context for Interpreting Facial and Head Movements in Clinical Interviews},
  author  = {Zhang, Mingwen and Dang, Jisheng and Yang, Minqiang and Wang, Bimei and Zhao, Jingwen and Ma, Wenjun and Peng, Hong and Zheng, Wei-Shi and Tian, Qi and Hu, Bin and Chua, Tat-Seng},
  journal = {International Journal of Computer Vision},
  year    = {2026}
}
```

## License

This repository is released under the [Apache 2.0 License](LICENSE). Dataset access and usage remain subject to the official licenses of DAIC-WOZ, E-DAIC, and D-Vlog.
