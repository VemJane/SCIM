#!/usr/bin/env bash
# Reproduce controlled cross-modal transfer experiments across 3 seeds (Table 3, Fig. 4).
# Usage: bash scripts/run_transfer.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

BASE_MODEL="${SCIM_MERGED_BASE:-outputs/merged_text_base}"
TRAIN_YAML="${SCIM_TRAIN_YAML:-configs/edaic_train.yaml}"
DEV_YAML="${SCIM_DEV_YAML:-configs/edaic_dev.yaml}"
TEST_YAML="${SCIM_TEST_YAML:-configs/edaic_test.yaml}"
OUT_ROOT="${SCIM_OUT_ROOT:-outputs/transfer_runs}"

for SEED in 1 2 3; do
  # 1. Parameter-matched "No modulation" baseline
  RUN_NOMOD="${OUT_ROOT}/no_modulation_s${SEED}"
  python scripts/train_scim.py \
    --base-model "${BASE_MODEL}" \
    --train-dataset "${TRAIN_YAML}" \
    --output-dir "${RUN_NOMOD}" \
    --no-modulation \
    --seed "${SEED}"

  # 2. SCIM w/o CCAL
  RUN_NOCCAL="${OUT_ROOT}/scim_wo_ccal_s${SEED}"
  python scripts/train_scim.py \
    --base-model "${BASE_MODEL}" \
    --train-dataset "${TRAIN_YAML}" \
    --output-dir "${RUN_NOCCAL}" \
    --no-ccal \
    --seed "${SEED}"

  # 3. Full SCIM (co-speech modulation + differential sparsemax + CCAL)
  RUN_SCIM="${OUT_ROOT}/scim_s${SEED}"
  python scripts/train_scim.py \
    --base-model "${BASE_MODEL}" \
    --train-dataset "${TRAIN_YAML}" \
    --output-dir "${RUN_SCIM}" \
    --seed "${SEED}"

  # Dev threshold selection + Test evaluation
  for RUN in "${RUN_NOMOD}" "${RUN_NOCCAL}" "${RUN_SCIM}"; do
    python scripts/evaluate_scim.py \
      --base-model "${BASE_MODEL}" \
      --model "${RUN}/adapter" \
      --scim "${RUN}/scim" \
      --dataset "${DEV_YAML}" \
      --output "${RUN}/dev_preds.jsonl" \
      --report "${RUN}/dev_report.json" \
      --freeze-threshold

    python scripts/evaluate_scim.py \
      --base-model "${BASE_MODEL}" \
      --model "${RUN}/adapter" \
      --scim "${RUN}/scim" \
      --dataset "${TEST_YAML}" \
      --output "${RUN}/test_preds.jsonl" \
      --report "${RUN}/test_report.json" \
      --threshold-json "${RUN}/dev_report.json"
  done
done
