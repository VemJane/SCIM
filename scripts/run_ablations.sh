#!/usr/bin/env bash
# Reproduce end-to-end routing and CCAL component ablations (Table 4, Fig. 5a).
# Usage: bash scripts/run_ablations.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

BASE_MODEL="${SCIM_BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
TRAIN_YAML="${SCIM_TRAIN_YAML:-configs/edaic_train.yaml}"
TEST_YAML="${SCIM_TEST_YAML:-configs/edaic_test.yaml}"
OUT_ROOT="${SCIM_OUT_ROOT:-outputs/ablation_runs}"

for SEED in 1 2 3; do
  for MODE in uniform shared indep_softmax indep_sparsemax diff_sparsemax; do
    RUN="${OUT_ROOT}/${MODE}_no_ccal_s${SEED}"
    python scripts/train_scim.py \
      --base-model "${BASE_MODEL}" \
      --train-dataset "${TRAIN_YAML}" \
      --output-dir "${RUN}" \
      --routing-mode "${MODE}" \
      --no-ccal \
      --seed "${SEED}"

    python scripts/evaluate_scim.py \
      --base-model "${BASE_MODEL}" \
      --model "${RUN}/adapter" \
      --scim "${RUN}/scim" \
      --dataset "${TEST_YAML}" \
      --output "${RUN}/test_preds.jsonl" \
      --report "${RUN}/test_report.json"
  done

  # Full SCIM (+ CCAL)
  RUN_FULL="${OUT_ROOT}/scim_ccal_s${SEED}"
  python scripts/train_scim.py \
    --base-model "${BASE_MODEL}" \
    --train-dataset "${TRAIN_YAML}" \
    --output-dir "${RUN_FULL}" \
    --routing-mode diff_sparsemax \
    --seed "${SEED}"

  python scripts/evaluate_scim.py \
    --base-model "${BASE_MODEL}" \
    --model "${RUN_FULL}/adapter" \
    --scim "${RUN_FULL}/scim" \
    --dataset "${TEST_YAML}" \
    --output "${RUN_FULL}/test_preds.jsonl" \
    --report "${RUN_FULL}/test_report.json"
done
