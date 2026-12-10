#!/usr/bin/env bash
# Reproduce test-time synchrony perturbations (Table 3, Fig. 4c),
# pathway masking (Fig. 6a), and selective vs. forced binary decoding (Table 5, Fig. 5b).
# Usage: bash scripts/run_perturbations.sh [RUN_DIR]
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

RUN_DIR="${1:-outputs/transfer_runs/scim_s1}"
BASE_MODEL="${SCIM_MERGED_BASE:-outputs/merged_text_base}"
TEST_YAML="${SCIM_TEST_YAML:-configs/edaic_test.yaml}"

# 1. Test-time synchrony perturbations (cyclic shift, within-interview permutation, visual removal)
for PERT in intact shift permute remove; do
  python scripts/evaluate_scim.py \
    --base-model "${BASE_MODEL}" \
    --model "${RUN_DIR}/adapter" \
    --scim "${RUN_DIR}/scim" \
    --dataset "${TEST_YAML}" \
    --visual-perturbation "${PERT}" \
    --output "${RUN_DIR}/test_preds_${PERT}.jsonl" \
    --report "${RUN_DIR}/test_report_${PERT}.json"
done

# 2. Test-time pathway masking (Fig. 6a)
python scripts/evaluate_scim.py \
  --base-model "${BASE_MODEL}" --model "${RUN_DIR}/adapter" --scim "${RUN_DIR}/scim" \
  --dataset "${TEST_YAML}" --mask-modalities text \
  --output "${RUN_DIR}/test_preds_mask_text.jsonl" --report "${RUN_DIR}/test_report_mask_text.json"

python scripts/evaluate_scim.py \
  --base-model "${BASE_MODEL}" --model "${RUN_DIR}/adapter" --scim "${RUN_DIR}/scim" \
  --dataset "${TEST_YAML}" --mask-modalities audio \
  --output "${RUN_DIR}/test_preds_mask_audio.jsonl" --report "${RUN_DIR}/test_report_mask_audio.json"

python scripts/evaluate_scim.py \
  --base-model "${BASE_MODEL}" --model "${RUN_DIR}/adapter" --scim "${RUN_DIR}/scim" \
  --dataset "${TEST_YAML}" --mask-modalities audio visual \
  --output "${RUN_DIR}/test_preds_mask_av.jsonl" --report "${RUN_DIR}/test_report_mask_av.json"

# 3. Forced binary {+, -} vs. selective {+, -, abstain} (Table 5, Fig. 5b)
python scripts/evaluate_scim.py \
  --base-model "${BASE_MODEL}" --model "${RUN_DIR}/adapter" --scim "${RUN_DIR}/scim" \
  --dataset "${TEST_YAML}" --forced-binary \
  --output "${RUN_DIR}/test_preds_forced_binary.jsonl" --report "${RUN_DIR}/test_report_forced_binary.json"
