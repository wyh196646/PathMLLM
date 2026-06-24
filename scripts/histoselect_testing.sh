#!/usr/bin/env bash
set -euo pipefail

# ===============================================================
# HistoSelect inference on a held-out test set.
#
# Runs tools/test_histoselect.py and dumps per-sample predictions
# to JSON.
#
# Required env vars:
#   CKPT       — trained checkpoint (.pth)
#   TEST_JSON  — evaluation data (SlideChat-style VQA JSON)
#   QEMB       — precomputed CONCH question embeddings (.pt)
#
# Optional:
#   CONFIG, OUT_DIR, CUDA_VISIBLE_DEVICES, FEATURE_ROOT, WEAK_LABEL_ROOT, FEATURE_IDENTIFIER
# ===============================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG="${CONFIG:-configs/histoselect/stage_2_selector.py}"
CKPT="${CKPT:?must set CKPT to a trained iter_*.pth path}"
TEST_JSON="${TEST_JSON:?must set TEST_JSON to evaluation data path}"
QEMB="${QEMB:?must set QEMB to question_embeddings.pt path}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/eval}"
mkdir -p "${OUT_DIR}"
EXTRA_ARGS=()
if [[ -n "${FEATURE_ROOT:-}" ]]; then
  EXTRA_ARGS+=(--feature_root "${FEATURE_ROOT}")
fi
if [[ -n "${WEAK_LABEL_ROOT:-}" ]]; then
  EXTRA_ARGS+=(--weak_label_root "${WEAK_LABEL_ROOT}")
fi
if [[ -n "${FEATURE_IDENTIFIER:-}" ]]; then
  EXTRA_ARGS+=(--feature_identifier "${FEATURE_IDENTIFIER}")
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "${REPO_ROOT}/xtuner"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python tools/test_histoselect.py \
  "${CONFIG}" \
  --checkpoint "${CKPT}" \
  --test_json_path "${TEST_JSON}" \
  --question_embedding_path "${QEMB}" \
  --output_log_json "${OUT_DIR}/predictions.json" \
  "${EXTRA_ARGS[@]}" \
  --local_rank 0
