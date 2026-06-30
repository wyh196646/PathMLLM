#!/usr/bin/env bash
set -euo pipefail

# Download Qwen2.5-7B-Instruct to a local directory using a China-friendly
# HuggingFace endpoint. Run this once before HistoSelect training.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
LOCAL_DIR="${LOCAL_DIR:-/data/yuhaowang/huggingface/Qwen2.5-7B-Instruct}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_HOME="${HF_HOME:-/data/yuhaowang/huggingface/.cache}"
HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

export MODEL_ID LOCAL_DIR
export HF_ENDPOINT HF_HOME HUGGINGFACE_HUB_CACHE HF_HUB_ENABLE_HF_TRANSFER

mkdir -p "${LOCAL_DIR}" "${HUGGINGFACE_HUB_CACHE}"

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Downloading ${MODEL_ID}"
echo "  endpoint: ${HF_ENDPOINT}"
echo "  local dir: ${LOCAL_DIR}"
echo "  cache: ${HUGGINGFACE_HUB_CACHE}"

if command -v hf >/dev/null 2>&1; then
  hf download "${MODEL_ID}" \
    --local-dir "${LOCAL_DIR}" \
    --local-dir-use-symlinks False
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "${MODEL_ID}" \
    --local-dir "${LOCAL_DIR}" \
    --local-dir-use-symlinks False
else
  python - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ['MODEL_ID'],
    local_dir=os.environ['LOCAL_DIR'],
    local_dir_use_symlinks=False,
    resume_download=True,
)
PY
fi

python xtuner/tools/check_hf_model.py --model-path "${LOCAL_DIR}"
