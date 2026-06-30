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
#
# Optional:
#   CONFIG, OUT_DIR, CUDA_VISIBLE_DEVICES, FEATURE_ROOT, WEAK_LABEL_ROOT,
#   FEATURE_IDENTIFIER, SAMPLE_NUM, TORCH_DTYPE, HISTOSELECT_EVAL_MAX_SAMPLES
#   HISTOSELECT_SELECTED_PATCH_NUM, HISTOSELECT_SELECTOR_ATTN_DIM
# ===============================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG="${CONFIG:-xtuner/configs/histoselect/stage_2_selector.py}"
CKPT="${CKPT:?must set CKPT to a trained iter_*.pth path}"
WSILLM_DATA_ROOT="${WSILLM_DATA_ROOT:-/data/yuhaowang/WSILLM}"
HISTOSELECT_OUTPUT_ROOT="${HISTOSELECT_OUTPUT_ROOT:-${WSILLM_DATA_ROOT}/HistoSelect}"
TEST_JSON="${TEST_JSON:-${WSILLM_DATA_ROOT}/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/test_merge_cleaned.json}"
QEMB="${QEMB:-${WSILLM_DATA_ROOT}/HistoSelect/embeddings/wsi-llava_test_question_embeddings.pt}"
HISTOSELECT_LLM_PATH="${HISTOSELECT_LLM_PATH:-/data/yuhaowang/huggingface/Qwen2.5-7B-Instruct}"
HISTOSELECT_LLM_INIT_FROM_CONFIG="${HISTOSELECT_LLM_INIT_FROM_CONFIG:-1}"
HISTOSELECT_ENABLE_LONG_NET="${HISTOSELECT_ENABLE_LONG_NET:-False}"
HISTOSELECT_SELECTED_PATCH_NUM="${HISTOSELECT_SELECTED_PATCH_NUM:-512}"
HISTOSELECT_SELECTOR_ATTN_DIM="${HISTOSELECT_SELECTOR_ATTN_DIM:-512}"
FEATURE_ROOT="${FEATURE_ROOT:-${WSILLM_DATA_ROOT}/Processed-WSI/Slidebench-TCGA-CLAM/feature}"
WEAK_LABEL_ROOT="${WEAK_LABEL_ROOT:-${WSILLM_DATA_ROOT}/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels}"
FEATURE_IDENTIFIER="${FEATURE_IDENTIFIER:-}"
HISTOSELECT_CLUSTER_TEXT_FIELDS="${HISTOSELECT_CLUSTER_TEXT_FIELDS:-${REPO_ROOT}/xtuner/configs/histoselect/cluster_text_fields.json}"
HISTOSELECT_PREFLIGHT_H5_SAMPLES="${HISTOSELECT_PREFLIGHT_H5_SAMPLES:-32}"
HISTOSELECT_DISABLE_NCCL_NVLS="${HISTOSELECT_DISABLE_NCCL_NVLS:-1}"
HISTOSELECT_TRANSFORMERS_OFFLINE="${HISTOSELECT_TRANSFORMERS_OFFLINE:-1}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_HOME="${HF_HOME:-/data/yuhaowang/huggingface/.cache}"
HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"

OUT_DIR="${OUT_DIR:-${HISTOSELECT_OUTPUT_ROOT}/outputs/eval}"
WORK_DIR="${WORK_DIR:-${OUT_DIR}/work_dir}"
mkdir -p "${OUT_DIR}"
mkdir -p "${WORK_DIR}"
EXTRA_ARGS=()
EXTRA_ARGS+=(--feature_root "${FEATURE_ROOT}")
EXTRA_ARGS+=(--weak_label_root "${WEAK_LABEL_ROOT}")
if [[ -n "${FEATURE_IDENTIFIER:-}" ]]; then
  EXTRA_ARGS+=(--feature_identifier "${FEATURE_IDENTIFIER}")
fi
if [[ -n "${SAMPLE_NUM:-}" ]]; then
  EXTRA_ARGS+=(--sample_num "${SAMPLE_NUM}")
fi
if [[ -n "${TORCH_DTYPE:-}" ]]; then
  EXTRA_ARGS+=(--torch-dtype "${TORCH_DTYPE}")
fi
if [[ -n "${HISTOSELECT_EVAL_MAX_SAMPLES:-}" ]]; then
  EXTRA_ARGS+=(--max_samples "${HISTOSELECT_EVAL_MAX_SAMPLES}")
fi
if [[ -n "${HISTOSELECT_GPU_LOG_INTERVAL:-}" ]]; then
  EXTRA_ARGS+=(--gpu_log_interval "${HISTOSELECT_GPU_LOG_INTERVAL}")
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${HISTOSELECT_DISABLE_NCCL_NVLS}" == "1" ]]; then
  export NCCL_NVLS_ENABLE=0
else
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_ENDPOINT HF_HOME HUGGINGFACE_HUB_CACHE
if [[ "${HISTOSELECT_TRANSFORMERS_OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MODEL_CHECK_ARGS=(--model-path "${HISTOSELECT_LLM_PATH}")
if [[ "${HISTOSELECT_LLM_INIT_FROM_CONFIG}" == "1" ]]; then
  MODEL_CHECK_ARGS+=(--allow-missing-weights)
fi
if ! python xtuner/tools/check_hf_model.py "${MODEL_CHECK_ARGS[@]}"; then
  cat >&2 <<EOF

Local Qwen config/tokenizer is not ready. Download the full model if needed:

  HF_ENDPOINT=https://hf-mirror.com \\
  LOCAL_DIR=${HISTOSELECT_LLM_PATH} \\
  bash scripts/download_qwen25_7b.sh
EOF
  exit 2
fi

python xtuner/tools/check_histoselect_data.py \
  --json "${TEST_JSON}" \
  --question-embedding-path "${QEMB}" \
  --feature-root "${FEATURE_ROOT}" \
  --weak-label-root "${WEAK_LABEL_ROOT}" \
  --feature-identifier "${FEATURE_IDENTIFIER}" \
  --cluster-text-fields-json "${HISTOSELECT_CLUSTER_TEXT_FIELDS}" \
  --max-h5-samples "${HISTOSELECT_PREFLIGHT_H5_SAMPLES}"

python xtuner/tools/test_histoselect.py \
  "${CONFIG}" \
  --checkpoint "${CKPT}" \
  --work-dir "${WORK_DIR}" \
  --test_json_path "${TEST_JSON}" \
  --question_embedding_path "${QEMB}" \
  --output_log_json "${OUT_DIR}/predictions.json" \
  --cfg-options \
    HISTOSELECT_LLM_PATH="${HISTOSELECT_LLM_PATH}" \
    llm_name_or_path="${HISTOSELECT_LLM_PATH}" \
    model.llm.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}" \
    model.llm.local_files_only=True \
    model.llm.init_from_config="${HISTOSELECT_LLM_INIT_FROM_CONFIG}" \
    model.enable_long_net="${HISTOSELECT_ENABLE_LONG_NET}" \
    model.selected_patch_num="${HISTOSELECT_SELECTED_PATCH_NUM}" \
    model.selector_attn_dim="${HISTOSELECT_SELECTOR_ATTN_DIM}" \
    selected_patch_num="${HISTOSELECT_SELECTED_PATCH_NUM}" \
    selector_attn_dim="${HISTOSELECT_SELECTOR_ATTN_DIM}" \
    per_image_length="${HISTOSELECT_SELECTED_PATCH_NUM}" \
    enable_long_net="${HISTOSELECT_ENABLE_LONG_NET}" \
    tokenizer.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}" \
    tokenizer.local_files_only=True \
    llava_dataset.tokenizer.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}" \
    llava_dataset.tokenizer.local_files_only=True \
    llava_dataset.per_image_length="${HISTOSELECT_SELECTED_PATCH_NUM}" \
    custom_hooks.0.tokenizer.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}" \
    custom_hooks.0.tokenizer.local_files_only=True \
  "${EXTRA_ARGS[@]}" \
  --local_rank 0

python xtuner/tools/evaluate_histoselect_predictions.py \
  "${OUT_DIR}/predictions.json" \
  --test-json "${TEST_JSON}" \
  --group-fields broad_category narrow_category tumor \
  --out "${OUT_DIR}/metrics.json" \
  --csv-out "${OUT_DIR}/metrics_by_category.csv"
