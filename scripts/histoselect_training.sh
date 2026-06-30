#!/usr/bin/env bash
set -euo pipefail

# ===============================================================
# HistoSelect main-method training.
#
# Config: configs/histoselect/stage_2_selector.py
#   - Switch dataset by editing DATASET = 'wsi-llava' or 'slidechat'.
#   - Eff batch = 8 (per-device B=1, accum=2, 4 GPU).
#
# Override defaults via env vars:
#   CONFIG, DEEPSPEED_CONFIG, WORK_DIR, CUDA_VISIBLE_DEVICES, NPROC_PER_NODE, PORT
#   HISTOSELECT_DATASET, HISTOSELECT_SELECTED_PATCH_NUM, HISTOSELECT_ROLLOUT_NUM
#   HISTOSELECT_ROLLOUT_BATCH_SIZE, HISTOSELECT_GRAD_ACCUM
#   HISTOSELECT_NUM_WORKERS, HISTOSELECT_PREFETCH_FACTOR, HISTOSELECT_CPU_THREADS
#   HISTOSELECT_CSV, HISTOSELECT_QEMB_SOURCE, HISTOSELECT_AUTO_PREPARE
#   HISTOSELECT_PREFLIGHT_ONLY, HISTOSELECT_NCCL_CHECK
#   HISTOSELECT_SELECTION_LOG, HISTOSELECT_SELECTION_STDOUT, HISTOSELECT_SELECTION_FILE
#   HISTOSELECT_SELECTION_LOG_PATH
#   HISTOSELECT_MAX_ITERS (optional smoke-test override)
# ===============================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG="${CONFIG:-xtuner/configs/histoselect/stage_2_selector.py}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-xtuner/configs/deepspeed/deepspeed_zero2.json}"
WSILLM_DATA_ROOT="${WSILLM_DATA_ROOT:-/data/yuhaowang/WSILLM}"
HISTOSELECT_OUTPUT_ROOT="${HISTOSELECT_OUTPUT_ROOT:-${WSILLM_DATA_ROOT}/HistoSelect}"
WORK_DIR="${WORK_DIR:-${HISTOSELECT_OUTPUT_ROOT}/work_dirs/histoselect_run}"
HISTOSELECT_SELECTION_LOG_PATH="${HISTOSELECT_SELECTION_LOG_PATH:-${WORK_DIR}/selection.txt}"
HISTOSELECT_DATA_ROOT="${HISTOSELECT_DATA_ROOT:-${WSILLM_DATA_ROOT}/HistoSelect/instruct}"
HISTOSELECT_FEATURE_ROOT="${HISTOSELECT_FEATURE_ROOT:-${WSILLM_DATA_ROOT}/Processed-WSI/Slidebench-TCGA-CLAM/feature}"
HISTOSELECT_WEAK_LABEL_ROOT="${HISTOSELECT_WEAK_LABEL_ROOT:-${WSILLM_DATA_ROOT}/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels}"
HISTOSELECT_STAGE2_INIT="${HISTOSELECT_STAGE2_INIT:-/data/yuhaowang/huggingface/stage2_pth}"
HISTOSELECT_LLM_PATH="${HISTOSELECT_LLM_PATH:-/data/yuhaowang/huggingface/Qwen2.5-7B-Instruct}"
HISTOSELECT_LLM_INIT_FROM_CONFIG="${HISTOSELECT_LLM_INIT_FROM_CONFIG:-1}"
HISTOSELECT_FEATURE_IDENTIFIER="${HISTOSELECT_FEATURE_IDENTIFIER:-}"
HISTOSELECT_DATASET="${HISTOSELECT_DATASET:-wsi-llava}"
HISTOSELECT_BATCH_SIZE="${HISTOSELECT_BATCH_SIZE:-1}"
HISTOSELECT_SELECTED_PATCH_NUM="${HISTOSELECT_SELECTED_PATCH_NUM:-512}"
HISTOSELECT_ROLLOUT_NUM="${HISTOSELECT_ROLLOUT_NUM:-4}"
HISTOSELECT_ROLLOUT_BATCH_SIZE="${HISTOSELECT_ROLLOUT_BATCH_SIZE:-${HISTOSELECT_ROLLOUT_NUM}}"
HISTOSELECT_GRAD_ACCUM="${HISTOSELECT_GRAD_ACCUM:-2}"
HISTOSELECT_SELECTOR_RL_WEIGHT="${HISTOSELECT_SELECTOR_RL_WEIGHT:-1.0}"
HISTOSELECT_SELECTOR_ATTN_DIM="${HISTOSELECT_SELECTOR_ATTN_DIM:-512}"
HISTOSELECT_ENABLE_LONG_NET="${HISTOSELECT_ENABLE_LONG_NET:-False}"
HISTOSELECT_NUM_WORKERS="${HISTOSELECT_NUM_WORKERS:-4}"
HISTOSELECT_PREFETCH_FACTOR="${HISTOSELECT_PREFETCH_FACTOR:-4}"
HISTOSELECT_PERSISTENT_WORKERS="${HISTOSELECT_PERSISTENT_WORKERS:-True}"
HISTOSELECT_PIN_MEMORY="${HISTOSELECT_PIN_MEMORY:-True}"
HISTOSELECT_CPU_THREADS="${HISTOSELECT_CPU_THREADS:-8}"
HISTOSELECT_TQDM="${HISTOSELECT_TQDM:-True}"
HISTOSELECT_TQDM_INTERVAL="${HISTOSELECT_TQDM_INTERVAL:-1}"
HISTOSELECT_LOG_INTERVAL="${HISTOSELECT_LOG_INTERVAL:-10}"
HISTOSELECT_MAX_EPOCHS="${HISTOSELECT_MAX_EPOCHS:-3}"
HISTOSELECT_MAX_ITERS="${HISTOSELECT_MAX_ITERS:-}"
HISTOSELECT_SAVE_STEPS="${HISTOSELECT_SAVE_STEPS:-1000}"
HISTOSELECT_CLUSTER_TEXT_FIELDS="${HISTOSELECT_CLUSTER_TEXT_FIELDS:-${REPO_ROOT}/xtuner/configs/histoselect/cluster_text_fields.json}"
HISTOSELECT_CSV="${HISTOSELECT_CSV:-${REPO_ROOT}/SlideBench-VQA-TCGA.csv}"
HISTOSELECT_QEMB_SOURCE="${HISTOSELECT_QEMB_SOURCE:-${REPO_ROOT}/SlideBench-VQA_question_embeddings.pt}"
HISTOSELECT_AUTO_PREPARE="${HISTOSELECT_AUTO_PREPARE:-1}"
HISTOSELECT_TRAIN_RATIO="${HISTOSELECT_TRAIN_RATIO:-0.9}"
HISTOSELECT_PREFLIGHT_H5_SAMPLES="${HISTOSELECT_PREFLIGHT_H5_SAMPLES:-32}"
HISTOSELECT_PREFLIGHT_ONLY="${HISTOSELECT_PREFLIGHT_ONLY:-0}"
HISTOSELECT_NCCL_CHECK="${HISTOSELECT_NCCL_CHECK:-1}"
HISTOSELECT_DISABLE_NCCL_NVLS="${HISTOSELECT_DISABLE_NCCL_NVLS:-1}"
HISTOSELECT_TRANSFORMERS_OFFLINE="${HISTOSELECT_TRANSFORMERS_OFFLINE:-1}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_HOME="${HF_HOME:-/data/yuhaowang/huggingface/.cache}"
HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"

if [[ "${HISTOSELECT_DATASET}" == "wsi-llava" ]]; then
  DEFAULT_TRAIN_JSON="${HISTOSELECT_DATA_ROOT}/stage_2_vqa_selector_wsi-llava/train_merge_cleaned.json"
  DEFAULT_QEMB="${WSILLM_DATA_ROOT}/HistoSelect/embeddings/train_question_embeddings.pt"
elif [[ "${HISTOSELECT_DATASET}" == "slidechat" ]]; then
  DEFAULT_TRAIN_JSON="${HISTOSELECT_DATA_ROOT}/stage_2_vqa_selector_slidechat/SlideInstruct_train_stage2_vqa.json"
  DEFAULT_QEMB="${WSILLM_DATA_ROOT}/HistoSelect/embeddings/SlideChat_train_question_embeddings.pt"
else
  echo "Unknown HISTOSELECT_DATASET=${HISTOSELECT_DATASET}; expected wsi-llava or slidechat" >&2
  exit 2
fi

if [[ "${HISTOSELECT_BATCH_SIZE}" != "1" ]]; then
  cat >&2 <<EOF
Current Cluster-RL selector training expects per-device batch_size=1.
To use more 96GB GPU memory and speed up training, increase:

  HISTOSELECT_ROLLOUT_NUM=8 or 16
  HISTOSELECT_ROLLOUT_BATCH_SIZE=\${HISTOSELECT_ROLLOUT_NUM}

instead of HISTOSELECT_BATCH_SIZE.
EOF
  exit 2
fi

HISTOSELECT_TRAIN_JSON="${HISTOSELECT_TRAIN_JSON:-${DATA_PATH:-${DEFAULT_TRAIN_JSON}}}"
HISTOSELECT_QUESTION_EMBEDDING_PATH="${HISTOSELECT_QUESTION_EMBEDDING_PATH:-${QEMB:-${DEFAULT_QEMB}}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
  NPROC_PER_NODE="${#GPU_LIST[@]}"
fi
PORT="${PORT:-29540}"
if [[ "${HISTOSELECT_DISABLE_NCCL_NVLS}" == "1" ]]; then
  export NCCL_NVLS_ENABLE=0
else
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${HISTOSELECT_CPU_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${HISTOSELECT_CPU_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${HISTOSELECT_CPU_THREADS}}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_ENDPOINT HF_HOME HUGGINGFACE_HUB_CACHE HISTOSELECT_SELECTION_LOG_PATH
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

Local Qwen model is not ready, so training is stopped before Transformers can
try to download from HuggingFace.

For stage2 warmstart training, this directory only needs Qwen config/tokenizer
files because the model structure is initialized from config and weights are
loaded from HISTOSELECT_STAGE2_INIT=${HISTOSELECT_STAGE2_INIT}.

If you want a complete local base model, download it through the mirror:

  HF_ENDPOINT=https://hf-mirror.com \\
  LOCAL_DIR=${HISTOSELECT_LLM_PATH} \\
  bash scripts/download_qwen25_7b.sh

Then rerun scripts/histoselect_training.sh.
EOF
  exit 2
fi

if [[ "${HISTOSELECT_AUTO_PREPARE}" == "1" && "${HISTOSELECT_DATASET}" == "wsi-llava" ]]; then
  if [[ ! -f "${HISTOSELECT_TRAIN_JSON}" || ! -f "${HISTOSELECT_QUESTION_EMBEDDING_PATH}" ]]; then
    if [[ -f "${HISTOSELECT_CSV}" ]]; then
      echo "Preparing SlideBench/HistoSelect JSON under ${WSILLM_DATA_ROOT}/HistoSelect ..."
      python data_preprocessing/prepare_slidebench_histoselect.py \
        --csv "${HISTOSELECT_CSV}" \
        --output-root "${WSILLM_DATA_ROOT}/HistoSelect" \
        --feature-root "${HISTOSELECT_FEATURE_ROOT}" \
        --weak-label-root "${HISTOSELECT_WEAK_LABEL_ROOT}" \
        --dataset-dir "stage_2_vqa_selector_wsi-llava" \
        --train-ratio "${HISTOSELECT_TRAIN_RATIO}" \
        --embedding-in "${HISTOSELECT_QEMB_SOURCE}" \
        --embedding-out "${HISTOSELECT_QUESTION_EMBEDDING_PATH}" \
        --test-embedding-out "${WSILLM_DATA_ROOT}/HistoSelect/embeddings/wsi-llava_test_question_embeddings.pt"
    else
      echo "Auto-prepare skipped because CSV is missing: ${HISTOSELECT_CSV}" >&2
    fi
  fi
fi

missing=0
for required_dir in "${HISTOSELECT_FEATURE_ROOT}" "${HISTOSELECT_WEAK_LABEL_ROOT}"; do
  if [[ ! -d "${required_dir}" ]]; then
    echo "Missing directory: ${required_dir}" >&2
    missing=1
  fi
done
for required_file in "${HISTOSELECT_TRAIN_JSON}" "${HISTOSELECT_QUESTION_EMBEDDING_PATH}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing file: ${required_file}" >&2
    missing=1
  fi
done
if [[ ! -e "${HISTOSELECT_STAGE2_INIT}" ]]; then
  echo "Missing stage-2 warmstart: ${HISTOSELECT_STAGE2_INIT}" >&2
  missing=1
fi
if [[ "${missing}" -ne 0 ]]; then
  cat >&2 <<EOF

Preflight failed. Current resolved paths:
  HISTOSELECT_DATASET=${HISTOSELECT_DATASET}
  HISTOSELECT_TRAIN_JSON=${HISTOSELECT_TRAIN_JSON}
  HISTOSELECT_QUESTION_EMBEDDING_PATH=${HISTOSELECT_QUESTION_EMBEDDING_PATH}
  HISTOSELECT_FEATURE_ROOT=${HISTOSELECT_FEATURE_ROOT}
  HISTOSELECT_WEAK_LABEL_ROOT=${HISTOSELECT_WEAK_LABEL_ROOT}
  HISTOSELECT_STAGE2_INIT=${HISTOSELECT_STAGE2_INIT}
  HISTOSELECT_LLM_PATH=${HISTOSELECT_LLM_PATH}
  HISTOSELECT_LLM_INIT_FROM_CONFIG=${HISTOSELECT_LLM_INIT_FROM_CONFIG}
  HISTOSELECT_ROLLOUT_NUM=${HISTOSELECT_ROLLOUT_NUM}
  HISTOSELECT_ROLLOUT_BATCH_SIZE=${HISTOSELECT_ROLLOUT_BATCH_SIZE}
  HISTOSELECT_GRAD_ACCUM=${HISTOSELECT_GRAD_ACCUM}
  HISTOSELECT_MAX_EPOCHS=${HISTOSELECT_MAX_EPOCHS}
  HISTOSELECT_MAX_ITERS=${HISTOSELECT_MAX_ITERS:-<unset>}
  HISTOSELECT_NUM_WORKERS=${HISTOSELECT_NUM_WORKERS}
  HISTOSELECT_CPU_THREADS=${HISTOSELECT_CPU_THREADS}
  HISTOSELECT_CSV=${HISTOSELECT_CSV}
  HISTOSELECT_QEMB_SOURCE=${HISTOSELECT_QEMB_SOURCE}

Set HISTOSELECT_TRAIN_JSON and HISTOSELECT_QUESTION_EMBEDDING_PATH if your
instruction JSON or question embeddings are stored elsewhere.
EOF
  exit 2
fi

python xtuner/tools/check_histoselect_data.py \
  --json "${HISTOSELECT_TRAIN_JSON}" \
  --question-embedding-path "${HISTOSELECT_QUESTION_EMBEDDING_PATH}" \
  --feature-root "${HISTOSELECT_FEATURE_ROOT}" \
  --weak-label-root "${HISTOSELECT_WEAK_LABEL_ROOT}" \
  --feature-identifier "${HISTOSELECT_FEATURE_IDENTIFIER}" \
  --cluster-text-fields-json "${HISTOSELECT_CLUSTER_TEXT_FIELDS}" \
  --max-h5-samples "${HISTOSELECT_PREFLIGHT_H5_SAMPLES}"

if [[ "${HISTOSELECT_NCCL_CHECK}" == "1" && "${NPROC_PER_NODE}" -gt 1 ]]; then
  NCCL_CHECK_CODE="import os, torch, torch.distributed as dist; local_rank=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local_rank); dist.init_process_group('nccl'); x=torch.tensor([local_rank], device='cuda'); dist.broadcast(x, src=0); print(f'nccl-check rank={local_rank} value={int(x.item())}', flush=True); dist.destroy_process_group()"
  torchrun \
    --standalone \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --no-python \
    python -c "${NCCL_CHECK_CODE}"
fi

if [[ "${HISTOSELECT_PREFLIGHT_ONLY}" == "1" ]]; then
  echo "HISTOSELECT_PREFLIGHT_ONLY=1, data/NCCL preflight passed; skip training."
  exit 0
fi

CFG_OPTIONS=(
  data_path="${HISTOSELECT_TRAIN_JSON}"
  question_embedding_path="${HISTOSELECT_QUESTION_EMBEDDING_PATH}"
  pretrained_pth="${HISTOSELECT_STAGE2_INIT}"
  model.pretrained_pth="${HISTOSELECT_STAGE2_INIT}"
  HISTOSELECT_LLM_PATH="${HISTOSELECT_LLM_PATH}"
  llm_name_or_path="${HISTOSELECT_LLM_PATH}"
  HISTOSELECT_FEATURE_ROOT="${HISTOSELECT_FEATURE_ROOT}"
  HISTOSELECT_WEAK_LABEL_ROOT="${HISTOSELECT_WEAK_LABEL_ROOT}"
  HISTOSELECT_FEATURE_IDENTIFIER="${HISTOSELECT_FEATURE_IDENTIFIER}"
  selected_patch_num="${HISTOSELECT_SELECTED_PATCH_NUM}"
  rollout_num="${HISTOSELECT_ROLLOUT_NUM}"
  rollout_batch_size="${HISTOSELECT_ROLLOUT_BATCH_SIZE}"
  selector_rl_weight="${HISTOSELECT_SELECTOR_RL_WEIGHT}"
  selector_attn_dim="${HISTOSELECT_SELECTOR_ATTN_DIM}"
  enable_long_net="${HISTOSELECT_ENABLE_LONG_NET}"
  per_image_length="${HISTOSELECT_SELECTED_PATCH_NUM}"
  batch_size="${HISTOSELECT_BATCH_SIZE}"
  accumulative_counts="${HISTOSELECT_GRAD_ACCUM}"
  dataloader_num_workers="${HISTOSELECT_NUM_WORKERS}"
  dataloader_prefetch_factor="${HISTOSELECT_PREFETCH_FACTOR}"
  dataloader_persistent_workers="${HISTOSELECT_PERSISTENT_WORKERS}"
  max_epochs="${HISTOSELECT_MAX_EPOCHS}"
  save_steps="${HISTOSELECT_SAVE_STEPS}"
  enable_tqdm="${HISTOSELECT_TQDM}"
  tqdm_interval="${HISTOSELECT_TQDM_INTERVAL}"
  log_interval="${HISTOSELECT_LOG_INTERVAL}"
  model.selected_patch_num="${HISTOSELECT_SELECTED_PATCH_NUM}"
  model.rollout_num="${HISTOSELECT_ROLLOUT_NUM}"
  model.rollout_batch_size="${HISTOSELECT_ROLLOUT_BATCH_SIZE}"
  model.selector_rl_weight="${HISTOSELECT_SELECTOR_RL_WEIGHT}"
  model.selector_attn_dim="${HISTOSELECT_SELECTOR_ATTN_DIM}"
  model.enable_long_net="${HISTOSELECT_ENABLE_LONG_NET}"
  model.llm.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}"
  model.llm.local_files_only=True
  model.llm.init_from_config="${HISTOSELECT_LLM_INIT_FROM_CONFIG}"
  tokenizer.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}"
  tokenizer.local_files_only=True
  llava_dataset.data_path="${HISTOSELECT_TRAIN_JSON}"
  llava_dataset.question_embedding_path="${HISTOSELECT_QUESTION_EMBEDDING_PATH}"
  llava_dataset.tokenizer.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}"
  llava_dataset.tokenizer.local_files_only=True
  llava_dataset.image_feature_prefix="${HISTOSELECT_FEATURE_ROOT}"
  llava_dataset.weak_label_prefix="${HISTOSELECT_WEAK_LABEL_ROOT}"
  llava_dataset.identifier="${HISTOSELECT_FEATURE_IDENTIFIER}"
  llava_dataset.per_image_length="${HISTOSELECT_SELECTED_PATCH_NUM}"
  train_dataloader.batch_size="${HISTOSELECT_BATCH_SIZE}"
  train_dataloader.num_workers="${HISTOSELECT_NUM_WORKERS}"
  train_dataloader.prefetch_factor="${HISTOSELECT_PREFETCH_FACTOR}"
  train_dataloader.persistent_workers="${HISTOSELECT_PERSISTENT_WORKERS}"
  train_dataloader.pin_memory="${HISTOSELECT_PIN_MEMORY}"
  optim_wrapper.accumulative_counts="${HISTOSELECT_GRAD_ACCUM}"
  train_cfg.max_epochs="${HISTOSELECT_MAX_EPOCHS}"
  default_hooks.checkpoint.interval="${HISTOSELECT_SAVE_STEPS}"
  default_hooks.logger.interval="${HISTOSELECT_LOG_INTERVAL}"
  custom_hooks.1.enabled="${HISTOSELECT_TQDM}"
  custom_hooks.1.interval="${HISTOSELECT_TQDM_INTERVAL}"
  custom_hooks.0.tokenizer.pretrained_model_name_or_path="${HISTOSELECT_LLM_PATH}"
  custom_hooks.0.tokenizer.local_files_only=True
)

if [[ -n "${HISTOSELECT_MAX_ITERS}" ]]; then
  CFG_OPTIONS+=(
    train_cfg.max_epochs=None
    train_cfg.max_iters="${HISTOSELECT_MAX_ITERS}"
    param_scheduler.0.by_epoch=False
    param_scheduler.0.convert_to_iter_based=False
    param_scheduler.0.end="${HISTOSELECT_MAX_ITERS}"
  )
fi

torchrun \
  --nnodes=1 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr=127.0.0.1 \
  --master_port="${PORT}" \
  xtuner/tools/train.py \
  "${CONFIG}" \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --work-dir "${WORK_DIR}" \
  --cfg-options "${CFG_OPTIONS[@]}" \
  --launcher pytorch
