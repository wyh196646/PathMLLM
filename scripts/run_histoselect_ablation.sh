#!/usr/bin/env bash
set -uo pipefail

# ===============================================================
# HistoSelect grid ablation driver.
#
# It trains every grid point on GPUs 0-3, evaluates the trained checkpoint,
# and summarizes all results into CSV files.
#
# Main outputs:
#   /data/yuhaowang/WSILLM/HistoSelect/ablation/<ablation_name>/<run_name>/
#     train/                  DeepSpeed checkpoints and train logs
#     eval/                   predictions.json, metrics.json, metrics CSV
#     logs/                   captured train/eval stdout
#     run_config.json         resolved hyper-parameters
#   /data/.../<ablation_name>/ablation_summary.csv
#   /data/.../<ablation_name>/ablation_category_metrics.csv
# ===============================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

WSILLM_DATA_ROOT="${WSILLM_DATA_ROOT:-/data/yuhaowang/WSILLM}"
HISTOSELECT_OUTPUT_ROOT="${HISTOSELECT_OUTPUT_ROOT:-${WSILLM_DATA_ROOT}/HistoSelect}"
HISTOSELECT_ABLATION_NAME="${HISTOSELECT_ABLATION_NAME:-diagnosis_grid_$(date +%Y%m%d_%H%M%S)}"
HISTOSELECT_ABLATION_ROOT="${HISTOSELECT_ABLATION_ROOT:-${HISTOSELECT_OUTPUT_ROOT}/ablation/${HISTOSELECT_ABLATION_NAME}}"

HISTOSELECT_ABLATION_PATCH_GRID="${HISTOSELECT_ABLATION_PATCH_GRID:-512 768}"
HISTOSELECT_ABLATION_ROLLOUT_GRID="${HISTOSELECT_ABLATION_ROLLOUT_GRID:-4 8}"
HISTOSELECT_ABLATION_RL_WEIGHT_GRID="${HISTOSELECT_ABLATION_RL_WEIGHT_GRID:-0.5 1.0 2.0}"
HISTOSELECT_ABLATION_ATTN_DIM_GRID="${HISTOSELECT_ABLATION_ATTN_DIM_GRID:-512}"
HISTOSELECT_ABLATION_LONGNET_GRID="${HISTOSELECT_ABLATION_LONGNET_GRID:-False}"

HISTOSELECT_ABLATION_TRAIN_GPUS="${HISTOSELECT_ABLATION_TRAIN_GPUS:-0,1,2,3}"
HISTOSELECT_ABLATION_EVAL_GPUS="${HISTOSELECT_ABLATION_EVAL_GPUS:-0}"
HISTOSELECT_ABLATION_BASE_PORT="${HISTOSELECT_ABLATION_BASE_PORT:-29640}"
HISTOSELECT_ABLATION_MAX_EPOCHS="${HISTOSELECT_ABLATION_MAX_EPOCHS:-3}"
HISTOSELECT_ABLATION_MAX_ITERS="${HISTOSELECT_ABLATION_MAX_ITERS:-}"
HISTOSELECT_ABLATION_SAVE_STEPS="${HISTOSELECT_ABLATION_SAVE_STEPS:-1000}"
HISTOSELECT_ABLATION_NUM_WORKERS="${HISTOSELECT_ABLATION_NUM_WORKERS:-4}"
HISTOSELECT_ABLATION_CPU_THREADS="${HISTOSELECT_ABLATION_CPU_THREADS:-8}"
HISTOSELECT_ABLATION_NCCL_CHECK="${HISTOSELECT_ABLATION_NCCL_CHECK:-1}"
HISTOSELECT_ABLATION_SKIP_EXISTING="${HISTOSELECT_ABLATION_SKIP_EXISTING:-1}"
HISTOSELECT_ABLATION_RUN_TRAIN="${HISTOSELECT_ABLATION_RUN_TRAIN:-1}"
HISTOSELECT_ABLATION_RUN_EVAL="${HISTOSELECT_ABLATION_RUN_EVAL:-1}"
HISTOSELECT_ABLATION_DRY_RUN="${HISTOSELECT_ABLATION_DRY_RUN:-0}"
HISTOSELECT_ABLATION_CONTINUE_ON_ERROR="${HISTOSELECT_ABLATION_CONTINUE_ON_ERROR:-1}"
HISTOSELECT_ABLATION_ALLOW_PARTIAL="${HISTOSELECT_ABLATION_ALLOW_PARTIAL:-1}"

IFS=',' read -r -a _train_gpu_list <<< "${HISTOSELECT_ABLATION_TRAIN_GPUS}"
HISTOSELECT_ABLATION_NPROC="${HISTOSELECT_ABLATION_NPROC:-${#_train_gpu_list[@]}}"

read -r -a PATCH_GRID <<< "${HISTOSELECT_ABLATION_PATCH_GRID}"
read -r -a ROLLOUT_GRID <<< "${HISTOSELECT_ABLATION_ROLLOUT_GRID}"
read -r -a RL_WEIGHT_GRID <<< "${HISTOSELECT_ABLATION_RL_WEIGHT_GRID}"
read -r -a ATTN_DIM_GRID <<< "${HISTOSELECT_ABLATION_ATTN_DIM_GRID}"
read -r -a LONGNET_GRID <<< "${HISTOSELECT_ABLATION_LONGNET_GRID}"

mkdir -p "${HISTOSELECT_ABLATION_ROOT}"

sanitize_name() {
  local value="$1"
  value="${value//./p}"
  value="${value//-/m}"
  value="${value//[^A-Za-z0-9_]/_}"
  printf '%s' "${value}"
}

latest_checkpoint() {
  local train_dir="$1"
  find "${train_dir}" -maxdepth 1 -type d -name 'iter_*.pth' 2>/dev/null \
    | sort -V \
    | tail -n 1
}

write_run_config() {
  local config_path="$1"
  CONFIG_PATH="${config_path}" python - <<'PY'
import json
import os

keys = [
    'run_name', 'status', 'checkpoint', 'selected_patch_num', 'rollout_num',
    'rollout_batch_size', 'selector_rl_weight', 'selector_attn_dim',
    'enable_long_net', 'max_epochs', 'max_iters', 'train_gpus', 'eval_gpus',
    'train_dir', 'eval_dir', 'log_dir'
]
data = {key: os.environ.get(key.upper(), '') for key in keys}
with open(os.environ['CONFIG_PATH'], 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2)
PY
}

cat > "${HISTOSELECT_ABLATION_ROOT}/grid.tsv" <<EOF
selected_patch_num	rollout_num	selector_rl_weight	selector_attn_dim	enable_long_net
EOF

run_index=0
failures=0

for selected_patch_num in "${PATCH_GRID[@]}"; do
  for rollout_num in "${ROLLOUT_GRID[@]}"; do
    for selector_rl_weight in "${RL_WEIGHT_GRID[@]}"; do
      for selector_attn_dim in "${ATTN_DIM_GRID[@]}"; do
        for enable_long_net in "${LONGNET_GRID[@]}"; do
          rollout_batch_size="${HISTOSELECT_ABLATION_ROLLOUT_BATCH_SIZE:-${rollout_num}}"
          safe_rl="$(sanitize_name "${selector_rl_weight}")"
          safe_long="$(sanitize_name "${enable_long_net}")"
          run_name="patch${selected_patch_num}_rollout${rollout_num}_rl${safe_rl}_attn${selector_attn_dim}_long${safe_long}"
          run_dir="${HISTOSELECT_ABLATION_ROOT}/${run_name}"
          train_dir="${run_dir}/train"
          eval_dir="${run_dir}/eval"
          log_dir="${run_dir}/logs"
          mkdir -p "${train_dir}" "${eval_dir}" "${log_dir}"

          printf '%s\t%s\t%s\t%s\t%s\n' \
            "${selected_patch_num}" "${rollout_num}" "${selector_rl_weight}" \
            "${selector_attn_dim}" "${enable_long_net}" \
            >> "${HISTOSELECT_ABLATION_ROOT}/grid.tsv"

          checkpoint="$(latest_checkpoint "${train_dir}")"
          status="pending"
          export RUN_NAME="${run_name}" STATUS="${status}" CHECKPOINT="${checkpoint}"
          export SELECTED_PATCH_NUM="${selected_patch_num}"
          export ROLLOUT_NUM="${rollout_num}"
          export ROLLOUT_BATCH_SIZE="${rollout_batch_size}"
          export SELECTOR_RL_WEIGHT="${selector_rl_weight}"
          export SELECTOR_ATTN_DIM="${selector_attn_dim}"
          export ENABLE_LONG_NET="${enable_long_net}"
          export MAX_EPOCHS="${HISTOSELECT_ABLATION_MAX_EPOCHS}"
          export MAX_ITERS="${HISTOSELECT_ABLATION_MAX_ITERS}"
          export TRAIN_GPUS="${HISTOSELECT_ABLATION_TRAIN_GPUS}"
          export EVAL_GPUS="${HISTOSELECT_ABLATION_EVAL_GPUS}"
          export TRAIN_DIR="${train_dir}" EVAL_DIR="${eval_dir}" LOG_DIR="${log_dir}"
          write_run_config "${run_dir}/run_config.json"

          echo "================================================================"
          echo "[Ablation ${run_index}] ${run_name}"
          echo "  train_dir=${train_dir}"
          echo "  eval_dir=${eval_dir}"

          if [[ "${HISTOSELECT_ABLATION_DRY_RUN}" == "1" ]]; then
            {
              echo "[dry-run] ${run_name}"
              echo "  train GPUs: ${HISTOSELECT_ABLATION_TRAIN_GPUS}"
              echo "  eval GPUs:  ${HISTOSELECT_ABLATION_EVAL_GPUS}"
              echo "  selected_patch_num=${selected_patch_num}"
              echo "  rollout_num=${rollout_num}"
              echo "  rollout_batch_size=${rollout_batch_size}"
              echo "  selector_rl_weight=${selector_rl_weight}"
              echo "  selector_attn_dim=${selector_attn_dim}"
              echo "  enable_long_net=${enable_long_net}"
            } | tee "${log_dir}/dry_run.log"
            status="dry_run"
            export STATUS="${status}" CHECKPOINT=""
            write_run_config "${run_dir}/run_config.json"
            run_index=$((run_index + 1))
            continue
          fi

          if [[ "${HISTOSELECT_ABLATION_SKIP_EXISTING}" == "1" && -f "${eval_dir}/metrics.json" ]]; then
            echo "Skip existing evaluated run: ${run_name}"
            status="complete"
            export STATUS="${status}" CHECKPOINT="${checkpoint}"
            write_run_config "${run_dir}/run_config.json"
            run_index=$((run_index + 1))
            continue
          fi

          if [[ "${HISTOSELECT_ABLATION_RUN_TRAIN}" == "1" ]]; then
            if [[ "${HISTOSELECT_ABLATION_SKIP_EXISTING}" == "1" && -n "${checkpoint}" ]]; then
              echo "Reuse existing checkpoint: ${checkpoint}"
            else
              echo "Start training ${run_name}"
              (
                export CUDA_VISIBLE_DEVICES="${HISTOSELECT_ABLATION_TRAIN_GPUS}"
                export NPROC_PER_NODE="${HISTOSELECT_ABLATION_NPROC}"
                export PORT="$((HISTOSELECT_ABLATION_BASE_PORT + run_index))"
                export WORK_DIR="${train_dir}"
                export HISTOSELECT_SELECTED_PATCH_NUM="${selected_patch_num}"
                export HISTOSELECT_ROLLOUT_NUM="${rollout_num}"
                export HISTOSELECT_ROLLOUT_BATCH_SIZE="${rollout_batch_size}"
                export HISTOSELECT_SELECTOR_RL_WEIGHT="${selector_rl_weight}"
                export HISTOSELECT_SELECTOR_ATTN_DIM="${selector_attn_dim}"
                export HISTOSELECT_ENABLE_LONG_NET="${enable_long_net}"
                export HISTOSELECT_MAX_EPOCHS="${HISTOSELECT_ABLATION_MAX_EPOCHS}"
                export HISTOSELECT_MAX_ITERS="${HISTOSELECT_ABLATION_MAX_ITERS}"
                export HISTOSELECT_SAVE_STEPS="${HISTOSELECT_ABLATION_SAVE_STEPS}"
                export HISTOSELECT_NUM_WORKERS="${HISTOSELECT_ABLATION_NUM_WORKERS}"
                export HISTOSELECT_CPU_THREADS="${HISTOSELECT_ABLATION_CPU_THREADS}"
                export HISTOSELECT_NCCL_CHECK="${HISTOSELECT_ABLATION_NCCL_CHECK}"
                export HISTOSELECT_SELECTION_LOG_PATH="${run_dir}/selection.txt"
                bash scripts/histoselect_training.sh
              ) 2>&1 | tee "${log_dir}/train.log"
              train_status="${PIPESTATUS[0]}"
              if [[ "${train_status}" -ne 0 ]]; then
                echo "Training failed for ${run_name} with status ${train_status}" >&2
                failures=$((failures + 1))
                status="train_failed"
                export STATUS="${status}" CHECKPOINT=""
                write_run_config "${run_dir}/run_config.json"
                if [[ "${HISTOSELECT_ABLATION_CONTINUE_ON_ERROR}" != "1" ]]; then
                  exit "${train_status}"
                fi
                run_index=$((run_index + 1))
                continue
              fi
              checkpoint="$(latest_checkpoint "${train_dir}")"
            fi
          fi

          if [[ -z "${checkpoint}" ]]; then
            checkpoint="$(latest_checkpoint "${train_dir}")"
          fi
          if [[ -z "${checkpoint}" ]]; then
            echo "No checkpoint found for ${run_name}" >&2
            failures=$((failures + 1))
            status="no_checkpoint"
            export STATUS="${status}" CHECKPOINT=""
            write_run_config "${run_dir}/run_config.json"
            if [[ "${HISTOSELECT_ABLATION_CONTINUE_ON_ERROR}" != "1" ]]; then
              exit 3
            fi
            run_index=$((run_index + 1))
            continue
          fi

          if [[ "${HISTOSELECT_ABLATION_RUN_EVAL}" == "1" ]]; then
            if [[ "${HISTOSELECT_ABLATION_SKIP_EXISTING}" == "1" && -f "${eval_dir}/metrics.json" ]]; then
              echo "Reuse existing metrics: ${eval_dir}/metrics.json"
            else
              echo "Start evaluation ${run_name} with ${checkpoint}"
              (
                export CUDA_VISIBLE_DEVICES="${HISTOSELECT_ABLATION_EVAL_GPUS}"
                export CKPT="${checkpoint}"
                export OUT_DIR="${eval_dir}"
                export WORK_DIR="${eval_dir}/work_dir"
                export HISTOSELECT_SELECTED_PATCH_NUM="${selected_patch_num}"
                export HISTOSELECT_SELECTOR_ATTN_DIM="${selector_attn_dim}"
                export HISTOSELECT_ENABLE_LONG_NET="${enable_long_net}"
                bash scripts/histoselect_testing.sh
              ) 2>&1 | tee "${log_dir}/eval.log"
              eval_status="${PIPESTATUS[0]}"
              if [[ "${eval_status}" -ne 0 ]]; then
                echo "Evaluation failed for ${run_name} with status ${eval_status}" >&2
                failures=$((failures + 1))
                status="eval_failed"
                export STATUS="${status}" CHECKPOINT="${checkpoint}"
                write_run_config "${run_dir}/run_config.json"
                if [[ "${HISTOSELECT_ABLATION_CONTINUE_ON_ERROR}" != "1" ]]; then
                  exit "${eval_status}"
                fi
                run_index=$((run_index + 1))
                continue
              fi
            fi
          fi

          status="complete"
          export STATUS="${status}" CHECKPOINT="${checkpoint}"
          write_run_config "${run_dir}/run_config.json"
          run_index=$((run_index + 1))
        done
      done
    done
  done
done

if compgen -G "${HISTOSELECT_ABLATION_ROOT}/*/eval/metrics.json" >/dev/null; then
  python xtuner/tools/summarize_histoselect_ablation.py \
    "${HISTOSELECT_ABLATION_ROOT}" \
    --out-summary "${HISTOSELECT_ABLATION_ROOT}/ablation_summary.csv" \
    --out-category "${HISTOSELECT_ABLATION_ROOT}/ablation_category_metrics.csv"
else
  echo "No metrics.json files found under ${HISTOSELECT_ABLATION_ROOT}; skip summary." >&2
fi

echo "Ablation root: ${HISTOSELECT_ABLATION_ROOT}"
echo "Failures: ${failures}"
if [[ "${failures}" -gt 0 && "${HISTOSELECT_ABLATION_ALLOW_PARTIAL}" != "1" ]]; then
  exit 1
fi
