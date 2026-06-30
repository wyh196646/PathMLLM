# HistoSelect Cluster-RL Token Selector

This repo is configured for your HistoSelect-style WSI selector training on:

```text
/home/yuhaowang/project/WSIMLLM/HistoSelect
/data/yuhaowang/WSILLM
/data/yuhaowang/huggingface
```

The implemented method uses CONCH text-aligned weak labels as cluster IDs, then trains a question-guided Cluster-RL selector. It does not use KMeans/GMM/DBSCAN.

## 1. Environment

```bash
cd /home/yuhaowang/project/WSIMLLM/HistoSelect
conda activate hest
pip install -e .
```

Check the runtime:

```bash
python -c "import torch, deepspeed, mmengine; print(torch.__version__, deepspeed.__version__, mmengine.__version__)"
```

Default local paths:

```bash
export WSILLM_DATA_ROOT=/data/yuhaowang/WSILLM
export HISTOSELECT_OUTPUT_ROOT=/data/yuhaowang/WSILLM/HistoSelect
export HISTOSELECT_LLM_PATH=/data/yuhaowang/huggingface/Qwen2.5-7B-Instruct
export HISTOSELECT_STAGE2_INIT=/data/yuhaowang/huggingface/stage2_pth
```

By default, training uses `HISTOSELECT_LLM_INIT_FROM_CONFIG=1`. Qwen is initialized from local `config.json` and tokenizer files, then loaded from the stage-2 checkpoint. It will not download `model-0000x-of-00004.safetensors`.

If a full base Qwen model is ever needed, use the mainland mirror:

```bash
HF_ENDPOINT=https://hf-mirror.com \
LOCAL_DIR=/data/yuhaowang/huggingface/Qwen2.5-7B-Instruct \
bash scripts/download_qwen25_7b.sh
```

## 2. Data Layout

Your processed data is expected here:

```text
/data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature/
  h5_files/<slide_id>.h5

/data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels/
  h5_files/<slide_id>.h5
```

Training and test JSON files:

```text
/data/yuhaowang/WSILLM/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/train_merge_cleaned.json
/data/yuhaowang/WSILLM/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/test_merge_cleaned.json
/data/yuhaowang/WSILLM/HistoSelect/embeddings/train_question_embeddings.pt
/data/yuhaowang/WSILLM/HistoSelect/embeddings/wsi-llava_test_question_embeddings.pt
```

Cluster text fields:

```text
xtuner/configs/histoselect/cluster_text_fields.json
```

## 3. Preprocessing

Your data is already preprocessed, so this section is only for rebuilding.

Patch WSI with CLAM:

```bash
python ./CLAM/create_patches_fp.py \
  --source /data/yuhaowang/WSILLM/Slidebench-TCGA \
  --save_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM \
  --patch_size 448 \
  --step_size 448 \
  --patch_level 0 \
  --seg --patch --stitch
```

Extract CONCH features:

```bash
python fast_extract_features_fp.py \
  --data_h5_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM \
  --data_slide_dir /data/yuhaowang/WSILLM/Slidebench-TCGA \
  --feat_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature \
  --slide_ext .tif \
  --model_name conch_v1 \
  --conch_ckpt_path /home/yuhaowang/project/WSIMLLM/HistoSelect/pytorch_model.bin \
  --target_patch_size 448 \
  --batch_size 2048 \
  --gpus 0,1,2,3 \
  --num_workers 96
```

Generate CONCH text-aligned weak labels:

```bash
python data_preprocessing/tissue_segmentation.py \
  --clam_h5_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM \
  --data_slide_dir /data/yuhaowang/WSILLM/Slidebench-TCGA \
  --slide_ext .tif \
  --csv_path SlideBench-VQA-TCGA.csv \
  --csv_slide_column Slide \
  --output_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels \
  --ckpt /home/yuhaowang/project/WSIMLLM/HistoSelect/pytorch_model.bin \
  --gpus 0,1,2,3 \
  --batch_size 2048 \
  --num_workers 16
```

Build deterministic train/test JSON and question embeddings:

```bash
python data_preprocessing/prepare_slidebench_histoselect.py \
  --csv SlideBench-VQA-TCGA.csv \
  --output-root /data/yuhaowang/WSILLM/HistoSelect \
  --feature-root /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature \
  --weak-label-root /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels \
  --dataset-dir stage_2_vqa_selector_wsi-llava \
  --train-ratio 0.9 \
  --embedding-in SlideBench-VQA_question_embeddings.pt \
  --embedding-out /data/yuhaowang/WSILLM/HistoSelect/embeddings/train_question_embeddings.pt \
  --test-embedding-out /data/yuhaowang/WSILLM/HistoSelect/embeddings/wsi-llava_test_question_embeddings.pt
```

## 4. Preflight Debug

Run this before training:

```bash
CUDA_VISIBLE_DEVICES=0 \
NPROC_PER_NODE=1 \
HISTOSELECT_NCCL_CHECK=0 \
HISTOSELECT_PREFLIGHT_ONLY=1 \
bash scripts/histoselect_training.sh
```

Expected status:

```text
Local model check ok
"status": "ok"
HISTOSELECT_PREFLIGHT_ONLY=1 ... skip training.
```

For manual data checking:

```bash
python xtuner/tools/check_histoselect_data.py \
  --json /data/yuhaowang/WSILLM/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/train_merge_cleaned.json \
  --question-embedding-path /data/yuhaowang/WSILLM/HistoSelect/embeddings/train_question_embeddings.pt \
  --feature-root /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature \
  --weak-label-root /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels \
  --cluster-text-fields-json xtuner/configs/histoselect/cluster_text_fields.json \
  --max-h5-samples 64
```

## 5. Training

Important: current Cluster-RL training keeps `per-device batch_size=1` because each WSI has its own cluster-balanced rollout process. To use more 96GB GPU memory, increase `HISTOSELECT_ROLLOUT_NUM` and `HISTOSELECT_ROLLOUT_BATCH_SIZE`, not dataloader batch size.

Default 4-GPU run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
WORK_DIR=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava \
bash scripts/histoselect_training.sh
```

Recommended 96GB-GPU throughput run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
WORK_DIR=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8 \
HISTOSELECT_ROLLOUT_NUM=8 \
HISTOSELECT_ROLLOUT_BATCH_SIZE=8 \
HISTOSELECT_NUM_WORKERS=4 \
HISTOSELECT_PREFETCH_FACTOR=4 \
HISTOSELECT_CPU_THREADS=8 \
HISTOSELECT_TQDM=True \
bash scripts/histoselect_training.sh
```

More aggressive 96GB run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
WORK_DIR=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout16 \
HISTOSELECT_ROLLOUT_NUM=16 \
HISTOSELECT_ROLLOUT_BATCH_SIZE=16 \
HISTOSELECT_NUM_WORKERS=6 \
HISTOSELECT_CPU_THREADS=12 \
bash scripts/histoselect_training.sh
```

If CUDA OOM happens, reduce in this order:

```text
HISTOSELECT_ROLLOUT_BATCH_SIZE: 16 -> 8 -> 4
HISTOSELECT_ROLLOUT_NUM:        16 -> 8 -> 4
```

Useful training knobs:

```bash
export HISTOSELECT_SELECTED_PATCH_NUM=512
export HISTOSELECT_ROLLOUT_NUM=8
export HISTOSELECT_ROLLOUT_BATCH_SIZE=8
export HISTOSELECT_GRAD_ACCUM=2
export HISTOSELECT_MAX_EPOCHS=3
export HISTOSELECT_SAVE_STEPS=1000
export HISTOSELECT_LOG_INTERVAL=10
export PORT=29540
```

NCCL settings are handled by the script. On this H20/NCCL environment, `NCCL_NVLS_ENABLE=0` is required to avoid early `broadcast` failures.

## 6. Ablation Experiments

The ablation driver trains every grid point on GPUs `0,1,2,3`, evaluates the
checkpoint automatically, and stores all results under:

```text
/data/yuhaowang/WSILLM/HistoSelect/ablation/<ablation_name>/
```

Each run uses nested folders:

```text
<ablation_name>/
  patch512_rollout8_rl1p0_attn512_longFalse/
    train/                  # checkpoints and train config
    eval/                   # predictions.json, metrics.json, metrics_by_category.csv
    logs/                   # captured train/eval stdout
    run_config.json
  ablation_summary.csv
  ablation_category_metrics.csv
  grid.tsv
```

Dry run to inspect the grid without training:

```bash
HISTOSELECT_ABLATION_DRY_RUN=1 \
HISTOSELECT_ABLATION_NAME=diagnosis_grid_dryrun \
bash scripts/run_histoselect_ablation.sh
```

Fast smoke ablation:

```bash
HISTOSELECT_ABLATION_NAME=debug_ablation_smoke \
HISTOSELECT_ABLATION_PATCH_GRID="512" \
HISTOSELECT_ABLATION_ROLLOUT_GRID="4" \
HISTOSELECT_ABLATION_RL_WEIGHT_GRID="1.0" \
HISTOSELECT_ABLATION_ATTN_DIM_GRID="512" \
HISTOSELECT_ABLATION_MAX_ITERS=2 \
bash scripts/run_histoselect_ablation.sh
```

Diagnosis-focused grid:

```bash
HISTOSELECT_ABLATION_NAME=diagnosis_grid_patch_rollout_rl \
HISTOSELECT_ABLATION_PATCH_GRID="512 768 1024" \
HISTOSELECT_ABLATION_ROLLOUT_GRID="4 8" \
HISTOSELECT_ABLATION_RL_WEIGHT_GRID="0.5 1.0 2.0" \
HISTOSELECT_ABLATION_ATTN_DIM_GRID="512" \
HISTOSELECT_ABLATION_LONGNET_GRID="False" \
HISTOSELECT_ABLATION_MAX_EPOCHS=3 \
HISTOSELECT_ABLATION_SAVE_STEPS=1000 \
bash scripts/run_histoselect_ablation.sh
```

Useful overrides:

```bash
export HISTOSELECT_ABLATION_TRAIN_GPUS=0,1,2,3
export HISTOSELECT_ABLATION_EVAL_GPUS=0
export HISTOSELECT_ABLATION_ROOT=/data/yuhaowang/WSILLM/HistoSelect/ablation/my_grid
export HISTOSELECT_ABLATION_SKIP_EXISTING=1
export HISTOSELECT_ABLATION_CONTINUE_ON_ERROR=1
```

Rebuild CSV summaries from finished runs:

```bash
python xtuner/tools/summarize_histoselect_ablation.py \
  /data/yuhaowang/WSILLM/HistoSelect/ablation/diagnosis_grid_patch_rollout_rl
```

Result files:

```text
ablation_summary.csv
  one row per run, including overall accuracy and Microscopy/Diagnosis/Clinical
  accuracy columns.

ablation_category_metrics.csv
  one row per run per category. It includes broad_category, narrow_category,
  and tumor grouped accuracies.

*/eval/metrics_by_category.csv
  per-run detailed category metrics.
```

## 7. Watch Progress

Interactive runs show a rank-0 tqdm bar by default.

For background training:

```bash
mkdir -p /data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8
LOG=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/train_$(date +%Y%m%d_%H%M%S).log

setsid bash -c 'cd /home/yuhaowang/project/WSIMLLM/HistoSelect && \
  CUDA_VISIBLE_DEVICES=0,1,2,3 \
  WORK_DIR=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8 \
  HISTOSELECT_ROLLOUT_NUM=8 \
  HISTOSELECT_ROLLOUT_BATCH_SIZE=8 \
  bash scripts/histoselect_training.sh' \
  > "$LOG" 2>&1 < /dev/null &

echo $! > /data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/train.pid
tail -f "$LOG"
```

Check latest iteration:

```bash
rg "Iter\\(train\\)" /data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/*.log | tail
```

Check GPU memory:

```bash
watch -n 2 nvidia-smi
```

Verbose per-sample selector logs are off by default. Enable only for debugging:

```bash
export HISTOSELECT_SELECTION_LOG=1
export HISTOSELECT_SELECTION_STDOUT=1
export HISTOSELECT_SELECTION_FILE=1
export HISTOSELECT_SELECTION_LOG_PATH=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/selection.txt
```

## 8. Inference

Choose a checkpoint:

```bash
ls -lh /data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/iter_*.pth
```

Run evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 \
CKPT=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/iter_2118.pth  \
OUT_DIR=/data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava \
bash scripts/histoselect_testing.sh
```

Override test data if needed:

```bash
CUDA_VISIBLE_DEVICES=0 \
CKPT=/data/yuhaowang/WSILLM/HistoSelect/work_dirs/cluster_rl_wsi_llava_rollout8/iter_XXXX.pth \
TEST_JSON=/path/to/test.json \
QEMB=/path/to/test_question_embeddings.pt \
OUT_DIR=/data/yuhaowang/WSILLM/HistoSelect/outputs/eval_custom \
bash scripts/histoselect_testing.sh
```

Outputs:

```text
/data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/predictions.json
/data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/metrics.json
/data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/metrics_by_category.csv
```

Each prediction includes:

```text
Answer
Output
patch_counts
sampler_selection_rate
cluster_quota
selected_cluster_counts
```

## 9. Performance Metrics

The testing script automatically runs:

```bash
python xtuner/tools/evaluate_histoselect_predictions.py \
  /data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/predictions.json \
  --test-json /data/yuhaowang/WSILLM/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/test_merge_cleaned.json \
  --group-fields broad_category narrow_category tumor \
  --out /data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/metrics.json \
  --csv-out /data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/metrics_by_category.csv
```

The metrics file reports:

```text
closed_choice_total
closed_choice_parsed
closed_choice_correct
closed_choice_accuracy
closed_choice_parse_rate
by_broad_category
by_narrow_category
by_tumor
```

Recompute metrics manually:

```bash
python xtuner/tools/evaluate_histoselect_predictions.py \
  /data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/predictions.json \
  --test-json /data/yuhaowang/WSILLM/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/test_merge_cleaned.json \
  --group-fields broad_category narrow_category tumor \
  --csv-out /data/yuhaowang/WSILLM/HistoSelect/outputs/eval_wsi_llava/metrics_by_category.csv
```

## 10. Important Files

```text
xtuner/configs/histoselect/stage_2_selector.py
xtuner/model/llava_selector.py
xtuner/model/cluster_rl_selector.py
xtuner/engine/hooks/tqdm_progress_hook.py
scripts/histoselect_training.sh
scripts/histoselect_testing.sh
xtuner/tools/check_histoselect_data.py
xtuner/tools/check_hf_model.py
xtuner/tools/evaluate_histoselect_predictions.py
xtuner/tools/summarize_histoselect_ablation.py
data_preprocessing/prepare_slidebench_histoselect.py
```

## 11. Common Issues

NCCL invalid argument during startup:

```bash
export NCCL_NVLS_ENABLE=0
```

Model tries to download weights:

```bash
export HISTOSELECT_LLM_INIT_FROM_CONFIG=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

`flash_attn_func is not None` assertion:

```bash
export HISTOSELECT_ENABLE_LONG_NET=False
```

GPU memory still too low:

```bash
export HISTOSELECT_ROLLOUT_NUM=16
export HISTOSELECT_ROLLOUT_BATCH_SIZE=16
```

Out of memory:

```bash
export HISTOSELECT_ROLLOUT_BATCH_SIZE=8
```
