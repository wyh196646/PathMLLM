<div align="center">
<h1> [CVPR 2026] Act Like a Pathologist: Tissue-Aware Whole Slide Image Reasoning </h1>

[Wentao Huang](https://winston52.github.io/)<sup>1</sup>, [Weimin Lyu](https://weimin17.github.io/)<sup>1</sup>, [Peiliang Lou](https://scholar.google.com/citations?user=4qSntjYAAAAJ&hl=zh-CN)<sup>2</sup>, [Qingqiao Hu](https://winstonhutiger.github.io/)<sup>1</sup>, [Xiaoling Hu](https://huxiaoling.github.io/)<sup>3</sup>, [Shahira Abousamra](https://shahiraabousamra.github.io/)<sup>4</sup>, [Wenchao Han](https://www.mayo.edu/research/faculty/han-wenchao-pd-d/bio-20576975)<sup>2</sup>, [Ruifeng Guo](https://www.mayo.edu/research/faculty/guo-ray-m-d-ph-d/bio-20491543)<sup>2</sup>, [Jiawei Zhou](https://joezhouai.com/)<sup>1</sup>, [Chao Chen](https://chaochen.github.io/)<sup>1</sup>, [Chen Wang](https://www.mayo.edu/research/faculty/wang-chen-ph-d/bio-20140227)<sup>2</sup>

<sup>1</sup> Stony Brook University &nbsp;&nbsp; <sup>2</sup> Mayo Clinic &nbsp;&nbsp; <sup>3</sup> Harvard Medical School &nbsp;&nbsp; <sup>4</sup> Stanford University

[![GitHub Project](https://img.shields.io/badge/GitHub-Project-blue?logo=github)](https://github.com/winston52/HistoSelect)
[![arXiv](https://img.shields.io/badge/arXiv-2603.00667-b31b1b.svg)](https://arxiv.org/abs/2603.00667)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
</div>


## Introduction

We propose **HistoSelect**, a tissue-aware hierarchical patch selector for whole slide image (WSI) reasoning. Inspired by how pathologists first locate relevant tissue regions and then attend to discriminative patches inside them, HistoSelect plugs a `GroupSampler → PatchSelector` head into a LLaVA-style multimodal LLM, trained with a variational information-bottleneck objective.

<div align="center">
<img src="./figure/HistoSelect_framework.png" width="80%">
</div>


## 🔥 Recent Updates

* **`2026/06/02`**: Updated the tissue segmentation files, training and testing code.
* `2026/04/08`: Updated the tissue segmentation code.
* `2026/04/01`: Added feature extraction scripts and updated documentation.
* `2026/03/30`: The preprocessing code for tiling WSI into patches.
* We are currently organizing the codebase. Stay tuned for further updates!


## 🛠️ Install

Clone this repository and set up the conda environment:

```bash
git clone https://github.com/winston52/HistoSelect.git
cd HistoSelect

conda env create -f environment.yaml
conda activate histoselect
pip install -e .
```


## Step-by-step Tutorial

### 1. Prepare Data

#### 1.1 Cut whole slide images into CLAM patches

```bash
python ./CLAM/create_patches_fp.py \
    --source /data/yuhaowang/WSILLM/Slidebench-TCGA \
    --save_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM \
    --patch_size 448 \
    --step_size 448 \
    --patch_level 0 \
    --seg --patch --stitch
```

This produces CLAM-style `patches/<slide_id>.h5` files with `coords` and
`coords.attrs` (`patch_size`, `patch_level`, `downsample`, etc.). HistoSelect
now consumes these files directly instead of relying on PNG patch folders.

#### 1.2 Extract CONCH patch features from CLAM patches

```bash
python fast_extract_features_fp.py \
  --data_h5_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM \
  --data_slide_dir /data/yuhaowang/WSILLM/Slidebench-TCGA  \
  --feat_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature \
  --slide_ext .tif \
  --model_name conch_v1 \
  --conch_ckpt_path /home/yuhaowang/project/WSIMLLM/HistoSelect/pytorch_model.bin \
  --target_patch_size 448 \
  --batch_size 2048 \
  --gpus 0,1,2,3 \
  --num_workers 96


```

> Before running, place the CONCH model checkpoint at `/home/yuhaowang/project/WSIMLLM/HistoSelect/pytorch_model.bin` (or pass the checkpoint path explicitly).

#### 1.3 Tissue segmentation

Generate a tissue-class map and per-patch weak labels using a Vision-Language Model (e.g., CONCH):

```bash
python data_preprocessing/tissue_segmentation.py \
    --clam_h5_dir /data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM \
    --data_slide_dir /data/yuhaowang/WSILLM/Slidebench-TCGA \
    --slide_ext .svs \
    --csv_path /home/yuhaowang/project/WSIMLLM/HistoSelect/SlideBench-VQA-TCGA.csv \
    --csv_slide_column Slide \
    --output_dir /data/yuhaowang/WSIMLLM/HistoSelect/weak_labels \
    --ckpt /home/yuhaowang/project/WSIMLLM/HistoSelect/pytorch_model.bin \
    --gpus 2,3 \
    --batch_size 2048 \
    --max_batch_size 16384 \
    --num_workers 12
```

The script launches one worker per GPU, splits slides across GPUs, and saves:

- weak-label H5 files under `/data/yuhaowang/WSIMLLM/HistoSelect/weak_labels/h5_files/`
- per-patch CSV files under `/data/yuhaowang/WSIMLLM/HistoSelect/weak_labels/csv_files/`
- tissue-map PNGs under `/data/yuhaowang/WSIMLLM/HistoSelect/weak_labels/tissue_maps/`

`--auto_batch_size` searches the largest per-GPU batch size up to `--max_batch_size` to better use large-memory GPUs. The script no longer generates tissue-class bar charts; it saves a side-by-side original WSI thumbnail and predicted tissue-class visualization:

<div align="center">
<img src="./figure/TCGA-E5-A2PC-01Z-00-DX1.png" width="80%">
</div>

Pre-computed tissue segmentation results for the TCGA cohort (covering both the [SlideChat](https://github.com/uni-medical/SlideChat) and [WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA) datasets) are available via Google Drive:

> 📥 [**Download tissue segmentation (Google Drive)**](https://drive.google.com/drive/folders/1KsyUE1sLEBGb2tYck1tb6I0jnxK4khMx?usp=sharing)

#### 1.4 Pre-compute question embeddings

```bash
python data_preprocessing/generate_question_embeddings.py \
    --json /home/yuhaowang/project/WSIMLLM/HistoSelect/SlideBench-VQA-TCGA.csv \
    --out /data/yuhaowang/WSIMLLM/HistoSelect/embeddings/SlideBench-VQA_question_embeddings.pt
```


### 2. Training and Evaluation

Both training and evaluation require a stage-2 warmstart checkpoint. Download it from [SlideChat on HuggingFace](https://huggingface.co/General-Medical-AI/SlideChat_Weight/tree/main/stage2_pth) and place it at `/data/yuhaowang/WSIMLLM/HistoSelect/models/stage2.pth`.

HistoSelect fine-tuned checkpoints are available via Google Drive:

> 📥 [**Download HistoSelect weights (Google Drive)**](https://drive.google.com/drive/folders/1x9Pyh--tb7vowRRPh6N6sUQRQruleTx9?usp=sharing)
>
> - `histoselect_wsi-llava.pth` — HistoSelect trained on WSI-LLaVA
> - `histoselect_slidechat.pth` — HistoSelect trained on SlideBench-VQA-TCGA

#### 2.1 Training

```bash
bash scripts/histoselect_training.sh
```

This launches 4-GPU training with `xtuner/configs/histoselect/stage_2_selector.py`. Switch between WSI-LLaVA and SlideChat datasets by editing the `DATASET` variable at the top of the config. Checkpoints are saved to `work_dirs/histoselect_run/iter_*.pth/`.


#### 2.2 Evaluation

Run `scripts/histoselect_testing.sh` with the trained checkpoint and the appropriate test data:

**WSI-LLaVA**

```bash
CKPT=<path-to-your-checkpoint.pth> \
TEST_JSON=/data/yuhaowang/WSIMLLM/HistoSelect/instruct/stage_2_vqa_selector_wsi-llava/test_merge_cleaned.json \
QEMB=/data/yuhaowang/WSIMLLM/HistoSelect/embeddings/wsi-llava_test_question_embeddings.pt \
OUT_DIR=/data/yuhaowang/WSIMLLM/HistoSelect/outputs/eval \
bash scripts/histoselect_testing.sh
```

**SlideChat (SlideBench-VQA-TCGA)**

```bash
CKPT=<path-to-your-checkpoint.pth> \
TEST_JSON=/data/yuhaowang/WSIMLLM/HistoSelect/instruct/stage_2_vqa_selector_slidechat/SlideBench-VQA-TCGA.json \
QEMB=/data/yuhaowang/WSIMLLM/HistoSelect/embeddings/SlideBench-VQA-TCGA_question_embeddings.pt \
OUT_DIR=/data/yuhaowang/WSIMLLM/HistoSelect/outputs/eval \
bash scripts/histoselect_testing.sh
```

Predictions are saved to `/data/yuhaowang/WSIMLLM/HistoSelect/outputs/eval/predictions.json`.


## 🤝 Acknowledgments

- [SlideChat](https://github.com/uni-medical/SlideChat) — the WSI VQA pipeline our framework is built on.
- [WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA) — provide WSI-Bench dataset.
- [DSMIL](https://github.com/binli123/dsmil-wsi) & [CLAM](https://github.com/mahmoodlab/CLAM) — data preprocessing (WSI tiling and patch feature extraction).
- [CONCH](https://github.com/mahmoodlab/CONCH) — the vision-language model used for tissue segmentation and question-embedding generation.


## ✏️ Reference

If you find HistoSelect useful in your research or applications, please consider giving a star ⭐ and citing using the following BibTeX:

```bibtex
@inproceedings{huang2026act,
  title={Act Like a Pathologist: Tissue-Aware Whole Slide Image Reasoning},
  author={Huang, Wentao and Lyu, Weimin and Lou, Peiliang and Hu, Qingqiao and Hu, Xiaoling and Abousamra, Shahira and Han, Wenchao and Guo, Ruifeng and Zhou, Jiawei and Chen, Chao and Wang, Chen},
  booktitle={CVPR},
  year={2026}
}
```
# PathMLLM
# PathMLLM
# PathMLLM
# PathMLLM
