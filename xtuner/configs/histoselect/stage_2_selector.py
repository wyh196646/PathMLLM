# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmengine.dataset import DefaultSampler
from mmengine.hooks import (CheckpointHook, DistSamplerSeedHook, IterTimerHook,
                            LoggerHook, ParamSchedulerHook)
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from xtuner.dataset import LLaVADataset
from xtuner.dataset.collate_fns import default_collate_fn
from xtuner.dataset.map_fns import llava_map_fn, template_map_fn_factory
from xtuner.engine.hooks import DatasetInfoHook, TqdmProgressHook
from xtuner.engine.runner import TrainLoop
from xtuner.model import LLaVAModel_Selector
from xtuner.utils import PROMPT_TEMPLATE

from peft import LoraConfig

HISTOSELECT_DATA_ROOT = '/data/yuhaowang/WSILLM/HistoSelect/instruct'
HISTOSELECT_FEATURE_ROOT = '/data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature'
HISTOSELECT_WEAK_LABEL_ROOT = '/data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/HistoSelect/weak_labels'
HISTOSELECT_STAGE2_INIT = '/data/yuhaowang/huggingface/stage2_pth'
HISTOSELECT_FEATURE_IDENTIFIER = ''
HISTOSELECT_LLM_PATH = '/data/yuhaowang/huggingface/Qwen2.5-7B-Instruct'

cluster_text_fields = [
    "malignant tissue", "benign tissue", "stroma", "lymphocytes",
    "necrosis", "adipose tissue", "tissue artifact", "blood vessel",
    "extracellular mucin", "nerve", "hemorrhage", "smooth muscle",
    "plasma cells"
]

selected_patch_num = 512
rollout_num = 4
rollout_batch_size = 4
selector_rl_weight = 1.0
selector_attn_dim = 512
enable_long_net = False
enable_tqdm = True
tqdm_interval = 1
log_interval = 10

# Dataset selection: export HISTOSELECT_DATASET=wsi-llava or slidechat.
DATASET = 'wsi-llava'

if DATASET == 'wsi-llava':
    data_path = f'{HISTOSELECT_DATA_ROOT}/stage_2_vqa_selector_wsi-llava/train_merge_cleaned.json'
    question_embedding_path = '/data/yuhaowang/WSILLM/HistoSelect/embeddings/train_question_embeddings.pt'
elif DATASET == 'slidechat':
    data_path = f'{HISTOSELECT_DATA_ROOT}/stage_2_vqa_selector_slidechat/SlideInstruct_train_stage2_vqa.json'
    question_embedding_path = '/data/yuhaowang/WSILLM/HistoSelect/embeddings/SlideChat_train_question_embeddings.pt'
else:
    raise ValueError(f"Unknown DATASET: {DATASET!r}")

#######################################################################
#                          PART 1  Settings                           #
#######################################################################
# Model
llm_name_or_path = HISTOSELECT_LLM_PATH

image_path_list = None
pretrained_pth = HISTOSELECT_STAGE2_INIT

prompt_template = PROMPT_TEMPLATE.qwen_chat


max_length = 19600
per_image_length = selected_patch_num
sample_type='wsi' # 'wsi'or'image'

# Scheduler & Optimizer
batch_size = 1  # per_device
accumulative_counts = 2  # 4 GPU × accum=2 = eff batch 8
dataloader_num_workers = 4
dataloader_prefetch_factor = 4
dataloader_persistent_workers = True
max_epochs = 3
optim_type = AdamW
lr = 1e-4
betas = (0.9, 0.999)
weight_decay = 0
max_norm = 1  # grad clip
warmup_ratio = 0.03

# Save — every 1k iters matches the eval watcher cadence
save_steps = 1000
save_total_limit = -1  # Maximum checkpoints to keep (-1 means unlimited)

#######################################################################
#            PART 2  Model & Tokenizer & Image Processor              #
#######################################################################
tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=llm_name_or_path,
    trust_remote_code=True,
    local_files_only=True,
    padding_side='right')


model = dict(
    type=LLaVAModel_Selector,
    freeze_llm=True,
    pretrained_pth=pretrained_pth,
    train_stage='2',
    enable_long_net=enable_long_net,
    selector_type='question_guided_cross_attention',
    cluster_text_fields=cluster_text_fields,
    selected_patch_num=selected_patch_num,
    rollout_num=rollout_num,
    rollout_batch_size=rollout_batch_size,
    selector_attn_dim=selector_attn_dim,
    selector_rl_weight=selector_rl_weight,
    max_iters=5000,
    llm=dict(
        type=AutoModelForCausalLM.from_pretrained,
        pretrained_model_name_or_path=llm_name_or_path,
        trust_remote_code=True,
        local_files_only=True,
        init_from_config=True,
        torch_dtype=torch.float16,
    ),
    llm_lora=dict(
        type=LoraConfig,
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias='none',
        task_type='CAUSAL_LM')
    )

#######################################################################
#                      PART 3  Dataset & Dataloader                   #
#######################################################################
llava_dataset = dict(
    type=LLaVADataset,
    data_path=data_path,
    image_folder='',
    image_path_list=image_path_list,
    tokenizer=tokenizer,
    dataset_map_fn=llava_map_fn,
    template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
    max_length=max_length,
    per_image_length=per_image_length,
    pad_image_to_square=False,
    sample_num=10000,# max patch number
    identifier=HISTOSELECT_FEATURE_IDENTIFIER,
    image_feature_prefix=HISTOSELECT_FEATURE_ROOT,
    image_feature_suffix='.h5',
    weak_label_prefix=HISTOSELECT_WEAK_LABEL_ROOT,
    weak_label_suffix='.h5',
    question_embedding_path=question_embedding_path,
    cluster_text_fields=cluster_text_fields,
    ) 



train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    pin_memory=True,
    persistent_workers=dataloader_persistent_workers,
    prefetch_factor=dataloader_prefetch_factor,
    dataset=llava_dataset,
    sampler=dict(type=DefaultSampler, shuffle=True),
    collate_fn=dict(type=default_collate_fn))

#######################################################################
#                    PART 4  Scheduler & Optimizer                    #
#######################################################################
# optimizer
optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(
        type=optim_type, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts,
    loss_scale='dynamic',
    dtype='float16')

# learning policy
param_scheduler = [
    dict(
        type=CosineAnnealingLR,
        eta_min=0.0,
        by_epoch=True,
        begin=0,
        end=max_epochs,
        convert_to_iter_based=True)
]

# train, val, test setting
train_cfg = dict(type=TrainLoop, max_epochs=max_epochs)

#######################################################################
#                           PART 5  Runtime                           #
#######################################################################
custom_hooks = [
    dict(type=DatasetInfoHook, tokenizer=tokenizer),
    dict(
        type=TqdmProgressHook,
        enabled=enable_tqdm,
        interval=tqdm_interval,
        desc='HistoSelect train'),
]

# configure default hooks
default_hooks = dict(
    # record the time of every iteration.
    timer=dict(type=IterTimerHook),
    # print log every `log_interval` iterations.
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=log_interval),
    # enable the parameter scheduler.
    param_scheduler=dict(type=ParamSchedulerHook),
    # save checkpoint per `save_steps`.
    checkpoint=dict(
        type=CheckpointHook,
        by_epoch=False,
        interval=save_steps,
        max_keep_ckpts=save_total_limit),
    # set sampler seed in distributed evrionment.
    sampler_seed=dict(type=DistSamplerSeedHook),
)

# configure environment
env_cfg = dict(
    # whether to enable cudnn benchmark
    cudnn_benchmark=False,
    # set multi process parameters
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    # set distributed parameters
    dist_cfg=dict(backend='nccl'),
)

# set visualizer
visualizer = None

# set log level
log_level = 'INFO'

# load from which checkpoint
load_from = None

# whether to resume training from the loaded checkpoint
resume = False
 
# Defaults to use random seed and disable `deterministic`
randomness = dict(seed=None, deterministic=False)

# set log processor
log_processor = dict(by_epoch=False)
