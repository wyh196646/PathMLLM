# Copyright (c) OpenMMLab. All rights reserved.
import math
import os
import os.path as osp
import warnings
from datetime import datetime
from collections import OrderedDict

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from mmengine import print_log
from mmengine.config import Config, ConfigDict
from mmengine.model import BaseModel
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import (AddedToken, AutoConfig, AutoModelForCausalLM,
                          CLIPImageProcessor,
                          CLIPVisionModel, LlamaForCausalLM,
                          LlamaTokenizerFast, LlavaConfig,
                          LlavaForConditionalGeneration, LlavaProcessor)
from transformers.integrations import is_deepspeed_zero3_enabled
from peft import LoraConfig, get_peft_model

from xtuner.registry import BUILDER
from xtuner.utils import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX
from .modules import ProjectorConfig, ProjectorModel, dispatch_modules
from .modules.dispatch import SUPPORT_FLASH1, SUPPORT_FLASH2
from .utils import (LoadWoInit, find_all_linear_names,
                    get_peft_model_state_dict, guess_load_checkpoint,
                    make_inputs_require_grad,
                    prepare_inputs_labels_for_multimodal, traverse_dict)
from .cluster_rl_selector import (ClusterAwareSelector,
                                  cluster_balanced_sample,
                                  cluster_balanced_sample_with_logprob,
                                  cluster_balanced_topk,
                                  compute_cluster_quota)

from .torchscale.model.LongNet import make_longnet_from_name
import torch.nn.functional as F

def convert_state_dict_to_hf(state_dict, mapping):
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.endswith('.inv_freq'):
            continue
        for key_to_modify, new_key in mapping.items():
            if key_to_modify in key:
                key = key.replace(key_to_modify, new_key)
        new_state_dict[key] = value
    return new_state_dict

class AdaptiveAvgPool1dLayer(nn.Module):
    def __init__(self, output_size):
        super(AdaptiveAvgPool1dLayer, self).__init__()
        self.output_size = output_size

    def forward(self, x):
        return F.adaptive_avg_pool1d(x, self.output_size)
    
class LLaVAModel_Selector(BaseModel):

    def __init__(self,
                 llm,
                 freeze_llm=True,
                 freeze_projector=False,
                 visual_select_layer=-2,
                 pretrained_pth=None,
                 projector_depth=2,
                 llm_lora=None,
                 visual_encoder_lora=None,
                 use_activation_checkpointing=True,
                 max_position_embeddings=None,
                 hidden_size=512,
                 train_stage='2',
                 enable_long_net=True,
                 
                 use_selector=True,
                 selector_type='question_guided_cross_attention',
                 question_embedding_dim=512,
                 num_groups=13,
                 cluster_text_fields=None,
                 selected_patch_num=512,
                 rollout_num=4,
                 rollout_batch_size=None,
                 selector_attn_dim=512,
                 selector_hidden_dim=1024,
                 selector_rl_weight=1.0,
                 max_iters=5000,
                 text_encoder = 'conch',
                 log_path=None,
                 selection_log_stdout=None,
                 selection_log_file=None):
        super().__init__()
        
        self.enable_long_net = enable_long_net
        if enable_long_net:
            print('enable long net')
        else:
            print('disable long net')
            
        self.freeze_projector = freeze_projector
        self.freeze_llm = freeze_llm
        self.freeze_visual_encoder = True
        if train_stage == '1':
            print('train_stage == 1')
            self.freeze_llm = True
            self.freeze_long_net = False

        elif train_stage == '2':
            print('train_stage == 2')
            self.freeze_llm = True #False
            self.freeze_long_net = False #False

        with LoadWoInit():
            if isinstance(llm, dict):
                llm = self._dispatch_lm_model_cfg(llm, max_position_embeddings)

            self.llm = self._build_from_cfg_or_module(llm)

        self.encoder_name = "LongNet_{}_layers_{}_dim".format(2, 512)
        self.LongNet_encoder = make_longnet_from_name(self.encoder_name) # , drop_path_rate=0.3, dropout=0.3, segment_length=1024
        
        self.llm.config.use_cache = False
        dispatch_modules(self.llm)

        self.projector_depth = projector_depth

        projector_config = ProjectorConfig(
            visual_hidden_size=hidden_size,
            llm_hidden_size=self.llm.config.hidden_size,
            depth=self.projector_depth)        

        self.projector = ProjectorModel(projector_config).to(self.llm.dtype)
        
        self.question_prior_proj = nn.Linear(
            question_embedding_dim, self.llm.config.hidden_size)
        self.max_iters = max_iters
        self.cluster_text_fields = list(cluster_text_fields or [
            "malignant tissue", "benign tissue", "stroma", "lymphocytes",
            "necrosis", "adipose tissue", "tissue artifact", "blood vessel",
            "extracellular mucin", "nerve", "hemorrhage", "smooth muscle",
            "plasma cells"
        ])
        self.num_clusters = len(self.cluster_text_fields)
        self.num_groups = self.num_clusters
        if num_groups != self.num_clusters:
            print(
                f"num_groups={num_groups} is ignored; using "
                f"{self.num_clusters} cluster_text_fields.")
        self.selected_patch_num = int(selected_patch_num)
        self.rollout_num = int(rollout_num)
        self.rollout_batch_size = (
            int(rollout_batch_size)
            if rollout_batch_size is not None and int(rollout_batch_size) > 0
            else self.rollout_num)
        self.selector_rl_weight = float(selector_rl_weight)
        print(
            "Cluster-RL policy training enabled: "
            f"rollout_num={self.rollout_num}, "
            f"rollout_batch_size={self.rollout_batch_size}, "
            f"selected_patch_num={self.selected_patch_num}, "
            "reward=-answer_loss, "
            "selector_update=group_relative_policy_gradient")
        
        self.register_buffer('_iter_counter', torch.tensor(0, dtype=torch.long))

        self.use_selector = use_selector
        self.cluster_selector = None

        if self.use_selector:
            if selector_type != 'question_guided_cross_attention':
                raise ValueError(
                    "Cluster-RL Token Selector requires "
                    "selector_type='question_guided_cross_attention'.")
            print("Initializing ClusterAwareSelector.")
            self.cluster_selector = ClusterAwareSelector(
                patch_dim=self.llm.config.hidden_size,
                question_dim=self.llm.config.hidden_size,
                num_clusters=self.num_clusters,
                attn_dim=selector_attn_dim,
                hidden_dim=selector_hidden_dim,
            )
            
        else:
            print("Cluster-RL selection is disabled. The model will use all patches.")
        
        def _env_flag(name, default=False):
            value = os.getenv(name)
            if value is None:
                return default
            return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}

        selection_log_enabled = _env_flag('HISTOSELECT_SELECTION_LOG', False)
        self.selection_log_stdout = (
            selection_log_stdout if selection_log_stdout is not None
            else _env_flag('HISTOSELECT_SELECTION_STDOUT',
                           selection_log_enabled))
        self.selection_log_file = (
            selection_log_file if selection_log_file is not None
            else _env_flag('HISTOSELECT_SELECTION_FILE',
                           selection_log_enabled))

        env_log_path = os.getenv('HISTOSELECT_SELECTION_LOG_PATH')
        self.log_path = (
            log_path if log_path is not None else
            env_log_path if env_log_path else
            os.path.join(os.getcwd(), 'selection.txt'))
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        def _log_to_file(message: str):
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(message + '\n')
        self._log = _log_to_file

        self.use_llm_lora = llm_lora is not None
        self.use_visual_encoder_lora = False

        if pretrained_pth is not None: # load the pretrained checkpoint
            pretrained_state_dict = guess_load_checkpoint(pretrained_pth)

            load_info = self.load_state_dict(pretrained_state_dict, strict=False)
            missing_keys = getattr(load_info, 'missing_keys', [])
            unexpected_keys = getattr(load_info, 'unexpected_keys', [])
            print_log(
                f'Load pretrained weight from {pretrained_pth} '
                f'(missing={len(missing_keys)}, unexpected={len(unexpected_keys)})',
                'current')
            if missing_keys:
                print_log(
                    'First missing pretrained keys: '
                    f'{missing_keys[:20]}',
                    'current')
            if unexpected_keys:
                print_log(
                    'First unexpected pretrained keys: '
                    f'{unexpected_keys[:20]}',
                    'current')

        if self.freeze_llm:
            print('freeze_llm')
            self.llm.requires_grad_(False)
        if self.freeze_long_net:
            print('freeze_long_net')
            self.LongNet_encoder.requires_grad_(False)
        if self.freeze_projector:
            print('freeze_projector')
            self.projector.requires_grad_(False)

        if llm_lora is not None:
            print("Found LoRA config, preparing model for LoRA training via helper function...")
            self._prepare_llm_for_lora(llm_lora)
            print("Model prepared for LoRA.")
            self.llm.print_trainable_parameters()
        
        # check the gradient of all part of the model
        print("\n" + "="*50)
        print("Verifying which model parts are trainable...")
        print("="*50)

        # A dictionary containing the main components of your model
        modules_to_check = {
            "LLM": self.llm,
            "LongNet Encoder": self.LongNet_encoder,
            "Projector": self.projector,
            "Cluster Selector": self.cluster_selector,
            "Question Projector": self.question_prior_proj
        }

        total_trainable_params = 0

        # Iterate through each module to check its parameters
        for name, module in modules_to_check.items():
            if module is None:
                print(f"Module: {name:<20} | Status: DISABLED             | Trainable params: 0")
                continue
            # Calculate total and trainable parameters for the current module
            module_params = sum(p.numel() for p in module.parameters())
            module_trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            
            total_trainable_params += module_trainable_params
            
            # Determine the training status
            status = "FROZEN"
            if module_trainable_params > 0:
                if module_trainable_params == module_params:
                    status = "FULLY TRAINABLE"
                else:
                    # This case handles scenarios like LoRA where only some params are trainable
                    status = "PARTIALLY TRAINABLE"

            # Print a formatted summary line for the module
            print(f"Module: {name:<20} | Status: {status:<20} | Trainable params: {module_trainable_params}")

        print("-" * 50)
        print(f"Total Trainable Parameters in Model: {total_trainable_params}")
        print("="*50 + "\n")
        

        if use_activation_checkpointing:
            # For backward compatibility
            if hasattr(self.llm, 'enable_input_require_grads'):
                self.llm.enable_input_require_grads()
            else:
                self.llm.get_input_embeddings().register_forward_hook(
                    make_inputs_require_grad)
                
            self.projector.enable_input_require_grads()
            # enable gradient (activation) checkpointing for memory efficiency
            self.gradient_checkpointing_enable()

        self.visual_select_layer = visual_select_layer

        self._is_init = True

        self.is_first_iter = True
        
    def _update_weight(self):
        """Kept for backward compatibility with older checkpoints/configs."""
        return

    def _parse_lora_config(self, lora_config):
        if isinstance(lora_config, dict) or isinstance(
                lora_config, Config) or isinstance(lora_config, ConfigDict):
            lora_config = BUILDER.build(lora_config)
        return lora_config

    def _prepare_llm_for_lora(self,
                              lora_config,
                              use_activation_checkpointing=True):
        lora_config = self._parse_lora_config(lora_config)
        self.llm = prepare_model_for_kbit_training(
            self.llm, use_activation_checkpointing)
        if lora_config.target_modules is None:
            modules = find_all_linear_names(self.llm)
            lora_config.target_modules = modules
        self.llm = get_peft_model(self.llm, lora_config)

    def _prepare_visual_encoder_for_lora(self,
                                         lora_config,
                                         use_activation_checkpointing=True):
        lora_config = self._parse_lora_config(lora_config)
        if lora_config.target_modules is None:
            modules = find_all_linear_names(self.visual_encoder)
            lora_config.target_modules = modules
        self.visual_encoder = get_peft_model(self.visual_encoder, lora_config)

    def gradient_checkpointing_enable(self):
        self.activation_checkpointing_enable()

    def activation_checkpointing_enable(self):
        self.llm.gradient_checkpointing_enable()
        self.projector.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self):
        self.activation_checkpointing_disable()

    def activation_checkpointing_disable(self):
        self.llm.gradient_checkpointing_disable()
        self.projector.gradient_checkpointing_disable()

    def init_weights(self):
        pass

    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        to_return = OrderedDict()
        # Step 1. visual_encoder
        if self.use_visual_encoder_lora:
            to_return.update(
                get_peft_model_state_dict(
                    self.visual_encoder, state_dict=state_dict))
        elif not self.freeze_visual_encoder:
            to_return.update({
                k: v
                for k, v in state_dict.items() if 'visual_encoder.' in k
            })
        # Step 2. LLM
        if self.use_llm_lora:
            to_return.update(
                get_peft_model_state_dict(self.llm, state_dict=state_dict))
        elif not self.freeze_llm:
            to_return.update(
                {k: v
                 for k, v in state_dict.items() if 'llm.' in k})
        # Step 3. Projector
        to_return.update(
            {k: v
             for k, v in state_dict.items() if 'projector.' in k})
        
        # Step 4. LongNet_encoder
        to_return.update(
            {k: v
             for k, v in state_dict.items() if 'LongNet_encoder.' in k})
        
        if self.use_selector:
            to_return.update(
                {k: v
                 for k, v in state_dict.items()
                 if k.startswith(('cluster_selector.',
                                  'question_prior_proj.'))})
            
        return to_return

    @staticmethod
    def _prepare_for_long_context_training(cfg, llm_cfg,
                                           max_position_embeddings):

        orig_rope_scaling = getattr(llm_cfg, 'rope_scaling', None)
        if orig_rope_scaling is None:
            orig_rope_scaling = {'factor': 1}

        orig_rope_scaling_factor = orig_rope_scaling[
            'factor'] if 'factor' in orig_rope_scaling.keys() else 1
        orig_ctx_len = getattr(llm_cfg, 'max_position_embeddings', None)
        if orig_ctx_len:
            orig_ctx_len *= orig_rope_scaling_factor
            if max_position_embeddings > orig_ctx_len:
                scaling_factor = float(
                    math.ceil(max_position_embeddings / orig_ctx_len))
                llm_cfg.rope_scaling = {
                    'type': 'linear',
                    'factor': scaling_factor
                }

        # hardcode for internlm2
        llm_cfg.attn_implementation = 'flash_attention_2'
        cfg.config = llm_cfg

        return cfg, llm_cfg

    @staticmethod
    def _prepare_for_flash_attn(cfg, llm_cfg):
        cls_name = type(llm_cfg).__name__
        SUPPORT_SDPA_ATTN = ('LlamaConfig', 'GemmaConfig', 'MistralConfig',
                             'MixtralConfig', 'Qwen2Config', 'Qwen2MoeConfig',
                             'Starcoder2Config', 'Starcoder2Config',
                             'Phi3Config')
        SUPPORT_FLASH_ATTN2 = ('InternLM2Config', 'LlamaConfig', 'GemmaConfig',
                               'MistralConfig', 'MixtralConfig', 'Qwen2Config',
                               'Qwen2MoeConfig', 'Starcoder2Config',
                               'Starcoder2Config', 'Phi3Config')

        torch_dtype = torch.bfloat16 if (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()) \
            else torch.float16

        if getattr(cfg, 'attn_implementation', None) is not None:
            # Flash Attention 2.0 only supports torch.float16 and
            # torch.bfloat16 dtypes
            if cfg.attn_implementation == 'flash_attention_2':
                cfg.torch_dtype = torch_dtype
        elif SUPPORT_FLASH2 and cls_name in SUPPORT_FLASH_ATTN2:
            cfg.torch_dtype = torch_dtype
            cfg.attn_implementation = 'flash_attention_2'
        elif SUPPORT_FLASH1 and cls_name in SUPPORT_SDPA_ATTN:
            cfg.attn_implementation = 'sdpa'

        return cfg, llm_cfg

    @staticmethod
    def _prepare_for_qlora_zero3(cfg):
        if (not is_deepspeed_zero3_enabled()) or (not hasattr(
                cfg, 'quantization_config')):
            return cfg

        torch_dtype = torch.bfloat16 if (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()) \
            else torch.float16

        cfg.torch_dtype = torch_dtype
        quantization_config = cfg.quantization_config
        quantization_config.bnb_4bit_compute_dtype = torch_dtype
        quantization_config.bnb_4bit_quant_storage = torch_dtype

        return cfg

    def _dispatch_lm_model_cfg(self, cfg, max_position_embeddings=None):
        cfg = self._prepare_for_qlora_zero3(cfg)
        pretrained_model_name_or_path = cfg.pretrained_model_name_or_path
        local_files_only = getattr(cfg, 'local_files_only', False)
        init_from_config = bool(getattr(cfg, 'init_from_config', False))
        llm_cfg = AutoConfig.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True,
            local_files_only=local_files_only)
        cfg, llm_cfg = self._prepare_for_flash_attn(cfg, llm_cfg)
        if max_position_embeddings is not None:
            cfg, llm_cfg = self._prepare_for_long_context_training(
                cfg, llm_cfg, max_position_embeddings)
        if init_from_config:
            cfg.type = AutoModelForCausalLM.from_config
            cfg.pop('pretrained_model_name_or_path', None)
            cfg.pop('local_files_only', None)
            cfg.pop('init_from_config', None)
            cfg.config = llm_cfg
        return cfg

    def _build_from_cfg_or_module(self, cfg_or_mod):
        if isinstance(cfg_or_mod, nn.Module):
            return cfg_or_mod
        elif isinstance(cfg_or_mod, dict):
            traverse_dict(cfg_or_mod)
            return BUILDER.build(cfg_or_mod)
        else:
            raise NotImplementedError

    def _metadata_value(self, value, index=0):
        if isinstance(value, (list, tuple)):
            return value[index] if len(value) > index else None
        return value

    def _prepare_llm_inputs(self, base_data, pixel_values):
        llm_data = dict(base_data)
        llm_data['pixel_values'] = pixel_values
        return prepare_inputs_labels_for_multimodal(llm=self.llm, **llm_data)

    def _repeat_base_data(self, base_data, repeat_count):
        repeated = {}
        for key, value in base_data.items():
            if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == 1:
                repeats = [repeat_count] + [1] * (value.dim() - 1)
                repeated[key] = value.repeat(*repeats)
            elif isinstance(value, (list, tuple)) and len(value) == 1:
                repeated[key] = list(value) * repeat_count
            else:
                repeated[key] = value
        return repeated

    def _per_sample_lm_loss(self, outputs, labels):
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous().float()
        shift_labels = labels[..., 1:].contiguous()
        flat_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=IGNORE_INDEX,
            reduction='none')
        token_loss = flat_loss.view(shift_labels.shape)
        valid_mask = shift_labels.ne(IGNORE_INDEX)
        token_count = valid_mask.sum(dim=1).clamp_min(1)
        return (token_loss * valid_mask).sum(dim=1) / token_count

    def _batched_rollout_answer_losses(self, base_data, patch_features,
                                       rollout_indices):
        losses = []
        batch_size = max(1, min(self.rollout_batch_size, len(rollout_indices)))
        for start in range(0, len(rollout_indices), batch_size):
            batch_indices = rollout_indices[start:start + batch_size]
            if not batch_indices:
                continue

            first_len = int(batch_indices[0].numel())
            can_batch = all(int(item.numel()) == first_len
                            for item in batch_indices)
            if can_batch:
                selected_pixel_values = torch.cat([
                    patch_features.index_select(1, item.to(patch_features.device))
                    for item in batch_indices
                ], dim=0)
                rollout_data = self._repeat_base_data(
                    base_data, len(batch_indices))
                llm_inputs = self._prepare_llm_inputs(
                    rollout_data, selected_pixel_values)
                outputs = self.llm(**llm_inputs)
                losses.extend(self._per_sample_lm_loss(
                    outputs, llm_inputs['labels']).detach().unbind(0))
            else:
                for selected_indices in batch_indices:
                    selected_pixel_values = patch_features.index_select(
                        1, selected_indices.to(patch_features.device))
                    llm_inputs = self._prepare_llm_inputs(
                        base_data, selected_pixel_values)
                    losses.append(self.llm(**llm_inputs).loss.detach())
        return losses

    def _project_patch_features(self, pixel_values):
        feat_to_proj = pixel_values.to(self.llm.dtype)
        if self.enable_long_net:
            long_net_output = self.LongNet_encoder(
                src_tokens=None,
                token_embeddings=feat_to_proj.permute(1, 0, 2))["encoder_out"]
            feat_to_proj = long_net_output.permute(1, 0, 2)
        return self.projector(feat_to_proj.to(self.llm.dtype))

    def _valid_patch_inputs(self, patch_features, cluster_ids, coords):
        bsz, num_patches, _ = patch_features.shape
        cluster_ids = cluster_ids.to(patch_features.device).long()
        if cluster_ids.dim() == 1:
            cluster_ids = cluster_ids.unsqueeze(0)
        cluster_ids = cluster_ids[:, :num_patches]
        present_ids = cluster_ids[cluster_ids >= 0]
        if present_ids.numel() > 0 and int(present_ids.max().item()) >= self.num_clusters:
            raise ValueError(
                f'cluster id {int(present_ids.max().item())} exceeds '
                f'num_clusters={self.num_clusters}. Check cluster_text_fields.')

        valid_mask = cluster_ids >= 0
        if valid_mask.shape[1] < num_patches:
            pad_len = num_patches - valid_mask.shape[1]
            valid_mask = F.pad(valid_mask, (0, pad_len), value=False)
            cluster_ids = F.pad(cluster_ids, (0, pad_len), value=-1)

        if coords is not None:
            coords = coords.to(patch_features.device).long()
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)
            coords = coords[:, :num_patches]
        return cluster_ids, coords, valid_mask

    def _selected_cluster_summary(self, selected_indices, cluster_ids):
        summary = {}
        selected_clusters = cluster_ids.index_select(0, selected_indices)
        for cid in torch.unique(selected_clusters, sorted=True).tolist():
            if cid < 0:
                continue
            name = self.cluster_text_fields[int(cid)] if int(cid) < len(
                self.cluster_text_fields) else str(int(cid))
            summary[name] = int((selected_clusters == int(cid)).sum().item())
        return summary

    def select_patches_for_inference(self,
                                     patch_features,
                                     question_embedding,
                                     cluster_ids,
                                     coords=None):
        cluster_ids, coords, valid_mask = self._valid_patch_inputs(
            patch_features, cluster_ids, coords)
        probs, _, _ = self.cluster_selector(
            patch_features.detach(),
            question_embedding,
            cluster_ids,
            valid_mask=valid_mask)
        probs_1d = probs[0] if probs.dim() == 2 else probs
        cluster_ids_1d = cluster_ids[0]
        coords_1d = coords[0] if coords is not None else None
        selected_indices = cluster_balanced_topk(
            probs_1d, cluster_ids_1d, coords_1d, self.selected_patch_num)
        if selected_indices.numel() == 0 and probs_1d.numel() > 0:
            selected_indices = torch.topk(
                probs_1d, k=min(max(1, self.selected_patch_num),
                                probs_1d.numel())).indices
        info = {
            'probs': probs_1d.detach(),
            'quota': compute_cluster_quota(cluster_ids_1d, self.selected_patch_num),
            'selected_cluster_counts': self._selected_cluster_summary(
                selected_indices, cluster_ids_1d)
        }
        return selected_indices, info

    def _compute_cluster_rl_loss(self, base_data, patch_features,
                                 question_embedding, cluster_ids, coords,
                                 log_info):
        if patch_features.shape[0] != 1:
            raise NotImplementedError(
                'Cluster-RL selector currently expects per-device batch_size=1. '
                'Use multi-GPU torchrun for data-parallel training.')

        cluster_ids, coords, valid_mask = self._valid_patch_inputs(
            patch_features, cluster_ids, coords)
        selector_features = patch_features.detach()
        probs, _, _ = self.cluster_selector(
            selector_features, question_embedding, cluster_ids,
            valid_mask=valid_mask)

        probs_1d = probs.squeeze(0)
        cluster_ids_1d = cluster_ids.squeeze(0)
        coords_1d = coords.squeeze(0) if coords is not None else None
        rollout_num = max(1, self.rollout_num)
        rollout_indices = []
        rollout_logprobs = []
        rollout_losses = []

        for _ in range(rollout_num):
            selected_indices, rollout_logprob = cluster_balanced_sample_with_logprob(
                probs_1d, cluster_ids_1d, coords_1d, self.selected_patch_num)
            if selected_indices.numel() == 0:
                selected_indices = cluster_balanced_topk(
                    probs_1d, cluster_ids_1d, coords_1d,
                    max(1, min(self.selected_patch_num, probs_1d.numel())))
                rollout_logprob = probs_1d.float().new_zeros(())
            selected_indices = selected_indices.to(patch_features.device)
            rollout_indices.append(selected_indices)
            rollout_logprobs.append(rollout_logprob)

        with torch.no_grad():
            rollout_losses = self._batched_rollout_answer_losses(
                base_data, patch_features, rollout_indices)

        rollout_loss_tensor = torch.stack(rollout_losses)
        rewards = -rollout_loss_tensor
        best_rollout_id = int(torch.argmin(rollout_loss_tensor).item())
        best_indices = rollout_indices[best_rollout_id]
        best_pixel_values = patch_features.index_select(1, best_indices)
        best_inputs = self._prepare_llm_inputs(base_data, best_pixel_values)
        llm_loss = self.llm(**best_inputs).loss

        if rollout_num > 1:
            reward_std = rewards.std(unbiased=False)
            if torch.isfinite(reward_std) and reward_std > 0:
                advantages = (rewards - rewards.mean()) / (reward_std + 1e-8)
            else:
                advantages = torch.zeros_like(rewards)
        else:
            advantages = torch.zeros_like(rewards)

        logprobs = torch.stack(rollout_logprobs)
        advantages = advantages.detach().to(logprobs.device)
        rl_loss = -(logprobs * advantages).mean()
        total_loss = llm_loss + self.selector_rl_weight * rl_loss.to(llm_loss.dtype)

        if log_info is not None:
            log_info.update({
                'rl_enabled': True,
                'num_patches_all': int(patch_features.shape[1]),
                'num_selected_patches': int(best_indices.numel()),
                'patch_selection_rate': (
                    float(best_indices.numel()) / max(1, patch_features.shape[1])),
                'rollout_answer_losses': [
                    float(item.detach().cpu()) for item in rollout_loss_tensor
                ],
                'rollout_rewards': [
                    float(item.detach().cpu()) for item in rewards
                ],
                'rollout_advantages': [
                    float(item.detach().cpu()) for item in advantages
                ],
                'rollout_logprobs': [
                    float(item.detach().cpu()) for item in logprobs
                ],
                'reward_mean': float(rewards.mean().detach().cpu()),
                'reward_std': float(
                    rewards.std(unbiased=False).detach().cpu()
                    if rewards.numel() > 1 else torch.tensor(0.0)),
                'best_rollout_id': best_rollout_id,
                'quota': compute_cluster_quota(
                    cluster_ids_1d, self.selected_patch_num),
                'selected_cluster_counts': self._selected_cluster_summary(
                    best_indices, cluster_ids_1d),
            })

        return {
            'loss': total_loss,
            'vqa_nll': llm_loss.detach(),
            'selector_pg': rl_loss.detach().to(llm_loss.dtype),
        }

    def forward(self, data, data_samples=None, mode='loss'):
        self._update_weight()

        if self.is_first_iter:
            self.to(data['input_ids'].device)
            self.is_first_iter = False

        sample_id = data.pop('id', None)
        question_embedding = data.pop('question_embedding', None)
        cluster_ids = data.pop('weak_labels', None)
        coords = data.pop('coords', None)
        organ_name = data.pop('organ_name', None)
        case_name = data.pop('case_name', None)
        question = data.pop('question', None)
        answer = data.pop('answer', None)
        data.pop('idx_to_class', None)

        log_info = {
            'id': self._metadata_value(sample_id),
            'case_name': self._metadata_value(case_name),
            'organ_name': self._metadata_value(organ_name),
            'question': self._metadata_value(question),
            'answer': self._metadata_value(answer),
        }

        if 'pixel_values' in data:
            raw_pixel_values = data.pop('pixel_values')
            patch_features = self._project_patch_features(raw_pixel_values)

            can_select = (
                self.use_selector and self.cluster_selector is not None
                and question_embedding is not None and cluster_ids is not None)
            if can_select:
                projected_q_emb = self.question_prior_proj(
                    question_embedding.to(patch_features.device,
                                          dtype=self.llm.dtype))
                if mode == 'loss' and self.training:
                    loss_dict = self._compute_cluster_rl_loss(
                        data, patch_features, projected_q_emb, cluster_ids,
                        coords, log_info)
                    if self.training:
                        self._iter_counter.add_(1)
                    self._log_cluster_rl(log_info, loss_dict)
                    return loss_dict

                selected_indices, selector_info = self.select_patches_for_inference(
                    patch_features, projected_q_emb, cluster_ids, coords)
                log_info.update(selector_info)
                data['pixel_values'] = patch_features.index_select(
                    1, selected_indices)
            else:
                data['pixel_values'] = patch_features

            data = prepare_inputs_labels_for_multimodal(llm=self.llm, **data)

        if self.training:
            self._iter_counter.add_(1)

        if mode == 'loss':
            return self.compute_loss(data, data_samples, log_info=log_info)
        elif mode == 'predict':
            return self.predict(data, data_samples)
        elif mode == 'tensor':
            return self._forward(data, data_samples)
        else:
            raise NotImplementedError

    def _forward(self, data, data_samples=None):

        outputs = self.llm(**data)

        return outputs

    def predict(self, data, data_samples=None):
        outputs = self.llm(**data)
        logits_dict = [{'logits': logits} for logits in outputs.logits]
        return logits_dict

    def compute_loss(self, data, data_samples=None, log_info=None):
        """Computes the answer loss for non-RL/fallback paths."""
        outputs = self.llm(**data)
        vqa_loss = outputs.loss
        
        loss_dict = {
            'loss': vqa_loss,
            'vqa_nll': vqa_loss.detach(),
        }
        self._log_cluster_rl(log_info, loss_dict)
        return loss_dict

    def _log_cluster_rl(self, log_info=None, loss_dict=None):
        if not log_info or not self.training:
            return
        if not (self.selection_log_stdout or self.selection_log_file):
            return
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return
        loss_dict = loss_dict or {}
        selection_counts = log_info.get('selected_cluster_counts', {})
        if self.selection_log_stdout:
            print("\n" + "=" * 80)
            print("CLUSTER-RL TOKEN SELECTION LOG")
            print(f"  - ID: {log_info.get('id', 'N/A')}")
            print(f"  - Case Name: {log_info.get('case_name', 'N/A')}")
            print(f"  - Question: {log_info.get('question', 'N/A')}")
            print(f"  - GT Answer: {log_info.get('answer', 'N/A')}")
            print("-" * 40)
            print(f"  - Patch Counts (Selected/Total): "
                  f"{int(log_info.get('num_selected_patches', 0))} / "
                  f"{log_info.get('num_patches_all', 0)}")
            print(f"  - Final Patch Selection Rate: "
                  f"{log_info.get('patch_selection_rate', 0):.2%}")
            print(f"  - RL Enabled: {log_info.get('rl_enabled', False)}")
            print(f"  - Best Rollout: {log_info.get('best_rollout_id', 'N/A')}")
            print(f"  - Reward Mean/Std: "
                  f"{log_info.get('reward_mean', 0):.6f} / "
                  f"{log_info.get('reward_std', 0):.6f}")
            if selection_counts:
                print("  - Selected Cluster Counts:")
                for class_name, count in selection_counts.items():
                    print(f"    - {class_name:<24}: {count}")
            print("-" * 40)
            for name, value in loss_dict.items():
                if torch.is_tensor(value):
                    print(f"  - {name}: {value.detach().float().item():.6f}")
            print("=" * 80 + "\n")

        if not self.selection_log_file:
            return
        try:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            selection_details_str = "\n".join(
                [f"    - {name}: {count}" for name, count in selection_counts.items()])
            rollout_losses = log_info.get('rollout_answer_losses', [])
            rollout_rewards = log_info.get('rollout_rewards', [])
            rollout_advantages = log_info.get('rollout_advantages', [])
            rollout_logprobs = log_info.get('rollout_logprobs', [])
            losses_str = ", ".join(f"{item:.6f}" for item in rollout_losses)
            rewards_str = ", ".join(f"{item:.6f}" for item in rollout_rewards)
            advantages_str = ", ".join(
                f"{item:.6f}" for item in rollout_advantages)
            logprobs_str = ", ".join(
                f"{item:.6f}" for item in rollout_logprobs)
            log_content = (
                f"-------------------------- [{timestamp}] --------------------------\n"
                f"[Info]\n"
                f"    - ID:         {log_info.get('id', 'N/A')}\n"
                f"    - Case Name:  {log_info.get('case_name', 'N/A')}\n"
                f"    - Question:   {log_info.get('question', 'N/A')}\n"
                f"    - GT Answer:  {log_info.get('answer', 'N/A')}\n\n"
                f"[Cluster Quota]\n    - {log_info.get('quota', {})}\n\n"
                f"[Selected Cluster Counts]\n{selection_details_str}\n\n"
                f"[Patch Selection Results]\n"
                f"    - Total:    {log_info.get('num_patches_all', 0)}\n"
                f"    - Selected: {int(log_info.get('num_selected_patches', 0))}\n"
                f"    - Rate:     {log_info.get('patch_selection_rate', 0):.2%}\n\n"
                f"[Rollouts]\n"
                f"    - RL Enabled:     {log_info.get('rl_enabled', False)}\n"
                f"    - Answer Losses: {losses_str}\n"
                f"    - Rewards:       {rewards_str}\n"
                f"    - Advantages:    {advantages_str}\n"
                f"    - LogProbs:      {logprobs_str}\n"
                f"    - Reward Mean:   {log_info.get('reward_mean', 0):.6f}\n"
                f"    - Reward Std:    {log_info.get('reward_std', 0):.6f}\n"
                f"    - Best Rollout:  {log_info.get('best_rollout_id', 'N/A')}\n\n"
                f"[Loss]\n"
                + "\n".join(
                    f"    - {name}: {value.detach().float().item():.6f}"
                    for name, value in loss_dict.items()
                    if torch.is_tensor(value))
                + "\n\n\n"
            )
            self._log(log_content)
        except Exception as exc:
            warnings.warn(f'Failed to write selection log: {exc}')

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.llm, name)

    def to_hf(self,
              cfg,
              save_dir,
              fp32=False,
              save_pretrained_kwargs={},
              save_format='xtuner',
              **kwargs):
        if save_format == 'xtuner':
            self.to_xtuner_llava(cfg, save_dir, fp32, save_pretrained_kwargs)
        elif save_format == 'huggingface':
            self.to_huggingface_llava(cfg, save_dir, fp32,
                                      save_pretrained_kwargs)
        elif save_format == 'official':
            self.to_official_llava(cfg, save_dir, fp32, save_pretrained_kwargs)
        else:
            raise NotImplementedError

    def to_xtuner_llava(self,
                        cfg,
                        save_dir,
                        fp32=False,
                        save_pretrained_kwargs={}):
        # LLM
        self.llm.config.use_cache = True
        if not fp32:
            print_log('Convert LLM to float16', 'current')
            self.llm.half()
        if self.use_llm_lora:
            llm_path = osp.join(save_dir, 'llm_adapter')
            print_log(f'Saving LLM adapter to {llm_path}', 'current')
            self.llm.save_pretrained(llm_path, **save_pretrained_kwargs)
        elif not self.freeze_llm:
            llm_path = save_dir
            print_log(f'Saving LLM tokenizer to {llm_path}', 'current')
            tokenizer = BUILDER.build(cfg.tokenizer)
            tokenizer.save_pretrained(llm_path, **save_pretrained_kwargs)
            print_log(f'Saving LLM to {llm_path}', 'current')
            self.llm.save_pretrained(llm_path, **save_pretrained_kwargs)
        self.llm.config.use_cache = False

        # Visual Encoder
        if self.use_visual_encoder_lora:
            visual_encoder_path = osp.join(save_dir, 'visual_encoder_adapter')
            print_log(
                f'Saving visual_encoder adapter to {visual_encoder_path}',
                'current')
            self.visual_encoder.save_pretrained(visual_encoder_path,
                                                **save_pretrained_kwargs)
        elif not self.freeze_visual_encoder:
            visual_encoder_path = osp.join(save_dir, 'visual_encoder')
            print_log(
                'Saving visual_encoder image_processor to'
                f'{visual_encoder_path}', 'current')
            image_processor = BUILDER.build(cfg.image_processor)
            image_processor.save_pretrained(visual_encoder_path,
                                            **save_pretrained_kwargs)
            print_log(f'Saving visual_encoder to {visual_encoder_path}',
                      'current')
            self.visual_encoder.save_pretrained(visual_encoder_path,
                                                **save_pretrained_kwargs)

        # Projector
        projector_path = osp.join(save_dir, 'projector')
        print_log(f'Saving projector to {projector_path}', 'current')
        self.projector.save_pretrained(projector_path,
                                       **save_pretrained_kwargs)

        # LongNet_encoder
        LongNet_encoder_path = osp.join(save_dir, 'LongNet_encoder')
        print_log(f'Saving LongNet_encoder to {LongNet_encoder_path}', 'current')
        self.LongNet_encoder.save_pretrained(LongNet_encoder_path,
                                       **save_pretrained_kwargs)
        
        
        
        

    def to_huggingface_llava(self,
                             cfg,
                             save_dir,
                             fp32=False,
                             save_pretrained_kwargs={}):

        LLM_MAPPING = {
            'model': 'language_model.model',
            'lm_head': 'language_model.lm_head',
        }
        VIT_MAPPING = {
            'vision_model': 'vision_tower.vision_model',
        }
        PROJECTOR_MAPPING = {
            'model.0': 'multi_modal_projector.linear_1',
            'model.2': 'multi_modal_projector.linear_2',
        }
        LONGNET_MAPPING = {
            'layers.0': 'LongNet_encoder.layers.0',
            'layers.1': 'LongNet_encoder.layers.1',
            'layer_norm': 'LongNet_encoder.layer_norm'
        }

        assert getattr(self.llm, 'hf_quantizer', None) is None, \
            'This conversion format does not support quantized LLM.'

        # get state_dict
        llm = self.llm
        if self.use_llm_lora:
            llm = self.llm.merge_and_unload()
        llm.config.use_cache = True
        if not fp32:
            print_log('Convert LLM to float16', 'current')
            llm.half()

        assert isinstance(llm, LlamaForCausalLM), \
            'This conversion format only supports LlamaForCausalLM.'
        llm_state_dict = llm.state_dict()
        llm_state_dict = convert_state_dict_to_hf(llm_state_dict, LLM_MAPPING)

        need_visual_encoder = (not self.freeze_visual_encoder
                               or self.use_visual_encoder_lora)
        visual_encoder = self.visual_encoder
        if self.use_visual_encoder_lora:
            visual_encoder = self.visual_encoder.merge_and_unload()
        assert isinstance(visual_encoder, CLIPVisionModel),\
            'This conversion format only supports CLIPVisionModel.'
        if need_visual_encoder:
            visual_encoder_state_dict = visual_encoder.state_dict()
            visual_encoder_state_dict = convert_state_dict_to_hf(
                visual_encoder_state_dict, VIT_MAPPING)
        else:
            visual_encoder_state_dict = {}

        projector_state_dict = self.projector.state_dict()
        projector_state_dict = convert_state_dict_to_hf(
            projector_state_dict, PROJECTOR_MAPPING)

        LongNet_encoder_state_dict = self.LongNet_encoder.state_dict()
        LongNet_encoder_state_dict = convert_state_dict_to_hf(
            LongNet_encoder_state_dict, LONGNET_MAPPING)

        state_dict = {
            **projector_state_dict,
            **llm_state_dict,
            **visual_encoder_state_dict,
            **LongNet_encoder_state_dict
        }

        # init model
        text_config = llm.config
        vision_config = visual_encoder.config
        config = LlavaConfig(
            text_config=text_config,
            vision_config=vision_config,
            attn_implementation='eager')

        with init_empty_weights():
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore', message='.*non-meta.*', category=UserWarning)
                model = LlavaForConditionalGeneration(config)
        model.load_state_dict(state_dict, strict=True, assign=True)

        # processor
        cfg.tokenizer.type = LlamaTokenizerFast.from_pretrained
        tokenizer = BUILDER.build(cfg.tokenizer)

        tokenizer.add_tokens(
            AddedToken(DEFAULT_IMAGE_TOKEN, special=True, normalized=False),
            special_tokens=True)
        tokenizer.add_special_tokens({'pad_token': '<pad>'})

        image_processor = BUILDER.build(cfg.image_processor)
        assert isinstance(image_processor, CLIPImageProcessor),\
            'This conversion format only supports CLIPImageProcessor.'

        processor = LlavaProcessor(
            tokenizer=tokenizer, image_processor=image_processor)

        # Pad to 64 for performance reasons
        pad_shape = 64

        pre_expansion_embeddings = \
            model.language_model.model.embed_tokens.weight.data
        mu = torch.mean(pre_expansion_embeddings, dim=0).float()
        n = pre_expansion_embeddings.size()[0]
        sigma = ((pre_expansion_embeddings - mu).T
                 @ (pre_expansion_embeddings - mu)) / n
        dist = torch.distributions.multivariate_normal.MultivariateNormal(
            mu, covariance_matrix=1e-5 * sigma)

        # We add an image token so we need to resize the model
        ori_vocab_size = config.text_config.vocab_size
        tokenizer_vocab_size = tokenizer.encode('<pad>')[-1]
        added_token = tokenizer_vocab_size - ori_vocab_size

        if added_token > 0:
            model.resize_token_embeddings(ori_vocab_size + added_token,
                                          pad_shape)
            model.language_model.model.embed_tokens.weight.data[
                ori_vocab_size:] = torch.stack(
                    tuple(
                        dist.sample()
                        for _ in range(model.language_model.model.embed_tokens.
                                       weight.data[ori_vocab_size:].shape[0])),
                    dim=0,
                )
            model.language_model.lm_head.weight.data[
                ori_vocab_size:] = torch.stack(
                    tuple(dist.sample()
                          for _ in range(model.language_model.lm_head.weight.
                                         data[ori_vocab_size:].shape[0])),
                    dim=0,
                )
        model.config.image_token_index = tokenizer.encode(
            DEFAULT_IMAGE_TOKEN)[-1]
        model.config.pad_token_id = tokenizer.encode('<pad>')[-1]

        # save
        print_log(f'Saving to {save_dir}', 'current')
        model.save_pretrained(save_dir, **save_pretrained_kwargs)
        processor.save_pretrained(save_dir, **save_pretrained_kwargs)

    def to_official_llava(self,
                          cfg,
                          save_dir,
                          fp32=False,
                          save_pretrained_kwargs={}):

        VIT_MAPPING = {
            'vision_model': 'model.vision_tower.vision_tower.vision_model',
        }
        PROJECTOR_MAPPING = {
            'model.0': 'model.mm_projector.0',
            'model.2': 'model.mm_projector.2',
        }
        LONGNET_MAPPING = {
            'layers.0': 'LongNet_encoder.layers.0',
            'layers.1': 'LongNet_encoder.layers.1',
            'layer_norm': 'LongNet_encoder.layer_norm'
        }

        try:
            from llava.model import LlavaConfig, LlavaLlamaForCausalLM
        except ImportError:
            raise ImportError(
                'Please install llava with '
                '`pip install git+https://github.com/haotian-liu/LLaVA.git '
                '--no-deps`.')

        assert getattr(self.llm, 'hf_quantizer', None) is None, \
            'This conversion format does not support quantized LLM.'

        # get state_dict
        llm = self.llm
        if self.use_llm_lora:
            llm = self.llm.merge_and_unload()
        llm.config.use_cache = True
        if not fp32:
            print_log('Convert LLM to float16', 'current')
            llm.half()

        assert isinstance(llm, LlamaForCausalLM), \
            'This conversion format only supports LlamaForCausalLM.'
        llm_state_dict = llm.state_dict()

        need_visual_encoder = (not self.freeze_visual_encoder
                               or self.use_visual_encoder_lora)
        visual_encoder = self.visual_encoder
        if self.use_visual_encoder_lora:
            visual_encoder = self.visual_encoder.merge_and_unload()
        assert isinstance(visual_encoder, CLIPVisionModel),\
            'This conversion format only supports CLIPVisionModel.'
        if need_visual_encoder:
            visual_encoder_state_dict = visual_encoder.state_dict()
            visual_encoder_state_dict = convert_state_dict_to_hf(
                visual_encoder_state_dict, VIT_MAPPING)
        else:
            visual_encoder_state_dict = {}

        projector_state_dict = self.projector.state_dict()
        projector_state_dict = convert_state_dict_to_hf(
            projector_state_dict, PROJECTOR_MAPPING)

        LongNet_encoder_state_dict = self.LongNet_encoder.state_dict()
        LongNet_encoder_state_dict = convert_state_dict_to_hf(
            LongNet_encoder_state_dict, LONGNET_MAPPING)

        state_dict = {
            **projector_state_dict,
            **llm_state_dict,
            **visual_encoder_state_dict,
            **LongNet_encoder_state_dict
        }

        # init model
        tokenizer = BUILDER.build(cfg.tokenizer)
        image_processor = BUILDER.build(cfg.image_processor)
        assert isinstance(image_processor, CLIPImageProcessor),\
            'This conversion format only supports CLIPImageProcessor.'

        llava_config_dict = llm.config.__dict__.copy()
        llava_config_dict.update(
            dict(
                image_aspect_ratio='pad',
                mm_hidden_size=visual_encoder.config.hidden_size,
                mm_projector_type=f'mlp{self.projector_depth}x_gelu',
                mm_use_im_patch_token=False,
                mm_use_im_start_end=False,
                mm_vision_select_feature='patch',
                mm_vision_select_layer=self.visual_select_layer,
                mm_vision_tower=visual_encoder.config.name_or_path,
                unfreeze_mm_vision_tower=need_visual_encoder,
                model_type='llava',
                use_cache=True,
                use_mm_proj=True))

        llava_config = LlavaConfig(**llava_config_dict)

        with init_empty_weights():
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore', message='.*non-meta.*', category=UserWarning)
                model = LlavaLlamaForCausalLM(llava_config)

        model.load_state_dict(state_dict, strict=True, assign=True)

        # save
        print_log(f'Saving to {save_dir}', 'current')

        model.save_pretrained(save_dir, **save_pretrained_kwargs)
        image_processor.save_pretrained(save_dir, **save_pretrained_kwargs)
        tokenizer.save_pretrained(save_dir, **save_pretrained_kwargs)
