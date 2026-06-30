# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import json
import h5py
import os.path as osp
from types import FunctionType
import deepspeed

from mmengine.config import Config, DictAction
from mmengine.registry import RUNNERS
from mmengine.runner import Runner
from sympy import im

from xtuner.configs import cfgs_name_path
from xtuner.model.utils import guess_load_checkpoint
from xtuner.registry import MAP_FUNC
from xtuner.utils import (DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX,
                          StopWordStoppingCriteria)
import torch
from xtuner.model.utils import LoadWoInit, prepare_inputs_labels_for_multimodal
from transformers import (AutoModel, AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, CLIPImageProcessor,
                          CLIPVisionModel, GenerationConfig)
from xtuner.utils import PROMPT_TEMPLATE
import torch.nn.functional as F
from PIL import Image
import pandas as pd
import numpy as np
from transformers import GenerationConfig, StoppingCriteriaList
try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

import os

TORCH_DTYPE_MAP = dict(
    fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32, auto='auto')


def resolve_data_file(prefix, organ_name, identifier, subdir, case_name, suffix):
    candidates = []
    if organ_name:
        if identifier:
            candidates.append(os.path.join(
                prefix, f'{organ_name}{identifier}', subdir, case_name + suffix))
        candidates.append(os.path.join(
            prefix, organ_name, subdir, case_name + suffix))
    candidates.append(os.path.join(prefix, subdir, case_name + suffix))
    candidates.append(os.path.join(prefix, case_name + suffix))
    if identifier:
        candidates.append(os.path.join(
            prefix, identifier.lstrip('_'), subdir, case_name + suffix))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]

def parse_args():
    parser = argparse.ArgumentParser(description='Test model')
    parser.add_argument('config', help='config file name or path.')
    parser.add_argument('--checkpoint', default=None, help='checkpoint file')
    parser.add_argument('--test_json_path', default=None, help='Path to the test JSON file.')
    parser.add_argument('--question_embedding_path', default=None, help='Path to the question embeddings .pt file.')
    parser.add_argument('--output_log_json', default=None, help='Path to save detailed JSON log for analysis.')
    parser.add_argument('--feature_root', default=None, help='Root directory for CONCH feature files.')
    parser.add_argument('--weak_label_root', default=None, help='Root directory for weak-label H5 files.')
    parser.add_argument('--feature_identifier', default=None, help='Feature folder suffix, e.g. _448x448_b20_t15.')
    parser.add_argument('--sample_num', type=int, default=None, help='Maximum number of patches sampled per slide.')
    parser.add_argument('--max_samples', type=int, default=None, help='Maximum number of test samples to run.')
    parser.add_argument(
        '--gpu_log_interval',
        type=int,
        default=20,
        help='Print CUDA memory every N evaluated samples. Set <=0 to disable.')
    parser.add_argument(
        '--load_config_pretrained',
        action='store_true',
        help='Force loading model.pretrained_pth from the config before loading --checkpoint.')
    parser.add_argument(
        '--skip_config_pretrained',
        action='store_true',
        help='Force skipping model.pretrained_pth from the config. Use only when '
        'the local LLM directory contains complete base weights.')

    parser.add_argument(
    '--torch-dtype',
    default='bf16',
    choices=TORCH_DTYPE_MAP.keys(),
    help='Override the default `torch.dtype` and load the model under '
    'a specific `dtype`.')
    parser.add_argument(
        '--work-dir',
        help='the directory to save the file containing evaluation metrics')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def register_function(cfg_dict):
    if isinstance(cfg_dict, dict):
        for key, value in dict.items(cfg_dict):
            if isinstance(value, FunctionType):
                value_str = str(value)
                if value_str not in MAP_FUNC:
                    MAP_FUNC.register_module(module=value, name=value_str)
                cfg_dict[key] = value_str
            else:
                register_function(value)
    elif isinstance(cfg_dict, (list, tuple)):
        for value in cfg_dict:
            register_function(value)


def describe_cuda(device):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')
    if device.type != 'cuda':
        return f'CUDA unavailable; running on CPU. CUDA_VISIBLE_DEVICES={visible}'
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    total_gb = props.total_memory / 1024**3
    return (
        f'Using cuda:{idx} ({props.name}, {total_gb:.1f} GB visible). '
        f'CUDA_VISIBLE_DEVICES={visible}')


def describe_model_device(model):
    try:
        param = next(model.parameters())
    except StopIteration:
        return 'model has no parameters'
    return f'first_param_device={param.device}, first_param_dtype={param.dtype}'


def log_cuda_memory(prefix):
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_allocated = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f'{prefix}: cuda_allocated={allocated:.2f}GB, '
        f'cuda_reserved={reserved:.2f}GB, cuda_max_allocated={max_allocated:.2f}GB',
        flush=True)


def log_weight_probe(model):
    suffixes = ('embed_tokens.weight', 'lm_head.weight')
    seen = set()
    for name, param in model.named_parameters():
        if not any(name.endswith(suffix) for suffix in suffixes):
            continue
        if name in seen:
            continue
        seen.add(name)
        sample = param.detach().flatten()[:1024].float()
        print(
            f'[HistoSelect test] weight probe {name}: '
            f'device={param.device}, dtype={param.dtype}, '
            f'mean={sample.mean().item():.6f}, '
            f'std={sample.std(unbiased=False).item():.6f}, '
            f'finite={bool(torch.isfinite(sample).all().item())}',
            flush=True)


def has_local_hf_weights(model_path):
    if not model_path or not osp.isdir(model_path):
        return False
    names = set(os.listdir(model_path))
    if 'model.safetensors.index.json' in names or 'pytorch_model.bin.index.json' in names:
        return True
    return any(
        name.endswith('.safetensors') or name.startswith('pytorch_model')
        for name in names)


def model_cfg_get(cfg, key, default=None):
    if cfg.get('model', None) is None:
        return default
    return cfg.model.get(key, default)

def main():
    args = parse_args()
    if torch.cuda.is_available():
        local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device('cpu')
    print(f'[HistoSelect test] {describe_cuda(device)}', flush=True)

    if not osp.isfile(args.config):
        try:
            args.config = cfgs_name_path[args.config]
        except KeyError:
            raise FileNotFoundError(f'Cannot find {args.config}')
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    llm_cfg = cfg.model.get('llm', {}) if cfg.get('model', None) is not None else {}
    llm_path = cfg.get(
        'llm_name_or_path',
        llm_cfg.get('pretrained_model_name_or_path',
                    cfg.get('HISTOSELECT_LLM_PATH', None)))
    init_from_config = bool(llm_cfg.get('init_from_config', False))
    config_pretrained = model_cfg_get(cfg, 'pretrained_pth')
    should_skip_config_pretrained = False
    if args.skip_config_pretrained:
        should_skip_config_pretrained = True
    elif args.load_config_pretrained:
        should_skip_config_pretrained = False
    elif config_pretrained is not None:
        should_skip_config_pretrained = (not init_from_config) or has_local_hf_weights(llm_path)

    if should_skip_config_pretrained:
        if cfg.get('pretrained_pth', None) is not None:
            cfg.pretrained_pth = None
        if cfg.get('model', None) is not None and cfg.model.get(
                'pretrained_pth', None) is not None:
            cfg.model.pretrained_pth = None
        print('[HistoSelect test] skip config pretrained_pth; base LLM is expected from local HF weights or checkpoint.', flush=True)
    elif config_pretrained is not None:
        print(
            '[HistoSelect test] keep config pretrained_pth because local HF '
            'base weights are not complete; this restores frozen LLM weights '
            'before loading the trained selector checkpoint.',
            flush=True)
    register_function(cfg._cfg_dict)
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        data_root = os.getenv('WSILLM_DATA_ROOT', '/data/yuhaowang/WSILLM')
        output_root = os.getenv('HISTOSELECT_OUTPUT_ROOT',
                                osp.join(data_root, 'HistoSelect'))
        cfg.work_dir = osp.join(output_root, 'outputs', 'eval', 'work_dir')
    cfg.work_dir = osp.abspath(cfg.work_dir)
    os.makedirs(cfg.work_dir, exist_ok=True)
    print(f'[HistoSelect test] work_dir={cfg.work_dir}', flush=True)
    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)

    dataset_cfg = cfg.get('llava_dataset', {})
    feature_root = args.feature_root or dataset_cfg.get(
        'image_feature_prefix', './data/features/conch_v1')
    weak_label_root = args.weak_label_root or dataset_cfg.get(
        'weak_label_prefix', './data/weak_labels')
    feature_identifier = args.feature_identifier
    if feature_identifier is None:
        feature_identifier = dataset_cfg.get('identifier', '_448x448_b20_t15')
    sample_num = args.sample_num or dataset_cfg.get('sample_num', 10000)
    target_dtype = TORCH_DTYPE_MAP[args.torch_dtype]
    runner.model.to(device=device, dtype=target_dtype)
    print(
        f'[HistoSelect test] model moved before checkpoint load: '
        f'{describe_model_device(runner.model)}',
        flush=True)
    if args.checkpoint is None:
        raise ValueError('--checkpoint is required for HistoSelect testing.')
    model_kwargs = {
        'trust_remote_code': True,
        'torch_dtype': target_dtype
    }
    state_dict = guess_load_checkpoint(args.checkpoint)
    load_info = runner.model.load_state_dict(state_dict, strict=False)
    missing_keys = getattr(load_info, 'missing_keys', [])
    unexpected_keys = getattr(load_info, 'unexpected_keys', [])
    print(
        f'[HistoSelect test] checkpoint loaded with '
        f'{len(missing_keys)} missing keys and {len(unexpected_keys)} unexpected keys.',
        flush=True)
    del state_dict
    runner.model.eval()
    runner.model.to(device=device, dtype=model_kwargs['torch_dtype'])
    print(
        f'[HistoSelect test] model ready for inference: '
        f'{describe_model_device(runner.model)}',
        flush=True)
    log_weight_probe(runner.model)
    log_cuda_memory('[HistoSelect test] after model load')
    runner.logger.info(f'Load checkpoint from {args.checkpoint}')

    llm_name_or_path = cfg.get(
        'llm_name_or_path',
        cfg.get('HISTOSELECT_LLM_PATH', 'Qwen/Qwen2.5-7B-Instruct'))
    tokenizer = AutoTokenizer.from_pretrained(
                llm_name_or_path,
                trust_remote_code=True,
                local_files_only=osp.exists(llm_name_or_path)
                or cfg.get('HISTOSELECT_LLM_PATH', None) is not None,
                encode_special_tokens=True)

    # Access the underlying model directly (user already provided this)
    llm = runner.model.llm
    LongNet_encoder = runner.model.LongNet_encoder
    projector = runner.model.projector
    question_prior_proj = runner.model.question_prior_proj
    cluster_text_fields = list(getattr(runner.model, 'cluster_text_fields', []))
    if not cluster_text_fields:
        cluster_text_fields = list(dataset_cfg.get('cluster_text_fields', []))
    if not cluster_text_fields:
        raise ValueError('cluster_text_fields is missing from model/config.')
    class_to_idx_map = {name: idx for idx, name in enumerate(cluster_text_fields)}
    
    if args.question_embedding_path:
        question_embeddings = torch.load(args.question_embedding_path, map_location='cpu')
    else:
        question_embeddings = None
    
    with open(args.test_json_path, 'r') as f:
        test_data = json.load(f)
    if args.max_samples is not None and args.max_samples > 0:
        test_data = test_data[:args.max_samples]
    print(f"Loaded {len(test_data)} samples from {args.test_json_path}")
    
    closed_results = []
    open_results = []

    iterator = tqdm(test_data, desc='HistoSelect eval') if tqdm else test_data
    for i, item in enumerate(iterator):
        print('*'*30)
        
        image_path = item['image']
        # tumor_name becomes "TCGA-LUSC"
        tumor_name = os.path.dirname(image_path).replace('TCGA-', '')
        # base_filename becomes "TCGA-21-1083-01Z-00-DX1.pt"
        base_filename = os.path.basename(image_path)
        # case_name becomes "TCGA-21-1083-01Z-00-DX1"
        case_name = os.path.splitext(base_filename)[0]
        
        print(f"Processing ID: {i}, Slide: {case_name}, Tumor: {tumor_name}")
        
        compression_rate = 1.0
        sampler_selection_rate = 1.0
        test_image_file = resolve_data_file(
            feature_root, tumor_name.lower(), feature_identifier,
            'pt_files', case_name, '.pt')
        if not os.path.exists(test_image_file):
            test_image_file = resolve_data_file(
                feature_root, tumor_name.lower(), feature_identifier,
                'h5_files', case_name, '.h5')
        weak_label_file = resolve_data_file(
            weak_label_root, tumor_name.lower(), '',
            'h5_files', case_name, '.h5')
        
        if not os.path.exists(test_image_file) or not os.path.exists(weak_label_file):
            print(f"Skipping slide {case_name} due to missing feature or label file.")
            with open("missing_WSI_log.txt", "a") as f:
                f.write(f"Image: {test_image_file}, WeakLabel: {weak_label_file}\n")
            continue
        
        with h5py.File(weak_label_file, 'r') as h5_label_file:
            byte_labels = h5_label_file['labels'][:]
            if 'coords' in h5_label_file:
                coords = h5_label_file['coords'][:].astype(np.int64)
            else:
                coords = None

        string_labels = [label.decode('utf-8') for label in byte_labels]
        missing_labels = sorted(set(string_labels) - set(class_to_idx_map))
        if missing_labels:
            raise KeyError(
                f"{case_name} contains labels not present in "
                f"cluster_text_fields: {missing_labels}")
        weak_label_indices = [class_to_idx_map[label] for label in string_labels]
        weak_label_numpy = np.array(weak_label_indices, dtype=np.int64)
            
        if test_image_file.endswith('.h5'):
            with h5py.File(test_image_file, 'r') as h5_file:
                image = h5_file['features'][:]
                if 'coords' in h5_file:
                    coords = h5_file['coords'][:].astype(np.int64)
        else:
            image_cpu = torch.load(test_image_file, map_location='cpu')
            image = image_cpu.numpy()
        total_rows_before_sampling = image.shape[0]
        if coords is None:
            coords = np.stack(
                [np.arange(total_rows_before_sampling, dtype=np.int64),
                 np.zeros(total_rows_before_sampling, dtype=np.int64)],
                axis=1)
        if image.shape[0] != weak_label_numpy.shape[0]:
            raise ValueError(
                f"Mismatch in counts for {case_name}: "
                f"features={image.shape[0]}, labels={weak_label_numpy.shape[0]}")
        
        if total_rows_before_sampling >= sample_num:
            compression_rate = sample_num / total_rows_before_sampling
            indices = np.linspace(0, total_rows_before_sampling - 1, sample_num, dtype=int)
            image = image[indices]
            weak_label_numpy = weak_label_numpy[indices]
            coords = coords[indices]
        
        image = torch.from_numpy(image.reshape(1, -1, 512)).to(TORCH_DTYPE_MAP[args.torch_dtype])
        weak_label = torch.from_numpy(weak_label_numpy).long().unsqueeze(0).to(device)
        coords_tensor = torch.from_numpy(coords).long().unsqueeze(0).to(device)
        image = image.to(device)

        prompt_template = PROMPT_TEMPLATE.qwen_chat
        SYSTEM = ''
        full_input_text = item['conversations'][0]['value']
        sample_input = full_input_text.replace('<image>\n', '', 1)
        ground_truth_answer = item['conversations'][1]['value']
        print('Input: ', sample_input)

        instruction = prompt_template.get('INSTRUCTION', '{input}')
        sample_input_with_token = DEFAULT_IMAGE_TOKEN + '\n' + sample_input
        inputs = (SYSTEM + instruction).format(input=sample_input_with_token, round=1, **runner.cfg)
        chunk_encode = []
        for idx, chunk in enumerate(inputs.split(DEFAULT_IMAGE_TOKEN)):
            cur_encode = tokenizer.encode(chunk, add_special_tokens=(idx==0))
            chunk_encode.append(cur_encode)
        input_ids = []
        for idx, cur_chunk_encode in enumerate(chunk_encode):
            input_ids.extend(cur_chunk_encode)
            if idx != len(chunk_encode) - 1:
                input_ids.append(IMAGE_TOKEN_INDEX)
        input_ids = torch.tensor(input_ids).to(device)
        
        with torch.no_grad():
            image = image.to(projector.dtype)
            if getattr(runner.model, 'enable_long_net', True):
                image = LongNet_encoder(
                    src_tokens=None,
                    token_embeddings=image.permute(1, 0, 2))["encoder_out"]
                image = image.permute(1, 0, 2)
            pixel_values = projector(image)
        
        log_entry = {
            "slide_id": case_name,
            "question_id": item['id'],
            "tumor": item.get('tumor'),
            "broad_category": item.get('broad_category'),
            "narrow_category": item.get('narrow_category'),
            "question": sample_input,
        }
        
        if runner.model.cluster_selector is not None and question_embeddings is not None:
            q_embedding_key = item['id']
            current_q_embedding = question_embeddings.get(q_embedding_key)
                
            if current_q_embedding is not None:
                current_q_embedding = current_q_embedding.to(image.device, dtype=image.dtype)
                
                with torch.no_grad():
                    projected_q_emb = question_prior_proj(current_q_embedding.unsqueeze(0).to(image.dtype))
                    original_token_count = pixel_values.shape[1]
                    selected_indices, selector_info = runner.model.select_patches_for_inference(
                        pixel_values, projected_q_emb, weak_label, coords_tensor)
                    pixel_values = pixel_values.index_select(1, selected_indices)
                    selected_token_count = pixel_values.shape[1]
                    if original_token_count > 0:
                        sampler_selection_rate = selected_token_count / original_token_count
                        
                    print(f"Selector reduced tokens from {original_token_count} to {pixel_values.shape[1]}")
                    
                    log_entry["patch_counts"] = {
                        "total_before_downsampling": int(total_rows_before_sampling),
                        "total_after_downsampling": original_token_count,
                        "total_after_selection": pixel_values.shape[1],
                    }
                    log_entry["sampler_selection_rate"] = sampler_selection_rate
                    log_entry["cluster_quota"] = selector_info.get('quota', {})
                    log_entry["selected_cluster_counts"] = selector_info.get(
                        'selected_cluster_counts', {})

            else:
                print("Could not find a corresponding Embedding.")
                
        # Access llm directly from runner.model
        mm_inputs = prepare_inputs_labels_for_multimodal(
            llm=runner.model.llm,
            input_ids=input_ids.unsqueeze(0),
            pixel_values=pixel_values)
        
        max_new_tokens=500
        gen_config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        stop_criteria = StoppingCriteriaList()
        for word in prompt_template.get('STOP_WORDS', []):
            stop_criteria.append(StopWordStoppingCriteria(tokenizer, word))
        
        with torch.inference_mode():
            generate_output = llm.generate(**mm_inputs, generation_config=gen_config, streamer=None, bos_token_id=tokenizer.bos_token_id, stopping_criteria=stop_criteria)
        generation_output = tokenizer.decode(generate_output[0])
        if generation_output.endswith('<|im_end|>'):
            generation_output = generation_output[:-10]
        print('Output: ', generation_output)

        log_entry['Answer'] = ground_truth_answer
        log_entry['Output'] = generation_output
        
        if ground_truth_answer.strip().upper() in ['A', 'B', 'C', 'D']:
            closed_results.append(log_entry)
        else:
            open_results.append(log_entry)

        if (args.gpu_log_interval > 0 and device.type == 'cuda'
                and (i == 0 or (i + 1) % args.gpu_log_interval == 0)):
            log_cuda_memory(f'[HistoSelect test] after sample {i + 1}')
            
    all_results = closed_results + open_results
    if args.output_log_json and all_results:
        with open(args.output_log_json, 'w') as f:
            json.dump(all_results, f, indent=4)

    print('Test ok!')


if __name__ == '__main__':
    main()
