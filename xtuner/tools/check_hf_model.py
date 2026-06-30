import argparse
import json
import os
import sys


def _exists(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def _check_indexed_weights(model_path, index_name):
    index_path = os.path.join(model_path, index_name)
    if not _exists(index_path):
        return None

    with open(index_path, encoding='utf-8') as f:
        index = json.load(f)
    weight_files = sorted(set(index.get('weight_map', {}).values()))
    missing = []
    for name in weight_files:
        path = os.path.join(model_path, name)
        if not _exists(path):
            missing.append(name)
    return weight_files, missing


def check_model(model_path, allow_missing_weights=False):
    errors = []
    if not os.path.isdir(model_path):
        errors.append(f'missing model directory: {model_path}')
        return errors

    required = ['config.json']
    tokenizer_candidates = [
        'tokenizer.json', 'tokenizer.model', 'vocab.json', 'merges.txt'
    ]
    for name in required:
        if not _exists(os.path.join(model_path, name)):
            errors.append(f'missing or empty {name}')

    if not any(_exists(os.path.join(model_path, name))
               for name in tokenizer_candidates):
        errors.append(
            'missing tokenizer files: expected one of '
            f'{tokenizer_candidates}')

    if allow_missing_weights:
        return errors

    safetensors_index = _check_indexed_weights(
        model_path, 'model.safetensors.index.json')
    bin_index = _check_indexed_weights(model_path, 'pytorch_model.bin.index.json')
    if safetensors_index is not None:
        weight_files, missing = safetensors_index
        if missing:
            errors.append(
                f'missing safetensors shards: {missing[:20]} '
                f'({len(missing)}/{len(weight_files)})')
        return errors
    if bin_index is not None:
        weight_files, missing = bin_index
        if missing:
            errors.append(
                f'missing pytorch shards: {missing[:20]} '
                f'({len(missing)}/{len(weight_files)})')
        return errors

    single_weight_candidates = [
        'model.safetensors', 'pytorch_model.bin', 'consolidated.00.pth'
    ]
    if not any(_exists(os.path.join(model_path, name))
               for name in single_weight_candidates):
        errors.append(
            'missing model weights: expected model.safetensors, '
            'pytorch_model.bin, consolidated.00.pth, or an index json.')
    return errors


def parse_args():
    parser = argparse.ArgumentParser(
        description='Check whether a local HuggingFace model directory is complete.')
    parser.add_argument('--model-path', required=True)
    parser.add_argument(
        '--allow-missing-weights',
        action='store_true',
        help='Only require config/tokenizer files. Use this when the LLM is '
        'instantiated from config and weights are loaded from a separate '
        'checkpoint such as stage2_pth.')
    return parser.parse_args()


def main():
    args = parse_args()
    errors = check_model(args.model_path, args.allow_missing_weights)
    if errors:
        print(f'Local model check failed: {args.model_path}', file=sys.stderr)
        for error in errors:
            print(f'- {error}', file=sys.stderr)
        return 1
    print(f'Local model check ok: {args.model_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
