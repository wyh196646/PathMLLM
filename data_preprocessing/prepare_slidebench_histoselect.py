import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter


DEFAULT_DATA_ROOT = '/data/yuhaowang/WSILLM/HistoSelect'
DEFAULT_FEATURE_ROOT = (
    '/data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/feature')
DEFAULT_WEAK_LABEL_ROOT = (
    '/data/yuhaowang/WSILLM/Processed-WSI/Slidebench-TCGA-CLAM/'
    'HistoSelect/weak_labels')


def _clean(value):
    if value is None:
        return ''
    return str(value).strip()


def _build_question(row, option_columns):
    question = _clean(row.get('Question'))
    options = []
    for option in option_columns:
        option_text = _clean(row.get(option))
        if option_text:
            options.append(f'{option}. {option_text}')
    if options:
        question = question + '\n' + '\n'.join(options)
    return question


def _has_slide_assets(slide_id, feature_root, weak_label_root):
    feature_path = os.path.join(feature_root, 'h5_files', slide_id + '.h5')
    weak_label_path = os.path.join(weak_label_root, 'h5_files', slide_id + '.h5')
    return os.path.exists(feature_path) and os.path.exists(weak_label_path)


def _convert_row(row, option_columns):
    slide_id = _clean(row.get('Slide'))
    tumor = _clean(row.get('Tumor'))
    sample_id = _clean(row.get('ID'))
    answer = _clean(row.get('Answer')).upper()
    image_prefix = f'TCGA-{tumor}' if tumor else 'TCGA'
    return {
        'id': sample_id,
        'image': f'{image_prefix}/{slide_id}.h5',
        'tumor': tumor,
        'broad_category': _clean(row.get('Broad Category')),
        'narrow_category': _clean(row.get('Narrow Category')),
        'conversations': [
            {
                'from': 'human',
                'value': '<image>\n' + _build_question(row, option_columns),
            },
            {
                'from': 'gpt',
                'value': answer,
            },
        ],
    }


def _split_by_slide(items, train_ratio, seed):
    slide_to_items = {}
    for item in items:
        slide_id = os.path.splitext(os.path.basename(item['image']))[0]
        slide_to_items.setdefault(slide_id, []).append(item)

    slide_ids = sorted(slide_to_items)
    rng = random.Random(seed)
    rng.shuffle(slide_ids)
    train_count = int(round(len(slide_ids) * train_ratio))
    train_slides = set(slide_ids[:train_count])

    train_items, test_items = [], []
    for slide_id in slide_ids:
        if slide_id in train_slides:
            train_items.extend(slide_to_items[slide_id])
        else:
            test_items.extend(slide_to_items[slide_id])
    train_items.sort(key=lambda item: int(item['id']) if item['id'].isdigit()
                     else item['id'])
    test_items.sort(key=lambda item: int(item['id']) if item['id'].isdigit()
                    else item['id'])
    return train_items, test_items


def _write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Prepare SlideBench-VQA-TCGA CSV for HistoSelect training.')
    parser.add_argument(
        '--csv',
        default='SlideBench-VQA-TCGA.csv',
        help='Input SlideBench-VQA-TCGA CSV.')
    parser.add_argument(
        '--output-root',
        default=DEFAULT_DATA_ROOT,
        help='Output root. JSONs are written under output-root/instruct.')
    parser.add_argument(
        '--feature-root',
        default=DEFAULT_FEATURE_ROOT,
        help='HistoSelect feature root containing h5_files/.')
    parser.add_argument(
        '--weak-label-root',
        default=DEFAULT_WEAK_LABEL_ROOT,
        help='HistoSelect weak-label root containing h5_files/.')
    parser.add_argument(
        '--dataset-dir',
        default='stage_2_vqa_selector_wsi-llava',
        help='Subdirectory under output-root/instruct.')
    parser.add_argument(
        '--train-json-name',
        default='train_merge_cleaned.json',
        help='Training JSON file name.')
    parser.add_argument(
        '--test-json-name',
        default='test_merge_cleaned.json',
        help='Test JSON file name.')
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.9,
        help='Train slide ratio for deterministic slide-level split.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--option-columns',
        default='A,B,C,D',
        help='Comma-separated option columns appended to the question.')
    parser.add_argument(
        '--embedding-in',
        default='SlideBench-VQA_question_embeddings.pt',
        help='Optional existing question embedding map to copy.')
    parser.add_argument(
        '--embedding-out',
        default=None,
        help='Output question embedding path. Defaults to '
        'output-root/embeddings/train_question_embeddings.pt.')
    parser.add_argument(
        '--test-embedding-out',
        default=None,
        help='Optional extra copy for test embeddings.')
    parser.add_argument(
        '--keep-missing-assets',
        action='store_true',
        help='Keep rows even if feature/weak-label H5 files are missing.')
    return parser.parse_args()


def main():
    args = parse_args()
    option_columns = [
        col.strip() for col in args.option_columns.split(',') if col.strip()]

    items = []
    skipped_missing = []
    answer_counter = Counter()
    with open(args.csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            slide_id = _clean(row.get('Slide'))
            if not slide_id:
                continue
            if not args.keep_missing_assets and not _has_slide_assets(
                    slide_id, args.feature_root, args.weak_label_root):
                skipped_missing.append(slide_id)
                continue
            item = _convert_row(row, option_columns)
            items.append(item)
            answer_counter[item['conversations'][1]['value']] += 1

    if not items:
        raise ValueError('No usable samples were produced from the CSV.')
    if not 0 < args.train_ratio < 1:
        raise ValueError('--train-ratio must be between 0 and 1.')

    train_items, test_items = _split_by_slide(items, args.train_ratio, args.seed)
    output_dir = os.path.join(args.output_root, 'instruct', args.dataset_dir)
    train_json = os.path.join(output_dir, args.train_json_name)
    test_json = os.path.join(output_dir, args.test_json_name)
    _write_json(train_json, train_items)
    _write_json(test_json, test_items)

    embedding_out = args.embedding_out or os.path.join(
        args.output_root, 'embeddings', 'train_question_embeddings.pt')
    copied_embeddings = []
    if args.embedding_in and os.path.exists(args.embedding_in):
        os.makedirs(os.path.dirname(os.path.abspath(embedding_out)),
                    exist_ok=True)
        shutil.copy2(args.embedding_in, embedding_out)
        copied_embeddings.append(embedding_out)

        test_embedding_out = args.test_embedding_out or os.path.join(
            args.output_root, 'embeddings',
            'wsi-llava_test_question_embeddings.pt')
        shutil.copy2(args.embedding_in, test_embedding_out)
        copied_embeddings.append(test_embedding_out)
    elif args.embedding_in:
        print(f'Warning: embedding input not found: {args.embedding_in}')

    stats = {
        'csv': os.path.abspath(args.csv),
        'train_json': train_json,
        'test_json': test_json,
        'train_samples': len(train_items),
        'test_samples': len(test_items),
        'train_slides': len({
            os.path.splitext(os.path.basename(item['image']))[0]
            for item in train_items
        }),
        'test_slides': len({
            os.path.splitext(os.path.basename(item['image']))[0]
            for item in test_items
        }),
        'skipped_missing_asset_rows': len(skipped_missing),
        'skipped_missing_asset_slides': sorted(set(skipped_missing)),
        'answer_counts': dict(sorted(answer_counter.items())),
        'copied_embeddings': copied_embeddings,
    }
    stats_path = os.path.join(output_dir, 'prepare_stats.json')
    _write_json(stats_path, stats)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
