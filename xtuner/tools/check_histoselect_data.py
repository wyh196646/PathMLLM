import argparse
import json
import os
import sys

import h5py
import torch


DEFAULT_CLUSTER_TEXT_FIELDS = [
    'malignant tissue', 'benign tissue', 'stroma', 'lymphocytes',
    'necrosis', 'adipose tissue', 'tissue artifact', 'blood vessel',
    'extracellular mucin', 'nerve', 'hemorrhage', 'smooth muscle',
    'plasma cells'
]


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_cluster_text_fields(path):
    if not path:
        return set(DEFAULT_CLUSTER_TEXT_FIELDS)
    with open(path, encoding='utf-8') as f:
        return set(json.load(f))


def infer_organ_name(image_file):
    first_part = image_file.split('/')[0]
    parts = first_part.split('-')
    if len(parts) > 1:
        return parts[1].lower()
    return first_part.lower()


def resolve_data_file(prefix, organ_name, identifier, subdir, case_name,
                      suffix):
    candidates = []
    if organ_name:
        if identifier:
            candidates.append(os.path.join(
                prefix, str(organ_name) + identifier, subdir,
                case_name + suffix))
        candidates.append(os.path.join(
            prefix, str(organ_name), subdir, case_name + suffix))
    candidates.append(os.path.join(prefix, subdir, case_name + suffix))
    candidates.append(os.path.join(prefix, case_name + suffix))
    if identifier:
        candidates.append(os.path.join(
            prefix, identifier.lstrip('_'), subdir, case_name + suffix))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def has_embedding(embedding_map, sample_id):
    if sample_id in embedding_map:
        return True
    sample_id_str = str(sample_id)
    if sample_id_str in embedding_map:
        return True
    if sample_id_str.isdigit() and int(sample_id_str) in embedding_map:
        return True
    return False


def parse_args():
    parser = argparse.ArgumentParser(
        description='Preflight-check HistoSelect training/test data.')
    parser.add_argument('--json', required=True, help='Instruction JSON path.')
    parser.add_argument(
        '--question-embedding-path',
        required=True,
        help='Question embedding .pt path.')
    parser.add_argument(
        '--feature-root',
        required=True,
        help='Feature root containing h5_files/.')
    parser.add_argument(
        '--weak-label-root',
        required=True,
        help='Weak-label root containing h5_files/.')
    parser.add_argument('--feature-identifier', default='')
    parser.add_argument(
        '--cluster-text-fields-json',
        default=None,
        help='Optional JSON list of legal weak-label names.')
    parser.add_argument(
        '--max-h5-samples',
        type=int,
        default=32,
        help='Number of samples whose H5 shapes/labels are checked. '
        'Use 0 to check every sample.')
    return parser.parse_args()


def main():
    args = parse_args()
    errors = []

    if not os.path.isfile(args.json):
        errors.append(f'Missing JSON: {args.json}')
        data = []
    else:
        data = load_json(args.json)
        if not isinstance(data, list):
            errors.append(f'JSON must be a list: {args.json}')
            data = []

    if not os.path.isfile(args.question_embedding_path):
        errors.append(
            f'Missing question embeddings: {args.question_embedding_path}')
        question_embeddings = {}
    else:
        question_embeddings = torch.load(
            args.question_embedding_path, map_location='cpu')
        if not isinstance(question_embeddings, dict):
            errors.append('Question embeddings must be a dict keyed by id.')
            question_embeddings = {}

    if not os.path.isdir(args.feature_root):
        errors.append(f'Missing feature root: {args.feature_root}')
    if not os.path.isdir(args.weak_label_root):
        errors.append(f'Missing weak-label root: {args.weak_label_root}')

    legal_labels = load_cluster_text_fields(args.cluster_text_fields_json)
    missing_feature = []
    missing_weak_label = []
    missing_embedding = []
    malformed = []
    h5_mismatch = []
    bad_labels = []

    h5_limit = len(data) if args.max_h5_samples == 0 else args.max_h5_samples
    checked_h5 = 0

    for idx, item in enumerate(data):
        sample_id = item.get('id')
        image_file = item.get('image')
        conversations = item.get('conversations', [])
        if (sample_id is None or not image_file or len(conversations) < 2
                or conversations[0].get('from') != 'human'
                or conversations[1].get('from') != 'gpt'):
            malformed.append(idx)
            continue

        if not has_embedding(question_embeddings, sample_id):
            missing_embedding.append(str(sample_id))

        organ_name = infer_organ_name(image_file)
        case_name = os.path.splitext(os.path.basename(image_file))[0]
        feature_file = resolve_data_file(
            args.feature_root, organ_name, args.feature_identifier,
            'h5_files', case_name, '.h5')
        weak_label_file = resolve_data_file(
            args.weak_label_root, organ_name, '', 'h5_files', case_name,
            '.h5')

        feature_exists = os.path.exists(feature_file)
        weak_label_exists = os.path.exists(weak_label_file)
        if not feature_exists:
            missing_feature.append(case_name)
        if not weak_label_exists:
            missing_weak_label.append(case_name)
        if not feature_exists or not weak_label_exists:
            continue

        if checked_h5 >= h5_limit:
            continue
        checked_h5 += 1

        with h5py.File(feature_file, 'r') as feature_h5:
            if 'features' not in feature_h5:
                h5_mismatch.append(f'{case_name}: missing features dataset')
                continue
            feature_count = feature_h5['features'].shape[0]

        with h5py.File(weak_label_file, 'r') as label_h5:
            if 'labels' not in label_h5:
                h5_mismatch.append(f'{case_name}: missing labels dataset')
                continue
            labels = label_h5['labels'][:]
            label_count = labels.shape[0]

        if feature_count != label_count:
            h5_mismatch.append(
                f'{case_name}: features={feature_count}, labels={label_count}')
        decoded_labels = [
            label.decode('utf-8') if isinstance(label, bytes) else str(label)
            for label in labels
        ]
        unknown = sorted(set(decoded_labels) - legal_labels)
        if unknown:
            bad_labels.append(f'{case_name}: {unknown}')

    if malformed:
        errors.append(f'Malformed JSON samples: {malformed[:20]}')
    if missing_feature:
        errors.append(
            'Missing feature H5 files: '
            f'{len(missing_feature)} samples, e.g. {missing_feature[:20]}')
    if missing_weak_label:
        errors.append(
            'Missing weak-label H5 files: '
            f'{len(missing_weak_label)} samples, e.g. '
            f'{missing_weak_label[:20]}')
    if missing_embedding:
        errors.append(
            'Missing question embeddings: '
            f'{len(missing_embedding)} samples, e.g. {missing_embedding[:20]}')
    if h5_mismatch:
        errors.append(f'H5 count/dataset errors: {h5_mismatch[:20]}')
    if bad_labels:
        errors.append(f'Unknown weak labels: {bad_labels[:20]}')

    summary = {
        'json': args.json,
        'samples': len(data),
        'feature_root': args.feature_root,
        'weak_label_root': args.weak_label_root,
        'question_embedding_path': args.question_embedding_path,
        'checked_h5_samples': checked_h5,
        'status': 'ok' if not errors else 'failed',
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if errors:
        print('\nPreflight errors:', file=sys.stderr)
        for error in errors:
            print(f'- {error}', file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
