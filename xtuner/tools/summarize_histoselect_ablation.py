import argparse
import csv
import json
import os
from pathlib import Path


DEFAULT_BROAD_COLUMNS = ('Microscopy', 'Diagnosis', 'Clinical')


def _load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _read_config(run_dir):
    config_path = run_dir / 'run_config.json'
    if config_path.exists():
        return _load_json(config_path)
    return {}


def _metric_percent(metric):
    if not isinstance(metric, dict):
        return None
    value = metric.get('accuracy_percent')
    if value is not None:
        return value
    accuracy = metric.get('accuracy')
    return accuracy * 100 if accuracy is not None else None


def _write_csv(path, rows, preferred_fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    all_fields = list(preferred_fields)
    for row in rows:
        for key in row:
            if key not in all_fields:
                all_fields.append(key)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(rows)


def _collect_one(metrics_path):
    eval_dir = metrics_path.parent
    run_dir = eval_dir.parent
    metrics = _load_json(metrics_path)
    config = _read_config(run_dir)

    run_name = config.get('run_name') or run_dir.name
    broad = metrics.get('by_broad_category', {})
    summary = {
        'run_name': run_name,
        'run_dir': str(run_dir),
        'train_dir': str(run_dir / 'train'),
        'eval_dir': str(eval_dir),
        'checkpoint': config.get('checkpoint', ''),
        'selected_patch_num': config.get('selected_patch_num', ''),
        'rollout_num': config.get('rollout_num', ''),
        'rollout_batch_size': config.get('rollout_batch_size', ''),
        'selector_rl_weight': config.get('selector_rl_weight', ''),
        'selector_attn_dim': config.get('selector_attn_dim', ''),
        'enable_long_net': config.get('enable_long_net', ''),
        'max_epochs': config.get('max_epochs', ''),
        'max_iters': config.get('max_iters', ''),
        'status': config.get('status', ''),
        'closed_choice_total': metrics.get('closed_choice_total'),
        'closed_choice_parsed': metrics.get('closed_choice_parsed'),
        'closed_choice_correct': metrics.get('closed_choice_correct'),
        'closed_choice_accuracy': metrics.get('closed_choice_accuracy'),
        'closed_choice_accuracy_percent':
        metrics.get('closed_choice_accuracy_percent'),
        'closed_choice_parse_rate': metrics.get('closed_choice_parse_rate'),
    }
    for category in DEFAULT_BROAD_COLUMNS:
        summary[f'{category}_accuracy_percent'] = _metric_percent(
            broad.get(category))
        summary[f'{category}_total'] = (
            broad.get(category, {}).get('total')
            if isinstance(broad.get(category), dict) else None)

    category_rows = []
    for key, grouped in metrics.items():
        if not key.startswith('by_') or not isinstance(grouped, dict):
            continue
        group_field = key[len('by_'):]
        for category, values in sorted(grouped.items()):
            category_rows.append({
                'run_name': run_name,
                'run_dir': str(run_dir),
                'group_field': group_field,
                'category': category,
                'total': values.get('total'),
                'parsed': values.get('parsed'),
                'correct': values.get('correct'),
                'accuracy': values.get('accuracy'),
                'accuracy_percent': values.get('accuracy_percent'),
                'parse_rate': values.get('parse_rate'),
                'selected_patch_num': config.get('selected_patch_num', ''),
                'rollout_num': config.get('rollout_num', ''),
                'rollout_batch_size': config.get('rollout_batch_size', ''),
                'selector_rl_weight': config.get('selector_rl_weight', ''),
                'selector_attn_dim': config.get('selector_attn_dim', ''),
                'enable_long_net': config.get('enable_long_net', ''),
            })
    return summary, category_rows


def main():
    parser = argparse.ArgumentParser(
        description='Summarize HistoSelect ablation metrics into CSV files.')
    parser.add_argument('ablation_root')
    parser.add_argument(
        '--out-summary',
        default=None,
        help='CSV path for one-row-per-run summary.')
    parser.add_argument(
        '--out-category',
        default=None,
        help='CSV path for one-row-per-run-per-category metrics.')
    parser.add_argument(
        '--metrics-name',
        default='metrics.json',
        help='Metrics filename to search under ablation_root.')
    args = parser.parse_args()

    root = Path(args.ablation_root).resolve()
    metrics_paths = sorted(root.glob(f'*/eval/{args.metrics_name}'))
    if not metrics_paths:
        raise FileNotFoundError(
            f'No */eval/{args.metrics_name} files found under {root}')

    summaries = []
    category_rows = []
    for metrics_path in metrics_paths:
        summary, rows = _collect_one(metrics_path)
        summaries.append(summary)
        category_rows.extend(rows)

    out_summary = args.out_summary or str(root / 'ablation_summary.csv')
    out_category = args.out_category or str(root / 'ablation_category_metrics.csv')

    _write_csv(
        out_summary,
        summaries,
        preferred_fields=[
            'run_name', 'status', 'selected_patch_num', 'rollout_num',
            'rollout_batch_size', 'selector_rl_weight', 'selector_attn_dim',
            'enable_long_net', 'max_epochs', 'max_iters',
            'closed_choice_accuracy_percent', 'Microscopy_accuracy_percent',
            'Diagnosis_accuracy_percent', 'Clinical_accuracy_percent',
            'closed_choice_total', 'closed_choice_correct',
            'closed_choice_parse_rate', 'checkpoint', 'run_dir', 'eval_dir',
            'train_dir'
        ])
    _write_csv(
        out_category,
        category_rows,
        preferred_fields=[
            'run_name', 'group_field', 'category', 'accuracy_percent', 'total',
            'correct', 'parsed', 'parse_rate', 'selected_patch_num',
            'rollout_num', 'rollout_batch_size', 'selector_rl_weight',
            'selector_attn_dim', 'enable_long_net', 'run_dir'
        ])

    print(
        json.dumps(
            {
                'ablation_root': str(root),
                'runs': len(summaries),
                'summary_csv': out_summary,
                'category_csv': out_category,
            },
            indent=2))


if __name__ == '__main__':
    main()
