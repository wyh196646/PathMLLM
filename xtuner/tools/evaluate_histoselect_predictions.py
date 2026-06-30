import argparse
from collections import defaultdict
import csv
import json
import re


CHOICES = {'A', 'B', 'C', 'D'}


def extract_choice(text):
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None

    for marker in ('<|im_start|>assistant', 'assistant\n', 'Assistant:'):
        if marker in text:
            text = text.split(marker)[-1].strip()
    text = text.replace('<|im_end|>', '').strip()

    upper = text.upper()
    if upper in CHOICES:
        return upper

    patterns = [
        r'(?i)(?:answer|option|答案|选项)\s*(?:is|:|为)?\s*[\(\[]?([ABCD])[\)\].:]?',
        r'^\s*[\(\[]?([ABCD])[\)\].:]',
        r'(?<![A-Z])([ABCD])(?![A-Z])',
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper()
    return None


FIELD_ALIASES = {
    'broad_category': ('broad_category', 'Broad Category', 'broad category'),
    'narrow_category': ('narrow_category', 'Narrow Category', 'narrow category'),
    'tumor': ('tumor', 'Tumor'),
}


def get_field(row, field):
    for key in FIELD_ALIASES.get(field, (field,)):
        value = row.get(key)
        if value not in (None, ''):
            return str(value)
    return None


def normalize_id(value):
    if value is None:
        return None
    return str(value).strip()


def load_test_metadata(path):
    if not path:
        return {}
    with open(path, encoding='utf-8') as f:
        rows = json.load(f)
    metadata = {}
    for row in rows:
        qid = normalize_id(row.get('id', row.get('ID')))
        if qid is None:
            continue
        metadata[qid] = {
            'tumor': get_field(row, 'tumor'),
            'broad_category': get_field(row, 'broad_category'),
            'narrow_category': get_field(row, 'narrow_category'),
        }
    return metadata


def summarize_closed(records):
    correct = sum(1 for record in records if record['pred'] == record['answer'])
    parsed = sum(1 for record in records if record['pred'] is not None)
    total = len(records)
    accuracy = correct / total if total else None
    parse_rate = parsed / total if total else None
    return {
        'total': total,
        'parsed': parsed,
        'correct': correct,
        'accuracy': accuracy,
        'accuracy_percent': accuracy * 100 if accuracy is not None else None,
        'parse_rate': parse_rate,
    }


def write_group_csv(metrics, out_path):
    rows = [{
        'group_field': 'overall',
        'category': 'overall',
        'total': metrics.get('closed_choice_total'),
        'parsed': metrics.get('closed_choice_parsed'),
        'correct': metrics.get('closed_choice_correct'),
        'accuracy': metrics.get('closed_choice_accuracy'),
        'accuracy_percent': metrics.get('closed_choice_accuracy_percent'),
        'parse_rate': metrics.get('closed_choice_parse_rate'),
    }]
    for key, grouped in metrics.items():
        if not key.startswith('by_') or not isinstance(grouped, dict):
            continue
        group_field = key[len('by_'):]
        for category, values in grouped.items():
            rows.append({
                'group_field': group_field,
                'category': category,
                'total': values.get('total'),
                'parsed': values.get('parsed'),
                'correct': values.get('correct'),
                'accuracy': values.get('accuracy'),
                'accuracy_percent': values.get('accuracy_percent'),
                'parse_rate': values.get('parse_rate'),
            })

    with open(out_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'group_field', 'category', 'total', 'parsed', 'correct',
                'accuracy', 'accuracy_percent', 'parse_rate'
            ])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('predictions_json')
    parser.add_argument(
        '--test-json',
        default=None,
        help='Original test JSON. Used to recover broad/narrow category fields '
        'for older predictions.json files.')
    parser.add_argument(
        '--group-fields',
        nargs='+',
        default=['broad_category', 'narrow_category'],
        help='Metadata fields used for grouped accuracy.')
    parser.add_argument('--out', default=None)
    parser.add_argument(
        '--csv-out',
        default=None,
        help='Optional CSV file with overall and grouped closed-choice metrics.')
    args = parser.parse_args()

    with open(args.predictions_json, encoding='utf-8') as f:
        rows = json.load(f)
    metadata = load_test_metadata(args.test_json)

    closed = []
    for row in rows:
        qid = normalize_id(row.get('question_id', row.get('id', row.get('ID'))))
        if qid in metadata:
            for key, value in metadata[qid].items():
                row.setdefault(key, value)
        answer = str(row.get('Answer', '')).strip().upper()
        if answer in CHOICES:
            pred = extract_choice(row.get('Output', ''))
            closed.append({'answer': answer, 'pred': pred, 'row': row})

    overall = summarize_closed(closed)
    metrics = {
        'total_predictions': len(rows),
        'closed_choice_total': overall['total'],
        'closed_choice_parsed': overall['parsed'],
        'closed_choice_correct': overall['correct'],
        'closed_choice_accuracy': overall['accuracy'],
        'closed_choice_accuracy_percent': overall['accuracy_percent'],
        'closed_choice_parse_rate': overall['parse_rate'],
    }

    for field in args.group_fields:
        grouped = defaultdict(list)
        for record in closed:
            value = get_field(record['row'], field)
            if value is not None:
                grouped[value].append(record)
        if grouped:
            metrics[f'by_{field}'] = {
                key: summarize_closed(grouped[key])
                for key in sorted(grouped)
            }

    print(json.dumps(metrics, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
    if args.csv_out:
        write_group_csv(metrics, args.csv_out)


if __name__ == '__main__':
    main()
