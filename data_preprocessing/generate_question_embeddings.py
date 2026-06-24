import argparse
import csv
import json
import os

import torch
from tqdm import tqdm
#set cuda visible devices
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def _clean_text(value):
    if value is None:
        return ''
    return str(value).strip()


def _load_json_or_jsonl(path):
    if path.endswith('.jsonl'):
        data = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    with open(path) as f:
        return json.load(f)


def _extract_from_json_items(data):
    ids, questions = [], []
    for item in data:
        if item.get('conversations') and item['conversations'][0].get('from') == 'human':
            ids.append(item['id'])
            questions.append(
                item['conversations'][0]['value'].replace('<image>\n', '').strip())
        else:
            print(f"  skipping malformed sample: id={item.get('id')}")
    return ids, questions


def _extract_from_csv(path, id_column='ID', question_column='Question',
                      include_options=True, option_columns='A,B,C,D'):
    ids, questions = [], []
    option_columns = [col.strip() for col in option_columns.split(',') if col.strip()]

    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if question_column not in fieldnames:
            raise ValueError(
                f"Cannot find question column {question_column!r} in {path}. "
                f"Available columns: {fieldnames}")

        has_id_column = id_column in fieldnames
        if not has_id_column:
            print(
                f"  warning: id column {id_column!r} not found; "
                "using row index as embedding key.")

        for row_idx, row in enumerate(reader):
            sample_id = _clean_text(row.get(id_column)) if has_id_column else str(row_idx)
            question = _clean_text(row.get(question_column))
            if not question:
                print(f"  skipping empty question at row {row_idx}")
                continue

            if include_options:
                options = []
                for opt in option_columns:
                    option_text = _clean_text(row.get(opt))
                    if option_text:
                        options.append(f"{opt}. {option_text}")
                if options:
                    question = question + '\n' + '\n'.join(options)

            ids.append(sample_id)
            questions.append(question)

    return ids, questions


def load_questions(path, id_column='ID', question_column='Question',
                   include_options=True, option_columns='A,B,C,D'):
    lower_path = path.lower()
    if lower_path.endswith('.csv'):
        return _extract_from_csv(
            path,
            id_column=id_column,
            question_column=question_column,
            include_options=include_options,
            option_columns=option_columns)

    data = _load_json_or_jsonl(path)
    return _extract_from_json_items(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--json',
        dest='input_path',
        required=True,
        help='Input VQA file. Supports SlideChat JSON/JSONL or SlideBench CSV.')
    ap.add_argument(
        '--csv-id-column',
        default='ID',
        help='CSV column used as embedding key. Default: ID')
    ap.add_argument(
        '--csv-question-column',
        default='Question',
        help='CSV column containing the question text. Default: Question')
    ap.add_argument(
        '--csv-option-columns',
        default='A,B,C,D',
        help='Comma-separated CSV option columns appended to the question. Default: A,B,C,D')
    ap.add_argument(
        '--no-options',
        action='store_true',
        help='For CSV input, embed only the question column without A/B/C/D options.')
    ap.add_argument('--out',  required=True, help='Output .pt path')
    ap.add_argument('--ckpt', default='/home/yuhaowang/project/WSIMLLM/HistoSelect/pytorch_model.bin')
    ap.add_argument('--gpu',  type=int, default=0)
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()

    from conch.open_clip_custom import (
        create_model_from_pretrained, get_tokenizer, tokenize)

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Loading CONCH from {args.ckpt} → {device}")
    model, _ = create_model_from_pretrained('conch_ViT-B-16', checkpoint_path=args.ckpt, device=device)
    model.eval()
    tokenizer = get_tokenizer()

    ids, questions = load_questions(
        args.input_path,
        id_column=args.csv_id_column,
        question_column=args.csv_question_column,
        include_options=not args.no_options,
        option_columns=args.csv_option_columns)
    if not questions:
        raise ValueError(f"No valid questions found in {args.input_path}")

    print(f"Generating embeddings for {len(questions)} questions...")
    all_emb = []
    with torch.inference_mode():
        for i in tqdm(range(0, len(questions), args.batch)):
            batch = questions[i:i + args.batch]
            toks = tokenize(texts=batch, tokenizer=tokenizer).to(device)
            emb = model.encode_text(toks)
            all_emb.append(emb.cpu())
    final = torch.cat(all_emb, dim=0)
    print(f"Final tensor shape: {final.shape}")

    embedding_map = {}
    for idx, emb in zip(ids, final):
        embedding_map[idx] = emb
        embedding_map[str(idx)] = emb
        if isinstance(idx, str) and idx.isdigit():
            embedding_map[int(idx)] = emb

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(embedding_map, args.out)
    print(
        f"Saved {len(ids)} embeddings ({len(embedding_map)} keys including "
        f"string-id aliases) → {args.out}")


if __name__ == '__main__':
    main()
