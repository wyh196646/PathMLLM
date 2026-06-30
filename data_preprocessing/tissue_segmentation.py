import argparse
import glob
import json
import os

import h5py
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
import torch.multiprocessing as mp
from tqdm import tqdm


MODEL_CFG = 'conch_ViT-B-16'

CLASSES = [
    "malignant tissue", "benign tissue", "stroma", "lymphocytes",
    "necrosis", "adipose tissue", "tissue artifact", "blood vessel",
    "extracellular mucin", "nerve", "hemorrhage", "smooth muscle",
    "plasma cells"
]

LABEL_TO_COLOR = {
    "malignant tissue": (217, 30, 30),
    "benign tissue": (60, 133, 194),
    "stroma": (250, 194, 99),
    "lymphocytes": (90, 186, 125),
    "necrosis": (128, 0, 128),
    "adipose tissue": (245, 237, 203),
    "tissue artifact": (128, 128, 128),
    "blood vessel": (255, 182, 193),
    "extracellular mucin": (0, 255, 255),
    "nerve": (75, 0, 130),
    "hemorrhage": (165, 42, 42),
    "smooth muscle": (210, 105, 30),
    "plasma cells": (255, 20, 147)
}

TEMPLATES = [
    "an H&E stained image of CLASSNAME.",
    "a photomicrograph showing CLASSNAME.",
    "tissue section showing CLASSNAME.",
    "area dominated by CLASSNAME.",
    "patch with abundant CLASSNAME.",
    "region with evidence of CLASSNAME.",
    "an example of CLASSNAME.",
    "this is CLASSNAME.",
    "presence of CLASSNAME.",
    "CLASSNAME is present.",
    "an image of CLASSNAME.",
    "a histopathological photograph of CLASSNAME.",
    "a histopathological image of CLASSNAME."
]


class ClamPatchDataset(Dataset):
    def __init__(self, h5_path, slide_path, preprocess):
        self.h5_path = h5_path
        self.slide_path = slide_path
        self.preprocess = preprocess
        self.slide = None
        with h5py.File(h5_path, 'r') as f:
            coord_dset = f['coords']
            self.coords = coord_dset[:].astype(np.int64)
            self.coord_attrs = {key: value for key, value in coord_dset.attrs.items()}
            self.patch_level = int(coord_dset.attrs['patch_level'])
            self.patch_size = int(coord_dset.attrs['patch_size'])

    def __len__(self):
        return len(self.coords)

    def _get_slide(self):
        if self.slide is None:
            self.slide = openslide.open_slide(self.slide_path)
        return self.slide

    def close(self):
        if self.slide is not None:
            self.slide.close()
            self.slide = None

    def __getitem__(self, idx):
        coord = self.coords[idx]
        image = self._get_slide().read_region(
            tuple(coord), self.patch_level, (self.patch_size, self.patch_size)
        ).convert('RGB')
        return {
            'image': self.preprocess(image),
            'coord': torch.from_numpy(coord.astype(np.int64)),
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate CONCH tissue weak labels from CLAM patches/*.h5.')
    parser.add_argument('--clam_h5_dir', required=True,
                        help='CLAM results directory or its patches/ subdirectory.')
    parser.add_argument('--data_slide_dir', required=True,
                        help='Directory containing raw WSI files.')
    parser.add_argument('--output_dir', required=True,
                        help='Output weak-label root. Writes h5_files/*.h5 by default.')
    parser.add_argument('--organ_name', default=None,
                        help='Optional organ folder name. If set, writes output_dir/organ_name/h5_files.')
    parser.add_argument('--csv_path', default=None,
                        help='Optional CSV with a slide_id column to control slide order/subset.')
    parser.add_argument('--csv_slide_column', default=None,
                        help='CSV slide-id column. Auto-detects slide_id/Slide/slide/case_name if omitted.')
    parser.add_argument('--slide_ext', default='.svs')
    parser.add_argument(
        '--cluster_text_fields_path',
        default=None,
        help='Optional JSON list of CONCH text-aligned cluster fields. '
        'Defaults to the HistoSelect tissue fields.')
    parser.add_argument(
        '--ckpt',
        default='/data/yuhaowang/WSIMLLM/HistoSelect/models/conch_v1.pt')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Per-GPU inference batch size. Increase for 96GB GPUs.')
    parser.add_argument('--auto_batch_size', action='store_true',
                        help='Search the largest per-GPU batch size that fits in memory on each worker.')
    parser.add_argument('--max_batch_size', type=int, default=16384,
                        help='Upper bound for --auto_batch_size.')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--gpus', default=None,
                        help='Comma-separated CUDA device ordinals, e.g. 0,1,2,3. Defaults to all visible GPUs.')
    parser.add_argument('--device', default=None)
    parser.add_argument('--save_vis', action='store_true', default=True,
                        help='Deprecated compatibility flag. Tissue map visualization is saved by default.')
    parser.add_argument('--no_vis', action='store_false', dest='save_vis',
                        help='Disable tissue map PNG generation.')
    parser.add_argument('--vis_downscale', type=int, default=64)
    parser.add_argument('--vis_dpi', type=int, default=150)
    parser.add_argument('--max_slides', type=int, default=None)
    parser.add_argument('--overwrite', action='store_true',
                        help='Recompute existing h5/csv/tissue-map outputs.')
    return parser.parse_args()


def resolve_clam_patch_dir(path):
    if os.path.basename(os.path.normpath(path)) == 'patches':
        return path
    return os.path.join(path, 'patches')


def _dedupe_keep_order(values):
    seen = set()
    deduped = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def load_slide_ids(clam_patch_dir, csv_path, slide_ext, csv_slide_column=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        if csv_slide_column is None:
            for candidate in ('slide_id', 'Slide', 'slide', 'case_name'):
                if candidate in df.columns:
                    csv_slide_column = candidate
                    break
        if csv_slide_column not in df.columns:
            raise ValueError(
                f"{csv_path} must contain a slide-id column. "
                f"Available columns: {df.columns.tolist()}")
        slide_ids = []
        for slide_name in df[csv_slide_column].dropna().astype(str):
            if slide_ext and slide_name.endswith(slide_ext):
                slide_name = slide_name[:-len(slide_ext)]
            else:
                slide_name = os.path.splitext(slide_name)[0]
            slide_ids.append(slide_name)
        return _dedupe_keep_order(slide_ids)
    h5_paths = sorted(glob.glob(os.path.join(clam_patch_dir, '*.h5')))
    slide_ids = [os.path.splitext(os.path.basename(path))[0] for path in h5_paths]
    return _dedupe_keep_order(slide_ids)


def find_slide_path(slide_id, data_slide_dir, slide_ext):
    candidates = []
    if slide_ext:
        candidates.append(os.path.join(data_slide_dir, slide_id + slide_ext))
    candidates.extend(glob.glob(os.path.join(data_slide_dir, slide_id + '.*')))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"Cannot find WSI for {slide_id} in {data_slide_dir} "
        f"(tried extension {slide_ext!r}).")


def build_text_embeddings(model, device):
    from conch.open_clip_custom import get_tokenizer, tokenize

    tokenizer = get_tokenizer()
    prompts = [
        template.replace("CLASSNAME", class_name)
        for class_name in CLASSES
        for template in TEMPLATES
    ]
    tokenized_prompts = tokenize(texts=prompts, tokenizer=tokenizer).to(device)
    with torch.no_grad():
        all_text_embeddings = model.encode_text(tokenized_prompts)
        all_text_embeddings /= all_text_embeddings.norm(dim=-1, keepdim=True)

    class_text_embeddings = []
    emb_per_class = len(TEMPLATES)
    for i in range(len(CLASSES)):
        class_embeds = all_text_embeddings[i * emb_per_class:(i + 1) * emb_per_class]
        avg_embed = class_embeds.mean(dim=0)
        avg_embed /= avg_embed.norm()
        class_text_embeddings.append(avg_embed)
    return torch.stack(class_text_embeddings, dim=0)


def write_weak_label_h5(output_h5_path, coords, coord_attrs, labels):
    os.makedirs(os.path.dirname(output_h5_path), exist_ok=True)
    with h5py.File(output_h5_path, 'w') as f:
        coord_dset = f.create_dataset('coords', data=coords.astype(np.int32))
        for key, value in coord_attrs.items():
            coord_dset.attrs[key] = value
        label_dset = f.create_dataset(
            'labels',
            data=np.asarray(labels, dtype=h5py.string_dtype()))
        label_dset.attrs['classes'] = np.asarray(CLASSES, dtype=h5py.string_dtype())


def read_weak_label_h5(h5_path):
    with h5py.File(h5_path, 'r') as f:
        coord_dset = f['coords']
        coords = coord_dset[:].astype(np.int64)
        coord_attrs = {key: value for key, value in coord_dset.attrs.items()}
        labels = [
            label.decode('utf-8') if isinstance(label, bytes) else str(label)
            for label in f['labels'][:]
        ]
    return coords, coord_attrs, labels


def save_segmentation_thumbnail(slide_path, coords, coord_attrs, labels,
                                output_path, downscale, dpi):
    slide = openslide.open_slide(slide_path)
    width, height = slide.dimensions
    thumb_size = (max(1, width // downscale), max(1, height // downscale))
    thumb = slide.get_thumbnail(thumb_size).convert('RGB')
    overlay = Image.new('RGB', thumb.size, (255, 255, 255))
    draw = ImageDraw.Draw(overlay)

    patch_size = int(coord_attrs['patch_size'])
    patch_level = int(coord_attrs['patch_level'])
    downsample = slide.level_downsamples[patch_level]
    patch_w = max(1, int(round(patch_size * downsample / downscale)))
    patch_h = max(1, int(round(patch_size * downsample / downscale)))

    for coord, label in zip(coords, labels):
        x = int(round(coord[0] / downscale))
        y = int(round(coord[1] / downscale))
        draw.rectangle(
            [x, y, x + patch_w, y + patch_h],
            fill=LABEL_TO_COLOR.get(label, (255, 255, 255)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11))
    ax1.imshow(thumb)
    ax1.set_title("Original WSI (Thumbnail)", fontsize=14)
    ax1.axis('off')
    ax2.imshow(overlay)
    ax2.set_title("Predicted Tissue Class Visualization", fontsize=14)
    ax2.axis('off')
    legend_patches = [
        mpatches.Patch(color=np.array(color) / 255.0, label=label)
        for label, color in LABEL_TO_COLOR.items()
    ]
    ax2.legend(handles=legend_patches, loc='center left', bbox_to_anchor=(1.02, 0.5),
               title='Tissue Types', title_fontsize='large', fontsize='medium')
    plt.tight_layout(rect=[0, 0, 0.85, 1.0])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def _is_cuda_oom(exc):
    return isinstance(exc, RuntimeError) and 'out of memory' in str(exc).lower()


def _fit_batch_once(dataset, batch_size, model, text_embeddings, device):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=device.type == 'cuda')
    batch = next(iter(loader))
    images = None
    image_embeddings = None
    logits = None
    try:
        images = batch['image'].to(device, non_blocking=True)
        with torch.inference_mode():
            image_embeddings = model.encode_image(images)
            image_embeddings /= image_embeddings.norm(dim=-1, keepdim=True)
            logits = (image_embeddings @ text_embeddings.T) * model.logit_scale.exp()
            _ = logits.softmax(dim=-1)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return True
    except RuntimeError as exc:
        if _is_cuda_oom(exc):
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            return False
        raise
    finally:
        del batch
        if images is not None:
            del images
        if image_embeddings is not None:
            del image_embeddings
        if logits is not None:
            del logits
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def tune_batch_size(dataset, model, text_embeddings, device, args, worker_name):
    if not args.auto_batch_size or device.type != 'cuda':
        return args.batch_size
    if len(dataset) == 0:
        return args.batch_size

    hi = max(1, min(args.max_batch_size, len(dataset)))
    lo = 1
    best = 1
    print(f'[{worker_name}] Auto-tuning batch size up to {hi} patches...')
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fit_batch_once(dataset, mid, model, text_embeddings, device):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    print(f'[{worker_name}] Using per-GPU batch size: {best}')
    return best


def process_slide(slide_id, h5_path, slide_path, output_base, model, preprocess,
                  text_embeddings, device, args, batch_size=None, worker_name='worker'):
    output_h5_path = os.path.join(output_base, 'h5_files', slide_id + '.h5')
    output_csv_path = os.path.join(output_base, 'csv_files', slide_id + '.csv')
    output_vis_path = os.path.join(output_base, 'tissue_maps', slide_id + '_tissue_map.png')

    if os.path.exists(output_h5_path) and not args.overwrite:
        print(f'[{worker_name}] Skipping {slide_id}: weak-label H5 already exists.')
        if args.save_vis and (not os.path.exists(output_vis_path)):
            coords, coord_attrs, labels = read_weak_label_h5(output_h5_path)
            save_segmentation_thumbnail(
                slide_path,
                coords,
                coord_attrs,
                labels,
                output_vis_path,
                args.vis_downscale,
                args.vis_dpi)
        return batch_size

    dataset = ClamPatchDataset(h5_path, slide_path, preprocess)
    if args.auto_batch_size:
        batch_cap = max(1, min(args.max_batch_size, len(dataset)))
        if batch_size is None or batch_size < batch_cap:
            batch_size = tune_batch_size(
                dataset, model, text_embeddings, device, args, worker_name)
    elif batch_size is None:
        batch_size = tune_batch_size(
            dataset, model, text_embeddings, device, args, worker_name)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda')

    pred_labels = []
    pred_scores = []
    for batch in tqdm(loader, desc=f'{worker_name} CONCH tissue labels: {slide_id}'):
        images = batch['image'].to(device, non_blocking=True)
        with torch.inference_mode():
            image_embeddings = model.encode_image(images)
            image_embeddings /= image_embeddings.norm(dim=-1, keepdim=True)
            logits = (image_embeddings @ text_embeddings.T) * model.logit_scale.exp()
            scores = logits.softmax(dim=-1)
        pred_idx = scores.argmax(dim=-1).cpu().numpy()
        pred_labels.extend(CLASSES[idx] for idx in pred_idx)
        pred_scores.extend(scores.max(dim=-1).values.cpu().numpy().tolist())
        del images, image_embeddings, logits, scores, batch

    write_weak_label_h5(output_h5_path, dataset.coords, dataset.coord_attrs, pred_labels)

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    pd.DataFrame({
        'x': dataset.coords[:, 0],
        'y': dataset.coords[:, 1],
        'pred_class': pred_labels,
        'confidence': pred_scores,
    }).to_csv(output_csv_path, index=False)

    if args.save_vis:
        save_segmentation_thumbnail(
            slide_path,
            dataset.coords,
            dataset.coord_attrs,
            pred_labels,
            output_vis_path,
            args.vis_downscale,
            args.vis_dpi)
    dataset.close()
    return batch_size


def parse_gpu_ids(gpus_arg, device_arg=None):
    if not torch.cuda.is_available():
        return []
    if gpus_arg:
        return [int(item.strip()) for item in gpus_arg.split(',') if item.strip()]
    if device_arg and device_arg.startswith('cuda'):
        if ':' in device_arg:
            return [int(device_arg.split(':', 1)[1])]
        return [0]
    return list(range(torch.cuda.device_count()))


def split_slide_ids(slide_ids, num_workers):
    return [slide_ids[i::num_workers] for i in range(num_workers)]


def worker_main(rank, gpu_id, worker_slide_ids, args, clam_patch_dir, output_base):
    if torch.cuda.is_available() and gpu_id is not None:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
        worker_name = f'GPU {gpu_id}'
    else:
        device = torch.device(args.device if args.device else 'cpu')
        worker_name = 'CPU'

    from conch.open_clip_custom import create_model_from_pretrained

    print(f'[{worker_name}] Loading CONCH from {args.ckpt}')
    model, preprocess = create_model_from_pretrained(
        MODEL_CFG, checkpoint_path=args.ckpt, device=device)
    model.eval()
    text_embeddings = build_text_embeddings(model, device)

    tuned_batch_size = None
    for slide_id in tqdm(worker_slide_ids, desc=f'{worker_name} slides', position=rank):
        h5_path = os.path.join(clam_patch_dir, slide_id + '.h5')
        if not os.path.isfile(h5_path):
            print(f'[{worker_name}] Skipping {slide_id}: missing CLAM patch H5 {h5_path}')
            continue
        slide_path = find_slide_path(slide_id, args.data_slide_dir, args.slide_ext)
        used_batch_size = process_slide(
            slide_id,
            h5_path,
            slide_path,
            output_base,
            model,
            preprocess,
            text_embeddings,
            device,
            args,
            batch_size=tuned_batch_size,
            worker_name=worker_name)
        if (args.auto_batch_size and used_batch_size is not None
                and (tuned_batch_size is None or used_batch_size > tuned_batch_size)):
            # Reuse the largest successful tuned size for the rest of this GPU worker.
            tuned_batch_size = used_batch_size
        if device.type == 'cuda':
            torch.cuda.empty_cache()



def main():
    args = parse_args()
    global CLASSES
    if args.cluster_text_fields_path:
        with open(args.cluster_text_fields_path, encoding='utf-8') as f:
            CLASSES = [str(item) for item in json.load(f)]
    device = torch.device(
        args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    clam_patch_dir = resolve_clam_patch_dir(args.clam_h5_dir)
    if not os.path.isdir(clam_patch_dir):
        raise FileNotFoundError(f'Cannot find CLAM patches directory: {clam_patch_dir}')

    output_base = args.output_dir
    if args.organ_name:
        output_base = os.path.join(output_base, args.organ_name)

    slide_ids = load_slide_ids(
        clam_patch_dir,
        args.csv_path,
        args.slide_ext,
        csv_slide_column=args.csv_slide_column)
    if args.max_slides is not None:
        slide_ids = slide_ids[:args.max_slides]

    gpu_ids = parse_gpu_ids(args.gpus, args.device)
    if len(gpu_ids) <= 1:
        gpu_id = gpu_ids[0] if gpu_ids else None
        worker_main(0, gpu_id, slide_ids, args, clam_patch_dir, output_base)
    else:
        slide_chunks = split_slide_ids(slide_ids, len(gpu_ids))
        print(f'Launching {len(gpu_ids)} GPU workers for {len(slide_ids)} slides: {gpu_ids}')
        ctx = mp.get_context('spawn')
        processes = []
        for rank, (gpu_id, worker_slide_ids) in enumerate(zip(gpu_ids, slide_chunks)):
            if not worker_slide_ids:
                continue
            proc = ctx.Process(
                target=worker_main,
                args=(rank, gpu_id, worker_slide_ids, args, clam_patch_dir, output_base))
            proc.start()
            processes.append(proc)
        for proc in processes:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(
                    f'Tissue segmentation worker {proc.pid} failed with exit code {proc.exitcode}')

    print(f'Weak labels saved under: {output_base}')


if __name__ == '__main__':
    main()
