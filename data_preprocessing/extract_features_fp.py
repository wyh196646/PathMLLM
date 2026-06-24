import time
import os
import argparse
import pdb
import glob
from functools import partial

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
import h5py
import openslide
from tqdm import tqdm

import numpy as np

from utils_clam.file_utils import save_hdf5
# from dataset_modules.dataset_h5 import Dataset_All_Bags, Whole_Slide_Bag_FP
from dataset_modules.dataset_patch import Whole_Slide_Bag_FP as PatchDirectoryBag_FP
from dataset_modules.dataset_h5 import Whole_Slide_Bag_FP as ClamH5Bag_FP
from models import get_encoder



device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def _coords_to_numpy(coord):
	if isinstance(coord, (list, tuple)):
		if len(coord) == 2:
			x_coords = coord[0].cpu().numpy().astype(np.int32)
			y_coords = coord[1].cpu().numpy().astype(np.int32)
			return np.stack((x_coords, y_coords), axis=1)
		coord = torch.as_tensor(coord)
	if torch.is_tensor(coord):
		return coord.cpu().numpy().astype(np.int32)
	return np.asarray(coord).astype(np.int32)


def _read_coord_attrs(h5_path):
	with h5py.File(h5_path, 'r') as f:
		return {key: value for key, value in f['coords'].attrs.items()}


def _resolve_clam_patch_dir(path):
	if path is None:
		return None
	if os.path.basename(os.path.normpath(path)) == 'patches':
		return path
	return os.path.join(path, 'patches')


def _load_slide_ids_from_csv(csv_path, slide_ext):
	df = pd.read_csv(csv_path)
	if 'slide_id' not in df.columns:
		raise ValueError(f"{csv_path} must contain a 'slide_id' column.")
	slide_ids = []
	for slide_name in df['slide_id'].dropna().astype(str):
		if slide_ext and slide_name.endswith(slide_ext):
			slide_name = slide_name[:-len(slide_ext)]
		else:
			slide_name = os.path.splitext(slide_name)[0]
		slide_ids.append(slide_name)
	return slide_ids


def _find_slide_path(slide_id, data_slide_dir, slide_ext):
	if data_slide_dir is None:
		raise ValueError('--data_slide_dir is required for CLAM H5 feature extraction.')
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


def _get_clam_slide_ids(clam_patch_dir, csv_path, slide_ext):
	if csv_path:
		return _load_slide_ids_from_csv(csv_path, slide_ext)
	h5_paths = sorted(glob.glob(os.path.join(clam_patch_dir, '*.h5')))
	return [os.path.splitext(os.path.basename(path))[0] for path in h5_paths]


def compute_w_loader(output_path, loader, model, coord_attrs=None, verbose = 0):
	"""
	args:
		output_path: directory to save computed features (.h5 file)
		model: pytorch model
		verbose: level of feedback
	"""
	if verbose > 0:
		print(f'processing a total of {len(loader)} batches'.format(len(loader)))

	mode = 'w'
	for count, data in enumerate(tqdm(loader)):
		with torch.inference_mode():	
			batch = data['img']
			coords = _coords_to_numpy(data['coord'])

			batch = batch.to(device, non_blocking=True)
			features = model(batch)
			features = features.cpu().numpy().astype(np.float32)

			asset_dict = {'features': features, 'coords': coords}
			attr_dict = {'coords': coord_attrs} if mode == 'w' and coord_attrs else None
			save_hdf5(output_path, asset_dict, attr_dict=attr_dict, mode=mode)
			mode = 'a'
	
	return output_path


parser = argparse.ArgumentParser(description='Feature Extraction')
parser.add_argument('--input_mode', type=str, default='auto',
					choices=['auto', 'clam_h5', 'patch_dir'],
					help='Use CLAM patches/*.h5 + WSI files, or legacy PNG patch folders.')
parser.add_argument('--clam_h5_dir', type=str, default=None,
					help='CLAM results directory or its patches/ subdirectory.')
parser.add_argument('--data_slide_dir', type=str, default=None)
parser.add_argument('--slide_ext', type=str, default='.svs')
parser.add_argument('--csv_path', type=str, default=None,
					help='Optional CLAM process list CSV with slide_id column.')
parser.add_argument('--patch_dir', type=str, default=None)
parser.add_argument('--feat_dir', type=str, default=None)
parser.add_argument('--model_name', type=str, default='resnet50_trunc', choices=['resnet50_trunc', 'uni_v1', 'conch_v1', 'dino_gbm', 'dino_brca','dino_default', 'uni'])
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--no_auto_skip', default=False, action='store_true')
parser.add_argument('--target_patch_size', type=int, default=448)
parser.add_argument('--target_magnification', type=int, default=20)
parser.add_argument('--original_magnification', type=int, default=40)
args = parser.parse_args()


if __name__ == '__main__':
	print('initializing dataset')
	if args.model_name == 'conch_v1' and args.target_patch_size != 448:
		print(
			f'WARNING: CONCH default input size is 448, but '
			f'--target_patch_size={args.target_patch_size} was requested.')

	os.makedirs(args.feat_dir, exist_ok=True)
	os.makedirs(os.path.join(args.feat_dir, 'pt_files'), exist_ok=True)
	os.makedirs(os.path.join(args.feat_dir, 'h5_files'), exist_ok=True)
	dest_files = os.listdir(os.path.join(args.feat_dir, 'pt_files'))
	print('dest_files', len(dest_files), dest_files)
	print(os.path.join(args.feat_dir, 'pt_files'))

	model, img_transforms = get_encoder(args.model_name, target_img_size=args.target_patch_size)
			
	_ = model.eval()
	model = model.to(device)

	loader_kwargs = {'num_workers': args.num_workers, 'pin_memory': True} if device.type == "cuda" else {'num_workers': args.num_workers}
 
	print("num_workers: ", loader_kwargs.get('num_workers', 0))

	# skip those already generated
	feat_path = os.path.join(args.feat_dir, 'pt_files')
	clam_patch_dir = _resolve_clam_patch_dir(args.clam_h5_dir)
	if args.input_mode == 'auto':
		input_mode = 'clam_h5' if clam_patch_dir and os.path.isdir(clam_patch_dir) else 'patch_dir'
	else:
		input_mode = args.input_mode

	if input_mode == 'clam_h5':
		if clam_patch_dir is None or not os.path.isdir(clam_patch_dir):
			raise FileNotFoundError(
				'CLAM H5 mode requires --clam_h5_dir pointing to a CLAM '
				'results directory or its patches/ subdirectory.')
		bags_dataset = _get_clam_slide_ids(clam_patch_dir, args.csv_path, args.slide_ext)
	else:
		if args.patch_dir is None:
			raise ValueError('--patch_dir is required for legacy patch_dir mode.')
		bags_dataset = os.listdir(args.patch_dir)

	total = len(bags_dataset)

	for bag_candidate_idx in tqdm(range(total)):
		slide_id = bags_dataset[bag_candidate_idx]
		print('\nprogress: {}/{}'.format(bag_candidate_idx, total))
		print(slide_id)

		# if slide_id already in the feature folder, then skip it
		check_exist_feat_path = os.path.join(feat_path, slide_id+'.pt')
		# Check if the slide_id already exists in the 'pt_files' folder
		if not args.no_auto_skip and os.path.exists(check_exist_feat_path):
			print(f"Skipping {slide_id} as it already exists in the folder.")
			continue  # Skip this iteration


		# skip those already generated
		# print(slide_id+'.pt')
		if not args.no_auto_skip and slide_id+'.pt' in dest_files:
			print('skipped {}'.format(slide_id))
			continue 

		output_path = os.path.join(args.feat_dir, 'h5_files', slide_id + '.h5')
		time_start = time.time()
		coord_attrs = None

		if input_mode == 'clam_h5':
			h5_file_path = os.path.join(clam_patch_dir, slide_id + '.h5')
			if not os.path.isfile(h5_file_path):
				print(f'Skipping {slide_id}: missing CLAM patch file {h5_file_path}')
				continue
			slide_file_path = _find_slide_path(slide_id, args.data_slide_dir, args.slide_ext)
			wsi = openslide.open_slide(slide_file_path)
			coord_attrs = _read_coord_attrs(h5_file_path)
			dataset = ClamH5Bag_FP(
				file_path=h5_file_path,
				wsi=wsi,
				img_transforms=img_transforms)
		else:
			patch_path = os.path.join(args.patch_dir, slide_id)
			scale_factor = int(args.original_magnification / args.target_magnification)
			dataset = PatchDirectoryBag_FP(
				file_path=patch_path,
				scale_factor=scale_factor,
				img_transforms=img_transforms)

		loader = DataLoader(dataset=dataset, batch_size=args.batch_size, **loader_kwargs)
		output_file_path = compute_w_loader(
			output_path,
			loader=loader,
			model=model,
			coord_attrs=coord_attrs,
			verbose=1)

		time_elapsed = time.time() - time_start
		print('\ncomputing features for {} took {} s'.format(output_file_path, time_elapsed))

		# in case some WSI has no patches, we will skip those patches
		if not os.path.exists(output_file_path):
			continue

		with h5py.File(output_file_path, "r") as file:
			features = file['features'][:]
			print('features size: ', features.shape)
			print('coordinates size: ', file['coords'].shape)

		features = torch.from_numpy(features)
		torch.save(features, os.path.join(args.feat_dir, 'pt_files', slide_id + '.pt'))
