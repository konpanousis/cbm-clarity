"""Data preparation: train/val folders, ground truth attributes and CLIP embeddings. Existing files are kept."""
import os
import shutil

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm

import clip
from .data_utils import (CUB_ROOT, DATA_DIRS, SUN_ROOT, ground_truth_path, image_features_path, load_concepts,
                         load_image_list, load_images, read_lines, text_features_path)


def copy_images(sources, targets, out_dir):
    """Copy to a temporary folder first, so that an interrupted copy is never mistaken for a complete one."""
    if os.path.exists(out_dir):
        return
    print(f'Creating {out_dir}')
    tmp_dir = f'{out_dir}_tmp'
    for src, dst in zip(sources, targets):
        os.makedirs(os.path.dirname(f'{tmp_dir}/{dst}'), exist_ok=True)
        shutil.copyfile(src, f'{tmp_dir}/{dst}')
    os.rename(tmp_dir, out_dir)


def split_cub():
    """Create data/CUB/{train,val} from the official split."""
    images = load_image_list('cub')
    is_train = [line.split(' ')[1] == '1' for line in read_lines(f'{CUB_ROOT}/train_test_split.txt')]
    is_rgb = []
    for path in images:
        with Image.open(f'{CUB_ROOT}/images/{path}') as img:
            is_rgb.append(img.mode == 'RGB')  # the 8 grayscale images are not used
    for split, flag in [('train', True), ('val', False)]:
        paths = [p for p, tr, rgb in zip(images, is_train, is_rgb) if rgb and tr == flag]
        copy_images([f'{CUB_ROOT}/images/{p}' for p in paths], paths, f"{DATA_DIRS['cub']}/{split}")


def split_sun():
    """Create data/SUN/{train,val} from the indices in data/splits."""
    raw = [str(x[0][0]) for x in loadmat(f'{SUN_ROOT}/images.mat')['images']]
    targets = load_image_list('sun')
    for split in ['train', 'val']:
        inds = np.load(f'data/splits/sun_{split}_inds.npy')
        copy_images([f"{DATA_DIRS['sun']}/images/{raw[i]}" for i in inds], [targets[i] for i in inds],
                    f"{DATA_DIRS['sun']}/{split}")


def ground_truth_cub():
    """Binary attributes of CUB: (images x 312, classes x 312)."""
    per_example = np.zeros([11788, 312], dtype=np.float32)
    with open(f'{CUB_ROOT}/attributes/image_attribute_labels.txt') as f:
        for line in f:
            image_id, attr_id, is_present = line.split(' ')[:3]
            per_example[int(image_id) - 1, int(attr_id) - 1] = float(is_present)

    # a class has an attribute if its frequency (%) is above the mean of the whole matrix (~11.38)
    freq = np.loadtxt(f'{CUB_ROOT}/attributes/class_attribute_labels_continuous.txt')
    return per_example, (freq > freq.mean()).astype(np.float32)


def ground_truth_sun():
    # each attribute has 3 votes per image; it is present if at least 2 of them are positive
    """Binary attributes of SUN: (images x 102, classes x 102)."""
    votes = loadmat(f'{SUN_ROOT}/attributeLabels_continuous.mat')['labels_cv']
    per_example = (votes > 0.5).astype(np.float32)

    # sorted class folders, so that the rows follow the labels of torchvision's ImageFolder
    folders = np.array([p.split('/')[0] for p in load_image_list('sun')])
    freq = np.stack([per_example[folders == c].mean(0) for c in sorted(set(folders))])
    return per_example, (freq > 0.1138).astype(np.float32)


def save_ground_truth(dataset):
    """Build and store the ground truth attributes, unless they exist."""
    paths = [ground_truth_path(dataset, level) for level in ['example', 'class']]
    if all(os.path.exists(p) for p in paths):
        return
    arrays = ground_truth_cub() if dataset == 'cub' else ground_truth_sun()
    os.makedirs(os.path.dirname(paths[0]), exist_ok=True)
    for path, array in zip(paths, arrays):
        np.save(path, array)


@torch.no_grad()
def save_embeddings(args, clip_version):
    """Compute and store the CLIP embeddings of the images and the concepts, unless they exist."""
    text_path = text_features_path(args.dataset, clip_version)
    image_paths = {split: image_features_path(args.dataset, clip_version, split) for split in ['train', 'val']}
    if all(os.path.exists(p) for p in [text_path, *image_paths.values()]):
        return

    split_cub() if args.dataset == 'cub' else split_sun()
    model, preprocess = clip.load(clip_version, args.device)

    os.makedirs(os.path.dirname(text_path), exist_ok=True)
    tokens = clip.tokenize(load_concepts(args.dataset)).to(args.device)
    torch.save(model.encode_text(tokens).float().cpu(), text_path)

    for split, path in image_paths.items():
        if os.path.exists(path):
            continue
        features, labels, names = [], [], []
        for images, targets, batch_names in tqdm(load_images(args, split, preprocess), desc=f'{clip_version} {split}'):
            features.append(model.encode_image(images.to(args.device)).float().cpu())
            labels.append(targets)
            names.extend(batch_names)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save((torch.cat(features), torch.cat(labels), names), path)


def prepare(args):
    """Run all the preparation steps for one dataset."""
    root = CUB_ROOT if args.dataset == 'cub' else SUN_ROOT
    if not os.path.isdir(root):
        raise FileNotFoundError(f'{root} not found. See the Data section of the README.')
    save_ground_truth(args.dataset)
    for clip_version in args.clip_version:
        save_embeddings(args, clip_version)
