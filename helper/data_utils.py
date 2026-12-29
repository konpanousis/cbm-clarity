"""Dataset paths, file locations and data loaders."""
import os

import torch
import torch.multiprocessing
from scipy.io import loadmat
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

torch.multiprocessing.set_sharing_strategy('file_system')

DATA_DIRS = {'cub': 'data/CUB', 'sun': 'data/SUN'}
CUB_ROOT = 'data/CUB/CUB_200_2011'
SUN_ROOT = 'data/SUN/SUNAttributeDB'
EMBEDDINGS_DIR = 'extracted_embeddings'


def read_lines(path):
    """Lines of a text file, stripped."""
    with open(path) as f:
        return [line.strip() for line in f]


def load_classes(dataset):
    """Class names of the dataset."""
    return read_lines(f'data/classes/{dataset}.txt')


def load_concepts(dataset):
    """Concept (attribute) names of the dataset."""
    return read_lines(f'data/concept_sets/{dataset}.txt')


def image_features_path(dataset, clip_version, split):
    return f"{EMBEDDINGS_DIR}/{dataset}/{clip_version.replace('/', '_')}/{dataset}_image_features_{split}_0.pt"


def text_features_path(dataset, clip_version):
    return f"{EMBEDDINGS_DIR}/concepts/{dataset}/{clip_version.replace('/', '_')}/{dataset}_concept_features.pt"


def ground_truth_path(dataset, level):
    """level: 'example' or 'class'."""
    return f'{EMBEDDINGS_DIR}/{dataset}/{dataset}_gt_per_{level}.npy'


def sun_folder_path(path):
    """'a/access_road/sun_x.jpg' -> 'access_road/sun_x.jpg', 'a/airport/entrance/sun_x.jpg' -> 'airport_entrance/sun_x.jpg'."""
    parts = path.split('/')[1:]
    return '_'.join(parts[:-1]) + '/' + parts[-1]


def load_image_list(dataset):
    """Paths ('class_folder/file.jpg') in the order of the rows of the attribute annotations."""
    if dataset == 'cub':
        return [line.split(' ')[1] for line in read_lines(f'{CUB_ROOT}/images.txt')]
    return [sun_folder_path(str(x[0][0])) for x in loadmat(f'{SUN_ROOT}/images.mat')['images']]


class ImageFolderWithPaths(datasets.ImageFolder):
    """ImageFolder that also returns the path of each image."""

    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        return img, label, self.imgs[index][0]


def load_images(args, split, preprocess, batch_size=256):
    """Loader over (image, label, path), used to extract the embeddings."""
    data = ImageFolderWithPaths(os.path.join(DATA_DIRS[args.dataset], split), preprocess)
    return DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=args.num_workers)


def load_embeddings(args, clip_version):
    """Train and val loaders over (image embedding, class label, row in the ground truth attributes)."""
    rows = {path: i for i, path in enumerate(load_image_list(args.dataset))}

    loaders = []
    for split in ['train', 'val']:
        features, labels, paths = torch.load(image_features_path(args.dataset, clip_version, split))
        inds = torch.tensor([rows['/'.join(p.split('/')[-2:])] for p in paths])
        loaders.append(DataLoader(
            TensorDataset(features.cpu().float(), labels.cpu().long(), inds),
            batch_size=args.batch_size, shuffle=split == 'train',
            num_workers=args.num_workers if split == 'train' else min(1, args.num_workers)))
    return loaders
