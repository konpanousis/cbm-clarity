"""Clarity and the comparison of the active concepts to the ground truth attributes."""
import numpy as np
import torch

from .data_utils import ground_truth_path
from .utils import normalize

# Frequency above which a concept counts as present in a class. It is the mean of the CUB
# class-attribute matrix, i.e., the value used to binarize the class-level ground truth.
CLASS_PRESENCE_TH = 0.1138


def load_ground_truth(dataset, level):
    """Binary ground truth attributes; level: 'example' or 'class'."""
    return np.load(ground_truth_path(dataset, level))


def compute_clarity(acc, precision, active, eps=1e-8):
    """Clarity: harmonic mean of accuracy, precision and sparsity (= 1 - fraction of active concepts)."""
    return 3. / (1. / (acc + eps) + 1. / (precision + eps) + 1. / (1. - active + eps))


def compute_ap(y_true, scores):
    """Average precision of a single ranking."""
    y_true = y_true[np.argsort(-scores)]
    precision = np.cumsum(y_true) / (np.arange(len(y_true)) + 1)
    return np.sum(precision * y_true) / max(np.sum(y_true), 1)


def compute_map(y_true, scores):
    """Mean average precision over the rows."""
    return float(np.mean([compute_ap(y, s) for y, s in zip(y_true, scores)]))


def eval_per_class(args, gate, loader, threshold):
    """Compare how often each concept is active within a class to the class-level ground truth."""
    gt = load_ground_truth(args.dataset, 'class')
    counts, examples = np.zeros(gt.shape), np.zeros([len(gt), 1])

    with torch.no_grad():
        for images, labels, _ in loader:
            mask = (gate(normalize(images.to(args.device)))[0] > threshold).cpu().numpy()
            np.add.at(counts, labels.numpy(), mask)
            np.add.at(examples, labels.numpy(), 1)

    present = (counts / examples > CLASS_PRESENCE_TH).astype(np.float32)
    return {'bin_acc': float((gt == present).mean()), 'mAP': compute_map(gt, present)}


def eval_per_example(args, z, loader, threshold, acc):
    """Compare the active concepts of each example to its ground truth. acc is the accuracy in [0, 100]."""
    gt = load_ground_truth(args.dataset, 'example')
    gt = gt[np.concatenate([inds.numpy() for _, _, inds in loader])]
    active = z > threshold

    tp = int(np.sum((gt == 1) & active))
    fp = int(np.sum((gt == 0) & active))
    fn = int(np.sum((gt == 1) & ~active))
    tn = int(np.sum((gt == 0) & ~active))
    precision = tp / (tp + fp + 1e-8)

    return {
        'bin_acc': (tp + tn) / gt.size,
        'mAP': compute_map(gt, z),
        'false_positives': fp, 'true_positives': tp, 'false_negatives': fn, 'true_negatives': tn,
        'precision': precision,
        'sparsity': float(active.mean()),
        'clarity': float(compute_clarity(float(acc) / 100, precision, active.mean())),
    }
