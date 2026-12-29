"""Small shared helpers: seeding, running averages, checkpoints and basic math."""
import random
import shutil

import numpy as np
import torch

EMBED_DIMS = {'ViT-B/16': 512, 'ViT-L/14': 768}


def set_seed(seed):
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AverageMeter:
    """Computes and stores a running average."""

    def __init__(self):
        self.sum, self.count, self.avg = 0, 0, 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, is_best, filename):
    """Save a checkpoint, and a copy ending in '_best' if is_best."""
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, filename.replace('.pth.tar', '_best.pth.tar'))


def accuracy(output, target):
    """Top-1 accuracy (%)."""
    return (output.argmax(1) == target).float().mean() * 100.


def normalize(data, dim=-1):
    """Scale to unit L2 norm along dim."""
    return data / data.norm(dim=dim, keepdim=True)


def binary_accuracy(probs, targets, threshold=0.5):
    """Accuracy (%) of the thresholded probabilities."""
    return ((probs >= threshold).float() == targets).float().mean() * 100.


def bernoulli_kl(p, q, eps=1e-7):
    """Element-wise KL(Bernoulli(p) || Bernoulli(q))."""
    return p * ((p + eps).log() - (q + eps).log()) + (1. - p) * ((1. - p + eps).log() - (1. - q + eps).log())


def bin_concrete_sample(logits, temperature, eps=1e-7):
    """Sample from the binary concrete distribution."""
    u = torch.rand_like(logits).clamp(eps, 1. - eps)
    noise = torch.log(u) - torch.log(1. - u)
    return torch.sigmoid((noise + logits) / temperature)
