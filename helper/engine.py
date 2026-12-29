"""Results folders, logging, concept scores, and the training / evaluation loops."""
import glob
import os

import pandas as pd
import torch
import torch.nn.functional as F

from .metrics import eval_per_class, eval_per_example
from .models import Predictor
from .utils import AverageMeter, accuracy, normalize

RESULTS_DIR = 'Results'


# ----------------------------------------------------------------------------------------
# Results folders and logging
# ----------------------------------------------------------------------------------------
def experiment_dir(clip_version, name, dataset):
    """Folder with all the runs of a model on a dataset."""
    return f"{RESULTS_DIR}/{clip_version.replace('/', '-').upper()}/{name}/{dataset}_cs_{dataset}"


def create_run_dir(args, clip_version, name, lr, kl_scale):
    """Create the next free run_N folder for this configuration."""
    base = f'{experiment_dir(clip_version, name, args.dataset)}/adam_lr_{lr:.0e}_kl_{kl_scale:.0e}_run_'
    run = 0
    while os.path.exists(f'{base}{run}'):
        run += 1
    run_dir = f'{base}{run}'
    os.makedirs(f'{run_dir}/logs')
    os.makedirs(f'{run_dir}/ckpts')
    with open(f'{run_dir}/args.txt', 'w') as f:
        f.write(str({**vars(args), 'clip_version': clip_version, 'learning_rate': lr, 'kl_scale': kl_scale}))
    return run_dir


def result_row(th, epoch, train_stats, val_stats):
    """Collect the metrics of one threshold at one epoch in a flat dict (one row of metrics.csv)."""
    loss, acc, penalty = train_stats
    val_loss, val_acc, active, per_class, per_example = val_stats
    row = {
        'threshold': th, 'epoch': epoch,
        'loss_train': round(loss, 4), 'loss_test': round(val_loss, 4), 'penalty': round(penalty, 4),
        'accuracy_train': round(float(acc), 4), 'accuracy_test': round(float(val_acc), 4),
        'active': active,  # fraction of active concepts; sparsity in the paper is 1 - active
    }
    row.update({f'example_{k}': round(v, 4) for k, v in per_example.items()})
    row.update({f'class_{k}': round(v, 4) for k, v in per_class.items()})
    return row


def log_line(row):
    """One-line summary of a result row."""
    clarity = f", Clarity: {row['example_clarity']:.4f}" if 'example_clarity' in row else ''
    return (f"Epoch: {row['epoch']}, Train Loss: {row['loss_train']:.4f}, Train Acc: {row['accuracy_train']:.4f}, "
            f"Val Loss: {row['loss_test']:.4f}, Val Acc: {row['accuracy_test']:.4f}, Active: {row['active']:.4f}, "
            f"Prec: {row['example_precision']:.4f}{clarity}, TH: {row['threshold']}")


def save_metrics(rows, out_dir):
    """Write metrics.csv (all epochs) and metrics_final_epoch.csv (last epoch of each threshold)."""
    df = pd.DataFrame(rows).sort_values(['threshold', 'epoch'])
    df.to_csv(f'{out_dir}/metrics.csv', index=False)
    df.groupby('threshold').tail(1).to_csv(f'{out_dir}/metrics_final_epoch.csv', index=False)


# ----------------------------------------------------------------------------------------
# Concept scores: (normalized image embeddings) -> (batch x concepts)
# ----------------------------------------------------------------------------------------
def vlm_scorer(text_features):
    """Concept scores as CLIP image-text cosine similarities."""
    text_features = normalize(text_features)
    return lambda images: images @ text_features.T


def predictor_scorer(args, clip_version, feat_dim, num_concepts):
    """Concept scores as the probabilities of the frozen attribute predictor."""
    ckpt = find_predictor_checkpoint(clip_version, args.dataset)
    print(f'Loading the attribute predictor from {ckpt}')
    predictor = Predictor(feat_dim, num_concepts)
    predictor.load_state_dict(torch.load(ckpt, map_location='cpu')['state_dict'])
    predictor.to(args.device).eval().requires_grad_(False)
    return lambda images: predictor(images)[0]


def find_predictor_checkpoint(clip_version, dataset):
    """Use the 'Best' folder if there is one, otherwise the most recent predictor run (None if there is none)."""
    root = experiment_dir(clip_version, 'Predictor_GTImage', dataset)
    name = 'ckpts/checkpoint_predictor.pth.tar'
    if os.path.exists(f'{root}/Best/{name}'):
        return f'{root}/Best/{name}'
    ckpts = sorted(glob.glob(f'{root}/*/{name}'), key=os.path.getmtime)
    return ckpts[-1] if ckpts else None


# ----------------------------------------------------------------------------------------
# Training and evaluation of the gates and the classifier
# ----------------------------------------------------------------------------------------
def train_epoch(args, loader, scorer, classifier, gate, optimizer, kl_scale, th=None):
    """One epoch. If th is given the gates are binarized, i.e., only the classifier is trained."""
    losses, top1, penalties = AverageMeter(), AverageMeter(), AverageMeter()

    for images, labels, _ in loader:
        images, labels = normalize(images.to(args.device)), labels.to(args.device)

        with torch.no_grad():
            scores = scorer(images)
        z, penalty = gate(images)
        output = classifier(scores, mask=z if th is None else z > th)
        loss = F.cross_entropy(output, labels) + kl_scale * penalty

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), len(labels))
        top1.update(accuracy(output, labels).item(), len(labels))
        penalties.update(penalty.item(), len(labels))

    if losses.avg != losses.avg:
        raise RuntimeError('The training loss is NaN.')
    return losses.avg, top1.avg, penalties.avg


@torch.no_grad()
def evaluate(args, loader, scorer, classifier, gate, th):
    """Evaluate with the gates binarized at th.

    Returns loss, accuracy, fraction of active concepts, and the per-class and per-example metrics.
    """
    losses, top1, zs = AverageMeter(), AverageMeter(), []

    for images, labels, _ in loader:
        images, labels = normalize(images.to(args.device)), labels.to(args.device)
        z, _ = gate(images)
        output = classifier(scorer(images), mask=z > th)

        zs.append(z.cpu())
        losses.update(F.cross_entropy(output, labels).item(), len(labels))
        top1.update(accuracy(output, labels).item(), len(labels))

    z = torch.cat(zs).numpy()
    per_class = eval_per_class(args, gate, loader, th)
    per_example = eval_per_example(args, z, loader, th, top1.avg)
    return losses.avg, top1.avg, float((z > th).mean()), per_class, per_example
