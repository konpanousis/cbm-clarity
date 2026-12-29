"""Train and evaluate sparsity-aware CBMs. Missing steps (data preparation, CLIP embeddings, attribute predictor) run first."""
import argparse
import itertools
import os

import pandas as pd
import torch

from helper.data_utils import load_classes, load_concepts, load_embeddings, text_features_path
from helper.engine import (create_run_dir, evaluate, find_predictor_checkpoint, log_line, predictor_scorer,
                           result_row, save_metrics, train_epoch, vlm_scorer)
from helper.models import GATES, LinearClassifier
from helper.predictor import train_predictor
from helper.prepare import prepare
from helper.utils import EMBED_DIMS, save_checkpoint, set_seed

# ----------------------------------------------------------------------------------------
# Default hyperparameters
# ----------------------------------------------------------------------------------------
# Default weight of the sparsity penalty. L1/L0 sum the penalty over the batch while Bernoulli averages it,
# hence the different ranges. If you change the batch size, rescale the L1/L0 values accordingly.
KL_SCALES = {
    ('predictor', 'l1'):        {'ViT-B/16': {'cub': 1e-6, 'sun': 5e-6}, 'ViT-L/14': {'cub': 5e-6, 'sun': 5e-6}},
    ('predictor', 'l0'):        {'ViT-B/16': {'cub': 5e-6, 'sun': 1e-5}, 'ViT-L/14': {'cub': 5e-6, 'sun': 1e-5}},
    ('predictor', 'bernoulli'): {'ViT-B/16': {'cub': 7e-4, 'sun': 1e-3}, 'ViT-L/14': {'cub': 6e-4, 'sun': 1e-3}},
    ('vlm', 'l1'):              {'ViT-B/16': {'cub': 5e-6, 'sun': 5e-6}, 'ViT-L/14': {'cub': 5e-6, 'sun': 1e-5}},
    ('vlm', 'l0'):              {'ViT-B/16': {'cub': 1e-6, 'sun': 1e-5}, 'ViT-L/14': {'cub': 1e-6, 'sun': 1e-5}},
    ('vlm', 'bernoulli'):       {'ViT-B/16': {'cub': 5e-4, 'sun': 5e-3}, 'ViT-L/14': {'cub': 5e-4, 'sun': 1e-3}},
}

HIGH_THRESHOLDS = [1e-1, 2e-1, 3e-1, 5e-1, 6e-1, 7e-1, 8e-1, 9e-1, 9.5e-1]
ALL_THRESHOLDS = [1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 7e-2] + HIGH_THRESHOLDS
THRESHOLDS = {'l1': ALL_THRESHOLDS, 'l0': ALL_THRESHOLDS, 'bernoulli': HIGH_THRESHOLDS}


def parse_args():
    """Command line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # what to run: every combination of the given values
    parser.add_argument('--dataset', nargs='+', choices=['cub', 'sun'], default=['cub'])
    parser.add_argument('--scores', nargs='+', choices=['predictor', 'vlm'], default=['predictor'],
                        help='concept scores: trained attribute predictor or CLIP image-text similarity')
    parser.add_argument('--sparsity', nargs='+', choices=list(GATES), default=['bernoulli'])
    parser.add_argument('--clip_version', nargs='+', choices=list(EMBED_DIMS), default=list(EMBED_DIMS))
    # training
    parser.add_argument('--kl_scale', type=float, help='sparsity penalty weight; if not set, see KL_SCALES in main.py')
    parser.add_argument('--thresholds', type=float, nargs='+', help='if not set, see THRESHOLDS in main.py')
    parser.add_argument('--learning_rate', type=float, default=5e-3)
    parser.add_argument('--finetune_learning_rate', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=2001)
    parser.add_argument('--finetune_epochs', type=int, default=301)
    parser.add_argument('--predictor_epochs', type=int, help='if not set, 5001 for cub and 1000 for sun')
    parser.add_argument('--eval_every', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def build(args, clip_version, lr):
    """Create the loaders, a new classifier and gate, and their optimizer."""
    loaders = load_embeddings(args, clip_version)
    num_concepts, num_classes = len(load_concepts(args.dataset)), len(load_classes(args.dataset))
    classifier = LinearClassifier(num_concepts, num_classes).to(args.device)
    gate = GATES[args.sparsity](EMBED_DIMS[clip_version], num_concepts).to(args.device)
    optimizer = torch.optim.AdamW([*classifier.parameters(), *gate.parameters()], lr=lr, weight_decay=0.)
    return *loaders, classifier, gate, optimizer


def train_gates(args, clip_version, kl_scale, thresholds, name):
    """Phase 1: train the gates and the classifier jointly.

    Returns the run folder and the function that computes the concept scores.
    """
    train_loader, val_loader, classifier, gate, optimizer = build(args, clip_version, args.learning_rate)
    if args.scores == 'predictor':
        scorer = predictor_scorer(args, clip_version, EMBED_DIMS[clip_version], classifier.W.shape[0])
    else:
        text_features = torch.load(text_features_path(args.dataset, clip_version), map_location=args.device)
        scorer = vlm_scorer(text_features.float())

    run_dir = create_run_dir(args, clip_version, name, args.learning_rate, kl_scale)
    print(f'\n=== Phase 1: gates + classifier | {args.dataset} | {clip_version} | kl_scale {kl_scale:g} | {run_dir} ===')

    rows, best_acc = [], 0.
    for epoch in range(args.epochs):
        classifier.train()
        gate.train()
        stats = train_epoch(args, train_loader, scorer, classifier, gate, optimizer, kl_scale)
        if epoch % args.eval_every and epoch != args.epochs - 1:
            continue

        classifier.eval()
        gate.eval()

        def save(th, is_best):
            save_checkpoint({'epoch': epoch + 1, 'state_dict': classifier.state_dict(),
                             'disc_state_dict': gate.state_dict(), 'best_acc1': best_acc,
                             'optimizer': optimizer.state_dict(), 'threshold': th},
                            is_best, f'{run_dir}/ckpts/checkpoint.pth.tar')

        for th in thresholds:
            row = result_row(th, epoch, stats, evaluate(args, val_loader, scorer, classifier, gate, th))
            rows.append(row)
            with open(f'{run_dir}/logs/log_th_{th}.txt', 'a') as f:
                f.write(log_line(row) + '\n')
            if row['accuracy_test'] > best_acc:
                best_acc = row['accuracy_test']
                save(th, is_best=True)
        print(log_line(row), flush=True)
        # phase 2 continues from the last epoch, not from the best one
        save(th, is_best=False)

    save_metrics(rows, run_dir)
    return run_dir, scorer


def retrain_classifier(args, clip_version, thresholds, run_dir, scorer):
    """Phase 2: freeze the gates and re-train the classifier for each threshold.

    Returns the results of the threshold with the highest Clarity at the last epoch.
    """
    print('\n=== Phase 2: classifier per threshold ===')
    ckpt = torch.load(f'{run_dir}/ckpts/checkpoint.pth.tar', map_location=args.device)

    rows = []
    for th in thresholds:
        logs_dir, ckpts_dir = f'{run_dir}/finetune/logs/th_{th}', f'{run_dir}/finetune/ckpts/th_{th}'
        os.makedirs(logs_dir)
        os.makedirs(ckpts_dir)

        train_loader, val_loader, classifier, gate, optimizer = build(args, clip_version, args.finetune_learning_rate)
        classifier.load_state_dict(ckpt['state_dict'])
        gate.load_state_dict(ckpt['disc_state_dict'])
        gate.eval().requires_grad_(False)

        best_acc = 0.
        for epoch in range(args.finetune_epochs):
            classifier.train()
            stats = train_epoch(args, train_loader, scorer, classifier, gate, optimizer, kl_scale=0., th=th)
            if epoch % args.eval_every and epoch != args.finetune_epochs - 1:
                continue

            classifier.eval()
            row = result_row(th, epoch, stats, evaluate(args, val_loader, scorer, classifier, gate, th))
            rows.append(row)
            with open(f'{logs_dir}/log.txt', 'a') as f:
                f.write(log_line(row) + '\n')
            is_best = row['accuracy_test'] >= best_acc
            best_acc = max(best_acc, row['accuracy_test'])
            save_checkpoint({'epoch': epoch + 1, 'state_dict': classifier.state_dict(), 'best_acc1': best_acc,
                             'optimizer': optimizer.state_dict(), 'threshold': th},
                            is_best, f'{ckpts_dir}/checkpoint.pth.tar')
        print(log_line(row), flush=True)

    save_metrics(rows, f'{run_dir}/finetune')
    best = max((r for r in rows if r['epoch'] == args.finetune_epochs - 1), key=lambda r: r['example_clarity'])
    return {'dataset': args.dataset, 'backbone': clip_version, 'scores': args.scores, 'sparsity': args.sparsity,
            'Clarity': best['example_clarity'], 'Accuracy': best['accuracy_test'], 'Sparsity': 1 - best['active'],
            'Precision': best['example_precision'], 'threshold': best['threshold']}


def main():
    """Run every requested combination, after preparing whatever is missing."""
    all_args, summary = parse_args(), []

    for dataset, scores, sparsity in itertools.product(all_args.dataset, all_args.scores, all_args.sparsity):
        args = argparse.Namespace(**{**vars(all_args), 'dataset': dataset, 'scores': scores, 'sparsity': sparsity})
        prepare(args)
        if scores == 'predictor':
            set_seed(args.seed)
            for clip_version in args.clip_version:
                if find_predictor_checkpoint(clip_version, dataset) is None:
                    train_predictor(args, clip_version)

        set_seed(args.seed)
        thresholds = args.thresholds or THRESHOLDS[sparsity]
        name = f"{'Predictor' if scores == 'predictor' else 'VLM'}Based_{sparsity.capitalize()}"
        for clip_version in args.clip_version:
            kl_scale = args.kl_scale
            if kl_scale is None:
                kl_scale = KL_SCALES[scores, sparsity][clip_version][dataset]
            run_dir, scorer = train_gates(args, clip_version, kl_scale, thresholds, name)
            summary.append(retrain_classifier(args, clip_version, thresholds, run_dir, scorer))

    print('\n=== Highest Clarity per setting ===')
    print(pd.DataFrame(summary).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
