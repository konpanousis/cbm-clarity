"""Train the attribute predictor on the per-example ground truth attributes."""
import os

import torch
import torch.nn.functional as F

from .data_utils import load_embeddings
from .engine import create_run_dir, log_line, result_row, save_metrics
from .metrics import eval_per_class, eval_per_example, load_ground_truth
from .models import Predictor
from .utils import EMBED_DIMS, AverageMeter, binary_accuracy, normalize, save_checkpoint

THRESHOLDS = [1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 7e-2,
              1e-1, 2e-1, 2.5e-1, 3e-1, 5e-1, 6e-1, 7e-1, 8e-1, 9e-1]
# the settings of the predictors used in the paper
DEFAULTS = {'cub': {'learning_rate': 1e-3, 'epochs': 5001}, 'sun': {'learning_rate': 5e-4, 'epochs': 1000}}


def train_epoch(args, loader, predictor, optimizer, gt):
    """One epoch with the binary cross-entropy. Returns loss, accuracy and the L2 norm of the weights (only logged)."""
    losses, accs, l2 = AverageMeter(), AverageMeter(), AverageMeter()
    for images, _, inds in loader:
        target = gt[inds.to(gt.device)]
        output, penalty = predictor(normalize(images.to(args.device)))
        loss = F.binary_cross_entropy(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), len(inds))
        accs.update(binary_accuracy(output, target).item(), len(inds))
        l2.update(penalty.item(), len(inds))
    return losses.avg, accs.avg, l2.avg


@torch.no_grad()
def evaluate(args, loader, predictor, gt, th):
    """Loss and attribute metrics with the predictions binarized at th."""
    losses, accs, outputs = AverageMeter(), AverageMeter(), []
    for images, _, inds in loader:
        target = gt[inds.to(gt.device)]
        output, _ = predictor(normalize(images.to(args.device)))
        outputs.append(output.cpu())
        losses.update(F.binary_cross_entropy(output, target).item(), len(inds))
        accs.update(((output > th).float() == target).float().mean().item() * 100, len(inds))

    outputs = torch.cat(outputs).numpy()
    per_class = eval_per_class(args, predictor, loader, th)
    per_example = eval_per_example(args, outputs, loader, th, accs.avg)
    del per_example['clarity']  # defined through the classification accuracy, which does not exist here
    return losses.avg, accs.avg, float((outputs > th).mean()), per_class, per_example


def train_predictor(args, clip_version, eval_every=100):
    """Train the attribute predictor of one backbone and store it in Results/."""
    lr, epochs = DEFAULTS[args.dataset]['learning_rate'], args.predictor_epochs or DEFAULTS[args.dataset]['epochs']
    gt = torch.tensor(load_ground_truth(args.dataset, 'example')).float().to(args.device)
    run_dir = create_run_dir(args, clip_version, 'Predictor_GTImage', lr, 0.)
    print(f'\n=== Attribute predictor | {args.dataset} | {clip_version} | {run_dir} ===')
    train_loader, val_loader = load_embeddings(args, clip_version)
    predictor = Predictor(EMBED_DIMS[clip_version], gt.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=0.)

    rows, best_acc = [], 0.
    for epoch in range(epochs):
        predictor.train()
        stats = train_epoch(args, train_loader, predictor, optimizer, gt)
        if epoch % eval_every and epoch != epochs - 1:
            continue

        predictor.eval()
        epoch_rows = [result_row(th, epoch, stats, evaluate(args, val_loader, predictor, gt, th)) for th in THRESHOLDS]
        rows += epoch_rows
        top = max(epoch_rows, key=lambda r: r['accuracy_test'])
        is_best = top['accuracy_test'] > best_acc
        best_acc = max(best_acc, top['accuracy_test'])
        print(log_line(top), flush=True)
        with open(f'{run_dir}/logs/log.txt', 'a') as f:
            f.write(log_line(top) + '\n')
        # saved under another name until training is over, so that an interrupted run is not picked up
        save_checkpoint({'epoch': epoch + 1, 'state_dict': predictor.state_dict(), 'best_acc1': best_acc,
                         'optimizer_predictor': optimizer.state_dict(), 'threshold': top['threshold']},
                        is_best, f'{run_dir}/ckpts/partial_predictor.pth.tar')
    save_metrics(rows, run_dir)
    os.rename(f'{run_dir}/ckpts/partial_predictor.pth.tar', f'{run_dir}/ckpts/checkpoint_predictor.pth.tar')
