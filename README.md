# Clarity: The Flexibility-Interpretability Trade-Off in Sparsity-aware Concept Bottleneck Models

Official implementation of the paper, TMLR 2026 ([OpenReview](https://openreview.net/forum?id=IyQEQBRR4M), [arXiv](https://arxiv.org/abs/2601.21944)).

Konstantinos P. Panousis, Diego Marcos

Concept Bottleneck Models (CBMs) can reach high accuracy while relying on semantically wrong concepts. We introduce
**Clarity**, the harmonic mean of accuracy, sparsity and concept precision, and use datasets with ground truth concept
annotations (CUB, SUN) to compare sparsity-aware CBMs. This repository covers:

- two sources of **concept scores**: a trained attribute predictor (`predictor`) and CLIP image-text similarities (`vlm`);
- three amortized per-example **sparsity** mechanisms: `l1`, `l0` (Hard Concrete) and `bernoulli`.

## Quick start

```bash
pip install -r requirements.txt
# download the data (see below), then:
python main.py --dataset cub --scores predictor --sparsity bernoulli
```

`main.py` is the only script. It runs whatever is missing (train/val split, ground truth attributes, CLIP embeddings,
attribute predictor), trains the model, and prints the setting with the highest Clarity. Finished preparation steps are
stored and reused by the next runs.

## Installation

```bash
conda create -n clarity python=3.10
conda activate clarity
pip install -r requirements.txt
```

Run all commands from the root of the repository. A GPU is used if there is one; use `--device cpu` to override it.

## Data

**CUB.** Download [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) and extract it in `data/CUB/`.
The archive contains a separate `attributes.txt` with the attribute names, which is not needed.

**SUN.** Download the images and the annotations of the
[SUN Attribute Database](https://cs.brown.edu/~gmpatter/sunattributes.html) and extract them in `data/SUN/`.

You should have:

```
data/CUB/CUB_200_2011/{images/, attributes/, images.txt, train_test_split.txt, ...}
data/SUN/images/{a/, b/, ...}
data/SUN/SUNAttributeDB/{images.mat, attributeLabels_continuous.mat, ...}
```

The first run creates the splits: 5990 / 5790 train / val images for CUB (the 8 grayscale images are left out) and
11472 / 2868 for SUN.

## Experiments

`--dataset`, `--scores`, `--sparsity` and `--clip_version` accept several values and all the combinations are run:

```bash
# VLM-based, L1, a single backbone
python main.py --dataset sun --scores vlm --sparsity l1 --clip_version ViT-B/16

# everything
python main.py --dataset cub sun --scores predictor vlm --sparsity l1 l0 bernoulli
```

Training has two phases: (1) the gates and the classifier are trained jointly; (2) the gates are frozen and binarized,
and the classifier is re-trained for every threshold.

`val` is the test split of each dataset. We use no separate validation set: models are evaluated at the last epoch, and
we report the behaviour over all thresholds, as well as the threshold with the highest Clarity on this split.

Useful options (`python main.py --help` for all of them):

| Option | Default | |
|---|---|---|
| `--kl_scale` | per setting, `KL_SCALES` in `main.py` | weight of the sparsity penalty |
| `--thresholds` | per method, `THRESHOLDS` in `main.py` | gate thresholds to evaluate |
| `--epochs`, `--finetune_epochs` | 2001, 301 | epochs of phase 1 and phase 2 |
| `--clip_version` | `ViT-B/16 ViT-L/14` | CLIP backbones |
| `--seed` | 42 | |

The L1 and L0 penalties are summed over the batch, so `--kl_scale` depends on `--batch_size` (default 2048).

## Results

```
Results/<backbone>/<Scores>Based_<Sparsity>/<dataset>_cs_<dataset>/adam_lr_*_kl_*_run_<N>/
├── args.txt, logs/, ckpts/
├── metrics.csv                      # phase 1, all evaluated epochs
└── finetune/
    ├── logs/, ckpts/
    ├── metrics.csv                  # phase 2, all evaluated epochs
    └── metrics_final_epoch.csv      # phase 2, one row per threshold: the final results
```

Main columns: `accuracy_test`, `example_precision`, `example_clarity` and `active`, the fraction of **active** concepts
(`example_sparsity` is the same quantity). The sparsity in the paper is `1 - active`. 

The attribute predictor is stored in `Results/<backbone>/Predictor_GTImage/`. The most recent one is used; to pin a
specific one, copy its run folder to `Best/` next to it.

## Code

| | |
|---|---|
| `main.py` | options, default hyperparameters and the two training phases |
| `helper/models.py` | classifier, attribute predictor and the L1 / L0 / Bernoulli gates |
| `helper/metrics.py` | Clarity, precision, mAP |
| `helper/engine.py` | training / evaluation loops, results folders |
| `helper/predictor.py`, `helper/prepare.py`, `helper/data_utils.py` | attribute predictor training, data preparation, loaders |
| `clip/` | [OpenAI CLIP](https://github.com/openai/CLIP) (MIT license) |

## Citation

```bibtex
@article{panousis2026clarity,
  title   = {Clarity: The Flexibility-Interpretability Trade-Off in Sparsity-aware Concept Bottleneck Models},
  author  = {Panousis, Konstantinos P. and Marcos, Diego},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=IyQEQBRR4M}
}
```

## License

MIT, see [LICENSE](LICENSE). The code in `clip/` is by OpenAI, under its own [MIT license](clip/LICENSE).
