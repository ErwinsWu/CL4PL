# RIDE: Parameter-Efficient Sequential Domain Expansion for Path-Loss Map Prediction

This repository contains the PyTorch implementation of **RIDE**, a deployment-oriented method for expanding a path-loss map predictor from a source domain to successive target domains.

RIDE keeps the shared PMNet encoder fixed after source training and allocates a domain-specific decoder plus lightweight residual correction and FiLM modules for each target. Two training-only selections determine where residual modules are inserted and whether a target uses LRRA or NLRRA. Earlier domain routes remain available without retraining.

## Method overview

The current implementation provides:

- a shared PMNet encoder and domain-specific decoder routes;
- sparse residual insertion selected from source/target feature shift;
- LRRA and nonlinear LRRA (NLRRA) residual correction;
- optional task-specific FiLM calibration at the selected sites;
- the canonical `USC -> UCLA -> Boston` sequential adaptation protocol;
- evaluation with MSE, RMSE, MAE, R2, SSIM, and PSNR under one common evaluator.

The selection utilities consume training inputs and intermediate activations only. Validation data may select the training checkpoint; test data are reserved for final evaluation.

## Repository layout

```text
configs/ride/                  Reproducible source and target templates
model/pmnet.py                 Source PMNet predictor
model/pmnet_lrra.py            RIDE routes, LRRA/NLRRA, and FiLM
scripts/selection/             Training-only site and adapter selection
dataloader.py                  Canonical seeded dataset split
train_ride.py                  Source and target training entry point
eval_ride.py                   Common route evaluator
```

The earlier continual-learning baselines and their configuration files are retained for comparison.

## Installation

```bash
git clone git@github.com:ErwinsWu/CL4PL.git
cd CL4PL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place each dataset at `./USC`, `./UCLA`, and `./Boston`, or edit the paths in the YAML files. Dataset directories are intentionally excluded from Git.

## Canonical workflow

### 1. Train the source predictor

```bash
python train_ride.py --config configs/ride/usc_source.yaml
```

The canonical split is 70% training, 20% test, and 10% validation with split seed 42.

### 2. Select sites and adapter family

First cache source statistics while the source data are available:

```bash
python scripts/selection/diagnose_adapter_family.py prepare-source-stats \
  --checkpoint checkpoints/ride/usc/USC_best_model_state_dict.pth \
  --old_dataset ./USC/ \
  --source_stats outputs/selection/usc_source_stats.json
```

Then diagnose each target without target labels:

```bash
python scripts/selection/diagnose_adapter_family.py diagnose-target \
  --checkpoint checkpoints/ride/usc/USC_best_model_state_dict.pth \
  --new_domain UCLA --new_dataset ./UCLA/ \
  --source_stats outputs/selection/usc_source_stats.json \
  --output outputs/selection/ucla_family.json

python scripts/selection/analyze_adapter_site_shift.py prepare-source-stats \
  --checkpoint checkpoints/ride/usc/USC_best_model_state_dict.pth \
  --source-data ./USC/ \
  --source-stats outputs/selection/usc_site_stats.pt

python scripts/selection/analyze_adapter_site_shift.py diagnose-target \
  --checkpoint checkpoints/ride/usc/USC_best_model_state_dict.pth \
  --target-data ./UCLA/ \
  --target-task UCLA \
  --source-stats outputs/selection/usc_site_stats.pt \
  --output outputs/selection/ucla_sites.json
```

Run each script with `--help` for all arguments. Copy the selected module names and adapter decision into the target YAML. The checked-in UCLA and Boston templates contain the routes used by the canonical experiments.

### 3. Expand to UCLA and Boston

```bash
python train_ride.py --config configs/ride/ucla_target.yaml
python train_ride.py --config configs/ride/boston_target.yaml
```

Each target template uses 1,331 training samples, equal to 10% of the USC training-set size in the canonical protocol. Update the Boston `pretrained_model` path if your UCLA checkpoint directory differs.

### 4. Evaluate all available routes

```bash
python eval_ride.py \
  --config configs/ride/boston_target.yaml \
  --checkpoint checkpoints/ride/boston/Boston_best_model_state_dict.pth \
  --tasks USC UCLA Boston \
  --output_csv outputs/ride_metrics.csv
```

The final-stage configuration retains the distinct UCLA and Boston masks, so every task is evaluated through its own saved route.

## Reproducibility notes

- Sequence: `USC -> UCLA -> Boston`.
- Split: seeded random 0.7/0.2/0.1 partition with seed 42.
- Target adaptation budget: 1,331 target training samples.
- Shared encoder and earlier routes are frozen during target adaptation.
- Checkpoints are selected by validation MSE; test metrics do not enter selection.
- Data, full logs, and checkpoints are not distributed in this repository.

## Legacy baselines

The original `train.py`, `eval.py`, baseline model files, and top-level YAML configurations remain available to reproduce the repository's earlier FE, EWC, MAS, distillation, parallel-adapter, series-adapter, RCM, fine-tuning, and LRRA baselines.
