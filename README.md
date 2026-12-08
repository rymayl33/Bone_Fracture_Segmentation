# Exploring Limited Supervision for Bone Fracture Segmentation in Radiographs

## Overview

This project investigates bone fracture segmentation under limited supervision using the pretrained [FleXray](https://github.com/VictorButoi/FleXray) model and the [FracAtlas](https://github.com/XLR8-07/FracAtlas) dataset.

Experiments evaluate supervised fine-tuning with 10%, 20%, 30%, and 100% of the available training labels, along with three semi-supervised learning (SSL) strategies:

- Standard SSL
- Balanced SSL
- Partially balanced SSL

Each SSL method is compared against a matched supervised control. Final experiments are repeated across five random seeds.

## Repository Structure

```text
common/          Shared experiment classes, metrics, and datasets
configs/         Custom FleXray dataset and protocol configurations
data/processed/  Dataset splits and labeled subsets
experiments/     Training and evaluation code
notebooks/       Dataset exploration and qualitative analysis
results/         Experimental results and figures
scripts/         Data preparation and analysis scripts
```

## Installation

Experiments were conducted using Python 3.11, FleXray 1.0.2, and CUDA-enabled PyTorch.

```bash
pip install "flexray[train]==1.0.2"
pip install numpy pandas pillow pyyaml matplotlib
```

Refer to the official FleXray documentation for additional information:

- [Dataset Preparation](https://github.com/VictorButoi/FleXray/blob/main/docs/datasets.md)
- [Protocols](https://github.com/VictorButoi/FleXray/blob/main/docs/protocols.md)
- [Training](https://github.com/VictorButoi/FleXray/blob/main/docs/training.md)

## Experiments

1. Download FracAtlas and prepare the datasets using `scripts/data_preparation/`.
2. Run the hyperparameter search in `experiments/grid_search/`.
3. Train and evaluate the supervised and SSL models using `experiments/multiseed/`.
4. Aggregate the results and generate figures.

Training scripts were developed for the UCF Newton computing cluster using Slurm. Local paths and environment settings must be adjusted before running.

Datasets, model checkpoints, and raw predictions are not included in this repository.

## Results

Mean test positive Dice (%) ± standard deviation across five seeds using validation-selected prediction thresholds.

| Method | 10% | 20% | 30% | 100% |
|---|---:|---:|---:|---:|
| Supervised | 31.58 ± 2.09 | **38.58 ± 1.03** | 38.10 ± 3.09 | 46.11 ± 1.79 |
| Supervised Control | 32.52 ± 1.79 | 38.41 ± 1.67 | **38.60 ± 1.36** | — |
| Standard SSL | 31.33 ± 1.02 | 38.28 ± 2.44 | 38.14 ± 1.70 | — |
| Balanced SSL | 30.45 ± 1.27 | 35.82 ± 0.89 | 36.43 ± 1.58 | — |
| Partially Balanced SSL | **32.70 ± 1.80** | 36.95 ± 1.19 | 37.75 ± 1.69 | — |

Using 20% of the training labels retains approximately 83.7% of fully supervised positive Dice. None of the tested SSL methods consistently outperform their matched supervised controls.

![Label Efficiency](results/figures/label_efficiency_best_positive_dice.png)

### Qualitative Results

![Qualitative Results](results/figures/qualitative/qualitative_examples.png)

Complete experimental results are available in `results/`.

## Visualization

Generate the quantitative figures from the provided results:

```bash
python scripts/analysis/generate_report_figures.py
```

Qualitative analysis is available in `notebooks/qualitative_results.ipynb`.