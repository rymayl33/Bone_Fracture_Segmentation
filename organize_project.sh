#!/bin/bash
set -euo pipefail

cd ~/Bone_Fracture_Segmentation

MODE="${1:-link}"

if [[ "$MODE" != "link" && "$MODE" != "move" ]]; then
    echo "Usage: bash organize_project.sh [link|move]"
    exit 1
fi

organize() {
    local source="$1"
    local destination="$2"

    if [[ ! -e "$source" ]]; then
        echo "SKIP: $source does not exist"
        return
    fi

    mkdir -p "$(dirname "$destination")"

    if [[ -L "$source" ]]; then
        echo "SKIP: $source already migrated"
        return
    fi

    if [[ "$MODE" == "link" ]]; then
        if [[ -e "$destination" || -L "$destination" ]]; then
            echo "SKIP: $destination already exists"
            return
        fi

        ln -sr "$source" "$destination"
        echo "LINK: $destination -> $source"

    else
        if [[ -L "$destination" ]]; then
            if [[ "$(realpath "$destination")" != "$(realpath "$source")" ]]; then
                echo "ERROR: Unexpected symlink: $destination"
                exit 1
            fi

            rm "$destination"
        fi

        if [[ -e "$destination" ]]; then
            echo "ERROR: $destination already exists"
            exit 1
        fi

        mv -T "$source" "$destination"

        if ! ln -srT "$destination" "$source"; then
            echo "ERROR: Failed to create compatibility link"
            mv -T "$destination" "$source"
            exit 1
        fi

        echo "MOVE: $source -> $destination"
    fi
}

group() {
    local destination="$1"
    shift

    for source in "$@"; do
        organize "$source" "$destination/$(basename "$source")"
    done
}

# ==================================================
# Data
# ==================================================

group data \
    FracAtlas \
    processed \
    flexray_data \
    flexray_packed \
    flexray_ssl

# ==================================================
# Shared code and configurations
# ==================================================

group common \
    fracture_experiment.py \
    fracture_metrics.py \
    fracture_ssl_dataset.py

organize flexray_configs/datasets configs/datasets
organize flexray_configs/protocols configs/protocols

# ==================================================
# Original U-Net baseline
# ==================================================

group experiments/unet_baseline \
    baseline.py

# ==================================================
# Supervised FleXray
# ==================================================

group experiments/supervised \
    flexray_baseline.py \
    train_flexray.slurm \
    train_flexray10.slurm \
    train_flexray20.slurm \
    train_flexray30.slurm \
    evaluate_flexray.py \
    evaluate_flexray.slurm \
    flexray_best_checkpoints.yml \
    flexray_results.csv

group experiments/supervised/configs \
    train_fracture.yml \
    train_fracture10.yml \
    train_fracture20.yml \
    train_fracture30.yml \
    train_fracture_TEMPLATE.yml

# ==================================================
# Continued-supervised control
# ==================================================

group experiments/supervised_control \
    prepare_supervised_control_configs.py \
    train_flexray_control.slurm \
    evaluate_flexray_control.py \
    evaluate_flexray_control.slurm \
    flexray_control_best_checkpoints.yml \
    flexray_control_results.csv

group experiments/supervised_control/configs \
    train_fracture_control10.yml \
    train_fracture_control20.yml \
    train_fracture_control30.yml

# ==================================================
# Standard SSL
# ==================================================

group experiments/ssl_standard \
    fracture_ssl_experiment.py \
    fracture_ssl_loss.py \
    prepare_ssl_configs.py \
    train_flexray_ssl.slurm \
    evaluate_flexray_ssl.py \
    evaluate_flexray_ssl.slurm \
    flexray_ssl_best_checkpoints.yml \
    flexray_ssl_results.csv

group experiments/ssl_standard/configs \
    train_fracture_ssl10.yml \
    train_fracture_ssl20.yml \
    train_fracture_ssl30.yml

# ==================================================
# Balanced SSL
# ==================================================

group experiments/ssl_balanced \
    fracture_ssl_balanced_experiment.py \
    fracture_ssl_balanced_loss.py \
    prepare_ssl_balanced_configs.py \
    train_flexray_ssl_balanced.slurm \
    evaluate_flexray_ssl_balanced.py \
    evaluate_flexray_ssl_balanced.slurm \
    flexray_ssl_balanced_best_checkpoints.yml \
    flexray_ssl_balanced_results.csv

group experiments/ssl_balanced/configs \
    train_fracture_ssl_balanced10.yml \
    train_fracture_ssl_balanced20.yml \
    train_fracture_ssl_balanced30.yml

# ==================================================
# Partial SSL
# ==================================================

group experiments/ssl_partial \
    fracture_ssl_partial_experiment.py \
    fracture_ssl_partial_loss.py \
    prepare_ssl_partial_configs.py \
    train_flexray_ssl_partial.slurm \
    evaluate_flexray_ssl_partial.py \
    evaluate_flexray_ssl_partial.slurm \
    flexray_ssl_partial_best_checkpoints.yml \
    flexray_ssl_partial_results.csv

group experiments/ssl_partial/configs \
    train_fracture_ssl_partial10.yml \
    train_fracture_ssl_partial20.yml \
    train_fracture_ssl_partial30.yml

# ==================================================
# Data preparation
# ==================================================

group scripts/data_preparation \
    prepare_fracatlas.py \
    prepare_fracatlas.slurm \
    package_fracatlas.slurm \
    prepare_ssl_splits.py \
    fracture_protocol.slurm

# ==================================================
# Diagnostics
# ==================================================

group scripts/diagnostics \
    inspect_flexray.slurm \
    test_ssl_dataset.py \
    test_ssl_dataset.slurm

# ==================================================
# Notebooks
# ==================================================

group notebooks \
    baseline_experiments.ipynb \
    explore_FracAtlas.ipynb

# ==================================================
# Training runs
# ==================================================

organize flexray_runs runs/supervised
organize flexray_supervised_control_runs runs/supervised_control
organize flexray_ssl_runs runs/ssl_standard
organize flexray_ssl_balanced_runs runs/ssl_balanced
organize flexray_ssl_partial_runs runs/ssl_partial

# ==================================================
# Smoke tests
# ==================================================

organize flexray_ssl_smoke runs/smoke/ssl_standard
organize flexray_ssl_balanced_smoke runs/smoke/ssl_balanced
organize flexray_ssl_partial_smoke runs/smoke/ssl_partial
organize flexray_supervised_control_smoke runs/smoke/supervised_control

# ==================================================
# Archived files
# ==================================================

group archive \
    evaluate_flexray.py.bak

# ==================================================
# Results
# ==================================================

mkdir -p results/metrics
mkdir -p results/figures
mkdir -p results/predictions
mkdir -p scripts/analysis

organize consolidate_results.py scripts/analysis/consolidate_results.py
organize flexray_all_results.csv results/metrics/flexray_all_results.csv

for file in \
    flexray_results.csv \
    flexray_ssl_results.csv \
    flexray_ssl_balanced_results.csv \
    flexray_ssl_partial_results.csv \
    flexray_control_results.csv
do
    if [[ -f "$file" ]]; then
        if [[ ! -e "results/metrics/$file" && ! -L "results/metrics/$file" ]]; then
            ln -sr "$file" "results/metrics/$file"
        fi
    fi
done

echo ""
echo "Organization complete: $MODE mode"