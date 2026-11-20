#!/bin/bash
#SBATCH --job-name=flexray-frac
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=flexray-%j.log
set -euo pipefail
# Activate your prepared environment before sbatch, or uncomment and edit:
# source "$HOME/venvs/flexray/bin/activate"
export OMP_NUM_THREADS=4
export WANDB_MODE=offline
: "${PACKED:?Set PACKED to the packed dataset absolute path}"
: "${SPEC:?Set SPEC to a verified dataset spec absolute path}"
: "${RUNS:?Set RUNS to run output absolute path}"
: "${CONFIG:?Set CONFIG to verified config absolute path}"
fxr-train "$CONFIG" \
  --set "data.Xray.FracAtlas100.path=$PACKED" \
  --set "data.Xray.FracAtlas100.dataset_spec=$SPEC" \
  --set "log.root=$RUNS" \
  --init-from VictorButoi/flexray --replace-head --device cuda
