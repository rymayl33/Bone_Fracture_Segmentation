#!/bin/bash
#SBATCH --job-name=flexray_qualitative
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --exclude=evc7,evc9,evc11,evc16,evc21
#SBATCH --output=output_logs/flexray_qualitative_%j.log
#SBATCH --error=output_logs/flexray_qualitative_%j.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD/common:$PWD:$PWD/experiments/ssl_standard:$PWD/experiments/ssl_balanced:$PWD/experiments/ssl_partial:${PYTHONPATH:-}"

export PYTHONUNBUFFERED=1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

METHOD="${1:?Specify method}"
RATIO="${2:?Specify ratio}"
SEED="${3:?Specify seed}"

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Method: $METHOD"
echo "Ratio: $RATIO"
echo "Seed: $SEED"
echo "Started: $(date)"

nvidia-smi

python scripts/analysis/generate_qualitative_predictions.py \
    "$METHOD" "$RATIO" "$SEED"

echo "Finished: $(date)"
