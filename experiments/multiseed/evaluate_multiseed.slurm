#!/bin/bash
#SBATCH --job-name=flexray_ms_eval
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --exclude=evc7,evc9,evc11,evc16,evc21
#SBATCH --output=output_logs/flexray_ms_eval_%A_%a.log
#SBATCH --error=output_logs/flexray_ms_eval_%A_%a.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

mkdir -p output_logs

export PYTHONPATH="$PWD/common:$PWD:$PWD/experiments/ssl_standard:$PWD/experiments/ssl_balanced:$PWD/experiments/ssl_partial:${PYTHONPATH:-}"

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

nvidia-smi

python experiments/multiseed/evaluate_multiseed.py \
    "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"