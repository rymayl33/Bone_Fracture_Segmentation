#!/bin/bash
#SBATCH --job-name=flexray_threshold
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --exclude=evc11,evc16
#SBATCH --output=output_logs/flexray_threshold_%j.log
#SBATCH --error=output_logs/flexray_threshold_%j.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD/common:$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

nvidia-smi

python experiments/grid_search/evaluate_grid_search.py

echo "Finished: $(date)"
