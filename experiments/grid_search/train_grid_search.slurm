#!/bin/bash
#SBATCH --job-name=flexray_grid
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-11%4
#SBATCH --exclude=evc11,evc16
#SBATCH --output=output_logs/flexray_grid_%A_%a.log
#SBATCH --error=output_logs/flexray_grid_%A_%a.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

RUN_ID=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
CONFIG="experiments/grid_search/configs/grid_${RUN_ID}.yml"

echo "=== Grid search information ==="
echo "Grid run: $RUN_ID"
echo "Configuration: $CONFIG"
echo "Job ID: $SLURM_JOB_ID"
echo "Array job ID: $SLURM_ARRAY_JOB_ID"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Start: $(date)"

echo "=== NVIDIA SMI ==="
nvidia-smi

test -f "$CONFIG"

echo "=== Hyperparameters ==="
grep -E 'lr:|weight:|epochs:|iters_per_epoch:' "$CONFIG"

echo "=== Fine-tuning FleXray ==="

fxr-train "$CONFIG" \
    --init-from VictorButoi/flexray \
    --replace-head \
    --device cuda \
    --smoke-data

echo "Finished: $(date)"
