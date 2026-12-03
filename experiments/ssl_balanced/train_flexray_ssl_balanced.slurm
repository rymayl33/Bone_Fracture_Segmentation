#!/bin/bash
#SBATCH --job-name=flexray_ssl_balanced
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --exclude=evc11
#SBATCH --time=00:15:00
#SBATCH --output=output_logs/flexray_ssl_balanced_%j.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD:${PYTHONPATH:-}" 
export PYTHONUNBUFFERED=1 
export OMP_NUM_THREADS=1 
export MKL_NUM_THREADS=1 
export OPENBLAS_NUM_THREADS=1

RATIO="${1:-10}" 
MODE="${2:-full}"

CHECKPOINT=$(python -c "
import yaml
with open('flexray_best_checkpoints.yml') as f:
    print(yaml.safe_load(f)['FracAtlas${RATIO}']['checkpoint'])
")

RUN_DIR=$(dirname "$(dirname "$CHECKPOINT")")
CHECKPOINT_TAG=$(basename "$CHECKPOINT" .pt)

echo "Labeled ratio: $RATIO"
echo "Training mode: $MODE"
echo "Teacher checkpoint: $CHECKPOINT"

nvidia-smi

echo "=== Slurm information ===" 
echo "Job ID: $SLURM_JOB_ID" 
echo "Node: $(hostname)" 
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" 

echo "=== Experiment information ===" 
echo "Labeled ratio: $RATIO" 
echo "Training mode: $MODE" 
echo "Teacher checkpoint: $CHECKPOINT" 

echo "=== NVIDIA devices ===" 
ls -l /dev/nvidia* 2>&1 || true 

echo "=== NVIDIA SMI ===" 
nvidia-smi 

echo "=== PyTorch diagnostics ===" 

time python -c '
import torch

print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("Supported architectures:", torch.cuda.get_arch_list())
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.zeros(1, device="cuda")
    print("CUDA tensor:", x)
else:
    raise RuntimeError("CUDA unavailable")
'

ARGS=()

if [[ "$MODE" == "smoke" ]]; then
    ARGS+=(
        --set train.epochs=1
        --set dataloader.iters_per_epoch=5
        --set "log.root=$PWD/flexray_ssl_balanced_smoke/FracAtlas${RATIO}"
    )
fi

echo "=== Starting SSL training ==="

fxr-train "train_fracture_ssl_balanced${RATIO}.yml" --init-from-run "$RUN_DIR" --init-checkpoint "$CHECKPOINT_TAG" --device cuda "${ARGS[@]}"

