#!/bin/bash
#SBATCH --job-name=flexray_30
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=evc11
#SBATCH --time=12:00:00
#SBATCH --output=output_logs/flexray_30_%j.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source /home/ry474630/flexray_env/bin/activate

cd /home/ry474630/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "=== Slurm information ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

scontrol show job "$SLURM_JOB_ID" | grep -E \
    "NodeList=|Gres=|TresPerNode=|AllocTRES=" || true

echo "=== NVIDIA devices ==="
ls -l /dev/nvidia* 2>&1 || true

echo "=== NVIDIA SMI ==="
nvidia-smi || true

echo "=== GPU test via srun ==="
srun --ntasks=1 --gres=gpu:1 nvidia-smi || true

echo "=== PyTorch diagnostics ==="
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("Supported architectures:", torch.cuda.get_arch_list())
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# Fine-tune FleXray
fxr-train train_fracture30.yml --init-from VictorButoi/flexray --replace-head --device cuda --smoke-data

