#!/bin/bash 
#SBATCH --job-name=flexray_ssl_balanced_eval 
#SBATCH --partition=normal 
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=1 
#SBATCH --mem=32G 
#SBATCH --exclude=evc11 
#SBATCH --time=00:15:00 
#SBATCH --output=output_logs/flexray_ssl_balanced_eval_%j.log

set -euo pipefail 

module load python/python-3.11.4-gcc-12.2.0 
source ~/flexray_env/bin/activate 

cd ~/Bone_Fracture_Segmentation 

export PYTHONPATH="$PWD:${PYTHONPATH:-}" 
export PYTHONUNBUFFERED=1 
export OMP_NUM_THREADS=1 
export MKL_NUM_THREADS=1 
export OPENBLAS_NUM_THREADS=1

python evaluate_flexray_ssl_balanced.py
