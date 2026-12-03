#!/bin/bash 
#SBATCH --job-name=flexray_eval 
#SBATCH --partition=normal 
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-gpu=8 
#SBATCH --mem=32G 
#SBATCH --time=01:00:00 
#SBATCH --output=output_logs/flexray_eval_%j.log

set -euo pipefail 

module load python/python-3.11.4-gcc-12.2.0 
source ~/flexray_env/bin/activate 

cd ~/Bone_Fracture_Segmentation 

export PYTHONPATH="$PWD:${PYTHONPATH:-}" 
export PYTHONUNBUFFERED=1

python evaluate_flexray.py
