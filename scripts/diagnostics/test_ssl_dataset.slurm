#!/bin/bash
#SBATCH --job-name=ssl_data_test
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=output_logs/ssl_data_test_%j.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

python test_ssl_dataset.py
