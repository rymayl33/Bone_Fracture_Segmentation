#!/bin/bash 
#SBATCH --job-name=fracture_protocol 
#SBATCH --partition=normal 
#SBATCH --time=00:10:00 
#SBATCH --cpus-per-task=1 
#SBATCH --mem=4G 
#SBATCH --output=output_logs/fracture_protocol_%j.out

set -euo pipefail 

module load python/python-3.11.4-gcc-12.2.0 
source ~/flexray_env/bin/activate 

cd /home/$USER/Bone_Fracture_Segmentation 

fxr-protocol compile --dataset flexray_data/FracAtlas100/dataset.yml
