#!/bin/bash 
#SBATCH --job-name=inspect_flexray 
#SBATCH --partition=normal 
#SBATCH --time=00:10:00 
#SBATCH --cpus-per-task=1 
#SBATCH --mem=4G 
#SBATCH --output=output_logs/inspect_flexray_%j.out

set -euo pipefail 

module load python/python-3.11.4-gcc-12.2.0 
source ~/flexray_env/bin/activate 

cd /home/$USER/Bone_Fracture_Segmentation 

echo "=== Dataset inspection help ===" 
fxr-dataset inspect --help 
echo "=== Protocol compilation help ===" 
fxr-protocol compile --help 
echo "=== FracAtlas100 inspection ===" 
fxr-dataset inspect flexray_packed/FracAtlas100
echo "=== Inspection complete ==="
echo "=== Existing dataset specification ==="
fxr-protocol compile --dataset HandBones
echo "=== Existing protocol ==="
fxr-protocol show all_structures_flexray_v4
