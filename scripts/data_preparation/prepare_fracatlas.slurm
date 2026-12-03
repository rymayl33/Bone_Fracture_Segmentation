#!/bin/bash 
#SBATCH --job-name=prepare_fracatlas 
#SBATCH --partition=normal 
#SBATCH --time=02:00:00 
#SBATCH --cpus-per-task=4 
#SBATCH --mem=16G 
#SBATCH --output=output_logs/prepare_fracatlas_%j.out

# Load Python and activate the FleXray environment
module load python/python-3.11.4-gcc-12.2.0 
source ~/flexray_env/bin/activate

# Navigate to the project directory
cd /home/$USER/Bone_Fracture_Segmentation

# Prepare the FracAtlas dataset
for percent in 10 20 30 100; do 
    echo "Preparing ${percent}% dataset..." 
    python prepare_fracatlas.py --root "$PWD" --out "$PWD/flexray_data" --percent "$percent" || exit 1
done
