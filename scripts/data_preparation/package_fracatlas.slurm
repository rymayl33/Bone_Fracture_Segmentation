#!/bin/bash 
#SBATCH --job-name=package_fracatlas 
#SBATCH --partition=normal 
#SBATCH --time=02:00:00 
#SBATCH --cpus-per-task=4 
#SBATCH --mem=16G 
#SBATCH --output=output_logs/package_fracatlas_%j.out

# Load Python and activate environment
module load python/python-3.11.4-gcc-12.2.0 
source ~/flexray_env/bin/activate

# Navigate to project directory
cd /home/$USER/Bone_Fracture_Segmentation 

# Validate, package, and check each dataset
for percent in 10 20 30 100; do 
    echo "Processing ${percent}% dataset..." 
    dataset="FracAtlas${percent}" 
    fxr-dataset validate "flexray_data/${dataset}/dataset.yml" 
    fxr-dataset pack "flexray_data/${dataset}/dataset.yml" "flexray_packed/${dataset}"
    fxr-dataset check "flexray_packed/${dataset}" 
    echo "Finished ${percent}% dataset."
done
echo "All datasets packaged successfully."
