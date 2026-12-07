#!/bin/bash
#SBATCH --job-name=flexray_multiseed
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=evc11,evc16
#SBATCH --output=output_logs/flexray_multiseed_%A_%a.log
#SBATCH --error=output_logs/flexray_multiseed_%A_%a.log

set -euo pipefail

module load python/python-3.11.4-gcc-12.2.0
source ~/flexray_env/bin/activate

cd ~/Bone_Fracture_Segmentation

export PYTHONPATH="$PWD/common:$PWD:$PWD/experiments/ssl_standard:$PWD/experiments/ssl_balanced:$PWD/experiments/ssl_partial:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

METHOD="${1:?Specify training method}"

MANIFEST="results/multiseed/${METHOD}_runs.csv"

test -f "$MANIFEST"

ROW=$(awk -F, -v id="$SLURM_ARRAY_TASK_ID" 'NR > 1 && $1 == id {print}' "$MANIFEST" | tr -d '\r')

test -n "$ROW"

IFS=',' read -r TASK_ID RATIO SEED RUN_NAME CONFIG <<< "$ROW"

test -f "$CONFIG"

echo "Job: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "Method: $METHOD"
echo "Ratio: $RATIO"
echo "Seed: $SEED"
echo "Run name: $RUN_NAME"
echo "Config: $CONFIG"
echo "Started: $(date)"

nvidia-smi

if [[ "$METHOD" == "supervised" ]]; then

    fxr-train "$CONFIG" --init-from VictorButoi/flexray --replace-head --device cuda --smoke-data

elif [[ "$METHOD" == "supervised_control" || "$METHOD" == "ssl_standard" || "$METHOD" == "ssl_balanced" || "$METHOD" == "ssl_partial" ]]; then

    CHECKPOINT_MANIFEST="results/multiseed/supervised_best_checkpoints.yml"

    test -f "$CHECKPOINT_MANIFEST"

    CHECKPOINT=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))[sys.argv[2]]["checkpoint"])' "$CHECKPOINT_MANIFEST" "$RUN_NAME")

    test -f "$CHECKPOINT"

    RUN_DIR=$(dirname "$(dirname "$CHECKPOINT")")
    CHECKPOINT_TAG=$(basename "$CHECKPOINT" .pt)

    echo "Initialization checkpoint: $CHECKPOINT"

    fxr-train "$CONFIG" --init-from-run "$RUN_DIR" --init-checkpoint "$CHECKPOINT_TAG" --device cuda

else

    echo "Unknown training method: $METHOD"
    exit 1

fi

echo "Finished: $(date)"

