#!/bin/bash
#SBATCH --job-name=synthlogs-gnn
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gnn_%j.out
# Graph neural network detector (gnn.py) on one GPU. Saves after every model, so if it hits the 8 h limit
# just submit it again: it skips finished results and continues.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python 2>/dev/null || true
echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
venv/bin/python gnn.py --data "$PWD/data"
echo "Finished with code $? at $(date). Results: data/eval/gnn_*.csv"
