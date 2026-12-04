#!/bin/bash
#SBATCH --job-name=synthlogs-eval
#SBATCH --partition=courses
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/eval_%j.out
# Runs the whole 3_evaluation.ipynb (Parts 0-G) + extras.py (X1-X5) on CPU. Submit from the synthlogs folder.
# If Slurm rejects the time limit: run  sinfo -p courses -o "%P %l"  and lower --time above to the limit shown.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python 2>/dev/null || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} MPLBACKEND=Agg
echo "Job $SLURM_JOB_ID on $(hostname) | $(date)"
venv/bin/python run_all.py --data "$PWD/data" --nb 3_evaluation.ipynb --extras extras.py
echo "Finished with code $? at $(date). Results: data/eval/"
