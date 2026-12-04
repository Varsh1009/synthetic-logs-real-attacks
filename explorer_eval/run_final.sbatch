#!/bin/bash
#SBATCH --job-name=synthlogs-final
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/final_%x_%j.out
# FINAL RUN. Submit twice (they run in parallel):  sbatch --export=PART=T run_final.sbatch   and   sbatch --export=PART=S run_final.sbatch
# If one stops at the 8 h limit, submit the same command again: finished results are skipped.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python 2>/dev/null || true
echo "Job $SLURM_JOB_ID part ${PART} on $(hostname) | $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader || true
venv/bin/python -u gnn_final.py --data "$PWD/data" --part "${PART}"
echo "Finished with code $? at $(date)"
