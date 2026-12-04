#!/bin/bash
#SBATCH --job-name=synthlogs-gen
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=11G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gen_%j.out
# Generates synthetic twins with local Ollama on one GPU. Resubmits itself until every model is finished.
# Submit from your synthlogs folder:  sbatch run_generation.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python 2>/dev/null || true
MODELS=${MODELS:-"mistral:7b qwen2.5:7b"}
echo "Job $SLURM_JOB_ID on $(hostname) | models: $MODELS"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OLLAMA_MODELS="$PWD/ollama_models"
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"     # private port: other students may share the node
export APPTAINERENV_OLLAMA_HOST="$OLLAMA_HOST"   # the container sets 0.0.0.0:11434, which would override it
export WORKERS=${WORKERS:-4}                     # windows generated at once on the one GPU
export APPTAINERENV_OLLAMA_NUM_PARALLEL="$WORKERS"
apptainer exec --nv --bind "$PWD" ollama_old.sif ollama serve > "logs/ollama_${SLURM_JOB_ID}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null' EXIT

venv/bin/python generate.py --data "$PWD/data" --models $MODELS --max-hours 7.5
STATUS=$?
if [ "$STATUS" -eq 3 ]; then
    echo "Not finished yet - resubmitting"
    sbatch --export=ALL,MODELS="$MODELS" "${SLURM_SUBMIT_DIR}/run_generation.sbatch"
elif [ "$STATUS" -eq 0 ]; then
    echo "All models finished. Copy data/synthetic/*/twins.jsonl back to Google Drive."
else
    echo "generate.py failed with code $STATUS - see this log and logs/ollama_${SLURM_JOB_ID}.log"
fi
