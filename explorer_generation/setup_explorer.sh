#!/bin/bash
# One-time setup on Explorer. Run in an Explorer shell (OnDemand -> Clusters -> Shell), not inside a job:
#   bash setup_explorer.sh
set -euo pipefail
WORK=${WORK:-$(ls -d /courses/*/students/$USER 2>/dev/null | head -1)}
[ -n "$WORK" ] || { echo "Could not find /courses/*/students/$USER - set WORK=/path/to/your/folder and rerun"; exit 1; }
echo "Working folder: $WORK"
mkdir -p "$WORK/synthlogs/data" "$WORK/synthlogs/ollama_models" "$WORK/synthlogs/logs"
cd "$WORK/synthlogs"
# 1. Python packages in a private virtual environment (no admin rights needed)
module load python 2>/dev/null || true
python3 -m venv venv
venv/bin/pip -q install --upgrade pip
venv/bin/pip -q install "pandas>=2" pyarrow numpy requests
venv/bin/python -c "import pandas, pyarrow; print('python ok:', pandas.__version__)"
# 2. Ollama as an Apptainer container (official image, runs on the GPU with --nv)
# Ollama 0.5.13: newer versions need NVIDIA driver >= 550, Explorer has 545 (newer ones silently fall back to CPU)
[ -f ollama_old.sif ] || apptainer pull ollama_old.sif docker://ollama/ollama:0.5.13
apptainer exec ollama_old.sif ollama --version || true
echo
echo "Next: upload windows_splits.parquet to $WORK/synthlogs/data/ (OnDemand Files app),"
echo "copy generate.py and run_generation.sbatch to $WORK/synthlogs/, then:  cd $WORK/synthlogs && sbatch run_generation.sbatch"
