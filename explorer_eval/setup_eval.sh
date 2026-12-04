#!/bin/bash
# One-time setup for the evaluation + GNN jobs. Run in an Explorer shell from your synthlogs folder:
#   cd /courses/<course>/students/$USER/synthlogs && bash setup_eval.sh
set -euo pipefail
module load python 2>/dev/null || true
[ -d venv ] || python3 -m venv venv
venv/bin/pip -q install --upgrade pip
venv/bin/pip -q install "pandas>=2" pyarrow numpy scipy scikit-learn xgboost duckdb statsmodels lxml pyyaml
# PyTorch with CUDA 12.1 (Explorer's NVIDIA driver 545 supports CUDA 12.1-12.3)
venv/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cu121
venv/bin/python -c "import pandas, sklearn, xgboost, torch; print('ok | torch', torch.__version__)"
mkdir -p logs
echo "Setup done. Next: sbatch run_eval.sbatch   and   sbatch run_gnn.sbatch"
