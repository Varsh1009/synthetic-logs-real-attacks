# Run the evaluation + GNN on Explorer (instead of Colab)

Two independent jobs:
- `run_eval.sbatch` (CPU): the whole `3_evaluation.ipynb` (Parts 0–G) and then `extras.py`
  (X1 false alarms by timing, X2 grouped validation, X3 scarcity baselines, X4 significance tests and RQ4 tests, X5 cost table)
- `run_gnn.sbatch` (GPU): `gnn.py`, the graph neural network detector (transfer, timing ablation, scarcity)

## 1. Get the data from Google Drive
In Drive, open `synthlogs/data`. Select everything **except** the `raw` and `security` folders, right-click, and choose **Download**.
Drive gives you one or more zip files.

The folders and files you need:
`windows_splits.parquet`, `splits.py`, `synthetic/`, `eval/`, `evidenceforge/`, `mordor/`, `ait/`, `camlds/`,
and `windows_all_datasets.parquet`. `events_clean.parquet` is optional.

## 2. Upload to Explorer
1. Go to https://ood.explorer.northeastern.edu, then **Files**, then your folder `/courses/<course>/students/<username>/synthlogs/`.
2. Upload this whole `explorer_eval` folder's files into `synthlogs/`.
3. Upload the Drive zip(s) into `synthlogs/`.
4. Open **Clusters → Shell** and run:
```bash
cd /courses/*/students/$USER/synthlogs
mkdir -p data && for z in drive-download-*.zip; do unzip -o "$z" -d data; done
ls data            # you should see windows_splits.parquet, synthetic, eval, ...
ls data/synthetic  # mistral_7b  qwen2.5_7b  gpt-4.1-mini (each has twins.jsonl and windows_splits.parquet)
```
If Drive put everything inside an extra `data/` folder, move it up one level: `mv data/data/* data/`.

## 3. One-time setup (about 10 min)
```bash
bash setup_eval.sh
```

## 4. Run both jobs (they can run at the same time)
```bash
sbatch run_eval.sbatch
sbatch run_gnn.sbatch
squeue -u $USER                 # are they running?
tail -f logs/eval_<jobid>.out   # progress of the notebook (one block per cell)
tail -f logs/gnn_<jobid>.out    # progress of the GNN
```
- GNN: if it stops at the 8 h limit, run `sbatch run_gnn.sbatch` again and it continues.
- Eval: if Slurm rejects `--time=24:00:00`, run `sinfo -p courses -o "%P %l"` to see the limit, then lower `--time` in `run_eval.sbatch`.
- Before the full GNN run, you can try a 2-minute check: `venv/bin/python gnn.py --data "$PWD/data" --quick`
  (it writes to `data/eval/gnn_quick_test/`, separate from the real results).

## 5. Get the results
```bash
cd data && zip -r ../eval_results.zip eval && cd ..
```
Download `eval_results.zip` from the Files app and share it with the team, together with `logs/eval_*.out` and `logs/gnn_*.out`.
