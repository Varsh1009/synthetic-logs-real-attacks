# Full generation on Northeastern Explorer

Runs Part C (full) on the `courses-gpu` partition. 8-hour jobs that resubmit themselves until every model is done.
`generate.py` contains the notebook's C2 cell unchanged (same prompt, schema, checks, resume rules).

## Once
1. Log in: https://ood.explorer.northeastern.edu → **Clusters → Shell**.
2. Upload `setup_explorer.sh`, `generate.py`, `run_generation.sbatch` (OnDemand **Files** app) to your course folder
   `/courses/<course>/students/<username>/` (find it with `ls -d /courses/*/students/$USER`).
3. Run `bash setup_explorer.sh` - creates `synthlogs/` with a Python environment and the Ollama container (~5 min).
4. Move `generate.py` and `run_generation.sbatch` into that `synthlogs/` folder.
5. From Google Drive, download `synthlogs/data/windows_splits.parquet` and upload it to `synthlogs/data/`.

## Run
```bash
cd /courses/<course>/students/$USER/synthlogs
sbatch run_generation.sbatch                          # both models: mistral:7b then qwen2.5:7b
MODELS="mistral:7b" sbatch run_generation.sbatch      # or one model (e.g. if Colab runs the other)
squeue -u $USER                                       # is it running / queued?
tail -f logs/gen_<jobid>.out                          # progress, one line per window
scancel <jobid>                                       # stop (progress is kept)
```
The course allows **1 GPU job at a time** and 8 h per job; the script resubmits itself and continues where it stopped.

## When done
Copy `synthlogs/data/synthetic/<model>/twins.jsonl` back to Google Drive at
`synthlogs/data/synthetic/<model>/twins.jsonl`, then in Colab run Part 0 → A6 → C-config → C2 → C4 → D → E → F (CPU is enough).

## If something fails
- `logs/gen_<jobid>.out` and `logs/ollama_<jobid>.log` show the error.
- `module load python` not found → run `module avail python` and load the listed version, then rerun `setup_explorer.sh`.
- Model download fails on the compute node → run once in the shell: `apptainer exec ollama.sif ollama serve &` then
  `OLLAMA_MODELS=$PWD/ollama_models apptainer exec ollama.sif ollama pull mistral:7b` (same for qwen2.5:7b).
- Help: rchelp@northeastern.edu
