# Synthetic Logs, Real Attacks?

**Do detectors trained on LLM-written security logs learn the attack, or the generator?**

CS 6983 final project by Shrivarshini Narayanan and Shweta Pattanaik (Northeastern University).

We cut the public [ATLASv2](https://arxiv.org/abs/2401.01341) Windows logs into 6,139 two-minute windows and asked
GPT-4.1-mini, Mistral 7B and Qwen 2.5 7B to write one "twin" for each of 582 real windows (1,746 twins in total).
We then trained six detector families on real logs, on twins and on both, and always tested on real attacks from a
CVE group the detector never saw (leave-one-CVE-group-out, 6 rounds).

| | Result |
|---|---|
| RQ1 Fidelity | Twins are ~5x closer to real logs than four existing synthetic datasets, but a simple classifier still tells them apart (AUC 0.98–1.00). |
| RQ2 Structure | Every requested attack stage appears, but only 5–9% of real parent→child process links survive. |
| RQ3 Transfer | Twin-only detectors: AUPRC 0.21–0.33 vs 0.81 for real logs, losing in 6 of 6 rounds. Real + twins: no reliable gain. With few real attacks, twins do no better than copying them. |
| RQ4 Generator bias | Trained on GPT twins, detectors flag 26.6% of real benign windows and 0% of GPT's own benign twins. |
| Graph detector | A GraphSAGE model over the process tree beats bag-of-words by +0.13 AUPRC in 6 of 6 rounds. |

The full report (ACM format) is in [`paper/main.pdf`](paper/main.pdf).

## Repository layout

```
finalproject.ipynb          data prep, windowing, labeling, twin generation (Colab), RQ1-RQ4 analysis
3_evaluation.ipynb          evaluation notebook (detectors, statistics, cost)
explorer_generation/        twin generation on the Explorer cluster (Ollama) and through the OpenAI API
explorer_eval/              evaluation + GraphSAGE detector on Explorer (Slurm scripts, gnn.py, extras.py)
partG.py, foldlevel.py      final GNN experiments and fold-level significance tests
final_results/              result tables (per-round metrics, scarcity runs, Wilcoxon tests)
paper/                      LaTeX source, bibliography, figures and the script that draws them
```

## Reproducing

1. Download ATLASv2 and the REAPr labels from the authors' repositories, and the baseline datasets
   (EvidenceForge, OTRF Security Datasets / Mordor, AIT-LDS v2, CAM-LDS) from their sources. Raw logs, windows
   and twins are not redistributed here.
2. Run `finalproject.ipynb` up to the windowing step to build `windows_splits.parquet`.
3. Generate twins: open models with `explorer_generation/run_generation.sbatch` (see its README); GPT with
   `explorer_generation/generate_gpt.py`, which reads `OPENAI_API_KEY` from a local `.env` file that is never committed.
4. Evaluate: `explorer_eval/run_eval.sbatch` (CPU) and `explorer_eval/run_gnn.sbatch` (GPU).
5. Figures: `python paper/scripts/make_figures.py --results final_results --twins <twins dir> --windows <windows_splits.parquet> --out paper/figures`
6. Paper: compile `paper/main.tex` with any LaTeX engine (ACM `acmart` class, `sigconf`).

## Notes on the code history

The pipeline builds on Shweta's original notebook. Later fixes: generation progress is tracked per
(window, condition) so attack-day twins are not skipped on resume; CAM-LDS was added as a fourth benchmark;
and the Explorer kits replace Colab's GPU limits for the full runs.
