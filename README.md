# Synthetic Logs, Real Attacks?

**Do detectors trained on LLM-written security logs learn the attack, or the generator?**

CS 6983 final project by Shrivarshini Narayanan and Shweta Pattanaik, Northeastern University.
The report is in [`paper/main.pdf`](paper/main.pdf) (ACM format, LaTeX source next to it).

## What we did

We took the public [ATLASv2](https://arxiv.org/abs/2401.01341) Windows logs (two machines, ten real attacks),
cut them into 6,139 two-minute windows, and asked three LLMs (GPT-4.1-mini, Mistral 7B and Qwen 2.5 7B) to
write a "twin" of 582 of those windows. That gave us 1,746 synthetic windows. Then we trained detectors on real
logs, on twins, and on both, and always tested on real attacks from an exploit the detector had never seen
(leave-one-CVE-group-out, six rounds).

Later we added a second way of generating twins: the model writes the process graph first (who starts whom,
when) and code turns it into log rows after a checker has signed off on it. We call these graph-first twins.

## What we found

| Question | Short answer |
|---|---|
| Do the twins look real? | To a person, yes. To a simple classifier, no: it separates twins from real windows with ROC-AUC 0.999-1.000. |
| Do they keep the attack chain? | Every attack stage we asked for shows up, but only 5-9% of the real parent-to-child process links survive. |
| Can twin-trained detectors catch real attacks? | Not well. AUPRC 0.22-0.32 against 0.81 for real logs, worse in 6 of 6 rounds. |
| Does adding twins to real logs help? | No. Word-based detectors get slightly worse (AUPRC 0.81 ± 0.10 to 0.77-0.78, a small drop whose interval stays below zero). The graph detector moves from 0.86 ± 0.08 to 0.90-0.92, but every 95% confidence interval for that change includes zero. |
| Does the detector learn the generator? | For GPT, yes: it flags 36% of real normal windows and only 0.03% of GPT's own held-out normal twins. |
| Does graph-first generation fix it? | It fixes the logs (chain overlap 0.05 to 0.20, no placeholders) but not the detectors. |

We report 21 metrics for every detector and training set, not just AUPRC: AUROC, AUPRC, recall at 1% and 0.1%
false-alarm rate, false-alarm rate at 90% recall, Brier score, log loss, accuracy, balanced accuracy,
precision, recall, specificity, NPV, F1, F2, MCC, Cohen's kappa, G-mean, FPR, FNR, and the share of whole
attacks caught. Each one is also computed on attack days only, and every number comes with a 95%
confidence interval over the six rounds. The full tables are in
`final_results/full_metrics/`.

## Layout

```
finalproject.ipynb        data prep, windowing, labels, first round of twin generation, RQ1-RQ4 analysis
3_evaluation.ipynb        the original evaluation notebook (detectors, stats, cost)
explorer_generation/      twin generation on the Explorer cluster (Ollama) and through the OpenAI API
explorer_eval/            evaluation and the GraphSAGE detector as run on Explorer (Slurm scripts)
partG.py, foldlevel.py    final graph-detector experiments and per-round significance tests
structure_aware/          graph-first generator, its checker, its evaluation, and the "why GPT" comparison
evaluation/               full-metrics rerun: every detector, every training set, every metric
final_results/            all result tables (per round, per seed, summaries, Wilcoxon tests)
paper/                    LaTeX source, bibliography, figures, and the script that draws the figures
```

## Running it

You need Python 3.11 and `pandas pyarrow scikit-learn xgboost scipy torch matplotlib openai`.
On a Mac, XGBoost also needs `brew install libomp`.

1. Download ATLASv2 and the REAPr labels from the authors, plus the comparison datasets (EvidenceForge,
   OTRF Security Datasets / Mordor, AIT-LDS v2, CAM-LDS) from their own pages. We don't redistribute raw logs,
   windows or twins.
2. Run `finalproject.ipynb` up to the windowing step. It writes `windows_splits.parquet`.
3. Generate twins. Open models: `explorer_generation/run_generation.sbatch` (see the README in that folder).
   GPT: `explorer_generation/generate_gpt.py`. Graph-first GPT twins: `structure_aware/generate_structured.py`.
   Both GPT scripts read `OPENAI_API_KEY` from a local `.env` file, which is git-ignored.
   We keep the twins in `~/Desktop/synthlogs_twins/<model>/twins.jsonl`; every script takes the folder as an argument.
4. Full metrics:
   ```
   python evaluation/run_full_metrics.py --part words
   python evaluation/run_full_metrics.py --part graph --folds G1     # one process per round, G1 ... G6
   python evaluation/import_graph_first.py
   python evaluation/summarize.py
   ```
5. Figures: `python paper/scripts/make_figures.py --results final_results --twins <twins dir> --windows <windows_splits.parquet> --out paper/figures`
6. Paper: compile `paper/main.tex` with pdfLaTeX, XeLaTeX or LuaLaTeX (ACM `acmart`, `sigconf`).

## A few honest caveats

- ATLASv2 is small: two machines and ten attacks. The gaps held in every round, but more data would help.
- The graph-first twins were only made with GPT-4.1-mini. Rerunning the open models with repair rounds was too
  slow on the hardware we had left.
- The graph-first twins were scored right after generation. That run saved AUROC, AUPRC, precision, recall
  and false alarms per round. The other thresholded metrics for those rows are computed from the confusion
  counts (`evaluation/import_graph_first.py` explains how). Brier score and log loss are missing for them.
- With six rounds, the Wilcoxon test can't go below p = 0.031, so "wins all six rounds" is the strongest
  result we can report.

## Code history

The pipeline started from Shweta's notebook. After that: per-(window, condition) progress tracking so
attack-day twins aren't skipped on resume, CAM-LDS as a fourth baseline, the Explorer job scripts (Colab's
GPU limits weren't enough for the full runs), the graph-first generator, and the full-metrics rerun.
