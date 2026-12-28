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

The setting we have in mind: a defender wants to train a host-based intrusion detector, has few real attack
logs, and asks an LLM to write more. The LLM isn't malicious; the question is whether its honest mistakes and
habits end up in the detector.

## What we found

| Question | Short answer |
|---|---|
| Do the twins look real? | To a person, yes, and they are 2-5 times closer to real logs than published synthetic datasets. To a simple classifier, no: it separates twins from real windows with ROC-AUC 0.999-1.000. |
| Do they keep the attack chain? | The attack stages and programs we asked for show up, but the parent-to-child process links overlap with the real ones by only 0.05-0.09. |
| Can twin-trained detectors catch real attacks? | Far less well. AUPRC 0.22-0.32 against 0.81 for real logs (2.5 to 3.7 times lower), worse in 6 of 6 rounds. With only a few real attacks, adding their twins is no better than copying those attacks until k = 10. |
| Does adding twins to real logs help? | No. Word-based detectors get slightly worse (AUPRC 0.81 ± 0.10 to 0.77-0.78, a small drop whose interval stays below zero). The graph detector moves from 0.86 ± 0.08 to 0.90, but every 95% confidence interval for that change includes zero. |
| Does the detector learn the generator? | For word-based detectors trained on GPT's twins, yes: they flag 36% of real normal windows and a single one of 50 held-out GPT normal twins across all runs (0.03%). The graph detector doesn't show this (1.3%). |
| Does graph-first generation fix it? | It improves the logs (chain overlap 0.05 to 0.20, no placeholders) but not the detectors. |

We report 21 metrics for every detector and training set, not just AUPRC: ROC-AUC, AUPRC, recall at 1% and 0.1%
false-alarm rate, false-alarm rate at 90% recall, Brier score, log loss, accuracy, balanced accuracy,
precision, recall, specificity, NPV, F1, F2, MCC, Cohen's kappa, G-mean, FPR, FNR, and the share of whole
attacks caught. AUPRC is the main one; AUPRC, F1 and MCC are also computed on attack days only. Every number
comes with a 95% confidence interval over the six rounds. The full tables are in `final_results/full_metrics/`.

Every number in the paper comes from a file in `final_results/`. The RQ1 overlap scores and the twin-style
numbers are recomputed by `paper/scripts/recompute_unbacked.py`; the published-dataset numbers are rebuilt from
scratch by `paper/scripts/rebuild_published.py` (`final_results/published_datasets/`).

## Layout

```
Makefile                  one entry point: make check | summarize | tables | figures | paper | all
requirements.txt          pinned versions the saved results were produced with
tests/                    unit tests (metrics, statistics) and leakage tests on the real windows
finalproject.ipynb        data prep, windowing, labels, first round of twin generation, RQ1-RQ4 analysis
3_evaluation.ipynb        the original evaluation notebook (detectors, stats, cost)
explorer_generation/      twin generation: Ollama on Explorer, OpenAI API, OpenRouter (larger models)
explorer_eval/            evaluation and GraphSAGE as run on Explorer (Slurm), plus partG.py and foldlevel.py
structure_aware/          graph-first generator, its checker, shared helpers (common.py)
evaluation/               full-metrics rerun: every detector, every training set, every metric
experiments/              what causes the false alarms (ablation), mixing ratio, realism vs usefulness
final_results/            all result tables (per round, per seed, summaries, paired tests)
paper/                    CS 6983 report (ACM)
paper_esorics/            ESORICS version (LNCS): fact sheets, tables, figures and the scripts that build them
```

## Where each number comes from

| Paper part | Result file | Built by |
|---|---|---|
| Labels (Sec. 4) | `final_results/label_agreement.json` | `paper_esorics/scripts/label_agreement.py` |
| RQ1 classifier, overlap | `final_results/recomputed_rq1_overlap_and_bias.json`, `structure_aware/structured_results.json` | `paper/scripts/recompute_unbacked.py`, `structure_aware/eval_structured.py` |
| RQ1/RQ2 for every generator | `final_results/bigger_models_rq12.json` | `paper_esorics/scripts/bigger_models_rq12.py` |
| Published datasets | `final_results/published_datasets/` | `paper/scripts/rebuild_published.py` |
| RQ3/RQ4 table, per-round results | `final_results/full_metrics/summary.csv`, `per_round.csv` | `evaluation/run_full_metrics.py` then `evaluation/summarize.py` |
| Paired tests (Wilcoxon, BH) | `final_results/full_metrics/paired_tests.csv` | `evaluation/summarize.py` |
| Few real attacks | `final_results/gnn_scarcity_final.csv` | `explorer_eval/partG.py` |
| Graph-first | `final_results/structure_aware/` | `structure_aware/` |
| Cause of the false alarms | `final_results/ablation/shortcut_summary.json` | `experiments/shortcut_ablation.py`, `make_ablation_figure.py` |
| Mixing ratio | `final_results/ablation/mixing_summary.csv` | `experiments/mixing_ratio.py`, `make_mixing_figure.py` |
| Same-size real control | `final_results/full_metrics/` (`Real seeds` rows) | `experiments/real_seed_control.py`, then `make eval-words`/`eval-graph GEN='Real seeds'` |
| Realism vs usefulness | `final_results/realism_vs_utility.json` | `experiments/realism_vs_utility.py` |

`make claims` re-reads the headline numbers from these files and fails if any no longer matches the paper.

## Running it

Python 3.11. `make venv` installs `requirements.txt` into `.venv` (on a Mac, XGBoost also needs `brew install libomp`).

1. Download ATLASv2 and the REAPr labels from the authors, plus the comparison datasets (EvidenceForge,
   OTRF Security Datasets / Mordor, AIT-LDS v2, CAM-LDS) from their own pages. We don't redistribute raw logs,
   windows or twins.
2. Run `finalproject.ipynb` up to the windowing step. It writes `windows_splits.parquet`.
3. Generate twins. Open models: `explorer_generation/run_generation.sbatch` (see the README in that folder).
   GPT: `explorer_generation/generate_gpt.py`. Larger and reasoning models: `explorer_generation/generate_openrouter.py`
   (`--shard i/n` to run in parallel, `--max-cost` to cap spending, `--reasoning-effort` for reasoning models).
   Graph-first GPT twins: `structure_aware/generate_structured.py`.
   Keys (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`) are read from a local `.env` file, which is git-ignored.
   Twins live in `<twins dir>/<model>/twins.jsonl`.
4. Evaluate and rebuild everything:
   ```
   make eval-words GEN='GPT-4.1' TWINS=<twins dir>
   make eval-graph GEN='GPT-4.1' TWINS=<twins dir>
   make all WINDOWS=<windows_splits.parquet> TWINS=<twins dir>
   ```
   `make all` runs summarize, RQ1/RQ2, tables, figures, the paper and `make check` (tests, claims, wording).

## A few honest caveats

- ATLASv2 is small: two machines and ten attacks. Each test round has only 6-18 attack windows (0.3-0.8% of
  the test set), so AUPRC moves a lot between rounds. The gaps held in every round, but more data would help.
- One window length (two minutes), one twin per seed, one prompt design, and attack labels built by matching
  rules rather than by hand.
- Larger generators (GPT-4.1, Qwen 2.5 72B) and a reasoning model (GPT-5-mini) were run through OpenRouter with the same prompts and seeds.
- `GPT-4.1-mini + judge` is GPT-4.1-mini with two review-and-rewrite rounds (`generate_openrouter.py --judge-rounds 2`); the same model writes and reviews.
- The graph-first twins were only made with GPT-4.1-mini. Rerunning the open models with repair rounds was too
  slow on the hardware we had left.
- The graph-first twins were scored right after generation. That run saved ROC-AUC, AUPRC, precision, recall
  and false alarms per round. The other thresholded metrics for those rows are computed from the confusion
  counts (`evaluation/import_graph_first.py` explains how). Brier score and log loss are missing for them.
- With six rounds, the Wilcoxon test can't go below p = 0.031, so "wins all six rounds" is the strongest
  result we can report. `paired_tests.csv` also gives Benjamini-Hochberg adjusted p (`p_bh`), one family per detector, metric and kind of comparison. Twins-only vs real stays at 0.031 after adjustment; the small drop from adding twins to real data (word-based) does not (0.094).
- The graph detector scored higher than logistic regression on real logs in five of six rounds (p = 0.06).
  That's a hint that process structure matters, not proof.
- Only a 111-row pilot of the graph-first twins file is kept; the numbers for the full graph-first run come from
  its saved summaries in `final_results/structure_aware/`.

## Code history

The pipeline started from Shweta's notebook. After that: per-(window, condition) progress tracking so
attack-day twins aren't skipped on resume, CAM-LDS as a fourth baseline, the Explorer job scripts (Colab's
GPU limits weren't enough for the full runs), the graph-first generator, and the full-metrics rerun.
