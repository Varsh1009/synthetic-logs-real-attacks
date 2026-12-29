# Reproduce the paper from the saved twins.   make help   lists the targets.
# Paths to data that is not in the repo (raw logs and twins are not redistributed):
WINDOWS ?= $(HOME)/Desktop/gpt_twins_run/windows_splits.parquet
TWINS   ?= $(HOME)/Desktop/synthlogs_twins
PY      ?= .venv/bin/python
RES      = final_results
PAPER    = paper_esorics
GEN     ?= GPT-4.1-mini
FOLDS    = G1 G2 G3 G4 G5 G6
export TWINS_DIR = $(TWINS)

.PHONY: experiments help venv test claims wording check eval-words eval-graph summarize rq12 labels tables figures paper all

help:
	@echo "make venv         create .venv from requirements.txt"
	@echo "make test         unit tests + leakage tests (tests/)"
	@echo "make claims       check the paper's headline numbers against final_results/"
	@echo "make wording      flag LLM-style words in the paper text"
	@echo "make check        test + claims + wording (run before every push)"
	@echo "make eval-words GEN='GPT-4.1'    word-based detectors for one generator (appends to full_metrics)"
	@echo "make eval-graph GEN='GPT-4.1'    graph detector, six rounds in parallel"
	@echo "make summarize    per-round means, 95% intervals, Wilcoxon + Benjamini-Hochberg"
	@echo "make rq12         RQ1/RQ2 numbers for every generator"
	@echo "make tables figures paper"
	@echo "make experiments  ablation + mixing sweep (about an hour); make experiment-figures redraws only"
	@echo "make all          summarize -> rq12 -> tables -> figures -> paper -> check"

venv:
	python3.11 -m venv .venv && .venv/bin/pip install -q -r requirements.txt

test:
	$(PY) -m pytest -q tests

claims:
	$(PY) $(PAPER)/scripts/check_claims.py

wording:
	@for f in $(PAPER)/main.tex $(PAPER)/sections/*.tex; do echo $$f; $(PY) $(PAPER)/scripts/check_wording.py $$f; done

check: test claims wording

eval-words:
	$(PY) -u evaluation/run_full_metrics.py --part words --generators '$(GEN)' --twins-dir $(TWINS)

eval-graph:
	@for f in $(FOLDS); do $(PY) -u evaluation/run_full_metrics.py --part graph --folds $$f --generators '$(GEN)' --twins-dir $(TWINS) & done; wait

summarize:
	$(PY) evaluation/summarize.py

rq12:
	$(PY) $(PAPER)/scripts/bigger_models_rq12.py $(TWINS) $(RES)/bigger_models_rq12.json

labels:
	$(PY) $(PAPER)/scripts/label_agreement.py --windows $(WINDOWS) --out $(RES)/label_agreement.json

tables:
	$(PY) $(PAPER)/scripts/make_tables.py --results $(RES) --out $(PAPER)/tables

figures:
	$(PY) $(PAPER)/scripts/make_figures.py --results $(RES) --twins $(TWINS) --windows $(WINDOWS) --out $(PAPER)/figures
	$(PY) $(PAPER)/scripts/make_gpt_style_figure.py --results $(RES) --out $(PAPER)/figures
	$(PY) $(PAPER)/scripts/make_bigger_figure.py --results $(RES) --out $(PAPER)/figures
	$(PY) $(PAPER)/scripts/make_pipeline_figure.py --out $(PAPER)/figures

# extra experiments: ablation, mixing (both resume), then their summaries and figures
experiments:
	$(PY) -u experiments/shortcut_ablation.py --twins-dir $(TWINS)
	$(PY) -u experiments/shortcut_ablation.py --twins-dir $(TWINS) --generators real --variants original no_cmd_words only_proc only_cmd only_file only_net
	$(PY) -u experiments/mixing_ratio.py --twins-dir $(TWINS)
	$(MAKE) experiment-figures

experiment-figures:
	$(PY) experiments/make_ablation_figure.py
	$(PY) experiments/make_mixing_figure.py
	$(PY) experiments/realism_vs_utility.py

paper:
	cd $(PAPER) && tectonic -X compile main.tex

all: summarize rq12 tables figures paper check
