# ESORICS 2027 version

Springer LNCS. Deadline 8 January 2027, 23:59 AoE (EasyChair, PDF). Body at most 16 pages; bibliography and clearly marked appendices extra; 20 pages total. Single blind.

- `main.tex`: section structure with fact sheets (grey boxes) and TODOs. Write each section in your own words from the boxes, then delete the box. Set `\notesfalse` to hide all boxes and see the real length.
- `tables/`: built by `scripts/make_tables.py` from `final_results/full_metrics/`.
- `figures/`: built by `scripts/make_figures.py` and `scripts/make_gpt_style_figure.py`, `scripts/make_bigger_figure.py` (no plot titles, LNCS width). `pipeline.pdf` is the old diagram; redraw it.
- `scripts/label_agreement.py`: label-source agreement on ATLASv2 (writes `final_results/label_agreement.json`).
- `scripts/check_wording.py main.tex`: lists words and phrases reviewers often read as LLM style in your own text.

Build: `tectonic main.tex`
