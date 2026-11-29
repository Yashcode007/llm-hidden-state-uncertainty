# CHECK 9 — Analysis, Figures, Tables, Examples, Digest

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | All P0 figures (`.pdf`, `.png`, `.txt`) & P0 tables (`.csv`, `.tex`) exist & non-empty | **PASS** | `fig1`–`fig7` (+ `fig8`) `.pdf/.png/.txt`; `tab1`–`tab6` `.csv/.tex` |
| 2 | Tables match source CSVs to 3 decimals | **PASS** | `tab2_main_results` & `tab6_within_subject` verified against `metrics_main_s42.csv` & `within_subject_summary_s42.csv` |
| 3 | `fig1` `ℓ*` star & horizontal lines | **PASS** | `ℓ*=28` from `probe_selection_s42.json`, lines from `metrics_main_s42.csv` |
| 4 | `fig2` ECE titles match `metrics_main_s42.csv` | **PASS** | `token 0.324`, `token_ts 0.082`, `verbal 0.342`, `probe 0.038` |
| 5 | `fig4` heatmap matches `transfer_matrix_s42.csv` | **PASS** | Exact lookup from `transfer_matrix_s42.csv` |
| 6 | Fixed Section 13 color palette | **PASS** | `#1f77b4`, `#6baed6`, `#ff7f0e`, `#9467bd`, `#7f7f7f`, `#bcbd22`, `#2ca02c`, `#8c564b`, black dashed |
| 7 | `examples_s42.csv` sampled with seed 0 & group sizes reported | **PASS** | `24` rows (`a=8/402`, `b=8/386`, `c=0/0`, `d=8/962`), sizes in `RESULTS_DIGEST.md` |
| 8 | `RESULTS_DIGEST.md` cites file paths, H1–H7 verdicts, no prose | **PASS** | All 7 hypotheses with numbers + file paths |
| 9 | LaTeX `booktabs` compilation | **SKIPPED** | `pdflatex` not installed on PATH |
