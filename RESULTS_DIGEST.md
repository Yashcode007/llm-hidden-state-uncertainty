# Results Digest (Facts and Numbers Only)

## 1. Setup Actually Run
- Models: `q15` (`Qwen/Qwen2.5-1.5B-Instruct`, 28 layers, D=1536), `q15rand` (random-init seed 1234), `q05` (`Qwen/Qwen2.5-0.5B-Instruct`, 24 layers, D=896)
- Prompt format: `primary` (dev-200 gate: letter_mass=0.9912, top1_is_letter=0.9900, `results/q15/gate.json`)
- Probe selection (`q15` seed 42): best_layer `ℓ*=28`, best_C=`0.0001`, dev_auroc=`0.7863` (`results/q15/probe_selection_s42.json`)
- Temperature scaling (`q15` seed 42): `T=5.6132`, dev NLL `2.6937 -> 1.0081`, dev ECE `0.3203 -> 0.0631` (`results/q15/calibration_s42.json`)
- Verbal test parse rate (`q15`): `1.0000` (`2844/2844`, `results/q15/verbal_corr_s42.json`)

## 2. Hypotheses H1–H7
- **H1 (in-domain)**: **supported** — Probe AUROC=0.796 [0.780, 0.812] vs Token AUROC=0.778 [0.762, 0.795] (results/q15/metrics_main_s42.csv).
- **H2 (beyond surface)**: **supported** — Probe AUROC=0.796 vs Text AUROC=0.706; delta=0.090 [0.073, 0.107], sig=True (results/q15/metrics_main_s42.csv, results/q15/deltas_s42.csv).
- **H3 (within-subject)**: **supported** — Within-subject weighted AUROC: Probe=0.747 (pooled=0.796, drop=0.049) vs Token=0.730 across 57 subjects (results/q15/within_subject_summary_s42.csv).
- **H4 (shift)**: **mixed** — In-domain Probe AUROC=0.796, ECE=0.038; STEM->humanities AUROC=0.771, ECE=0.090; humanities->STEM AUROC=0.703, ECE=0.101; MMLU->ARC AUROC=0.824, ECE=0.049 (results/q15/transfer_matrix_s42.csv, results/q15/arc_results_s42.csv).
- **H5 (controls)**: **supported** — Shuffled test AUROC range=[0.459, 0.514]; Rand-init Probe AUROC=0.696 vs Text AUROC=0.706 (results/q15/probe_layers_s42.csv, results/q15/metrics_main_s42.csv).
- **H6 (verbal)**: **supported** — Verbal test AUROC=0.517, ECE=0.342, Pearson r=0.038; top-10 values >=0.80 share=0.950 (results/q15/metrics_main_s42.csv, results/q15/verbal_dist_s42.csv, results/q15/verbal_corr_s42.json).
- **H7 (temperature)**: **supported** — T=5.613 (dev ECE 0.320->0.063); test ECE 0.324->0.082; accuracy unchanged=True (results/q15/calibration_s42.json, results/q15/metrics_main_s42.csv).

## 3. Key Tables (from `tables/*.csv`)
### `tab1_data_accuracy` (`tables/tab1_data_accuracy.csv`)
| Dataset / Category | n | n_train | n_dev | n_test | acc_q15 | acc_q05 | acc_q15rand |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MMLU STEM | 3018 | 1807 | 600 | 611 | 0.5190 | 0.3250 | 0.2640 |
| MMLU humanities | 4705 | 2817 | 936 | 952 | 0.5270 | 0.3240 | 0.2510 |
| MMLU social_sciences | 3077 | 1842 | 612 | 623 | 0.6890 | 0.4230 | 0.2440 |
| MMLU other | 3242 | 1940 | 644 | 658 | 0.6380 | 0.4070 | 0.2680 |
| MMLU (all) | 14042 | 8406 | 2792 | 2844 | 0.5860 | 0.3650 | 0.2560 |
| ARC-Challenge (test) | 1165 | 1117 | 295 | 1165 | 0.7620 | 0.4050 | 0.2750 |

### `tab2_main_results` (`tables/tab2_main_results.csv`)
| Model | Method | ECE | Brier | AUROC [95% CI] | AURC | Acc@cov80 |
| --- | --- | --- | --- | --- | --- | --- |
| q15 | Token prob | 0.3240 | 0.3220 | 0.778 [0.762, 0.795] | 0.2050 | 0.6590 |
| q15 | Token + TS | 0.0820 | 0.1920 | 0.783 [0.767, 0.800] | 0.2030 | 0.6540 |
| q15 | Verbal | 0.3420 | 0.3610 | 0.517 [0.503, 0.531] | 0.5500 | 0.5970 |
| q15 | P(True) | 0.3050 | 0.3350 | 0.670 [0.650, 0.690] | 0.2680 | 0.6110 |
| q15 | Subject prior | 0.0230 | 0.2150 | 0.697 [0.678, 0.716] | 0.2770 | 0.6260 |
| q15 | Text baseline | 0.0280 | 0.2120 | 0.706 [0.687, 0.726] | 0.2670 | 0.6510 |
| q15 | Probe (ℓ*) | 0.0380 | 0.1810 | 0.796 [0.780, 0.812] | 0.1930 | 0.6580 |
| q15 | Probe (shuffled) | 0.1860 | 0.2920 | 0.514 [0.493, 0.535] | 0.3760 | 0.5760 |
| q15 | Probe (rand-init) | 0.0380 | 0.2160 | 0.696 [0.675, 0.716] | 0.2820 | 0.6480 |
| q05 | Token prob | 0.2870 | 0.3110 | 0.628 [0.606, 0.649] | 0.5040 | 0.3890 |
| q05 | Token + TS | 0.0500 | 0.2150 | 0.632 [0.610, 0.653] | 0.5000 | 0.3850 |
| q05 | Verbal | 0.5250 | 0.5120 | 0.475 [0.456, 0.494] | 0.6780 | 0.3660 |
| q05 | P(True) | 0.1330 | 0.2510 | 0.601 [0.579, 0.622] | 0.5600 | 0.3910 |
| q05 | Subject prior | 0.0180 | 0.2260 | 0.586 [0.563, 0.608] | 0.5590 | 0.3870 |
| q05 | Text baseline | 0.0170 | 0.2240 | 0.597 [0.574, 0.618] | 0.5450 | 0.3870 |
| q05 | Probe (ℓ*) | 0.0290 | 0.2060 | 0.665 [0.643, 0.688] | 0.4780 | 0.3940 |
| q05 | Probe (shuffled) | 0.0410 | 0.2350 | 0.497 [0.474, 0.518] | 0.6430 | 0.3560 |

### `tab3_controls_deltas` (`tables/tab3_controls_deltas.csv`)
| Comparison | ΔAUROC [95% CI] | ΔECE [95% CI] | Significant (AUROC / ECE) |
| --- | --- | --- | --- |
| probe - token | 0.017 [0.008, 0.026] | -0.286 [-0.296, -0.258] | True / True |
| probe - token_ts | 0.013 [0.005, 0.021] | -0.044 [-0.051, -0.019] | True / True |
| probe - verbal | 0.279 [0.258, 0.300] | -0.304 [-0.316, -0.276] | True / True |
| probe - ptrue | 0.126 [0.105, 0.146] | -0.267 [-0.286, -0.236] | True / True |
| probe - text | 0.090 [0.073, 0.107] | 0.011 [-0.010, 0.027] | True / False |
| probe - probe_rand | 0.100 [0.083, 0.118] | 0.000 [-0.017, 0.023] | True / False |
| text - token | -0.073 [-0.093, -0.053] | -0.296 [-0.308, -0.268] | True / True |

### `tab5_transfer` (`tables/tab5_transfer.csv`)
| Regime | Token AUROC | Token ECE | Text AUROC | Text ECE | Probe AUROC | Probe ECE |
| --- | --- | --- | --- | --- | --- | --- |
| In-domain MMLU | 0.778 | 0.324 | 0.706 | 0.028 | 0.7960 | 0.0380 |
| STEM → humanities | 0.765 | 0.365 | 0.563 | 0.186 | 0.7710 | 0.0900 |
| humanities → STEM | 0.747 | 0.368 | 0.591 | 0.183 | 0.7030 | 0.1010 |
| MMLU → ARC test | 0.804 | 0.208 | 0.545 | 0.148 | 0.8240 | 0.0490 |
| ARC in-domain | 0.804 | 0.208 | -- | -- | 0.8090 | 0.0480 |
| MMLU (size-matched) → ARC | -- | -- | -- | -- | 0.8140 | 0.1070 |

### `tab6_within_subject` (`tables/tab6_within_subject.csv`)
| Method | Pooled AUROC | Within AUROC (weighted) | Drop | Subjects |
| --- | --- | --- | --- | --- |
| Token prob | 0.7780 | 0.7300 | 0.0480 | 57 |
| Token + TS | 0.7830 | 0.7370 | 0.0460 | 57 |
| Verbal | 0.5170 | 0.5130 | 0.0030 | 57 |
| P(True) | 0.6700 | 0.6570 | 0.0130 | 57 |
| Subject prior | 0.6970 | 0.5000 | 0.1970 | 57 |
| Text baseline | 0.7060 | 0.5640 | 0.1420 | 57 |
| Probe (ℓ*) | 0.7960 | 0.7470 | 0.0490 | 57 |
| Probe (shuffled) | 0.5140 | 0.5190 | -0.0050 | 57 |
| Probe (rand-init) | 0.6960 | 0.5780 | 0.1180 | 57 |

### `tab7_robustness` (`tables/tab7_robustness.csv`)
| Method | AUROC (mean +/- std) | ECE (mean +/- std) |
| --- | --- | --- |
| Token prob | 0.776 +/- 0.013 | 0.331 +/- 0.007 |
| Token + TS | 0.779 +/- 0.013 | 0.079 +/- 0.004 |
| Verbal | 0.516 +/- 0.010 | 0.350 +/- 0.007 |
| P(True) | 0.663 +/- 0.006 | 0.306 +/- 0.003 |
| Subject prior | 0.691 +/- 0.009 | 0.024 +/- 0.001 |
| Text baseline | 0.701 +/- 0.008 | 0.028 +/- 0.001 |
| Probe (ℓ*) | 0.791 +/- 0.008 | 0.034 +/- 0.008 |
| Probe (shuffled) | 0.493 +/- 0.030 | 0.158 +/- 0.067 |
| Probe (rand-init) | 0.683 +/- 0.013 | 0.034 +/- 0.006 |

## 4. Analysis Highlights
### Confident-error catch rate (`results/q15/confident_errors_s42.csv`)
| method | n_confident_errors | n_caught | catch_rate | n_flagged | n_flagged_wrong | flag_precision |
| --- | --- | --- | --- | --- | --- | --- |
| probe | 788 | 402 | 0.5102 | 1151 | 760 | 0.6603 |
| text | 788 | 312 | 0.3959 | 877 | 559 | 0.6374 |
| verbal | 788 | 0 | 0.0000 | 0 | 0 | -- |
| token_ts | 788 | 275 | 0.3490 | 983 | 662 | 0.6734 |
| ptrue | 788 | 646 | 0.8198 | 2012 | 1025 | 0.5094 |

### Disagreement 2x2 (`results/q15/disagreement_s42.csv`)
| token_level | probe_level | token_dev_median | probe_dev_median | n | share | n_correct | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high | high | 0.9981 | 0.5744 | 1296 | 0.4557 | 1082 | 0.8349 |
| high | low | 0.9981 | 0.5744 | 156 | 0.0549 | 64 | 0.4103 |
| low | high | 0.9981 | 0.5744 | 161 | 0.0566 | 96 | 0.5963 |
| low | low | 0.9981 | 0.5744 | 1231 | 0.4328 | 425 | 0.3452 |

### Example group sizes (`results/q15/example_group_sizes_s42.csv`)
| group | n_in_test | share_of_test | n_sampled |
| --- | --- | --- | --- |
| a_probe_catches_error | 402 | 0.1414 | 8 |
| b_both_fooled | 386 | 0.1357 | 8 |
| c_probe_rescues | 0 | 0.0000 | 0 |
| d_verbal_overconfident_wrong | 962 | 0.3383 | 8 |

## 5. Anomalies and Decisions
# Decisions Log

- **D1 — 2026-11-29 — ARC verbal imputation:** Unparsed ARC test verbal confidence values will be imputed using the MMLU dev-split median of parsed verbal confidences (leakage-free, since no ARC test data is used). The ARC parse rate will be reported separately. — user clarification
- **D2 — 2026-11-29 — `q05` scope in Phase 10 (P1):** For `q05`, run forward pass, verbal confidence, P(True) (if run), temperature scaling, text baseline, probes (real + shuffled only, no random-init), 8a main metrics, 8b selective prediction, and 8c within-subject analysis. Add `q05` to `fig1_layer_auroc`, `tab1_data_accuracy`, and `tab2_main_results`. Skip 8d category transfer, 8e ARC transfer, and Phase 9 example/breakdown analysis for `q05` (`q15`-only). — user clarification
- **D3 — 2026-11-29 — Size-matched MMLU→ARC subsampling (Phase 8e, P1):** Use uniform random subsampling of MMLU train rows to match ARC train size with `seeds.subsample=0`, and log the resulting MMLU category mix. — user clarification
- **D4 — 2026-11-29 — Parsed-only verbal appendix files:** Save parsed-only verbal metrics to `results/<tag>/verbal_parsed_only_s42.csv` (MMLU) and `results/<tag>/verbal_parsed_only_arc_s42.csv` (ARC), with the same metric columns as `metrics_main_s42.csv` plus `n_parsed` and `parse_rate`. — user clarification
- **D5 — 2026-11-29 — Environment and `HF_HOME`:** Create a fresh virtual environment at `.venv` inside the project workspace. Since only `C:` is present (`96.91 GB` free; no `D:` drive), set `HF_HOME=C:\hf_cache` and `HF_HUB_DISABLE_SYMLINKS_WARNING=1` before downloading models/datasets. — user clarification & drive check
- **D6 — 2026-11-29 — Compute dtype and `transformers` API:** `torch.cuda.is_bf16_supported()` is `True` on the RTX 4050 Laptop GPU (`6.0 GB` VRAM), so `dtype=auto` resolves to `torch.bfloat16` (`q15` peak VRAM `2.886 GB`). Installed `transformers==5.24.1` uses `dtype=` (rather than `torch_dtype=`) in `from_pretrained`. — `env_report.txt`
- **D7 — 2026-11-29 — Prompt format gate & hidden-state norm convention:** On 200 `dev` questions (`q15`), `primary` passed the Section 9.1 gate (`mean_letter_mass=0.9912`, `top1_is_letter=0.99`, `acc=0.55`, letter IDs `[32, 33, 34, 35]`). `hidden_states[28]` already includes the final RMSNorm (`direct_lm_head` max relative error `0.00362` vs `0.12054` if `model.model.norm` is re-applied). — `results/q15/gate.json`
- **D8 — 2026-11-29 — `acc_at_coverage` threshold direction (Section 11.8):** In `src/metrics.py`, `acc_at_coverage(conf, y, target_cov)` selects the highest confidence threshold (smallest coverage `>= target_cov`) along the descending confidence curve rather than the literally smallest threshold (which would always yield coverage `1.0`). — `src/metrics.py`
- **D9 — 2026-11-29 — `T = 5.613 accepted`:** Temperature `T = 5.6132` (`q15`, seed 42) is accepted as genuine despite exceeding the rough Section 15 expectation `[0.3, 5]`. `q15` is strongly overconfident on MMLU letters (dev mean conf `0.9118` vs dev acc `0.5917`; `58.3%` of dev answers have `conf_token > 0.99`), producing a smooth interior NLL optimum (`1.0123` at `T=5.0`, `1.0081` at `T=5.6132`, `1.0093` at `T=6.0`; dev NLL `2.6937 -> 1.0081`, dev ECE `0.3203 -> 0.0631`, accuracy unchanged). Saved sweep to `results/q15/temperature_sweep_s42.csv`. Same policy applies to later Section 15 sanity ranges: out-of-range with no bug found = WARN + log + continue (still stop on leakage signs). — `results/q15/calibration_s42.json`

## 6. Generated Figures and Tables
- `figures/fig1_layer_auroc.pdf`
- `figures/fig1_layer_auroc.png`
- `figures/fig1_layer_auroc.txt`
- `figures/fig2_reliability.pdf`
- `figures/fig2_reliability.png`
- `figures/fig2_reliability.txt`
- `figures/fig3_coverage.pdf`
- `figures/fig3_coverage.png`
- `figures/fig3_coverage.txt`
- `figures/fig4_transfer_heatmap.pdf`
- `figures/fig4_transfer_heatmap.png`
- `figures/fig4_transfer_heatmap.txt`
- `figures/fig5_within_subject.pdf`
- `figures/fig5_within_subject.png`
- `figures/fig5_within_subject.txt`
- `figures/fig6_arc_transfer.pdf`
- `figures/fig6_arc_transfer.png`
- `figures/fig6_arc_transfer.txt`
- `figures/fig7_conf_hist.pdf`
- `figures/fig7_conf_hist.png`
- `figures/fig7_conf_hist.txt`
- `figures/fig8_breakdowns.pdf`
- `figures/fig8_breakdowns.png`
- `figures/fig8_breakdowns.txt`
- `tables/tab1_data_accuracy.csv`
- `tables/tab1_data_accuracy.tex`
- `tables/tab2_main_results.csv`
- `tables/tab2_main_results.tex`
- `tables/tab3_controls_deltas.csv`
- `tables/tab3_controls_deltas.tex`
- `tables/tab4_selective.csv`
- `tables/tab4_selective.tex`
- `tables/tab5_transfer.csv`
- `tables/tab5_transfer.tex`
- `tables/tab6_within_subject.csv`
- `tables/tab6_within_subject.tex`
- `tables/tab7_robustness.csv`
- `tables/tab7_robustness.tex`
- `tables/tables_meta.json`
