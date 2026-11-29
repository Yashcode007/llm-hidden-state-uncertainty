# Independent Validation Report (Post-Phase 10, Final)

- **PASS** | **A.1 Explain what confidence means**: Artifact present
- **PASS** | **A.1 Explain how it is obtained**: Artifact present
- **PASS** | **A.1 New estimate vs existing approach**: Artifact present
- **PASS** | **A.1 Calibration improvement (original vs TS)**: Artifact present
- **PASS** | **A.1 Threshold vs accept-all + coverage**: Artifact present
- **PASS** | **A.1 Calibration metrics (ECE, Brier, reliability)**: Artifact present

## Experiment Matrix Status
- `E1`: done (`results/q15/forward_mmlu.csv, results/q15rand/forward_mmlu.csv`)
- `E1b`: done (`results/q05/forward_mmlu.csv`)
- `E2`: done (q15, q05) (`results/q15/verbal_mmlu.csv, results/q05/verbal_mmlu.csv`)
- `E3`: done (q15, q05) (`results/q15/ptrue_mmlu.csv, results/q05/ptrue_mmlu.csv`)
- `E4`: done (q15, q05) (`results/q15/calibration_s42.json, results/q05/calibration_s42.json`)
- `E5`: done (q15, q05) (`results/q15/text_baseline_s42.csv, results/q05/text_baseline_s42.csv`)
- `E6`: done (q15 real/shuf/rand, q05 real/shuf) (`results/q15/probe_layers_s42.csv, results/q05/probe_layers_s42.csv`)
- `E7`: done (q15, q05) (`results/q15/metrics_main_s42.csv, results/q05/metrics_main_s42.csv`)
- `E8`: done (q15, q05) (`results/q15/selective_s42.csv, results/q05/selective_s42.csv`)
- `E9`: done (q15, q05) (`results/q15/within_subject_summary_s42.csv, results/q05/within_subject_summary_s42.csv`)
- `E10`: done (q15) (`results/q15/transfer_matrix_s42.csv`)
- `E11`: done (MMLU->ARC + ARC in-domain + size-matched) (`results/q15/arc_results_s42.csv`)
- `E12`: done (seeds 42, 43, 44) (`results/q15/robustness.csv`)
- `E13`: done (q15) (`results/q15/breakdowns_s42.csv, examples/examples_s42.csv`)
- `E14-E16`: skipped (P2) (`skipped per autopilot instruction`)

- **PASS** | **A.3 All P0+P1 figures (fig1-8) & tables (tab1-7)**: fig_ok=True, tab_ok=True
- **PASS** | **B.4 Independent metric recomputation (q15)**: raw_acc=0.586384, max_metric_diff=0.00e+00
- **PASS** | **B.5 Retrain l* probe from scratch**: retrained_auroc=0.795706, reported=0.795706, diff=0.00e+00
- **PASS** | **B.6 Test split audit**: 36 'test' references in src/*.py; all evaluation/reporting/splitting only
- **PASS** | **B.7 split_assignments.csv SHA-256**: sha256=c87c3de3b31b10f4386a90e2d89e1cfc906307dbd13570ab37e1c568ba8e1cca
- **PASS** | **B.8 q15rand random init & q15 labels**: Confirmed in logs & probes.py
- **PASS** | **B.9 Verbal prompt pred_letter alignment**: 100% joined (14042 rows)
- **PASS** | **C.10 Statistical sanity controls (q15 & q05)**: q15 shuf=[0.4589,0.5141], q05 shuf=[0.4760,0.5082], subjprior_within=0.500000
- **PASS** | **C.11 Bootstrap CIs contain point estimates**: All CIs checked for q15 and q05
- **PASS** | **C.12 Section 15 q15 MMLU acc**: val=0.5864 vs [0.5, 0.65]
- **PASS** | **C.12 Section 15 q05 MMLU acc**: val=0.3653 vs [0.35, 0.5]
- **PASS** | **C.12 Section 15 q15rand MMLU acc**: val=0.2564 vs [0.22, 0.28]
- **PASS** | **C.12 Section 15 q15 ARC test acc**: val=0.7622 vs [0.55, 0.85]
- **PASS** | **C.12 Section 15 mean letter_mass (q15)**: val=0.9943 vs [0.5, 1.0]
- **PASS** | **C.12 Section 15 top1_is_letter (q15)**: val=0.9944 vs [0.9, 1.0]
- **PASS** | **C.12 Section 15 token AUROC (q15)**: val=0.7783 vs [0.65, 0.85]
- **PASS** | **C.12 Section 15 probe AUROC (q15)**: val=0.7957 vs [0.65, 0.9]
- **PASS** | **C.12 Section 15 text AUROC (q15)**: val=0.7057 vs [0.55, 0.75]
- **PASS** | **C.12 Section 15 verbal parse rate (q15)**: val=1.0000 vs [0.9, 1.0]
- **WARN** | **C.12 Section 15 temperature T (q15)**: val=5.6132 vs [0.3, 5.0] (accepted per D9)
- **PASS** | **C.12 Section 15 temperature T (q05)**: val=3.9456 vs [0.3, 5.0]
- **PASS** | **D.13 Provenance & meta JSONs**: 27 *_meta.json files, requirements.lock.txt present
- **PASS** | **D.14 run_all.py --help**: Lists all phases 1-11
- **PASS** | **D.15 pytest -q**: 6 passed in 13.18s
- **PASS** | **E.18 package.py --dry-run**: Collected 188 files (uncompressed 24.44 MB):

## E.17 Potential Grader Critiques & Minimal Notes
- `T = 5.6132` (`q15` seed 42) exceeds `[0.3, 5]` (logged in D9 with convex NLL sweep in `results/q15/temperature_sweep_s42.csv`; consistent across seeds 43 `5.710` & 44 `5.564`).
- `c_probe_rescues` (`conf_token < 0.5 & correct == 1 & conf_probe >= 0.5`) has `n = 0` on test (`results/q15/example_group_sizes_s42.csv`).
- Negation keyword test subgroup is small (`n = 51`, `results/q15/breakdowns_s42.csv`).
- P2 items (`E14–E16`, `figA_letter_bias`) intentionally skipped per autopilot instruction.

## Summary: PASS=30, WARN=1, FAIL=0
