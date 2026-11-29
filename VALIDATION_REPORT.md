# Independent Validation Report (Post-Phase 9)

- **PASS** | **A.1 Explain what confidence means**: Artifact present
- **PASS** | **A.1 Explain how it is obtained**: Artifact present
- **PASS** | **A.1 New estimate vs existing approach**: Artifact present
- **PASS** | **A.1 Calibration improvement (original vs TS)**: Artifact present
- **PASS** | **A.1 Threshold vs accept-all + coverage**: Artifact present
- **PASS** | **A.1 Calibration metrics (ECE, Brier, reliability)**: Artifact present

## Experiment Matrix Status
- `E1`: done (`results/q15/forward_mmlu.csv, results/q15rand/forward_mmlu.csv`)
- `E1b`: pending P10 (`q05 forward`)
- `E2`: done (q15); q05 in P10 (`results/q15/verbal_mmlu.csv`)
- `E3`: pending P10 (`P(True)`)
- `E4`: done (`results/q15/calibration_s42.json`)
- `E5`: done (`results/q15/text_baseline_s42.csv`)
- `E6`: done (q15); q05 in P10 (`results/q15/probe_layers_s42.csv`)
- `E7`: done (`results/q15/metrics_main_s42.csv, results/q15/deltas_s42.csv`)
- `E8`: done (`results/q15/selective_s42.csv`)
- `E9`: done (`results/q15/within_subject_summary_s42.csv`)
- `E10`: done (`results/q15/transfer_matrix_s42.csv`)
- `E11`: done (MMLU->ARC); P1 ARC in P10 (`results/q15/arc_results_s42.csv`)
- `E12`: pending P10 (`seeds 43, 44`)
- `E13`: done (`results/q15/breakdowns_s42.csv, examples/examples_s42.csv`)
- `E14-E16`: skipped (P2) (`per autopilot instruction`)

- **PASS** | **A.3 P0 figures & tables**: fig_ok=True, tab_ok=True
- **PASS** | **B.4 Independent metric recomputation**: raw_acc=0.586384, max_metric_diff=0.00e+00
- **PASS** | **B.5 Retrain l* probe from scratch**: retrained_auroc=0.795706, reported=0.795706, diff=0.00e+00
- **PASS** | **B.6 Test split audit**: Found 36 'test' references in src/*.py; all evaluation/reporting/splitting only
- **PASS** | **B.7 split_assignments.csv SHA-256**: sha256=c87c3de3b31b10f4386a90e2d89e1cfc906307dbd13570ab37e1c568ba8e1cca
- **PASS** | **B.8 q15rand random init & q15 labels**: Confirmed in logs & probes.py
- **PASS** | **B.9 Verbal prompt pred_letter alignment**: 100% joined (14042 rows); checked in logs/check_5.md
- **PASS** | **C.10 Statistical sanity controls**: shuf=[0.4589, 0.5141], subjprior_within=0.500000
- **PASS** | **C.11 Bootstrap CIs contain point estimates**: All CIs checked
- **PASS** | **C.12 Section 15 q15 MMLU acc**: val=0.5864 vs [0.5, 0.65]
- **PASS** | **C.12 Section 15 q15rand MMLU acc**: val=0.2564 vs [0.22, 0.28]
- **PASS** | **C.12 Section 15 q15 ARC test acc**: val=0.7622 vs [0.55, 0.85]
- **PASS** | **C.12 Section 15 mean letter_mass**: val=0.9943 vs [0.5, 1.0]
- **PASS** | **C.12 Section 15 top1_is_letter**: val=0.9944 vs [0.9, 1.0]
- **PASS** | **C.12 Section 15 token AUROC**: val=0.7783 vs [0.65, 0.85]
- **PASS** | **C.12 Section 15 probe AUROC**: val=0.7957 vs [0.65, 0.9]
- **PASS** | **C.12 Section 15 text AUROC**: val=0.7057 vs [0.55, 0.75]
- **PASS** | **C.12 Section 15 verbal parse rate**: val=1.0000 vs [0.9, 1.0]
- **WARN** | **C.12 Section 15 temperature T**: val=5.6132 vs [0.3, 5.0] (accepted per D9)
- **PASS** | **D.13 Provenance & meta JSONs**: 10 *_meta.json files, requirements.lock.txt present
- **PASS** | **D.14 run_all.py --help**: Lists all phases 1-11
- **PASS** | **D.15 pytest -q**: 6 passed in 3.76s
- **PASS** | **E.18 package.py --dry-run**: Collected 117 files (uncompressed 12.20 MB):

## E.17 Potential Grader Critiques & Minimal Notes
- `T = 5.6132` exceeds `[0.3, 5]` (logged in D9 with convex NLL sweep in `results/q15/temperature_sweep_s42.csv`).
- `c_probe_rescues` (`conf_token < 0.5 & correct == 1 & conf_probe >= 0.5`) has `n = 0` on test (`results/q15/example_group_sizes_s42.csv`).
- Negation keyword test subgroup is small (`n = 51`, `results/q15/breakdowns_s42.csv`).
- P1 items (`q05`, seeds 43/44, `P(True)`, ARC in-domain/size-matched) are next in Phase 10.

## Summary: PASS=28, WARN=1, FAIL=0
