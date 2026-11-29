# Progress Log

| Phase | Status | Key numbers | Output files | Date |
|---|---|---|---|---|
| 1 — Environment & scaffold | pass | CUDA True, RTX 4050 6.0 GB, bf16, q15 test="4", peak 2.886 GB | `env_report.txt`, `configs/config.yaml`, `src/common.py`, `src/validate.py`, `run_all.py`, `requirements*.txt`, `DECISIONS.md` | 2026-11-29 |
| 2 — Data & frozen splits | pass | MMLU 14,042 (8406/2792/2844); ARC 2,577 (1117/295/1165); SHA-256 `c87c3de3b31b10f4386a90e2d89e1cfc906307dbd13570ab37e1c568ba8e1cca` | `splits/split_assignments.csv`, `data/mmlu.jsonl`, `data/arc_challenge.jsonl`, `src/data.py` | 2026-11-29 |
| 3 — Forward pass (`q15`) | pass | MMLU acc 0.5864, ARC test 0.7622, `letter_mass` 0.9943, `top1_is_letter` 0.9944, gate `primary` | `results/q15/forward_*.csv`, `hidden_*.npy`, `gate.json`, `logs/check_3.md` | 2026-11-29 |
| 4 — Forward pass (`q15rand`, `q05`) | pass (`q15rand`; `q05` in P10) | `q15rand` MMLU acc 0.2564, ARC 0.2608, embed cos `-4.88e-05` | `results/q15rand/forward_*.csv`, `hidden_*.npy`, `logs/check_4.md` | 2026-11-29 |
| 5 — Verbal & P(True) | pass (verbal; P(True) in P10) | MMLU parse 100.00% (mean corr 0.9298 / wrong 0.9260), ARC 100.00% | `results/q15/verbal_*.csv`, `logs/check_5.md` | 2026-11-29 |
| 6 — Metrics & temperature scaling | pass (T=5.613 WARN accepted, D9) | `pytest` 6/6, `T=5.6132`, dev NLL `2.6937->1.0081`, dev ECE `0.3203->0.0631`, test ECE `0.3243->0.0821` | `src/metrics.py`, `src/calibrate.py`, `tests/test_metrics.py`, `results/q15/calibration_s42.*`, `results/q15/temperature_sweep_s42.csv` | 2026-11-29 |
| 7 — Baselines & probes | pass | Text AUROC 0.7057; Probe `ℓ*=28`, `C=1e-4`, dev 0.7863 / test 0.7957; shuf [0.4589, 0.5141]; rand 0.6960 | `results/q15/probe_layers_s42.csv`, `probe_selection_s42.json`, `scores_s42.csv`, `logs/check_7.md` | 2026-11-29 |
| 8 — Evaluation & transfer | pass | Probe AUROC 0.7957 (ECE 0.0384) > Token 0.7783 (Δ+0.0174 sig); within 0.7471; ARC 0.8236 | `results/q15/metrics_main_s42.csv`, `deltas_s42.csv`, `selective_s42.csv`, `within_subject_*.csv`, `transfer_matrix_s42.csv`, `arc_results_s42.csv` | 2026-11-29 |
| 9 — Analysis, figures, tables, digest | pass | Confident-error catch 51.0% (402/788); `fig1`–`fig8` & `tab1`–`tab6` generated; `RESULTS_DIGEST.md` written | `examples/examples_s42.csv`, `figures/fig1–8.*`, `tables/tab1–6.*`, `RESULTS_DIGEST.md`, `logs/check_9.md` | 2026-11-29 |
| 10 — Robustness & `q05` (P1) | pass | `q15` 3-seed probe AUROC `0.7913 ± 0.0080`; `q15` P(True) `0.663`; ARC in-domain `0.8087`, size-matched `0.8138`; `q05` probe `0.6645` > token `0.6285` | `results/q15/robustness.csv`, `results/q15/ptrue_*.csv`, `results/q05/*`, `tables/tab7_robustness.*`, `logs/check_10.md` | 2026-11-29 |
| 11 — Final validation & packaging | pass | `FINAL VALIDATION` 30 PASS / 1 WARN / 0 FAIL; `submission_code.zip` built & tagged `v1.0-submission` | `VALIDATION_REPORT.md`, `submission_code.zip`, `logs/check_11.md` | 2026-11-29 |
