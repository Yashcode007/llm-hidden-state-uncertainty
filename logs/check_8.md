# CHECK 8 — Evaluation, Selective Prediction, Within-Subject, Transfer (`q15`, seed 42)

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | All 8a–8e CSVs exist with expected row counts | **PASS** | `metrics_main_s42.csv` (8), `deltas_s42.csv` (12), `selective_s42.csv` (35), `coverage_curves_s42.csv` (17,047), `within_subject_s42.csv` (57), `within_subject_summary_s42.csv` (8), `transfer_matrix_s42.csv` (64), `arc_results_s42.csv` (5), `scores_arc_s42.csv` (1,165), `verbal_parsed_only_s42.csv` (1), `verbal_parsed_only_arc_s42.csv` (1) |
| 2 | All CIs satisfy `lo <= value <= hi` | **PASS** | Verified across `metrics_main`, `deltas`, and `arc_results` |
| 3 | Accuracy identical across all methods | **PASS** | `0.586146` across all 8 methods (`n = 2,844` test rows) |
| 4 | Selective coverage within `±0.03` for continuous methods; `ties` marked; dev-only thresholds | **PASS** | [src/evaluate.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/evaluate.py#L204-L206) (`np.quantile(dev_conf, 1-c)`); continuous methods within `±0.03`; `verbal` & `subjprior` marked `ties`; accept-all acc `0.586146 == test acc` |
| 5 | Within-subject `subjprior` AUROC `== 0.5` | **PASS** | `0.500000000` (weighted & macro) across `n_subjects_used = 57` |
| 6 | Transfer 16 cells/method, equal `n_train`, diagonal vs main table | **PASS** | `16` cells/method, `n_train = 1,807` for all sources; diagonal probe AUROCs (`STEM 0.7398`, `hum 0.7653`, `socsci 0.7898`, `other 0.8186`) differ from main table (`0.7957`) due to `n_train=1807` per category vs `8406` pooled |
| 7 | ARC transfer leakage-free | **PASS** | [src/transfer.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/transfer.py#L273-L370): MMLU probe trained only on `mmlu_train_idx`, `T` from MMLU `dev` (`calibration_arc_s42.csv`) |
| 8 | Fresh independent recomputation from `scores_s42.csv` | **PASS** | `token` & `probe` AUROC/ECE/Brier match `metrics_main_s42.csv` (`diff < 1e-12`) |
| 9 | H1–H7 numbers verified | **PASS** | H1 `0.7957 > 0.7783` (Δ+0.0174 sig); H2 `0.7957 > 0.7057` (Δ+0.0900 sig); H3 within `0.7471 > 0.7304 > 0.5`; H4 mixed (`hum->STEM 0.7033`, `STEM->hum 0.7710`, `MMLU->ARC 0.8236`, ECE `0.0494 > 0.0384`); H5 shuf `[0.4589, 0.5141]`, rand `0.6960 <= 0.7057`; H6 verbal AUROC `0.5166`, ECE `0.3424`; H7 TS ECE `0.3243 -> 0.0821`, acc unchanged |
