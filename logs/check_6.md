# CHECK 6 — Metrics Library and Temperature Scaling (`q15`, seed 42)

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | `pytest -q tests/test_metrics.py` | **PASS** | `6 passed in 5.49s` |
| 2 | Fit `T` on `split_s42 == "dev"` only | **PASS** | [src/calibrate.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/calibrate.py#L49-L57): `dev_mask = merged[split_col] == "dev"` (`n_dev = 2,792`) |
| 3 | `T` in `[0.3, 5.0]` and dev NLL after <= before | **WARN (accepted)** | `T = 5.6132` (logged as D9: genuine interior optimum due to `q15` overconfidence; dev NLL `2.6937 -> 1.0081`, dev ECE `0.3203 -> 0.0631`; test ECE `0.3243 -> 0.0821`, test Brier `0.3216 -> 0.1915`; sweep in `results/q15/temperature_sweep_s42.csv`) |
| 4 | `argmax(logits / T) == argmax(logits)` for 100% of rows | **PASS** | `True` across all `14,042` MMLU rows (`mmlu_accuracy = 0.5864` unchanged) |
| 5 | Independent 10-line ECE vs `compute_ece` on test split | **PASS** | `ece_lib = 0.324293475936`, `ece_ind = 0.324293475936`, `diff = 0.00e+00` (< `1e-9`) |
