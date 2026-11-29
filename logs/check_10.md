# CHECK 10 — Robustness, `q05`, and P1 Items

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | Split files for seeds 43 and 44 used | **PASS** | `split_s43`, `split_s44` in `src/calibrate.py`, `src/text_baseline.py`, `src/probes.py` (`results/q15/metrics_main_s4{3,4}.csv`) |
| 2 | No forward pass re-run for seeds 43/44 | **PASS** | `extract_q15_*` logs timestamped `03:19–03:22`; seed 43/44 CPU runs at `11:17–11:59` |
| 3 | `robustness.csv` mean and std match hand recomputation | **PASS** | All rows verified to `< 1e-12` (`ddof=1`) |
| 4 | Seed-to-seed std of probe AUROC & flag `std > 0.03` | **PASS (Flagged `probe_shuf`)** | `probe` AUROC `[0.7957, 0.7960, 0.7821]`, `mean=0.7913`, `std=0.0080`. Only `probe_shuf` has `std > 0.03` (`auroc std=0.0303`, `ece std=0.0667`, expected random noise around `0.50`) |
| 5 | `q05` leakage audit (CHECK 7 items 1–4 + within-subject) | **PASS** | `q05` `ℓ*=20`, `C=0.001`, dev AUROC `0.6725`, test AUROC `0.6645`, shuffled `[0.4760, 0.5082]` across all 25 layers, `subjprior` within-subject `0.500000` |
