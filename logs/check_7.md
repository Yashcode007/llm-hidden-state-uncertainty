# CHECK 7 — Leakage and Correctness Audit (`q15`, seed 42)

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | TF-IDF, StandardScaler, LogisticRegression fit on `train` only | **PASS** | [src/text_baseline.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/text_baseline.py#L82-L107); [src/probes.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/probes.py#L45-L61) (`train_idx` only) |
| 2 | `C` and `ℓ*` chosen on `dev` only | **PASS** | [src/text_baseline.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/text_baseline.py#L103-L114); [src/probes.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/probes.py#L57-L67,L167-L169) |
| 3 | Train/dev/test `qid` sets disjoint & match split file | **PASS** | `train=8,406`, `dev=2,792`, `test=2,844`; 0 overlap, exact match to `splits/split_assignments.csv` |
| 4 | Shuffled probe test AUROC in `[0.45, 0.55]` at all 29 layers | **PASS** | `min=0.4589`, `max=0.5141` across layers `0..28` |
| 5 | Random-init probe uses `q15` labels; compare with text baseline | **PASS** | Joined on `qid` in [src/probes.py](file:///c:/Users/shash/OneDrive/Desktop/experimentations_nlp/src/probes.py#L102-L105,L308-L320); `randinit` best layer `5` test AUROC=`0.6960` vs text baseline `0.7057` |
| 6 | Real probe at `ℓ*` test AUROC in `[0.65, 0.90]` | **PASS** | `ℓ*=28`, `best_C=0.0001`, `dev_auroc=0.7863`, `test_auroc=0.7957` |
| 7 | Mean `conf_probe` on test within `±0.05` of test accuracy | **PASS** | `mean(conf_probe)=0.5924` vs `test_acc=0.5861` (`diff=+0.0063`) |
| 8 | `scores_s42.csv` has 0 NaNs in P0 columns & `5,636` rows | **PASS** | `rows=5,636` (`2,792 dev + 2,844 test`), 0 NaNs in P0 columns |
| 9 | Recompute test AUROC directly with `sklearn` vs `probe_layers_s42.csv` | **PASS** | `probe=0.795706 == 0.795706`; `token=0.778339` |
