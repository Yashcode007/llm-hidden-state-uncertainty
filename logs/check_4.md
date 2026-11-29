# CHECK 4 — Random-Init Control (`q15rand`)

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | `q15rand` accuracy in `0.22–0.28` & mean `letter_mass` | **PASS** | MMLU `acc=0.2564`, `mean_letter_mass=3.1745e-05` (ARC `acc=0.2608`) |
| 2 | `q15rand` weights differ from `q15` | **PASS** | `embed_tokens` L2 norms `383.54` (`q15`) vs `292.52` (`q15rand`, float32 init); cosine similarity `-4.878e-05` (~0) |
| 3 | `hidden_mmlu.npy` shape, no NaN/Inf, `qid` order == `q15` | **PASS** | Shape `(14042, 29, 1536)`, `no_nan=True`, `order_identical_to_q15=True` |
| 4 | Probe labels source confirmed | **PASS** | `src/probes.py` joins `results/q15rand/hidden_index_mmlu.csv` with `results/q15/forward_mmlu.csv` on `qid` (`results/q15/forward_mmlu.csv` `correct` column) |
| 5 | `q05` (P1) | **DEFERRED TO PHASE 10** | Scheduled in Phase 10 (P1) after Phase 9 passes |
