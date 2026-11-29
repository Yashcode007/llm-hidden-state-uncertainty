# CHECK 5 — Verbal Confidence (`q15`)

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | `verbal_mmlu.csv` rows & 0-missing join to `forward_mmlu.csv` | **PASS** | `14,042` unique `qids` (`arc_rows=1,165`), 0 missing on `qid` join |
| 2 | Parse rate `>= 0.80` & values in `[0, 1]` | **PASS** | `parse_rate_mmlu=1.0000` (`14042/14042`), `parse_rate_arc=1.0000` (`1165/1165`), values in `[0.4, 1.0]` (`mean_correct=0.9298`, `mean_wrong=0.9260`) |
| 3 | Assistant turn in templated prompt matches `pred_letter` | **PASS** | Verified on 3 random `qids` (`mmlu-08943` `B`, `mmlu-07177` `C`, `mmlu-11942` `B`) |
| 4 | 15 random raw generations vs parsed values | **PASS** | All 15 matched (`95` -> `0.95`, `parsed=1`; top-3 MMLU shares: `0.95` 83.06%, `0.85` 11.88%, `0.75` 4.58%) |
| 5 | `P(True)` (P1) | **DEFERRED TO PHASE 10** | Scheduled in Phase 10 (P1) after Phase 9 passes |
