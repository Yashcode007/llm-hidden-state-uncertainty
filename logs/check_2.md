# CHECK 2 — Data and Frozen Splits

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | MMLU rows = 14,042, unique qids = 14,042, subjects = 57 | **PASS** | `rows=14042`, `unique_qids=14042`, `subjects=57` (`professional_law=1534`) |
| 2 | MMLU category counts | **PASS** | `STEM: 3018`, `humanities: 4705`, `social_sciences: 3077`, `other: 3242` |
| 3 | Splits s42/s43/s44 disjoint, union=all, sizes, min_subj >= 1, s42 != s43 | **PASS** | All 3 seeds: `train=8406 / dev=2792 / test=2844`, `min_subj=20`, `s42!=s43=True` |
| 4 | Category × `split_s42` counts | **PASS** | STEM `1807/600/611`, humanities `2817/936/952`, social_sciences `1842/612/623`, other `1940/644/658` |
| 5 | MMLU gold-letter distribution | **PASS** | `A: 3222`, `B: 3462`, `C: 3582`, `D: 3776` |
| 6 | ARC 4-option filter & `1-4 → A-D` mapping | **PASS** | train `1119→1117` (dropped 2, numeric 23), val `299→295` (dropped 4, numeric 4), test `1172→1165` (dropped 7, numeric 21); total `2577` |
| 7 | ARC gold-letter distribution | **PASS** | `A: 564`, `B: 676`, `C: 677`, `D: 660` |
| 8 | Idempotent `split_assignments.csv` SHA-256 | **PASS** | Before & after: `c87c3de3b31b10f4386a90e2d89e1cfc906307dbd13570ab37e1c568ba8e1cca` |
| 9 | No question text in `split_assignments.csv` | **PASS** | Exact columns: `['qid', 'subject', 'category', 'split_s42', 'split_s43', 'split_s44']` |
| 10 | Templated prompt check (Section 9.1) | **PASS** | Checked `mmlu-11944` and `arc-test-Mercury_7182245`: explicit system prompt, `A.–D.`, readable subject, instruction line |
