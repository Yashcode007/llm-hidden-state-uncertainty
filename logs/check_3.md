# CHECK 3 — Forward Pass for `q15`

| # | Check | Status | Evidence / Values |
|---|---|---|---|
| 1 | Independent recomputation of `prob_A..D`, `pred_idx`, `correct`, `conf_token` | **PASS** | `max_prob_diff=0.00e+00`, `max_conf_diff=0.00e+00`, exact `pred_idx` & `correct` match |
| 2 | `hidden_mmlu.npy` shape, dtype, no NaN/Inf, `qid` order | **PASS** | Shape `(14042, 29, 1536)`, `float16`, no NaN/Inf, exact `qid` order match (`hidden_index_mmlu.csv` == `forward_mmlu.csv`) |
| 3 | Live re-run on 10 random `qids` (logits + layers 0, 14, 28) | **PASS** | `max_dlogit=0.000000`, `max_hs_diff={0: 0.0, 14: 0.0, 28: 0.0}`, `min_cos={0: 0.99999994, 14: 0.99999988, 28: 0.99999994}` |
| 4 | `lm_head(hidden[28])` vs saved letter logits | **PASS** | `max_lm_rel_err=0.000000` (< 0.02; `direct_lm_head` convention) |
| 5 | Accuracy in Section 15 range & letter distributions | **PASS** | MMLU acc `0.5864` (range `0.50-0.65`; STEM `0.5192`, hum `0.5269`, other `0.6379`, socsci `0.6890`), ARC test `0.7622`, `letter_mass` mean `0.9943`, `top1_is_letter` `0.9944`, `n_prompt_tokens` max `1044` / p99 `514.0` |
| 6 | 5 random rows printed & verified | **PASS** | Sampled `mmlu-11936`, `mmlu-11419`, `mmlu-08939`, `mmlu-07173`, `mmlu-03786`; pred counts `{'A': 3672, 'B': 4369, 'C': 2912, 'D': 3089}` |
