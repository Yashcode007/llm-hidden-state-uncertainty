# Antigravity prompt sequence — CS 388 Topic 4B

Paste these **in order**, one at a time. Wait for each report before sending the next. `README.md` (the build
spec) must already be in the project root.

Flow: `KICKOFF → (PHASE n → CHECK n → your eyeball check → GO)` × 11 → `FINAL VALIDATION` → `PACKAGE`.

If the agent loses track at any point, send **RECOVERY**. If a check fails, send **FIX** with the failing item.

What to send back to the planner (Cursor chat) after Phase 9: `RESULTS_DIGEST.md`, `PROGRESS.md`,
`DECISIONS.md`, `tables/*.csv`, and the PNGs in `figures/`.

---

## KICKOFF (send first)

```text
You are the execution engineer for a research project. The complete specification is in README.md in this folder. You have no other context about this project, and you must not assume any.

1. Read README.md completely, every section, before doing anything else.
2. Do NOT write code yet. Reply with:
   a) A 10-line summary in your own words: research question, the main track, the models (with tags), the datasets and splits, the confidence estimators, the controls, the metrics, and what "confidence" means (README Section 5.1).
   b) The list of phases 1–11 with their output files.
   c) The leakage rules: what train, dev and test are each used for.
   d) Any ambiguity or contradiction you find in README.md, as numbered questions. If none, say "none".
   e) Your hardware assumptions, and what you will check first.
3. Confirm that you will follow README Section 16 (guardrails). In particular: no invented numbers, nothing selected on test, no paper prose, stop after each phase and wait for "GO".

Then stop and wait.
```

**Your eyeball check:** the summary must mention all of these: Qwen2.5-1.5B-Instruct; the random-init control
with labels taken from q15; MMLU test only, 60/20/20 split by subject with seed 42; the reading position is the
last prompt token; the label is argmax over A–D matching gold; probe ℓ\* chosen on dev; the question-text
baseline; within-subject AUROC; the 4×4 transfer; MMLU→ARC. If anything is missing, ask it to re-read that
section.

---

## PHASE 1 — Environment and scaffold

```text
GO. Execute README Phase 1 (Section 10, "Phase 1") plus Sections 6, 10.0, 10.1 and 17.
- Create the virtual environment, install packages, and write requirements.txt and requirements.lock.txt.
- Write env_report.txt with every item from Section 6.3.
- Create the exact repository layout of Section 10.0, configs/config.yaml exactly as in Section 10.1, .gitignore, PROGRESS.md, DECISIONS.md and src/common.py (paths, config loader, seeding, logger, prompt builders for Sections 9.1–9.3; prompt builders only, no model code yet).
- git init and make the first commit.
- Download Qwen/Qwen2.5-1.5B-Instruct (and Qwen/Qwen2.5-0.5B-Instruct if disk allows). Load q15 on the GPU with the dtype rule from Section 6.3, and run one greedy generation for "What is 2+2? Answer with a number." Print the output and peak VRAM.
- Decide the dtype (bf16 or fp16) and log it in DECISIONS.md.
Report as Section 16 rule 6 requires, then stop.
```

## CHECK 1

```text
Run the Phase 1 checks and show a PASS/FAIL table for each item:
1. torch.cuda.is_available() is True; print the GPU name, VRAM and bf16 support.
2. Print transformers, torch, datasets and sklearn versions, and show that they match requirements.lock.txt.
3. configs/config.yaml matches README Section 10.1 exactly; show a diff against the README block.
4. The folder layout matches Section 10.0; print the tree.
5. .gitignore excludes data/, *.npy, .venv/ and *.zip.
6. Print the q15 test generation and peak VRAM.
7. Free disk space is at least 15 GB.
8. Print the prompt builder's output for one fake MMLU question (Section 9.1) and one fake verbal prompt (Section 9.2), fully templated, special tokens included. Confirm that the explicit system message is used and Qwen's default system text does NOT appear.
Do not proceed. Wait for GO.
```

**Your eyeball check:** in item 8 the text must contain `<|im_start|>system\nYou are a helpful assistant.`
and must not contain "You are Qwen, created by Alibaba Cloud". The user message must end with the instruction
line, followed by `<|im_start|>assistant\n`.

---

## PHASE 2 — Data and frozen splits

```text
GO. Execute README Phase 2 (src/data.py) following Sections 8.1–8.5 exactly.
- Use the subject→category map in Section 8.3 verbatim, as a Python dict in src/common.py.
- Build the seed-42/43/44 splits within each subject, as Section 8.4 describes.
- Write data/mmlu.jsonl, data/arc_challenge.jsonl and splits/split_assignments.csv.
- Make data.py idempotent: re-running it must reproduce split_assignments.csv byte-for-byte. Store its SHA-256 in PROGRESS.md.
- Print everything Phase 2 lists (counts, gold-letter distribution, ARC drops, 3 formatted prompts per dataset).
Commit after the checks pass. Report, then stop.
```

## CHECK 2

```text
Run `python -m src.validate --phase 2` (implement it if needed) and show a PASS/FAIL table:
1. MMLU rows = 14,042; unique qids = 14,042; subjects = 57.
2. Category counts: STEM 3018, humanities 4705, social_sciences 3077, other 3242 (print the actual values; FAIL if they differ, and do not change the map).
3. For each of seeds 42, 43 and 44: train/dev/test are disjoint, their union is all qids, and the sizes are exactly train 8406 / dev 2792 / test 2844. Every subject has at least 1 row in each split. The seed-42 and seed-43 assignments differ.
4. Per-category x split counts for seed 42 must equal: STEM 1807/600/611, humanities 2817/936/952, social_sciences 1842/612/623, other 1940/644/658.
5. MMLU gold-letter distribution must equal A 3222, B 3462, C 3582, D 3776.
6. ARC counts per HF split before and after the 4-option filter; label mapping verified on 5 examples that originally used numeric labels (print them), or state that none exist.
7. ARC gold-letter distribution.
8. Re-run data.py and show the SHA-256 of split_assignments.csv before and after: they must be identical.
9. No question text in split_assignments.csv (columns are exactly qid, subject, category, split_s42, split_s43, split_s44).
10. Print 2 random fully templated prompts and check them by eye against README Section 9.1.
Wait for GO.
```

**Your eyeball check:** professional_law has 1,534 rows; the sizes are exactly 8,406 / 2,792 / 2,844.
The prompts must show `A. … B. … C. … D. …`, the readable subject name, and the instruction line.

---

## PHASE 3 — Forward pass for q15 (smoke test, then full run)

```text
GO. Execute README Phase 3 for model q15 (src/extract.py), following Section 9.1 exactly.
Step A (smoke test, then STOP):
- Run 200 questions from the seed-42 DEV split.
- Run the format-compliance gate from Section 9.1 (mean letter_mass >= 0.5 and top1_is_letter >= 0.90). Save results/q15/gate.json. If the gate fails, apply the fallback, re-run the gate, and log both in DECISIONS.md.
- Run correctness checks 1–5 from Phase 3 on these 200 questions.
- Report: letter token ids, gate numbers, accuracy on the 200, checks 1–5 results, seconds per question, and projected full runtime.
STOP after Step A and wait for my GO before the full run.
```

```text
GO for Step B. Run the full q15 forward pass on all 14,042 MMLU questions and on all ARC rows (train, validation and test), batch size 1, with memmap writing and --resume support (Phase 3). Then run `python -m src.validate --phase 3 --model q15` and report:
- Files written, with shapes and row counts
- Accuracy overall, per category and on ARC test
- letter_mass mean/min, top1_is_letter rate
- n_prompt_tokens max and p99
- Results of checks 1–5
- Runtime
Commit after the checks pass. Stop.
```

## CHECK 3

```text
Verify Phase 3 independently. Write a fresh small script (do not reuse extract.py internals) that:
1. Loads results/q15/forward_mmlu.csv, then recomputes prob_A..D = softmax(logit_A..D), pred_idx = argmax, correct = (pred_idx == answer_idx from data/mmlu.jsonl), and conf_token = max prob. Assert all of them match the CSV exactly (or to 1e-6).
2. Asserts that hidden_mmlu.npy has shape (14042, 29, 1536) and float16 dtype, has no NaN or Inf, and that its row order equals hidden_index_mmlu.csv, which equals forward_mmlu.csv qid order.
3. Picks 10 random qids, re-runs the model live on them, and compares: (a) letter logits (max abs diff), (b) the hidden state at layers 0, 14 and 28 (max abs diff and cosine similarity >= 0.999).
4. For those 10 qids, applies model.lm_head to the saved layer-28 vector (or to model.model.norm(vector), whichever convention DECISIONS.md records) and compares with the saved letter logits (relative error < 2%).
5. Prints accuracy against the README Section 15 range. Prints the predicted-letter vs gold-letter distribution.
6. Prints 5 random rows: question (truncated), gold, pred, the four probs, conf_token, correct.
Show a PASS/FAIL table. Wait for GO.
```

**Your eyeball check:** accuracy should be about 0.50–0.65; `top1_is_letter` above 0.9; cosine similarity of
at least 0.999. If accuracy is near 0.25, the letter tokens or the reading position are wrong, so stop
immediately.

---

## PHASE 4 — Random-init control (and the 0.5B model)

```text
GO. Execute README Phase 4.
- Model q15rand: build it from the config only (Section 7), after torch.manual_seed(1234), with NO pretrained weights. Prove that it is random: print the L2 norm of one weight matrix for q15 vs q15rand, and assert that they differ. Use the same prompt format decided in Phase 3 (see DECISIONS.md). Run on all MMLU and ARC rows and save to results/q15rand/ with the same file schema.
- Then, if time and disk allow (P1), model q05: run the full Phase 3 procedure (gate check on 200 dev questions, then the full run) into results/q05/.
Run `python -m src.validate --phase 3 --model q15rand` (and q05). Report accuracy, shapes and checks. Commit. Stop.
```

## CHECK 4

```text
Verify Phase 4 and show a PASS/FAIL table:
1. q15rand accuracy is in 0.22–0.28. Its letter_mass is tiny (print the mean); this is expected.
2. q15rand weights differ from q15: print the cosine similarity of the embedding matrices (should be about 0).
3. hidden_mmlu.npy for q15rand has shape (14042, 29, 1536), with no NaN or Inf. Row order is identical to q15's (same qid list).
4. Confirm in writing where the probe labels for q15rand will come from: results/q15/forward_mmlu.csv, joined on qid (README Section 7 and Phase 4).
5. If q05 was run: shape (14042, 25, 896), accuracy in 0.35–0.50, gate passed.
Wait for GO.
```

---

## PHASE 5 — Verbal confidence (and P(True))

```text
GO. Execute README Phase 5 for q15.
- Verbal: the two-turn prompt in Section 9.2, where the assistant turn holds the model's OWN predicted letter from results/q15/forward_mmlu.csv. Greedy, max_new_tokens=10, parsed as specified. Run on all MMLU rows and ARC test rows. First run 100 dev questions and report the parse rate and 10 raw outputs, then continue automatically if the parse rate is >= 80%; otherwise stop and report.
- P1: P(True) (Section 9.3) on the same rows, after verbal completes.
Report the parse rate, the top-10 verbal values with their shares, mean verbal confidence for correct vs wrong, 10 random raw outputs, and runtime. Commit. Stop.
```

## CHECK 5

```text
Verify Phase 5 and show a PASS/FAIL table:
1. verbal_mmlu.csv has 14,042 rows (or exactly the documented subset), unique qids, and joins to forward_mmlu.csv with 0 missing.
2. Parse rate >= 0.80 (print it). Values are within [0,1] after dividing by 100.
3. Re-render the templated verbal prompt for 3 qids and confirm that the assistant turn equals pred_letter from forward_mmlu.csv for those qids.
4. Print 15 random raw generations next to their parsed values, and check that the parser read them correctly.
5. P(True) (if run): True/False token ids are logged and conf_ptrue is in [0,1]. Print the mean for correct vs wrong.
Wait for GO.
```

**Your eyeball check:** a small model often says "95" or "100" almost every time. That is a finding (H6), not a
bug, as long as the parse is correct.

---

## PHASE 6 — Metrics library and temperature scaling

```text
GO. Execute README Phase 6: implement src/metrics.py exactly as in README Section 11, write tests/test_metrics.py with every unit test listed in Section 11, and run pytest -q. Then implement src/calibrate.py (Section 11.6): fit T on the seed-42 DEV rows only, using the 4 letter logits and gold indices. Save results/q15/calibration_s42.json and add conf_token_ts.
Report: pytest output, T, dev NLL before/after, dev ECE before/after, and a check that accuracy is unchanged. Commit. Stop.
```

## CHECK 6

```text
Verify Phase 6 and show a PASS/FAIL table:
1. pytest -q: all tests pass (show the output).
2. Show the exact code lines that select the rows used to fit T, and confirm they are split_s42 == "dev" only.
3. T is in [0.3, 5]; dev NLL after <= before.
4. Argmax of logits/T equals argmax of logits for 100% of rows.
5. Compute ECE for conf_token on the test split with your function AND with an independent 10-line re-implementation written now. They must match to 1e-9.
Wait for GO.
```

---

## PHASE 7 — Text baseline, subject prior and per-layer probes (real, shuffled, random-init)

```text
GO. Execute README Phase 7 for q15, seed 42.
- src/text_baseline.py: conf_text and conf_subjprior exactly as specified (vectorizer and scaler fit on TRAIN only; C chosen on DEV AUROC).
- src/probes.py: for every layer 0..28, variants real, shuffled and randinit (randinit uses results/q15rand/hidden_mmlu.npy with q15 labels). StandardScaler on train only, lbfgs logistic regression, class_weight=None, C grid from config, C and layer chosen on DEV AUROC. Load hidden states one layer at a time (memmap) to save RAM; parallelize over layers with joblib if slow.
- Write results/q15/probe_layers_s42.csv, probe_selection_s42.json and the central results/q15/scores_s42.csv (dev+test rows; columns exactly as in Phase 7).
- If q05 exists (P1): real + shuffled probes and its own scores_s42.csv.
Report: chosen layer ℓ* and C with dev AUROC; a table of dev and test AUROC per layer for each variant; text-baseline dev/test AUROC; runtime. Commit. Stop.
```

## CHECK 7 (leakage audit — the most important check)

```text
Run a leakage and correctness audit for Phase 7 and show a PASS/FAIL table:
1. Show the code lines that fit (a) the TF-IDF vectorizer, (b) the StandardScaler, (c) each LogisticRegression. Confirm they use only split_s42 == "train" rows.
2. Show the code lines that choose C and ℓ*. Confirm they use only "dev" rows, and that test AUROC is never used in a selection.
3. Assert that the train, dev and test qid sets used by the probe are disjoint and equal the split file's sets.
4. Shuffled probe: test AUROC at every layer is in [0.45, 0.55] (print min and max).
5. Random-init probe: labels are q15's 'correct' (show the join code). Print its best-layer test AUROC next to the text-baseline test AUROC.
6. Real probe at ℓ*: test AUROC is in [0.65, 0.90]. If it is > 0.95, FAIL and investigate leakage.
7. Mean conf_probe on test is within ±0.05 of test accuracy.
8. scores_s42.csv has no NaN in P0 columns (conf_token, conf_token_ts, conf_verbal, conf_text, conf_subjprior, conf_probe, conf_probe_shuf, conf_probe_rand), and its row count equals dev + test.
9. Recompute test AUROC for conf_probe and conf_token from scores_s42.csv with sklearn directly, and compare with the values in probe_layers_s42.csv.
Wait for GO.
```

**Your eyeball check:** ℓ\* is usually a middle-to-late layer (for example 12–24 of 28). If ℓ\* = 0 or the
curve is flat at 0.5, something is wrong. Write down the probe and token AUROC: that is your H1.

---

## PHASE 8 — Evaluation, selective prediction, within-subject, transfer

```text
GO. Execute README Phase 8 (8a–8e) for q15, seed 42, using src/evaluate.py and src/transfer.py, with metrics from src/metrics.py only.
- 8a metrics_main_s42.csv + deltas_s42.csv (paired bootstrap, 1000 resamples).
- 8b selective_s42.csv + coverage_curves_s42.csv (thresholds from DEV quantiles; also tau=0.5).
- 8c within_subject_s42.csv + within_subject_summary_s42.csv.
- 8d transfer_matrix_s42.csv (4x4, training size equalized to the smallest category's train count; ℓ and C chosen on the source DEV).
- 8e arc_results_s42.csv (MMLU-trained probe → ARC test; P1: ARC in-domain probe and size-matched MMLU probe).
Report the main table, deltas with CIs, the selective table, the within-subject summary, the 4x4 probe AUROC matrix, and the ARC table, all printed as markdown with file paths. Commit. Stop.
```

## CHECK 8

```text
Verify Phase 8 and show a PASS/FAIL table:
1. Every file listed in 8a–8e exists. Print row counts.
2. For every metric with a CI: lo <= value <= hi.
3. Accuracy is identical across all methods in metrics_main_s42.csv (the same rows and labels).
4. Selective: for coverage targets, test coverage is within ±0.03 of the target for continuous methods (token, token_ts, ptrue, text, probe). Tied methods (verbal, subjprior) report their actual coverage, marked "ties". Show the code that computes thresholds from DEV only. Accept-all accuracy equals test accuracy.
5. Within-subject: subjprior within-subject AUROC == 0.5 (exactly, or within 1e-9). Print n_subjects_used.
6. Transfer: 16 cells per method. n_train is identical across sources. Diagonal probe AUROC is printed next to the in-domain main-table AUROC (they will differ somewhat because of the smaller training set; explain the difference).
7. ARC: the probe trained on MMLU never saw ARC rows (show the code). T for ARC comes from MMLU dev.
8. Independently recompute, from scores_s42.csv, the test AUROC, ECE and Brier for conf_token and conf_probe using a fresh 15-line script, and compare with metrics_main_s42.csv.
9. List the hypotheses H1–H7 (README 3.3) with the exact numbers that bear on each. No interpretation beyond supported / not supported / mixed.
Wait for GO.
```

---

## PHASE 9 — Analysis, figures, tables, examples, digest

```text
GO. Execute README Phase 9 following Sections 13 and 14 exactly.
- src/analysis.py: confident-error catch rate, breakdowns, disagreement 2x2, letter bias, random examples (seed 0, group sizes reported), verbal distribution.
- src/plots.py: fig1–fig7 (fig8 P1, figA P2) with the exact colors, sizes and contents in Section 13; both PDF and PNG; plus a factual figures/<name>.txt for each.
- src/tables.py: tab1–tab6 (tab7 P1) as CSV and booktabs LaTeX.
- src/digest.py: RESULTS_DIGEST.md as specified in Section 14 item 7 (facts and numbers with file paths only; no prose paragraphs, no abstract).
Then show me every PNG (embed or list paths) and the full RESULTS_DIGEST.md. Commit. Stop.
```

## CHECK 9

```text
Verify Phase 9 and show a PASS/FAIL table:
1. Every figure in Section 13 marked P0 exists as both .pdf and .png, non-empty, with a .txt description. Every P0 table exists as .csv and .tex.
2. For each table, re-read the numbers from the source results CSV and assert they match the table (to 3 decimals). Print any mismatch.
3. fig1: ℓ* star position equals probe_selection_s42.json best_layer. Horizontal lines equal the metrics_main values.
4. fig2: the ECE in each panel title equals metrics_main_s42.csv.
5. fig4: the heatmap values equal transfer_matrix_s42.csv.
6. Colors follow README Section 13 for every method in every figure.
7. examples_s42.csv: groups were sampled with seed 0 (show the code), and group sizes appear in the digest.
8. RESULTS_DIGEST.md: every number cites a file path; H1–H7 each have a verdict and numbers; no narrative paragraphs.
9. The LaTeX tables compile: create a minimal tables/_test.tex that \input's all of them with booktabs, and compile it with pdflatex if available (otherwise skip and say so).
Wait for GO.
```

**Your eyeball check:** open every PNG yourself. Check that axes are labelled, legends do not hide data, text is
readable, and reliability diagrams show the diagonal. Then send `RESULTS_DIGEST.md`, `tables/*.csv` and the
PNGs to the planner chat for analysis before writing.

---

## PHASE 10 — Robustness and second model (P1; only after Phase 9 passes)

```text
GO. Execute README Phase 10:
1. For q15, split seeds 43 and 44: re-run calibrate, text_baseline, probes (real, shuffled, randinit) and evaluate 8a, reusing the saved forward passes and hidden states (no new GPU runs). Write results/q15/robustness.csv and tables/tab7_robustness.*
2. If q05 has not been fully processed: run Phases 5–8 for q05 (verbal, calibration, probes real + shuffled, metrics, selective, within-subject). Add q05 to fig1 and tab2, and update RESULTS_DIGEST.md.
3. P1 items not yet done: P(True), ARC in-domain probe, size-matched MMLU→ARC, fig8.
Report the new numbers with paths. Commit. Stop.
```

## CHECK 10

```text
Verify Phase 10: (1) the split files for seeds 43 and 44 were used (show code); (2) no forward pass was re-run (show logs); (3) robustness.csv mean and std recomputed by hand for 2 rows; (4) seed-to-seed std of probe AUROC is printed. Flag anything with std > 0.03; (5) q05 results follow the same leakage rules (repeat CHECK 7 items 1–4 for q05). PASS/FAIL table. Wait.
```

---

## FINAL VALIDATION (independent audit; send after Phase 9, and again after Phase 10 if run)

```text
Act as an independent reviewer who did not write this code. Audit the whole project against README.md. Do not modify results files. Write findings to VALIDATION_REPORT.md and show it to me.

A. Specification compliance
  1. Walk through README Section 2's compliance matrix row by row: does each artifact exist, and does it contain what the row requires? PASS/FAIL per row.
  2. Walk through README Section 12's experiment matrix: status of every E-ID (done / missing / partial), with file paths.
  3. Walk through the Section 13 figure and table list: present / missing.

B. Correctness and leakage
  4. Re-derive from raw files: q15 accuracy (forward_mmlu.csv vs data/mmlu.jsonl answers), test-split AUROC, ECE and Brier for conf_token, conf_token_ts and conf_probe, using a NEW script that does not import src/. Compare with metrics_main_s42.csv (tolerance 1e-6).
  5. Retrain the ℓ* probe from scratch in the new script (train rows, chosen C), predict test, and compare its AUROC with the reported value (tolerance 0.005).
  6. Grep the code for every use of the test split and list each one. Each must be evaluation only.
  7. Confirm that split_assignments.csv's SHA-256 equals the one recorded in PROGRESS.md at Phase 2.
  8. Confirm that q15rand weights were random (logs from Phase 4) and that its probe used q15 labels.
  9. Confirm the verbal prompt contained the model's own predicted letter (sample 5).

C. Statistical sanity
  10. Shuffled probe AUROC in [0.45, 0.55] at all layers; subject-prior within-subject AUROC = 0.5.
  11. Every CI contains its point estimate; paired deltas use the same bootstrap indices (show code).
  12. Print every value in README Section 15's table next to its range. Flag out-of-range values and say whether the cause was investigated.

D. Reproducibility
  13. Seeds come from config.yaml; requirements.lock.txt exists; every script has a *_meta.json with git hash and runtime.
  14. `python run_all.py --help` lists every phase. Describe the exact command sequence that regenerates all results from scratch.
  15. pytest -q passes.

E. Deliverable readiness
  16. List every hypothesis H1–H7 with its verdict and supporting numbers (copied from RESULTS_DIGEST.md, then re-checked against CSVs).
  17. List anything a grader could attack: missing controls, unfair comparisons, small n in groups, overclaims. Suggest the minimal fix for each.
  18. Confirm that no dataset files or .npy would enter the ZIP (dry-run package.py and list its contents).

End with a summary: number of PASS / FAIL / WARN, and a prioritized fix list. Do not fix anything until I say so.
```

---

## PACKAGE (Phase 11)

```text
GO. Execute README Phase 11: implement and run src/package.py to build submission_code.zip with exactly the include/exclude lists in Phase 11. Print the full file list and the total size. Assert that it contains no files under data/, no *.npy, no .venv, no video files, and nothing larger than 10 MB. Update PROGRESS.md and make a final commit tagged v1.0-submission. Stop.
```

---

## RECOVERY (use if the agent seems confused, forgot the design, or a new session starts)

```text
Stop what you are doing. Re-read README.md (fully), PROGRESS.md and DECISIONS.md. Then tell me:
1. Which phase we are in and which phases have passed their checks (from PROGRESS.md).
2. The files that exist in results/, figures/ and tables/ (list them).
3. Any decision in DECISIONS.md that deviates from README.md.
4. What you were about to do next, and whether it matches README.
Do not run anything until I reply GO.
```

## FIX (use when a CHECK item fails)

```text
CHECK item <N> failed: <paste the failing line>. Diagnose the root cause before changing anything:
1. State the hypothesis for the cause and the evidence (show the code lines and data).
2. Propose the minimal fix, and say whether it changes the README design. If it does, I must approve it first.
3. After I approve: apply the fix, re-run only the affected phase(s) and everything downstream of them, re-run that phase's CHECK, and log the change in DECISIONS.md.
Never adjust thresholds, ranges or tests to make a check pass.
```

---

## Common failure modes and what to tell the agent

| Symptom | Likely cause | Tell the agent |
|---|---|---|
| q15 accuracy about 0.25 | wrong letter token ids, reading the wrong position, or answer index off by one | "Print the templated prompt, the top-10 next tokens with probabilities, and the letter ids for 3 questions." |
| `letter_mass` low (< 0.5) | the model starts with "The answer is…" | "Apply the Section 9.1 fallback, re-run the gate, log it." |
| CUDA out of memory | very long professional_law prompts | "Confirm batch_size=1, use_cache=False, inference_mode; clear the cache between rows; log max tokens." |
| Inf in saved hidden states | fp16 overflow from large activations | "Switch hidden_save_dtype to float32 for this model and log it in DECISIONS.md." |
| Probe AUROC > 0.95 | leakage (test rows in train, or label-derived features) | "Run CHECK 7 items 1–3 and show the split masks." |
| Shuffled probe ≫ 0.5 | labels not shuffled, or dev labels leaking | "Show where the permutation is applied and to which arrays." |
| Verbal parse rate < 80% | the model writes words instead of a number | "Show 20 raw outputs; propose one prompt revision; log it." |
| Probes very slow | lbfgs on 1536 dims × 29 layers × 5 C × 3 variants | "Parallelize over layers with joblib; warm-start across C; do not subsample data." |
| Windows symlink or long-path errors | HF cache on Windows | "Set HF_HOME to a short path, set HF_HUB_DISABLE_SYMLINKS_WARNING=1." |
