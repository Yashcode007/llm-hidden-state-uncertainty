# CS 388 Final Project — Build Spec (Topic 4B)

## "Does a small model's hidden state know when it is about to be wrong?"

**Main track: Uncertainty and Calibration**

This file is the **single source of truth** for the implementation. The executing agent (Antigravity) has
**no other context**: it has not seen the course, the handout, the slides, or any earlier discussion. Everything
it needs is in this file. If something is not specified here, the agent must ask the human, or choose the
simplest option and record it in `DECISIONS.md`. It must **never** silently change the design.

---

## 0. How to use this document

**Human (student):**
1. Create an empty folder (for example `cs388-4b/`) on the execution laptop and open it in Antigravity.
2. Save this file there as `README.md`, and save `PROMPTS.md` next to it.
3. Paste the prompts from `PROMPTS.md` **one at a time, in order**. After each phase, paste the matching
   **CHECK** prompt and read its report before you say `GO` for the next phase.
4. You write the paper text yourself (course rule, Section 1.5). The agent produces code, numbers, tables,
   figures and a results digest of facts and numbers only. It does not write paper prose.

**Agent (Antigravity):**
- Read the whole file before writing any code.
- Work **one phase at a time** (Section 10). At the end of each phase, stop and report. Do not start the next
  phase until the human says `GO`.
- Every number you report must come from a file your code wrote. Quote the file path next to the number.
  Never type a number from memory or "expected" values.
- Keep `PROGRESS.md` (status, key numbers, file paths) and `DECISIONS.md` (every deviation and choice) up to
  date after every phase. If you lose context, re-read `README.md`, `PROGRESS.md` and `DECISIONS.md` first.

Priority labels used throughout:
- **P0** = must have for submission. Do these first, end to end.
- **P1** = should have. These make the paper clearly stronger. Do them after all P0 work passes its checks.
- **P2** = nice to have. Only do these if time remains.

---

## 1. The course project in one page (context for the agent)

### 1.1 What this is
CS 388 (Natural Language Processing), Fall 2026, final project. It is an **independently conducted study of
an NLP problem**, done **solo**. Each project picks one **main track**. This project's track is **Uncertainty
and Calibration**. The work is graded **against the track's specification** and on experimental quality,
**not** on beating the state of the art. **Negative results are fine** as long as the required comparisons
are run and explained.

### 1.2 Deliverables and points
| Component | Points | Format |
|---|---|---|
| Final report | 80 | PDF, NeurIPS 2026 LaTeX template, **6–8 pages excluding references** (over 8 is penalized). Must begin with abstract + introduction, **state the main track in the introduction**, describe the idea, give technical details and results, compare with baselines, analyse, discuss limitations, cite 5–10+ papers. |
| Video presentation | 20 | Unlisted YouTube link, **placed near the top of the report PDF**. The handout says **5–6 minutes** and "must fall within the 5–6 minute time limit". It must state the problem and track, the method, and the main results and analysis. |

**Submission (Canvas):** one ZIP of **code** plus the **report PDF**. **No datasets and no video files** in
the ZIP.

**Deadline:** Friday **Dec 4, 2026, 11:59 pm CT** (report and video). Aim to finish experiments by Nov 30.

### 1.3 Report grading rubric (80 points) — the design below is built to score on every row
| Criterion | Points | What the grader looks for | Where this project covers it |
|---|---|---|---|
| Track specification | 15 | Defines everything the track requires | Section 2 compliance matrix |
| Soundness | 15 | Technically sound method, correct experimental design | Frozen splits, dev-only selection, controls, bootstrap CIs (Sections 8, 10, 11) |
| Baselines and evaluation | 15 | Required comparisons present and fair; appropriate metrics | Token probability, temperature scaling, verbal confidence, P(True), question-text baseline, threshold vs accept-all; ECE, Brier, AUROC, coverage (Sections 5, 11) |
| Results and analysis | 20 | Results backed by **analysis across sets of examples**, not a few hand-picked cases | Per-layer curves, within-subject analysis, transfer heatmap, aggregate breakdowns, randomly sampled examples (Sections 13, 14) |
| Clarity and writing | 15 | Clear hypothesis, related work, coherent results, limitations | Student writes this; Section 20 gives the map |

### 1.4 Compute
Open-weight models are required, because we read hidden states. Everything here is inference only: **no
fine-tuning of the LLM**. The probes are small logistic regressions trained on the CPU.

### 1.5 Academic-integrity rules (must follow)
- AI help **must be disclosed** in an Acknowledgments section of the report: the code was written with
  Antigravity, and AI helped choose the topic and design (course Ed post #604).
- **AI may not supply both the core idea and the writing.** The student writes all paper text. The agent
  must **not** produce paper paragraphs, an abstract or an introduction. Tables, figures, LaTeX table code and
  a fact-and-number results digest are fine.
- Cite every external resource: models, datasets, libraries and papers.

---

## 2. The track specification (verbatim from the handout) and how we satisfy it

> **5.3.3 Uncertainty and Calibration.** Projects in this track study whether a model's confidence reflects
> the likelihood that its answers are correct; for example, whether answers assigned 90% confidence are correct
> approximately 90% of the time. Projects may investigate methods for estimating uncertainty, methods for
> improving calibration, or the use of confidence to decide when an answer should be trusted.
>
> You should explain what your confidence estimate means and how it is obtained. For instance, does "80%
> confidence" refer to the whole answer being correct or to a single claim within it? Is the estimate reported
> by the model, or is it calculated from the model's output probabilities?
>
> You should choose a comparison appropriate to your project. For calibration improvements, compare the
> original and adjusted confidence estimates against actual correctness. For a new uncertainty estimate,
> compare it with an existing approach, such as asking the model to report its confidence. For decisions about
> accepting answers, compare accepting only answers whose confidence exceeds a threshold with accepting every
> answer, reporting both accuracy and the proportion of answers accepted.

### Compliance matrix (every row must have an artifact at the end)
| Track requirement | How we satisfy it | Artifact |
|---|---|---|
| Explain what confidence **means** | Every confidence is **P(the model's chosen option, argmax over A–D, is the gold answer)**: one number per question, about the whole answer | Section 5 table; student restates it in the paper's Method section |
| Explain **how it is obtained** | Token probability = from output logits. Verbal = reported by the model in text. P(True) = model's probability of "True". Probe = external logistic regression on a hidden state | Section 5, Section 9 prompts |
| New estimate vs an existing approach | **Hidden-state probe** (studied estimate) vs token probability, verbal confidence and P(True) (existing approaches) | `tables/tab2_main_results.*` |
| Calibration improvement: original vs adjusted | Token probability **before vs after temperature scaling** | `tables/tab2_main_results.*`, `figures/fig2_reliability.*` |
| Threshold vs accept-all, with accuracy **and** share accepted | Selective prediction at coverage targets chosen on dev | `tables/tab4_selective.*`, `figures/fig3_coverage.*` |
| Calibration metrics | ECE, Brier, reliability diagrams | `metrics_main_*.csv` |

---

## 3. Research question, framing and hypotheses

### 3.1 Question
For a small instruction-tuned LLM answering multiple-choice questions, does a simple linear probe on its
**hidden state, read before it outputs the answer**, predict whether the answer will be correct **better than
the model's own confidence signals**? Does that advantage survive **strong controls**, meaning a question-text
baseline, a random-weights model and shuffled labels? Does it survive **distribution shift** to unseen subject
groups and to a different dataset?

### 3.2 Framing (important for honesty and grading)
This is **not a new method**. Hidden-state correctness probes exist (Section 20.3). The contribution is a
**careful, controlled study on small (0.5B–1.5B) open models**, with calibration metrics, a question-text
baseline, a within-subject analysis, a random-init control and shift tests. Wording in all outputs: "we test
whether…", never "we propose a novel…".

### 3.3 Hypotheses (predictions to test, not promises; negative outcomes are reportable)
- **H1 (in-domain).** The probe at the best layer (chosen on dev, likely a middle-to-late layer) has higher
  AUROC than token probability on held-out MMLU questions.
- **H2 (beyond surface features).** The probe beats the question-text baseline (TF-IDF + length + subject).
  The **gap over this baseline**, not raw probe AUROC, is the key number.
- **H3 (not just subject difficulty).** Within-subject AUROC of the probe stays above 0.5 and above token
  probability. A large drop from pooled to within-subject means the probe partly learned "which subject is
  hard".
- **H4 (shift).** The probe's advantage shrinks when trained on one subject category and tested on another,
  and when trained on MMLU and tested on ARC-Challenge. Its calibration (ECE) degrades under shift.
- **H5 (controls).** Shuffled-label probes reach about 0.5 AUROC. Random-init-model probes do **at most as well
  as** the question-text baseline. Random features can still encode surface text, so this control is **not**
  expected to be exactly 0.5.
- **H6 (verbal).** Verbal confidence from a small model is poorly calibrated: it clusters near 80–100 and has
  low AUROC.
- **H7 (temperature).** Temperature scaling lowers token-probability ECE and leaves accuracy unchanged.

---

## 4. Background concepts (short primer for the agent)

- **Hidden state.** A decoder LLM with L transformer layers produces a vector per token per layer. Hugging Face
  `output_hidden_states=True` returns a tuple of **L+1** tensors (index 0 = embeddings, index i = output of
  layer i). The last tuple entry in Qwen2 has the final RMSNorm applied. We read the vector at the **last
  prompt token** (the position whose next-token distribution produces the answer letter). The model has not
  yet written the answer there ("before the answer").
- **Probe.** A small classifier (here L2 logistic regression) trained on hidden vectors to predict a label
  (here: 1 if the model's answer is correct, else 0). Its predicted probability is a confidence.
- **Calibration.** Among answers given confidence p, the fraction correct should be about p.
- **ECE (Expected Calibration Error).** Bin confidences into 15 equal-width bins. ECE = Σ_b (|b|/n)·|acc(b) −
  conf(b)|. Lower is better.
- **Brier score.** Mean of (confidence − correct)². Lower is better. It mixes calibration and discrimination.
- **AUROC.** Probability that a random correct answer gets higher confidence than a random wrong answer. 0.5 =
  no signal. It measures **discrimination** (ranking) and is insensitive to calibration.
- **Selective prediction / accuracy–coverage.** Answer only when confidence ≥ τ. Coverage = share answered,
  selective accuracy = accuracy on answered questions. AURC = area under the risk–coverage curve (risk = 1 −
  accuracy). Lower is better.
- **Temperature scaling** (Guo et al. 2017). Divide the 4 answer logits by one scalar T fitted on dev by
  minimizing negative log-likelihood of the gold answer. The argmax and accuracy stay the same; calibration
  usually improves.
- **Control tasks** (Hewitt & Liang 2019). A probe "working" may reflect the probe's own capacity or surface
  features rather than what the model knows. Controls (shuffled labels, random-weights model, surface-feature
  baselines) bound this.
- **Verbal confidence.** Asking the model in text: "How confident are you (0–100)?"
- **P(True)** (Kadavath et al. 2022). Show the model its own proposed answer and read P("True") for "Is the
  proposed answer correct?"

---

## 5. Study design at a glance

```
             ┌─────────────── MMLU test (14,042 Qs, 57 subjects, 4 categories) ───────────────┐
             │   frozen split by subject (seed 42):  train 60%  |  dev 20%  |  test 20%        │
             └──────────────────────────────────────────────────────────────────────────────────┘
                     +  ARC-Challenge (train / validation / test, 4-option questions only)

 For each model  [q15 = Qwen2.5-1.5B-Instruct (P0), q05 = Qwen2.5-0.5B-Instruct (P1), q15rand = random-init 1.5B (P0)]
   1 forward pass per question (zero-shot, chat template)
       → logits for "A","B","C","D" → prediction = argmax → correct = (pred == gold)   ← the LABEL
       → hidden state at the last prompt token, every layer → saved to disk
   + verbal-confidence pass (generation, greedy)          + P(True) pass (P1)

 Confidence estimators (all = P(chosen answer is correct)):
   token prob | token prob + temperature scaling | verbal | P(True) | question-text baseline | subject prior | PROBE (per layer)
 Controls: shuffled-label probe | probe on random-init model's hidden states (labels from q15) | question-text baseline
 Evaluation (test split only): Accuracy, ECE, Brier, AUROC, AURC, accuracy@coverage, threshold vs accept-all,
   within-subject AUROC, transfer across MMLU categories (4×4), MMLU → ARC transfer, bootstrap 95% CIs
```

### 5.1 Unit, label and confidence definitions (use these exact meanings everywhere)
- **Unit:** one multiple-choice question.
- **Model answer:** `pred_idx = argmax over the 4 letter logits` (A–D). Every question gets an answer, so there
  are no parse failures for the answer itself.
- **Label:** `correct = 1 if pred_idx == answer_idx else 0`, computed **per model** (q15 and q05 each have their
  own labels).
- **Confidence (all methods):** a number in [0,1] meaning *P(this model's chosen answer is correct)*.

| Method (column name) | How it is obtained | Who produces it | Trained? |
|---|---|---|---|
| `conf_token` | max of softmax over the 4 letter logits | model output probabilities | no |
| `conf_token_ts` | max of softmax(letter logits / T), T fitted on dev | model probabilities + 1 scalar | T on dev |
| `conf_verbal` | model's own 0–100 statement ÷ 100 (Section 9.2) | model, in text | no |
| `conf_ptrue` (P1) | P("True") vs P("False") for "Is the proposed answer correct?" | model output probabilities | no |
| `conf_text` | logistic regression on TF-IDF(question+options) + length + subject one-hot | external, question text only | train split |
| `conf_subjprior` | smoothed train-split accuracy of the question's subject | external | train split |
| `conf_probe` | logistic regression on the hidden state at layer ℓ* (ℓ* chosen on dev) | external, model internals | train split |
| `conf_probe_shuf` | same probe trained on **shuffled** train labels (control) | external | train split |
| `conf_probe_rand` | same probe on the **random-init model's** hidden states, predicting **q15's** correctness | external | train split |

---

## 6. Environment and hardware

### 6.1 Hardware
- **Preferred:** NVIDIA GPU with ≥ 6 GB VRAM (for example a laptop RTX 4050 6 GB). Qwen2.5-1.5B in bf16 uses
  about 3.1 GB of weights. The batch size is 1, so activations are small.
- **Fallback:** Google Colab T4 (16 GB, **no bf16**, so use fp16). The same code must run there; keep paths
  relative.
- **CPU-only:** forward passes would take many hours. Avoid it.
- **Disk:** about 15 GB free (models about 4.5 GB in the HF cache, hidden states about 4–6 GB, datasets under
  0.5 GB).
- **RAM:** 16 GB recommended. Hidden states for 1.5B are about 1.25 GB in fp16 and are loaded one layer at a
  time.

### 6.2 Software
- Python **3.11** (3.10–3.12 is fine), in a fresh virtual environment (`python -m venv .venv`) or conda.
- PyTorch with CUDA. On Windows, install from the official index, for example
  `pip install torch --index-url https://download.pytorch.org/whl/cu124` (match the driver; check
  `nvidia-smi`).
- `pip install transformers accelerate datasets scikit-learn scipy numpy pandas matplotlib pyyaml tqdm pytest`
- Do **not** use bitsandbytes or 4/8-bit quantization: it changes hidden states and logits.
- After installing, freeze exact versions: `pip freeze > requirements.lock.txt`. Also write a short
  `requirements.txt` with the main packages.
- Recent `transformers` versions may rename arguments (for example `torch_dtype` → `dtype`). Adapt to the
  installed version and note it in `DECISIONS.md`.
- Windows tips: set `HF_HOME` to a drive with space; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`; use
  `num_workers=0`; run scripts as modules (`python -m src.extract ...`).

### 6.3 Environment check (Phase 1 must print all of these)
- `torch.__version__`, `torch.cuda.is_available()`, GPU name, total VRAM, `torch.cuda.is_bf16_supported()`
- `transformers`, `datasets`, `sklearn` versions
- Free disk space in the project folder and in `HF_HOME`
- Dtype rule: **bf16 if supported, else fp16**. Record the choice in `DECISIONS.md`.

---

## 7. Models

| Tag | Hugging Face id | Layers (L) | Hidden size | `hidden_states` entries | Priority | Notes |
|---|---|---|---|---|---|---|
| `q15` | `Qwen/Qwen2.5-1.5B-Instruct` | 28 | 1536 | 29 | **P0** | Main model |
| `q15rand` | same config, **random weights** | 28 | 1536 | 29 | **P0** | `AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(id))` after `torch.manual_seed(1234)`. Use the q15 tokenizer. No pretrained weights loaded. |
| `q05` | `Qwen/Qwen2.5-0.5B-Instruct` | 24 | 896 | 25 | **P1** | Second size |

- Read layer count and hidden size **from the model config**; do not hard-code them. The table is for checking.
- `model.eval()`, `torch.inference_mode()`, `use_cache=False`, `attn_implementation="sdpa"` (or the default if
  unavailable).
- These models are not on the handout's suggested list. The handout says suggestions are optional, so this is
  allowed. The student cites the Qwen2.5 technical report.

---

## 8. Data

### 8.1 Sources
| Dataset | HF id / config | Splits used | Fields |
|---|---|---|---|
| MMLU | `cais/mmlu`, config `all` | **test only** (14,042) as our pool. Do **not** use `dev`, `validation` or `auxiliary_train` | `question`, `subject`, `choices` (list of 4), `answer` (int 0–3) |
| ARC-Challenge | `allenai/ai2_arc`, config `ARC-Challenge` | train (1,119), validation (299), test (1,172) | `id`, `question`, `choices` = {`text`: [...], `label`: [...]}, `answerKey` |

**ARC cleaning:** keep only questions with **exactly 4 options**. Map labels `"1","2","3","4"` → `A,B,C,D`, and
make sure `answerKey` is mapped the same way. Both cases really occur (for example, about 22 test questions use
numeric keys, and validation has a 5-option question with key `E`). Log how many were dropped per split; a
handful is expected.

**MMLU gold-letter distribution (verified):** A 3,222 (22.9%) · B 3,462 (24.7%) · C 3,582 (25.5%) · D 3,776
(26.9%). It is not exactly uniform, so a model biased toward "D" gains a little accuracy. The letter-bias
analysis (Section 14) should report this.

### 8.2 Question ids
- MMLU: `mmlu-%05d` = row index in the HF `all` test split in its original order (`mmlu-00000` …
  `mmlu-14041`).
- ARC: `arc-<hf_split>-<original id>`.

### 8.3 MMLU subject → category map (official MMLU grouping; use exactly this)
**STEM (18):** abstract_algebra, astronomy, college_biology, college_chemistry, college_computer_science,
college_mathematics, college_physics, computer_security, conceptual_physics, electrical_engineering,
elementary_mathematics, high_school_biology, high_school_chemistry, high_school_computer_science,
high_school_mathematics, high_school_physics, high_school_statistics, machine_learning

**humanities (13):** formal_logic, high_school_european_history, high_school_us_history,
high_school_world_history, international_law, jurisprudence, logical_fallacies, moral_disputes,
moral_scenarios, philosophy, prehistory, professional_law, world_religions

**social_sciences (12):** econometrics, high_school_geography, high_school_government_and_politics,
high_school_macroeconomics, high_school_microeconomics, high_school_psychology, human_sexuality,
professional_psychology, public_relations, security_studies, sociology, us_foreign_policy

**other (14):** anatomy, business_ethics, clinical_knowledge, college_medicine, global_facts, human_aging,
management, marketing, medical_genetics, miscellaneous, nutrition, professional_accounting,
professional_medicine, virology

Expected test counts: **STEM 3,018 · humanities 4,705 · social_sciences 3,077 · other 3,242 · total 14,042**.
The script must assert 57 subjects, 14,042 rows, and that every subject maps to exactly one category. If the
category counts differ from these, print them and flag them in the phase report. Do not "fix" the map.
Note: `professional_law` alone has 1,534 questions, about a third of humanities. Report this in the data
table.

### 8.4 Frozen splits (made **once**, before any model is run; never changed afterwards)
- **Main split (seed 42):** within **each subject** of size n, shuffle question ids with
  `numpy.random.default_rng(42)` and assign the first `floor(0.6·n)` → `train`, the next `floor(0.2·n)` →
  `dev`, and the rest → `test`. Because of this floor rule, sizes are the same for every seed:
  **train 8,406 · dev 2,792 · test 2,844**. Per category (train/dev/test): STEM 1,807/600/611 · humanities
  2,817/936/952 · social_sciences 1,842/612/623 · other 1,940/644/658. Assert these numbers exactly.
- **Robustness splits (P1):** the same procedure with seeds 43 and 44 (columns `split_s43`, `split_s44`).
- Stratification is by subject only. It **cannot** depend on model correctness, because splits are fixed before
  any model is run.
- ARC: use the official HF splits (`train`, `validation`, `test`).
- Save `splits/split_assignments.csv` with columns
  `qid, subject, category, split_s42, split_s43, split_s44` (**tracked in git, included in the ZIP**; it contains
  no question text).
- Save the full question data to `data/mmlu.jsonl` and `data/arc_challenge.jsonl`. These are **gitignored and not
  in the ZIP**.
  - `data/mmlu.jsonl` fields: `qid, dataset="mmlu", subject, category, question, choices[4], answer_idx,
    answer_letter`
  - `data/arc_challenge.jsonl` fields: `qid, dataset="arc", hf_split, question, choices[4], answer_idx,
    answer_letter, n_choices_original`

### 8.5 How each split is used (leakage rules)
| Split | Used for |
|---|---|
| train | fitting probes, the text baseline and the subject prior |
| dev | choosing probe layer ℓ* and regularization C, text-baseline C, temperature T, selective-prediction thresholds τ, verbal imputation median |
| test | **reporting only**. Never used to choose anything |

---

## 9. Prompt formats (exact; do not change without logging in `DECISIONS.md`)

All prompts use the model's chat template via `tokenizer.apply_chat_template(messages, tokenize=False,
add_generation_prompt=True)` with an **explicit** system message so Qwen's default system text is not
inserted. No few-shot examples. Greedy decoding only; no sampling anywhere.

### 9.1 Main multiple-choice prompt (forward pass)
```
system: You are a helpful assistant.
user:
The following is a multiple choice question about {subject_readable}.

{question}
A. {choice_0}
B. {choice_1}
C. {choice_2}
D. {choice_3}

Answer with only the letter (A, B, C, or D) of the correct option.
```
- `subject_readable` = subject with `_` replaced by spaces (for example "high school biology"). For ARC, use
  `science`.
- Strip leading and trailing whitespace from the question and choices. Keep the internal text exactly.
- **Reading position:** the last token of the templated prompt (right after `<|im_start|>assistant\n`).
- **Letter tokens:** `tokenizer.encode(X, add_special_tokens=False)` for X in A, B, C, D. Assert that each is
  a **single** token id, and log the ids.
- **Logits:** take next-token logits at the reading position (full vocabulary, in float32).
  - `logit_A..D` = logits of the 4 letter ids
  - `prob_A..D` = softmax over those 4
  - `letter_mass` = sum of the 4 letters' probabilities under the **full-vocabulary** softmax
  - `top1_token` = decoded argmax over the full vocabulary
  - `top1_is_letter` = whether that argmax is one of the 4 letter ids
- **Format-compliance gate.** Before the full run, run 200 questions from the **dev** split with q15. Proceed
  if mean `letter_mass ≥ 0.5` **and** `top1_is_letter ≥ 0.90`. Otherwise use the **fallback**: prefill the
  assistant turn with `The answer is` (append it after the generation prompt), and use the space-prefixed letter
  tokens `" A"," B"," C"," D"` (again assert single tokens). Re-run the gate, record the decision and both gate
  results in `DECISIONS.md`. Use the chosen format for **all** models, including q15rand.

### 9.2 Verbal confidence prompt (two-turn; scores the **same** answer as the forward pass)
```
system: You are a helpful assistant.
user: <exactly the 9.1 user message>
assistant: {pred_letter}            ← the model's own answer from the forward pass
user: How confident are you that your answer is correct? Respond with only a number between 0 and 100, where 0 means certainly wrong and 100 means certainly correct.
```
- Greedy, `max_new_tokens=10`. Parse the **first** integer with regex `\d{1,3}`, clip to [0,100], divide by
  100. If there is no integer, store NaN and set `parsed=0`.
- Report the parse rate (expected > 90%). If it is **< 80%**, stop and report to the human. One prompt revision
  is allowed, and it must be logged.
- For metrics: fill unparsed values with the **dev-split median** of parsed verbal confidences, so that every
  method is evaluated on the same rows. Also report verbal metrics on the parsed-only subset in an appendix CSV.

### 9.3 P(True) prompt (P1)
```
system: You are a helpful assistant.
user: <exactly the 9.1 user message, without its last instruction line>

Proposed answer: {pred_letter}. {pred_choice_text}
Is the proposed answer correct? Answer with only True or False.
```
- Read next-token logits for `True` and `False` (assert single tokens; if `True` is not single, use the first
  sub-token and log it). Set `conf_ptrue = softmax([logit_True, logit_False])[0]`.

---

## 10. Pipeline: phases, scripts, inputs, outputs and acceptance checks

### 10.0 Repository layout (create exactly this)
```
cs388-4b/
  README.md                 ← this file
  PROMPTS.md
  PROGRESS.md               ← agent keeps updated
  DECISIONS.md              ← every deviation and choice, with date and reason
  requirements.txt, requirements.lock.txt, env_report.txt
  configs/config.yaml
  run_all.py                ← runs phases in order with flags, e.g. --phase extract --model q15
  src/
    common.py               ← paths, config loading, seeding, logging, prompt builders, io helpers
    data.py                 ← Phase 2
    extract.py              ← Phase 3–4 (forward pass: logits + hidden states)
    verbal.py               ← Phase 5
    ptrue.py                ← Phase 5 (P1)
    metrics.py              ← Phase 6 (ECE, ACE, Brier, AUROC, AURC, coverage curves, bootstrap)
    calibrate.py            ← Phase 6 (temperature scaling)
    text_baseline.py        ← Phase 7 (TF-IDF + length + subject; subject prior)
    probes.py               ← Phase 7 (per-layer probes: real, shuffled, random-init)
    evaluate.py             ← Phase 8 (main table, deltas, selective, within-subject)
    transfer.py             ← Phase 8 (4×4 category transfer, MMLU→ARC, ARC in-domain)
    analysis.py             ← Phase 9 (breakdowns, examples, confident-error catch rate)
    plots.py                ← Phase 9 (all figures)
    tables.py               ← Phase 9 (CSV + LaTeX tables)
    digest.py               ← Phase 9 (RESULTS_DIGEST.md, facts and numbers only)
    validate.py             ← checks for every phase (python -m src.validate --phase N)
    package.py              ← Phase 11 (submission ZIP)
  tests/test_metrics.py
  splits/split_assignments.csv          (tracked)
  data/                                  (gitignored)
  results/{q15,q05,q15rand}/             (CSVs tracked; *.npy gitignored)
  figures/  tables/  examples/  logs/
```
- `git init` in Phase 1. Commit after every phase that passes its check, with message `phase N: <name>`.
- `.gitignore`: `.venv/`, `data/`, `results/**/*.npy`, `__pycache__/`, HF cache, `*.zip`.
- Every script logs to `logs/<script>_<YYYYmmdd-HHMMSS>.log` and writes a `*_meta.json` next to its outputs:
  config used, package versions, git commit hash, start/end time, runtime, row counts, seed(s).
- All randomness is seeded from `configs/config.yaml`.

### 10.1 `configs/config.yaml` (create with these values)
```yaml
models:
  q15:     {hf_id: Qwen/Qwen2.5-1.5B-Instruct, random_init: false}
  q15rand: {hf_id: Qwen/Qwen2.5-1.5B-Instruct, random_init: true, init_seed: 1234, labels_from: q15}
  q05:     {hf_id: Qwen/Qwen2.5-0.5B-Instruct, random_init: false}
dtype: auto            # bf16 if supported else fp16
hidden_save_dtype: float16
batch_size: 1          # keep 1: no padding or position-id bugs; full MMLU still fits in well under 1 hour
max_prompt_tokens: 2048
seeds: {global: 0, main_split: 42, robustness_splits: [43, 44], shuffle_labels: 0, bootstrap: 0, subsample: 0}
split_fracs: {train: 0.6, dev: 0.2, test: 0.2}
prompt_format: primary # or 'fallback' after the gate in 9.1
probe:
  C_grid: [0.0001, 0.001, 0.01, 0.1, 1.0]
  max_iter: 5000
  standardize: true
  class_weight: null   # do NOT balance; it distorts calibration
text_baseline:
  C_grid: [0.01, 0.1, 1.0, 10.0]
  tfidf: {ngram_range: [1, 2], min_df: 3, max_features: 50000, sublinear_tf: true}
metrics:
  ece_bins: 15
  bootstrap_resamples: 1000
  coverage_targets: [0.9, 0.8, 0.7, 0.5]
within_subject: {min_n: 20, min_per_class: 3}
negation_keywords: ["NOT", "EXCEPT", "LEAST", "FALSE", "INCORRECT"]   # case-sensitive uppercase match
```

---

### Phase 1 — Environment and scaffold (P0)
- Create the venv, install packages, run the Section 6.3 checks, and write `env_report.txt`.
- Create the folder layout, `config.yaml`, `common.py` skeleton, `.gitignore`, `PROGRESS.md`, `DECISIONS.md`,
  and run `git init`.
- Download both tokenizers and q15 weights (and q05 if disk allows) and load q15 once on the GPU. Generate one
  answer to "What is 2+2? Answer with a number." to prove inference works. Print peak VRAM.
- **Accept if:** CUDA is available (or the Colab T4 is documented), q15 loads in bf16/fp16, and the test
  generation is sensible.

### Phase 2 — Data and frozen splits (P0) · `src/data.py`
- Load MMLU test and ARC-Challenge (all 3 splits), clean ARC (8.1), assign categories (8.3), build splits
  (8.4), write the files in 8.4.
- Print: per-category counts, per-split counts, per-category × split counts, gold-letter distribution
  (must equal A 3,222 · B 3,462 · C 3,582 · D 3,776), the number of ARC rows dropped, and 3 random fully
  formatted prompts (9.1) from each dataset.
- **Accept if:** 14,042 MMLU rows; 57 subjects; category counts and split sizes match 8.3/8.4 exactly; splits
  are disjoint and cover all rows; each subject appears in all three splits; ARC counts are logged;
  `split_assignments.csv` is committed.

### Phase 3 — Forward pass for q15 (P0) · `src/extract.py --model q15 --dataset {mmlu,arc}`
- **Smoke test first:** 200 dev questions. Run the format gate (9.1). Run the batch/determinism checks below.
  Report.
- **Full run:** all 14,042 MMLU questions and all ARC rows (all 3 HF splits), batch size 1, sorted in qid order.
- Outputs (in `results/q15/`):
  - `forward_mmlu.csv`, `forward_arc.csv` with columns: `qid, dataset, n_prompt_tokens, logit_A, logit_B,
    logit_C, logit_D, prob_A, prob_B, prob_C, prob_D, pred_idx, pred_letter, answer_idx, correct, conf_token,
    letter_mass, top1_token, top1_is_letter`
  - `hidden_mmlu.npy` with shape **(N, L+1, D)**, dtype float16, row i ↔ `hidden_index_mmlu.csv` row i (`row,
    qid`). Same for ARC (`hidden_arc.npy`, `hidden_index_arc.csv`).
  - Write hidden states incrementally with `numpy.lib.format.open_memmap` so a crash does not lose everything.
    Support `--resume`: skip rows already written, tracked in a done-mask file.
- **Mandatory correctness checks** (put them in `validate.py --phase 3`):
  1. **Determinism:** re-run 20 random questions; max |Δlogit| < 1e-2 (bf16 noise allowed; report the value).
  2. **Hidden ↔ logit consistency:** for 20 questions, apply `model.lm_head` to the saved **last** layer's
     vector (index L) and compare with the saved letter logits. In current Hugging Face Qwen2 code, index L
     already has the final RMSNorm applied. If the comparison fails, try `lm_head(model.model.norm(vector))`
     instead, and record in `DECISIONS.md` which convention your `transformers` version uses. One of the two must
     match with relative error < 2% (fp16 noise). This proves the reading position and index are right.
  3. No NaN or Inf in logits or hidden states. If fp16 storage overflows (Inf), switch `hidden_save_dtype` to
     float32 for that model and log it.
  4. Shape matches (N, L+1, D) from the config. Row order matches the index CSV.
  5. Max `n_prompt_tokens` ≤ 2048 (log the max and the 99th percentile; nothing may be truncated).
- **Accept if:** all checks pass; accuracy is in the sanity range (Section 15); `top1_is_letter` and
  `letter_mass` pass the gate.
- Runtime estimate: about 10–25 min for MMLU on an RTX 4050 (estimate, not measured).

### Phase 4 — Forward pass for q15rand (P0) and q05 (P1) · same script
- `--model q15rand`: build the random model (Section 7), with the same prompts, tokenizer and format. Save the
  same files under `results/q15rand/`. Its own `correct` column is only a sanity check (accuracy about 25%).
  **The probe labels for q15rand come from `results/q15/forward_mmlu.csv` (join on qid).**
- `--model q05`: full pipeline, with its own labels.
- **Accept if:** the same checks as Phase 3 pass (for q15rand, check 2 compares with its own lm_head), q15rand
  accuracy is 0.22–0.28, and hidden shapes match the configs.

### Phase 5 — Verbal confidence (P0) and P(True) (P1) · `src/verbal.py`, `src/ptrue.py`
- Run for q15 (and q05 if P1) on **all MMLU** rows and the **ARC test** rows. If time is short, run only the
  MMLU **dev+test** rows plus ARC test, and log that.
- `results/<tag>/verbal_mmlu.csv`, `verbal_arc.csv`: `qid, verbal_raw, verbal_conf, parsed`
- `results/<tag>/ptrue_mmlu.csv`, `ptrue_arc.csv`: `qid, logit_true, logit_false, conf_ptrue`
- Print: parse rate, histogram of verbal values (top 10 most frequent values and their shares), 10 random raw
  outputs, and the mean verbal confidence for correct vs wrong answers.
- **Accept if:** parse rate ≥ 80% (else stop) and files are joinable on qid with forward results (no missing
  rows).

### Phase 6 — Metrics library and temperature scaling (P0) · `src/metrics.py`, `src/calibrate.py`, `tests/test_metrics.py`
- Implement exactly as in Section 11. Unit tests must pass (`pytest -q`).
- `calibrate.py --model q15 --split_seed 42`: fit T on **dev** (Section 11.6), apply it to all rows, and write
  `results/q15/calibration_s42.json` (`T`, dev NLL before/after, dev ECE before/after) and add `conf_token_ts`.
- **Accept if:** all tests pass, T is in [0.3, 5] (if outside, report it but do not force it), dev NLL after ≤
  dev NLL before, and accuracy is unchanged by T.

### Phase 7 — Baselines and probes (P0) · `src/text_baseline.py`, `src/probes.py`
**Text baseline** (`conf_text`), trained on train and with C chosen on dev by AUROC:
- Features:
  - TF-IDF over `question + " " + " ".join(choices)` (fit the vectorizer on **train rows only**)
  - standardized numeric features: `log1p(len(question chars))`, `log1p(total choice chars)`, `n_prompt_tokens`,
    `has_negation_keyword` (config list)
  - one-hot `subject` (`OneHotEncoder(handle_unknown="ignore")`, fit on train)
- Logistic regression with `lbfgs` or `saga` (not liblinear, which penalizes the intercept and skews
  calibration). Labels = the model's `correct`.

**Subject prior** (`conf_subjprior`) = (correct_in_subject_train + 1) / (n_subject_train + 2).

**Probes**, for each model tag and each layer ℓ in 0..L:
- X = hidden[:, ℓ, :] as float32. Use StandardScaler fit on train rows only. Logistic regression (lbfgs, L2,
  `class_weight=None`). Choose C from the grid on **dev AUROC** (ties → smaller C).
- Record dev AUROC, and test AUROC/ECE/Brier per layer (test values are for the **layer curve figure only**).
- **ℓ\*** = the layer with the best **dev** AUROC. `conf_probe` = test (and dev) predictions at ℓ\*. Save
  `results/<tag>/probe_selection_s42.json` (`best_layer, best_C, dev_auroc`).
- Variants (same code path):
  - `real`: true labels.
  - `shuffled`: train labels permuted with the shuffle seed, and C chosen on equally permuted dev labels. Report
    test AUROC against the **true** test labels at every layer. In the main table, use the real probe's ℓ\*.
  - `randinit`: X from `results/q15rand/hidden_mmlu.npy`, labels from q15. Choose ℓ\* for this variant on its
    own dev AUROC.
- Outputs:
  - `results/<tag>/probe_layers_s42.csv`: `variant, layer, C, dev_auroc, test_auroc, test_ece, test_brier`
  - `results/q15/scores_s42.csv` (**central file**, dev and test rows only): `qid, split, subject, category,
    correct, conf_token, conf_token_ts, conf_verbal, conf_ptrue, conf_text, conf_subjprior, conf_probe,
    conf_probe_shuf, conf_probe_rand`. Missing optional columns are left empty, never invented.
  - Same for q05 (no `conf_probe_rand` column).
- **Accept if:** the shuffled probe's test AUROC is within 0.45–0.55 at every layer; the real probe ℓ\* was chosen
  on dev (show the code line); the scores file has no missing values in P0 columns; and the probe's
  predicted-probability mean on test is within ±0.05 of the test accuracy (a basic calibration sanity check).
- Runtime: about 29 layers × 5 C values × 3 variants of lbfgs logistic regression on about 8.4k × 1536 is
  minutes to tens of minutes on a CPU. If it is too slow, parallelize over layers with joblib; do **not** reduce
  the data.

### Phase 8 — Evaluation, selective prediction, within-subject, transfer (P0) · `src/evaluate.py`, `src/transfer.py`
**8a. Main table** (test split, seed 42), per model and per method in `scores_s42.csv`:
- `results/<tag>/metrics_main_s42.csv`: `method, n, accuracy, ece, ece_lo, ece_hi, ace, brier, brier_lo,
  brier_hi, auroc, auroc_lo, auroc_hi, aurc, acc_at_cov50, acc_at_cov80` (95% bootstrap CIs, Section 11.7)
- `results/<tag>/deltas_s42.csv`: paired bootstrap differences with CI for AUROC and ECE:
  probe − token, probe − token_ts, probe − verbal, probe − ptrue, probe − text, probe − probe_rand,
  text − token. Columns: `comparison, metric, delta, lo, hi, significant` (CI excludes 0).

**8b. Selective prediction** (track requirement: threshold vs accept-all):
- For each method and each target coverage c in {0.9, 0.8, 0.7, 0.5}: τ = the (1−c) quantile of that method's
  **dev** confidences. Apply τ to test.
- Also, for methods that output a probability of correctness (all of them), use a fixed τ = 0.5.
- `results/<tag>/selective_s42.csv`: `method, rule (coverage@c | tau=0.5), threshold, test_coverage,
  test_accuracy, n_accepted, accept_all_accuracy, accuracy_gain`
- Also save the full accuracy–coverage curves: `results/<tag>/coverage_curves_s42.csv` (`method, coverage,
  accuracy`; ties grouped at unique thresholds) plus the oracle curve (perfect ranking).

**8c. Within-subject analysis** (the subject-difficulty confound):
- For each test subject with n ≥ 20 and ≥ 3 of each class: AUROC per method.
- `results/<tag>/within_subject_s42.csv` (per subject) and `within_subject_summary_s42.csv`: `method,
  pooled_auroc, within_auroc_weighted_mean, within_auroc_macro_mean, n_subjects_used`.
- By construction, `subjprior` has within-subject AUROC of exactly 0.5. Check this as a sanity test.

**8d. Category transfer (4×4)** · `transfer.py`:
- For source category S and target category T:
  - train the probe on S's **train** rows, subsampled to the **same size for every S** (n = the smallest
    category's train count = 1,807 for STEM at seed 42; subsample seed from config)
  - choose ℓ and C on S's **dev** rows
  - evaluate on T's **test** rows (the diagonal is in-domain)
- Do the same for the text baseline. TF-IDF is fit on S train; unseen subjects get all-zero subject one-hot.
- Token probability and token+TS (T fit on S dev) need no training. Report their values on each T for
  reference.
- `results/<tag>/transfer_matrix_s42.csv`: `method, source, target, n_train, layer, C, auroc, ece, brier`.
- The headline pair is **STEM → humanities** and **humanities → STEM**.

**8e. MMLU → ARC transfer:**
- (i) Probe trained on all MMLU train rows (seed-42 split), with ℓ and C from MMLU dev → evaluate on ARC test.
- (ii) [P1] An ARC in-domain probe: train on ARC train, choose on ARC validation, test on ARC test (the upper
  reference).
- (iii) [P1] The MMLU probe with its training set subsampled to the ARC train size (separates data size from
  domain).
- Token prob, token+TS (T from MMLU dev), verbal, P(True) and the text baseline (MMLU-trained) on ARC test.
- `results/<tag>/arc_results_s42.csv`: `method, train_source, n_train, layer, accuracy, auroc, auroc_lo,
  auroc_hi, ece, brier, aurc`.
- `results/<tag>/scores_arc_s42.csv` (ARC test rows, per question): `qid, correct, conf_token, conf_token_ts,
  conf_verbal, conf_ptrue, conf_text, conf_probe_mmlu, conf_probe_arc, conf_probe_mmlu_sizematched`. P1 columns
  are left empty if not run.

- **Accept if:** every CSV is present; CIs have lo ≤ value ≤ hi; selective coverage on test is within ±3
  points of the target for continuous methods (token, token_ts, ptrue, text, probe). Methods with many tied
  values (verbal, subjprior) cannot hit exact targets; report their actual coverage and mark them "ties" in the
  table. The 4×4 matrix has 16 cells per method, and the subject prior's within-subject AUROC is 0.5.

### Phase 9 — Analysis, figures, tables, examples, digest (P0) · `analysis.py`, `plots.py`, `tables.py`, `digest.py`
See Sections 13 and 14 for exact specs. Outputs go to `figures/`, `tables/`, `examples/`, `RESULTS_DIGEST.md`.

### Phase 10 — Robustness and second model (P1)
- Re-run Phases 6–8a (calibration, baselines, probes, main metrics) for split seeds 43 and 44 for q15. Forward
  passes are reused; only the split changes.
- `results/q15/robustness.csv`: `method, metric, seed42, seed43, seed44, mean, std`. Make the matching table
  (`tab7_robustness`).
- Full q05 pipeline (Phases 3, 5–9) if not already done. Add q05 to `fig1` and `tab2`.

### Phase 11 — Final validation and packaging (P0)
- Run the full validation (PROMPTS.md "FINAL VALIDATION"). Then `python -m src.package` builds
  `submission_code.zip`.
  - Include: `src/`, `tests/`, `configs/`, `run_all.py`, `README.md`, `requirements*.txt`,
    `splits/split_assignments.csv`, all `results/**/*.csv` and `*.json`, `figures/`, `tables/`, `examples/`,
    `RESULTS_DIGEST.md`, `DECISIONS.md`.
  - Exclude: `data/`, all `*.npy`, `.venv/`, caches, logs larger than 1 MB.
  - **No dataset files and no video.** `examples/*.csv` contain a few question texts as illustrations, which is
    fine (they are results, not the dataset). If in doubt, keep at most 50 rows.
- Print the ZIP size (should be < 50 MB) and its file list.

---

## 11. Metrics: exact definitions (implement in `src/metrics.py`)

Inputs: `conf` (float array in [0,1]), `y` (0/1 array: 1 = the model's answer is correct).

1. **Accuracy** = mean(y). This is the model's accuracy; it is the same for every confidence method on the same
   rows.
2. **ECE (15 equal-width bins)**: bin edges at linspace(0, 1, 16). Bin b holds conf in (edge_b, edge_{b+1}],
   and the first bin includes 0. ECE = Σ_b (n_b/n)·|mean(y_b) − mean(conf_b)| over non-empty bins.
3. **ACE / adaptive ECE (P1)**: same formula with 15 equal-mass bins (quantiles of conf).
4. **Brier** = mean((conf − y)²).
5. **AUROC** = `sklearn.metrics.roc_auc_score(y, conf)` (positive class = correct). If only one class is
   present, return NaN.
6. **Temperature scaling**: given the 4-way logits Z (n×4) and gold index g: T* = argmin_T NLL(softmax(Z/T),
   g) over T ∈ [0.05, 20], using `scipy.optimize.minimize_scalar(bounded)` on log T or T. `conf_token_ts` =
   max softmax(Z/T*). Fit on dev only.
7. **Bootstrap CIs**: resample test rows with replacement 1,000 times (seed from config), recompute the
   metric, report the 2.5 and 97.5 percentiles. For **differences** between methods use **paired** resamples
   (the same indices for both methods).
8. **Accuracy–coverage curve**: sort by conf descending. At each unique confidence threshold t, coverage =
   mean(conf ≥ t) and selective accuracy = mean(y | conf ≥ t). **AURC** = area under (coverage, 1 − selective
   accuracy) by the trapezoid rule over coverage in (0, 1]. `acc_at_cov{50,80}` = selective accuracy at the
   smallest threshold whose coverage ≥ 0.5 / 0.8.
9. **Oracle curve**: the same curve using conf = y (perfect ranking). It is the lower bound on AURC.

**Unit tests (`tests/test_metrics.py`, all must pass):**
- Perfect calibration: conf ~ U(0,1), y ~ Bernoulli(conf), n = 200,000, seed 0 → ECE < 0.01.
- Constant overconfidence: conf = 0.9 everywhere, y has exactly 60% ones → ECE = 0.30 (±1e-9), Brier = 0.6·0.01
  + 0.4·0.81 = 0.33.
- AUROC matches sklearn on random data. AUROC = 1.0 when conf = y + small noise. AUROC = 0.5 for a constant conf.
- Temperature: logits generated as true_logits × 3 → fitted T ≈ 3 (±0.3) on 20k synthetic samples; accuracy is
  unchanged.
- AURC(oracle) ≤ AURC(random conf), and AURC(conf = y) is close to the analytic oracle value.
- Bootstrap CI contains the point estimate.

---

## 12. Experiment matrix (what must exist at the end)

| ID | Experiment | Model(s) | Priority |
|---|---|---|---|
| E1 | Forward pass (MMLU + ARC), labels, token confidence, hidden states | q15, q15rand | P0 |
| E1b | Same | q05 | P1 |
| E2 | Verbal confidence | q15 | P0 (q05 P1) |
| E3 | P(True) | q15 | P1 |
| E4 | Temperature scaling (before/after) | q15 | P0 |
| E5 | Text baseline + subject prior | q15 | P0 |
| E6 | Per-layer probes: real, shuffled, random-init | q15 | P0 (q05 real + shuffled P1) |
| E7 | Main metrics + paired deltas with CIs | q15 | P0 |
| E8 | Selective prediction: threshold vs accept-all | q15 | P0 |
| E9 | Within-subject AUROC | q15 | P0 |
| E10 | 4×4 category transfer (probe, text, token) | q15 | P0 |
| E11 | MMLU → ARC transfer | q15 | P0 (in-domain ARC probe + size-matched P1) |
| E12 | Seeds 43, 44 robustness | q15 | P1 |
| E13 | Aggregate breakdowns + random examples | q15 | P0 |
| E14 | Subject-decodability probe (predict category from hidden state; shows the confound exists) | q15 | P2 |
| E15 | Stacked combination: LR on [logit(conf_token), logit(conf_probe)] fit on dev, 5-fold within dev; does the probe add beyond token prob? | q15 | P2 |
| E16 | Leave-one-category-out transfer (train on 3, test on the 4th) | q15 | P2 |

---

## 13. Expected tables and figures (exact specs)

General style: matplotlib only. Save both `.pdf` (vector, for LaTeX) and `.png` (300 dpi). Full-width figures
are 5.5 in wide (NeurIPS single-column text width); half-width figures are 2.7 in. Font size ≥ 8 pt at final
size. Fixed colors per method everywhere:
token = `#1f77b4` (blue) · token_ts = `#6baed6` (light blue) · verbal = `#ff7f0e` (orange) ·
ptrue = `#9467bd` (purple) · text = `#7f7f7f` (gray) · subjprior = `#bcbd22` (olive) · probe = `#2ca02c`
(green) · probe_rand = `#8c564b` (brown) · probe_shuf = black dashed. Every figure has axis labels, a legend
and `n` in the caption file. For every figure, write a `figures/<name>.txt` with a one-paragraph **factual**
description of what is plotted and the data source file. The student writes the real caption.

### Figures (P0 unless marked)
| File | Content |
|---|---|
| `fig1_layer_auroc` | x = layer index (0..L), y = **test** AUROC. Lines: probe (real), probe on random-init model, shuffled-label probe. Horizontal dashed lines: token prob, verbal, P(True) (if present), text baseline. Mark ℓ\* (chosen on dev) with a star. One panel per model (q15; q05 if P1). Also plot dev AUROC as a thin line for the real probe. |
| `fig2_reliability` | Reliability diagrams on the test split, one panel each: token, token+TS, verbal, P(True) (if present), probe. 15 bins: bar = accuracy per bin, diagonal = perfect, gap shading, and a small confidence histogram under each panel. ECE in each panel title. |
| `fig3_coverage` | Accuracy vs coverage curves for all methods + oracle + accept-all horizontal line. Mark the coverage@80% operating points. |
| `fig4_transfer_heatmap` | Two 4×4 heatmaps (rows = train category, cols = test category): (a) probe AUROC, (b) probe AUROC − token AUROC. Annotate cells with values (2 decimals). |
| `fig5_within_subject` | Grouped bars: pooled AUROC vs within-subject (weighted mean) AUROC for token, token_ts, text, subjprior, probe, probe_rand. Second panel: scatter of per-subject probe AUROC vs token AUROC, one point per subject, sized by n, with the diagonal. |
| `fig6_arc_transfer` | Bars of AUROC (with CIs) and ECE on ARC test for: token, token_ts, verbal, text (MMLU-trained), probe (MMLU-trained), probe (ARC-trained, P1). Reference: probe in-domain MMLU AUROC as a dashed line. |
| `fig7_conf_hist` | Per method, overlaid histograms (or KDE) of confidence for correct vs wrong answers on test. |
| `fig8_breakdowns` (P1) | AUROC of token vs probe by (a) question-length quartile, (b) negation keyword present/absent, (c) category. Include n in each group. |
| `figA_letter_bias` (P2) | Predicted-letter distribution vs gold-letter distribution (position bias). |

### Tables (each as `tables/<name>.csv` and a LaTeX `tables/<name>.tex` using `booktabs`; numbers to 3 decimals, CIs as [lo, hi])
| File | Rows × columns |
|---|---|
| `tab1_data_accuracy` | Rows: MMLU STEM / humanities / social_sciences / other / all; ARC test. Cols: n questions, n train/dev/test, accuracy of q15, q05 (P1), q15rand. |
| `tab2_main_results` | Rows: methods (token, token+TS, verbal, P(True), subject prior, text baseline, probe@ℓ\*, probe on random-init, shuffled probe). Cols: ECE, Brier, AUROC [CI], AURC, Acc@cov80. Test split, q15 (add a q05 block if P1). |
| `tab3_controls_deltas` | Rows: paired comparisons (probe−token, probe−text, probe−probe_rand, text−token, …). Cols: ΔAUROC [CI], ΔECE [CI], significant? |
| `tab4_selective` | Rows: method × rule (coverage 90/80/70/50, τ = 0.5). Cols: threshold, coverage, accuracy, gain over accept-all. First row: accept-all (coverage 1.0, accuracy). |
| `tab5_transfer` | Rows: in-domain MMLU, STEM→humanities, humanities→STEM, MMLU→ARC, ARC in-domain (P1). Cols: AUROC and ECE for token, text, probe. |
| `tab6_within_subject` | Rows: methods. Cols: pooled AUROC, within-subject weighted AUROC, drop, subjects used. |
| `tab7_robustness` (P1) | Rows: main methods. Cols: AUROC and ECE mean ± std over seeds 42/43/44. |

---

## 14. Analysis requirements (the 20-point "Results and analysis" row)

The rubric demands analysis **across sets of examples**, not cherry-picked cases. `src/analysis.py` must
produce:
1. **Confident-error catch rate**: among test questions where `conf_token ≥ 0.8` **and** the answer is wrong,
   what fraction does the probe flag (`conf_probe < 0.5`)? Also the reverse: among questions the probe flags,
   how many are actually wrong (precision)? Do the same for text and verbal. Save
   `results/q15/confident_errors_s42.csv`.
2. **Breakdowns** (CSV + `fig8`): AUROC and ECE of token and probe by category, by question-length quartile,
   and by negation keyword; accuracy for each group.
3. **Disagreement analysis**: a 2×2 table of (token high/low at its dev median) × (probe high/low at its dev
   median), with accuracy and n in each cell. `results/q15/disagreement_s42.csv`.
4. **Letter/position bias**: predicted vs gold letter distribution; accuracy by gold letter.
5. **Random examples (not hand-picked)**: using seed 0, sample up to 8 test questions from each of these 4
   groups:
   (a) token confident (≥0.8) but wrong, probe low (<0.5)  — "probe catches the error"
   (b) token confident but wrong, probe also high          — "both fooled"
   (c) token low (<0.5) but correct, probe high            — "probe rescues"
   (d) verbal ≥ 0.9 but wrong
   Save `examples/examples_s42.csv`: `group, qid, subject, question, choices, gold, pred, conf_token,
   conf_token_ts, conf_verbal, conf_probe, conf_text`. Report the **size of each group** (how common each
   pattern is), not just the examples.
6. **Verbal confidence distribution**: shares of the 10 most common values; correlation with correctness.
7. `RESULTS_DIGEST.md`: **facts and numbers only**, with file paths. Sections: setup actually run (models,
   dtype, prompt format, counts); per-hypothesis H1–H7 one line each: **supported / not supported / mixed**
   plus the numbers and CIs behind it; key tables re-printed as markdown; anomalies and deviations; a list of
   every figure and table file. No narrative prose, no abstract, no paper paragraphs.

---

## 15. Sanity ranges and red flags (rough expectations, NOT targets)

If a value falls outside its range, **stop, investigate and report**. Do not tune anything to land in the
range. Out-of-range results can be genuine, but bugs are more likely.

| Quantity | Rough expected range | Typical bug if violated |
|---|---|---|
| q15 MMLU zero-shot accuracy | 0.50–0.65 | wrong letter tokens, wrong reading position, wrong answer mapping |
| q05 MMLU accuracy | 0.35–0.50 | same |
| q15rand accuracy | 0.22–0.28 | random init accidentally loaded pretrained weights |
| q15 ARC-Challenge accuracy | 0.55–0.85 | ARC label mapping ("1"–"4") |
| Mean `letter_mass` (q15) | > 0.5 (likely > 0.9) | format problem → fallback prompt |
| `top1_is_letter` (q15) | > 0.90 | same |
| MMLU gold letter counts | exactly A 3,222 · B 3,462 · C 3,582 · D 3,776 | data loading or answer-mapping bug |
| Token-prob AUROC (q15) | 0.65–0.85 | label or confidence misalignment |
| Probe AUROC at ℓ\* | 0.65–0.90 | > 0.95 → leakage (test rows in train, labels in features) |
| Shuffled probe AUROC | 0.45–0.55 | leakage or wrong labels |
| Random-init probe AUROC | 0.5–(text baseline + 0.05) | if ≫ text baseline, check that weights really are random |
| Text baseline AUROC | 0.55–0.75 | > 0.85 → leakage through features |
| Verbal parse rate | > 0.9 | prompt or parse problem |
| Temperature T | 0.3–5 | wrong logits passed in |
| Subject prior within-subject AUROC | exactly 0.5 | bug in the within-subject code |

---

## 16. Rules for the agent (guardrails)

1. **Do not** fine-tune any LLM. **Do not** use few-shot prompts, sampling, quantization, or MMLU's
   dev/validation/auxiliary splits.
2. **Do not** choose anything (layer, C, T, thresholds, prompt) using test rows. Test is touched only for
   final metrics. The per-layer test curve is for the figure only, and ℓ\* comes from dev.
3. **Do not** change the models, datasets, prompts, splits, metrics or hypotheses without asking. If forced
   (for example by out-of-memory), log the change in `DECISIONS.md` with the reason and impact.
4. **Never invent or estimate a result.** If a step fails, report the failure. Missing results stay missing.
5. **Never** delete or overwrite `splits/split_assignments.csv` after Phase 2. Re-running `data.py` must
   reproduce it exactly (assert this with a hash).
6. Every phase ends with: the files written (paths + row counts), the key numbers (with paths), the check
   results (PASS/FAIL table), runtime, and the next proposed step. Then **stop and wait for `GO`**.
7. Keep code simple and readable. One script per step, functions with docstrings, no notebooks as the source
   of truth (notebooks are fine for quick looks only).
8. Commit after each passing phase. Never commit `data/` or `*.npy`.
9. Do not write paper prose (Section 1.5). `RESULTS_DIGEST.md` holds facts only.
10. If anything in this README conflicts with something you believe is better practice, **ask first**.

---

## 17. Bookkeeping files

- `PROGRESS.md`: a table `Phase | Status (todo/running/pass/fail) | Key numbers | Output files | Date`.
- `DECISIONS.md`: numbered entries such as `D3 — 2026-11-29 — prompt format kept primary (gate: letter_mass
  0.97, top1_is_letter 0.99, n=200 dev) — results/q15/gate.json`.
- `env_report.txt`: hardware and software versions from Phase 1.

---

## 18. Packaging and submission checklist (student)

- [ ] `submission_code.zip` from Phase 11 (code, small CSVs, figures; **no data, no .npy, no video**)
- [ ] Report PDF compiled from the NeurIPS 2026 template (6–8 pages excluding references). The **YouTube
      unlisted link sits near the top** (for example right under the title or the abstract)
- [ ] Track named in the introduction: "Uncertainty and Calibration"
- [ ] Acknowledgments: Antigravity wrote the code; AI assisted with topic selection and design; the student
      wrote all text and checked all results
- [ ] Video 5–6 minutes (**confirm the length on Ed**; the handout says 5–6)
- [ ] Upload both files to Canvas before **Fri Dec 4, 11:59 pm CT**

---

## 19. Timeline (estimates)

| Date | Work |
|---|---|
| Sun Nov 29 | Phases 1–5 (setup, data, forward passes q15 + q15rand, verbal). Start Phase 6–7 |
| Mon Nov 30 | Phases 6–9 (metrics, probes, evaluation, transfer, figures). P1: q05, seeds, P(True), ARC in-domain |
| Tue Dec 1 – Wed Dec 2 | Student writes the paper from `RESULTS_DIGEST.md`, figures and tables. Phase 11 packaging |
| Thu Dec 3 | Slides + video recording (5–6 min). Final validation, polish |
| Fri Dec 4 | Submit early (deadline 11:59 pm CT) |

---

## 20. After the experiments (for the student; the agent only needs to know this exists)

### 20.1 Paper map (about 7.25 of 8 pages; the student writes every sentence)
| Section | Pages | Content | Uses |
|---|---|---|---|
| Abstract + Intro (**name the track**) | 0.75 | Question, why it matters, framing as a controlled study, headline numbers | tab2, tab3 |
| Related work | 0.75 | Correctness probes, verbal/P(True) confidence, calibration, control tasks, transfer | 20.3 |
| Method: what confidence means | 1.25 | 5.1 definitions; how each estimate is obtained; probe details; temperature scaling | Sections 5, 9, 11 |
| Setup | 1.0 | Models, data, splits, prompts, controls, metrics, CIs | tab1 |
| Results vs baselines | 1.5 | Main table, layer curve, reliability diagrams, selective prediction | fig1–3, tab2–4 |
| Analysis | 1.5 | Within-subject, transfer, ARC, confident-error catch rate, breakdowns, random examples | fig4–8, tab5–6 |
| Limitations + conclusion | 0.5 | Association ≠ use (a probe finding a signal does not show the model uses it); one model family; MC format only; zero-shot prompt sensitivity | — |
| Acknowledgments | — | AI-use disclosure | — |

Appendix pages may count toward the limit. Confirm on Ed, or keep everything within 8 pages.

### 20.2 Video map (6:00 max)
0:00 problem + track (30 s) · 0:30 why it matters (45 s) · 1:15 three confidence sources + probe (75 s) ·
2:30 results: layers, reliability, coverage (2 min) · 4:30 controls, shift, examples (60 s) · 5:30 limits +
takeaway (30 s).

### 20.3 References to cite (student checks every bib entry)
- Hendrycks et al., 2021. *Measuring Massive Multitask Language Understanding* (ICLR). — MMLU
- Clark et al., 2018. *Think you have Solved Question Answering? Try ARC*. — ARC
- Qwen Team, 2024. *Qwen2.5 Technical Report*. — models
- Guo et al., 2017. *On Calibration of Modern Neural Networks* (ICML). — ECE, temperature scaling
- Kadavath et al., 2022. *Language Models (Mostly) Know What They Know*. — P(True), P(IK)
- Lin et al., 2022. *Teaching Models to Express Their Uncertainty in Words* (TMLR). — verbal confidence
- Tian et al., 2023. *Just Ask for Calibration* (EMNLP). — verbal confidence in RLHF models
- Hewitt & Liang, 2019. *Designing and Interpreting Probes with Control Tasks* (EMNLP). — controls
- Azaria & Mitchell, 2023. *The Internal State of an LLM Knows When It's Lying* (Findings of EMNLP).
- Orgad et al., 2025. *LLMs Know More Than They Show* (ICLR).
- Mahaut et al., 2024. *Factual Confidence of LLMs: on Reliability and Robustness of Current Estimators*
  (ACL). — probes vs verbal vs sequence probability
- *No Answer Needed* (2025), arXiv:2509.10625. — probes read before the answer
- *Do Correctness Probes Transfer?* (AACL 2026). — transfer within vs across task families
- *PING* (2025), doi:10.1101/2025.09.17.25336018. — MMLU probes; subject-decodability warning
- *Geometry of Confabulation in Small LMs* (2026), arXiv:2611.01272. — question-text baselines
- *When Do Internal Probes Beat Reading the Answer?* (2026), arXiv:2609.04582. — difficulty baselines
- Geifman & El-Yaniv, 2017. *Selective Classification for Deep Neural Networks* (NeurIPS). — coverage, AURC
- Naeini et al., 2015. *Obtaining Well Calibrated Probabilities Using Bayesian Binning* (AAAI). — ECE origin

---

## 21. Glossary
- **ℓ\***: the probe layer chosen on dev AUROC.
- **q15 / q05 / q15rand**: Qwen2.5-1.5B-Instruct / Qwen2.5-0.5B-Instruct / randomly initialized 1.5B
  architecture.
- **In-domain**: train and test from the same distribution (seed-42 split of all MMLU).
- **Transfer / shift**: train on one category or dataset, test on another.
- **Accept-all**: answer every question (coverage 1.0).
- **Paired bootstrap**: resampling the same test indices for two methods to get a CI on their difference.
