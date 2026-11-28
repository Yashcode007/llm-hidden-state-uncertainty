"""Phase validation checks (python -m src.validate --phase N)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from src.common import (
    CONFIG_PATH,
    ROOT_DIR,
    load_config,
    resolve_torch_dtype,
    seed_everything,
    setup_logging,
)


def check_phase_1(download_q05: bool = True) -> bool:
    """Run Section 6.3 & Phase 1 environment checks, download models, and test q15 inference."""
    import os
    import datasets
    import sklearn
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger, log_path = setup_logging("validate_phase1")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    hf_home = Path(os.environ.get("HF_HOME", "C:/hf_cache"))
    hf_home.mkdir(parents=True, exist_ok=True)

    proj_usage = shutil.disk_usage(ROOT_DIR)
    hf_usage = shutil.disk_usage(hf_home)

    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "NONE"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_avail
        else 0.0
    )
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if cuda_avail else False
    chosen_dtype = resolve_torch_dtype(cfg["dtype"])

    lines = [
        "=== CS 388 Topic 4B Environment Report ===",
        f"python: {sys.version.split()[0]}",
        f"torch: {torch.__version__}",
        f"cuda_available: {cuda_avail}",
        f"gpu_name: {gpu_name}",
        f"total_vram_gb: {vram_gb}",
        f"bf16_supported: {bf16_ok}",
        f"chosen_dtype: {chosen_dtype}",
        f"transformers: {transformers.__version__}",
        f"datasets: {datasets.__version__}",
        f"sklearn: {sklearn.__version__}",
        f"project_dir: {ROOT_DIR}",
        f"project_free_gb: {round(proj_usage.free / (1024**3), 2)}",
        f"hf_home: {hf_home}",
        f"hf_home_free_gb: {round(hf_usage.free / (1024**3), 2)}",
    ]

    q15_id = cfg["models"]["q15"]["hf_id"]
    q05_id = cfg["models"]["q05"]["hf_id"]

    logger.info("Downloading tokenizers for %s and %s...", q15_id, q05_id)
    tok_q15 = AutoTokenizer.from_pretrained(q15_id)
    _ = AutoTokenizer.from_pretrained(q05_id)

    logger.info("Downloading and loading %s in %s...", q15_id, chosen_dtype)
    if cuda_avail:
        torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        q15_id,
        dtype=chosen_dtype,
        device_map="auto" if cuda_avail else None,
        attn_implementation="sdpa",
    )
    model.eval()

    prompt_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2? Answer with a number."},
    ]
    prompt_text = tok_q15.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tok_q15(prompt_text, return_tensors="pt")
    if cuda_avail:
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            use_cache=False,
        )
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    gen_text = tok_q15.decode(gen_ids, skip_special_tokens=True).strip()
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if cuda_avail else 0.0
    )

    lines.extend(
        [
            f"q15_test_prompt: What is 2+2? Answer with a number.",
            f"q15_test_output: {gen_text}",
            f"q15_peak_vram_gb: {peak_vram_gb}",
            f"q15_num_hidden_layers: {model.config.num_hidden_layers}",
            f"q15_hidden_size: {model.config.hidden_size}",
        ]
    )

    del model
    if cuda_avail:
        torch.cuda.empty_cache()

    if download_q05 and (hf_usage.free / (1024**3)) >= 15.0:
        logger.info("Disk has >= 15 GB free; pre-downloading %s weights...", q05_id)
        m05 = AutoModelForCausalLM.from_pretrained(q05_id, dtype=chosen_dtype)
        lines.append(
            f"q05_downloaded: true (layers={m05.config.num_hidden_layers}, hidden_size={m05.config.hidden_size})"
        )
        del m05
    else:
        lines.append("q05_downloaded: skipped")

    report = "\n".join(lines) + "\n"
    report_path = ROOT_DIR / "env_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("\n%s", report)
    logger.info("Wrote %s and log %s", report_path, log_path)

    passed = cuda_avail and ("4" in gen_text)
    return passed


def check_phase_2() -> bool:
    """Run CHECK 2 validations on MMLU, ARC, and frozen splits."""
    import json
    import subprocess
    from collections import Counter
    import numpy as np
    import pandas as pd
    from transformers import AutoTokenizer
    from src.common import (
        DATA_DIR,
        SPLITS_DIR,
        build_mc_prompt,
        read_jsonl,
        sha256_file,
    )

    logger, log_path = setup_logging("validate_phase2")
    cfg = load_config(CONFIG_PATH)

    mmlu_rows = read_jsonl(DATA_DIR / "mmlu.jsonl")
    arc_rows = read_jsonl(DATA_DIR / "arc_challenge.jsonl")
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    meta = json.loads((DATA_DIR / "data_meta.json").read_text(encoding="utf-8"))

    results: list[tuple[str, bool, str]] = []

    # 1. MMLU rows = 14042, unique qids = 14042, subjects = 57
    n_mmlu = len(mmlu_rows)
    n_uniq = len({r["qid"] for r in mmlu_rows})
    n_subj = len({r["subject"] for r in mmlu_rows})
    ok1 = (n_mmlu == 14042) and (n_uniq == 14042) and (n_subj == 57)
    results.append(("1. MMLU rows/qids/subjects", ok1, f"rows={n_mmlu}, unique_qids={n_uniq}, subjects={n_subj}"))

    # 2. Category counts
    cat_counts = dict(Counter(r["category"] for r in mmlu_rows))
    exp_cats = {"STEM": 3018, "humanities": 4705, "social_sciences": 3077, "other": 3242}
    ok2 = cat_counts == exp_cats
    results.append(("2. Category counts", ok2, str(cat_counts)))

    # 3. Splits 42, 43, 44 disjoint, union = all, sizes, min 1 per subject, s42 != s43
    all_qids = set(split_df["qid"])
    ok3 = len(all_qids) == 14042
    split_details = []
    for col in ("split_s42", "split_s43", "split_s44"):
        tr = set(split_df.loc[split_df[col] == "train", "qid"])
        dv = set(split_df.loc[split_df[col] == "dev", "qid"])
        te = set(split_df.loc[split_df[col] == "test", "qid"])
        disjoint = (len(tr & dv) == 0) and (len(tr & te) == 0) and (len(dv & te) == 0)
        union_ok = (tr | dv | te) == all_qids
        size_ok = (len(tr) == 8406) and (len(dv) == 2792) and (len(te) == 2844)
        subj_ct = pd.crosstab(split_df["subject"], split_df[col])
        min_per_subj = int(subj_ct.min().min())
        ok3 = ok3 and disjoint and union_ok and size_ok and (min_per_subj >= 1)
        split_details.append(f"{col}=({len(tr)}/{len(dv)}/{len(te)}, min_subj={min_per_subj})")
    diff_42_43 = not (split_df["split_s42"] == split_df["split_s43"]).all()
    ok3 = ok3 and diff_42_43
    results.append(("3. Splits s42/s43/s44", ok3, "; ".join(split_details) + f"; s42!=s43={diff_42_43}"))

    # 4. Per-category x split_s42
    ct = pd.crosstab(split_df["category"], split_df["split_s42"])[["train", "dev", "test"]]
    exp_ct = {
        "STEM": (1807, 600, 611),
        "humanities": (2817, 936, 952),
        "social_sciences": (1842, 612, 623),
        "other": (1940, 644, 658),
    }
    ok4 = all(
        (int(ct.loc[c, "train"]), int(ct.loc[c, "dev"]), int(ct.loc[c, "test"])) == v
        for c, v in exp_ct.items()
    )
    results.append(("4. Category x split_s42", ok4, ct.to_dict()))

    # 5. MMLU gold letters
    mmlu_letters = dict(sorted(Counter(r["answer_letter"] for r in mmlu_rows).items()))
    ok5 = mmlu_letters == {"A": 3222, "B": 3462, "C": 3582, "D": 3776}
    results.append(("5. MMLU gold letters", ok5, str(mmlu_letters)))

    # 6. ARC counts + numeric examples
    arc_stats = meta["row_counts"]["arc_per_split"]
    num_ex = meta["extra"]["arc_numeric_examples"]
    ok6 = len(arc_rows) > 0 and all(v["after"] > 0 for v in arc_stats.values())
    results.append(("6. ARC filter & 1-4->A-D", ok6, f"stats={arc_stats}, n_numeric_examples={len(num_ex)}"))
    logger.info("ARC numeric examples (up to 5):")
    for ex in num_ex[:5]:
        logger.info("  %s", ex)

    # 7. ARC gold letters
    arc_letters = dict(sorted(Counter(r["answer_letter"] for r in arc_rows).items()))
    ok7 = sum(arc_letters.values()) == len(arc_rows)
    results.append(("7. ARC gold letters", ok7, str(arc_letters)))

    # 8. Idempotency SHA-256 check
    sha_before = sha256_file(SPLITS_DIR / "split_assignments.csv")
    subprocess.run([sys.executable, "-m", "src.data"], check=True)
    sha_after = sha256_file(SPLITS_DIR / "split_assignments.csv")
    ok8 = sha_before == sha_after
    results.append(("8. Idempotent split SHA-256", ok8, f"before={sha_before} after={sha_after}"))

    # 9. Split columns exact
    expected_cols = ["qid", "subject", "category", "split_s42", "split_s43", "split_s44"]
    ok9 = list(split_df.columns) == expected_cols
    results.append(("9. Split CSV columns", ok9, str(list(split_df.columns))))

    # 10. Print 2 random templated prompts
    tok = AutoTokenizer.from_pretrained(cfg["models"]["q15"]["hf_id"])
    rng = np.random.default_rng(cfg["seeds"]["global"])
    r_m = mmlu_rows[int(rng.integers(0, len(mmlu_rows)))]
    r_a = arc_rows[int(rng.integers(0, len(arc_rows)))]
    p_m = build_mc_prompt(tok, r_m["subject"], r_m["question"], r_m["choices"], cfg["prompt_format"])
    p_a = build_mc_prompt(tok, "science", r_a["question"], r_a["choices"], cfg["prompt_format"])
    logger.info("Sample MMLU prompt (%s):\n%s", r_m["qid"], p_m)
    logger.info("Sample ARC prompt (%s):\n%s", r_a["qid"], p_a)
    ok10 = ("Answer with only the letter" in p_m) and ("Answer with only the letter" in p_a)
    results.append(("10. Templated prompt check", ok10, f"qids=({r_m['qid']}, {r_a['qid']})"))

    for name, ok, detail in results:
        logger.info("%s | %s | %s", "PASS" if ok else "FAIL", name, detail)
    logger.info("Validation log: %s", log_path)
    return all(ok for _, ok, _ in results)


def check_phase_3(model_tag: str) -> bool:
    """Run Phase 3 mandatory checks 1-5 on extracted MMLU and ARC outputs."""
    import json
    import numpy as np
    import pandas as pd
    import torch
    from src.common import DATA_DIR, LETTERS, RESULTS_DIR, read_jsonl
    from src.extract import get_letter_token_ids, load_model_and_tokenizer, run_single_question

    logger, log_path = setup_logging(f"validate_phase3_{model_tag}")
    cfg = load_config(CONFIG_PATH)
    rng = np.random.default_rng(cfg["seeds"]["global"])

    out_dir = RESULTS_DIR / model_tag
    prompt_format = cfg["prompt_format"]
    max_tokens = int(cfg["max_prompt_tokens"])

    model, tokenizer = load_model_and_tokenizer(model_tag, cfg, logger)
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    letter_ids = get_letter_token_ids(tokenizer, prompt_format)

    all_ok = True
    lm_convention = None

    for ds_name in ("mmlu", "arc"):
        data_file = DATA_DIR / ("mmlu.jsonl" if ds_name == "mmlu" else "arc_challenge.jsonl")
        records = sorted(read_jsonl(data_file), key=lambda x: x["qid"])
        rec_map = {r["qid"]: r for r in records}

        fwd_df = pd.read_csv(out_dir / f"forward_{ds_name}.csv")
        idx_df = pd.read_csv(out_dir / f"hidden_index_{ds_name}.csv")
        hs = np.load(out_dir / f"hidden_{ds_name}.npy", mmap_mode="r")

        n_expected = len(records)
        shape_ok = hs.shape == (n_expected, n_layers + 1, hidden_size)
        order_ok = (list(fwd_df["qid"]) == list(idx_df["qid"])) and (
            list(fwd_df["qid"]) == [r["qid"] for r in records]
        )
        logit_cols = [f"logit_{l}" for l in LETTERS]
        no_nan_logits = not np.isnan(fwd_df[logit_cols].to_numpy()).any() and not np.isinf(
            fwd_df[logit_cols].to_numpy()
        ).any()

        # Check hidden states for NaN/Inf in chunks to keep RAM low
        no_nan_hs = True
        for s in range(0, n_expected, 1000):
            chunk = np.asarray(hs[s : s + 1000])
            if np.isnan(chunk).any() or np.isinf(chunk).any():
                no_nan_hs = False
                break

        max_tok = int(fwd_df["n_prompt_tokens"].max())
        p99_tok = float(np.percentile(fwd_df["n_prompt_tokens"], 99))
        tok_ok = max_tok <= max_tokens

        # Checks 1 & 2 on 20 random questions
        sample_rows = rng.choice(n_expected, size=min(20, n_expected), replace=False)
        max_dlogit = 0.0
        direct_errs = []
        normed_errs = []
        for row_i in sample_rows:
            row_i = int(row_i)
            saved_row = fwd_df.iloc[row_i]
            rec = rec_map[saved_row["qid"]]
            live_row, _ = run_single_question(model, tokenizer, rec, letter_ids, prompt_format, max_tokens)
            saved_logits = np.array([saved_row[f"logit_{l}"] for l in LETTERS], dtype=np.float64)
            live_logits = np.array([live_row[f"logit_{l}"] for l in LETTERS], dtype=np.float64)
            max_dlogit = max(max_dlogit, float(np.max(np.abs(live_logits - saved_logits))))

            vec = torch.from_numpy(np.array(hs[row_i, -1, :])).to(device=model.device, dtype=model.dtype).unsqueeze(0)
            denom = max(float(np.linalg.norm(saved_logits)), 1e-6)
            with torch.inference_mode():
                ld = model.lm_head(vec)[0, letter_ids].float().cpu().numpy()
                ln = model.lm_head(model.model.norm(vec))[0, letter_ids].float().cpu().numpy()
            direct_errs.append(float(np.linalg.norm(ld - saved_logits) / denom))
            normed_errs.append(float(np.linalg.norm(ln - saved_logits) / denom))

        det_ok = max_dlogit < 1e-2
        max_direct = max(direct_errs)
        max_normed = max(normed_errs)
        best_rel_err = min(max_direct, max_normed)
        lm_ok = best_rel_err < 0.02
        if ds_name == "mmlu":
            lm_convention = "direct_lm_head" if max_direct <= max_normed else "norm_then_lm_head"

        ds_ok = shape_ok and order_ok and no_nan_logits and no_nan_hs and tok_ok and det_ok and lm_ok
        all_ok = all_ok and ds_ok
        logger.info(
            "[%s/%s] shape=%s (%s), order=%s, no_nan=(%s,%s), tok_max=%d (p99=%.1f, ok=%s), "
            "det_max_dlogit=%.6f (ok=%s), lm_head_rel_err=(direct=%.6f, normed=%.6f, ok=%s), acc=%.4f",
            model_tag,
            ds_name,
            hs.shape,
            shape_ok,
            order_ok,
            no_nan_logits,
            no_nan_hs,
            max_tok,
            p99_tok,
            tok_ok,
            max_dlogit,
            det_ok,
            max_direct,
            max_normed,
            lm_ok,
            float(fwd_df["correct"].mean()),
        )

    logger.info("Phase 3 validation for %s: %s (lm_convention=%s, log=%s)", model_tag, "PASS" if all_ok else "FAIL", lm_convention, log_path)
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate project phases.")
    parser.add_argument("--phase", type=int, required=True, help="Phase number (1-11)")
    parser.add_argument("--model", type=str, default="q15", help="Model tag for phase >= 3")
    args = parser.parse_args()

    if args.phase == 1:
        ok = check_phase_1()
        if not ok:
            sys.exit(1)
    elif args.phase == 2:
        ok = check_phase_2()
        if not ok:
            sys.exit(1)
    elif args.phase == 3:
        ok = check_phase_3(args.model)
        if not ok:
            sys.exit(1)
    else:
        raise NotImplementedError(f"Validation for phase {args.phase} not yet implemented.")


if __name__ == "__main__":
    main()
