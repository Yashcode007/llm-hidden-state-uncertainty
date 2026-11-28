"""Phase 2: Download MMLU and ARC-Challenge, clean, and create frozen splits."""

from __future__ import annotations

import hashlib
import io
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    LETTERS,
    MMLU_SUBJECT_TO_CATEGORY,
    SPLITS_DIR,
    build_mc_prompt,
    ensure_dir,
    load_config,
    seed_everything,
    setup_logging,
    sha256_file,
    write_jsonl,
    write_meta_json,
)

NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}


def build_mmlu_records(logger) -> list[dict]:
    """Load MMLU test pool (14,042 questions) and map subjects to categories."""
    logger.info("Loading cais/mmlu (config='all', split='test')...")
    ds = load_dataset("cais/mmlu", "all", split="test")

    records: list[dict] = []
    for idx, row in enumerate(ds):
        subject = row["subject"]
        if subject not in MMLU_SUBJECT_TO_CATEGORY:
            raise KeyError(f"Unmapped MMLU subject: {subject}")
        category = MMLU_SUBJECT_TO_CATEGORY[subject]
        choices = list(row["choices"])
        if len(choices) != 4:
            raise ValueError(f"MMLU row {idx} has {len(choices)} choices")
        ans_idx = int(row["answer"])
        if ans_idx not in (0, 1, 2, 3):
            raise ValueError(f"MMLU row {idx} invalid answer index: {ans_idx}")
        records.append(
            {
                "qid": f"mmlu-{idx:05d}",
                "dataset": "mmlu",
                "subject": subject,
                "category": category,
                "question": row["question"],
                "choices": choices,
                "answer_idx": ans_idx,
                "answer_letter": LETTERS[ans_idx],
            }
        )

    assert len(records) == 14042, f"Expected 14042 MMLU rows, got {len(records)}"
    subjects = {r["subject"] for r in records}
    assert len(subjects) == 57, f"Expected 57 subjects, got {len(subjects)}"
    return records


def build_arc_records(logger) -> tuple[list[dict], dict]:
    """Load ARC-Challenge train/validation/test, keep 4-option rows, map 1-4 -> A-D."""
    logger.info("Loading allenai/ai2_arc (config='ARC-Challenge')...")
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    records: list[dict] = []
    stats: dict[str, dict] = {}
    numeric_examples: list[dict] = []

    for hf_split in ("train", "validation", "test"):
        split_ds = ds[hf_split]
        n_before = len(split_ds)
        n_dropped = 0
        n_numeric_mapped = 0

        for row in split_ds:
            orig_labels = list(row["choices"]["label"])
            orig_texts = list(row["choices"]["text"])
            n_orig = len(orig_labels)
            if n_orig != 4 or len(orig_texts) != 4:
                n_dropped += 1
                continue

            orig_key = str(row["answerKey"]).strip()
            was_numeric = any(lbl in NUM_TO_LETTER for lbl in orig_labels) or (orig_key in NUM_TO_LETTER)
            mapped_labels = [NUM_TO_LETTER.get(str(lbl).strip(), str(lbl).strip()) for lbl in orig_labels]
            mapped_key = NUM_TO_LETTER.get(orig_key, orig_key)

            if set(mapped_labels) != set(LETTERS) or mapped_key not in LETTERS:
                n_dropped += 1
                continue

            # Order choices strictly as A, B, C, D
            label_to_text = dict(zip(mapped_labels, orig_texts))
            ordered_choices = [label_to_text[ltr] for ltr in LETTERS]
            ans_idx = LETTERS.index(mapped_key)

            if was_numeric:
                n_numeric_mapped += 1
                if len(numeric_examples) < 10:
                    numeric_examples.append(
                        {
                            "qid": f"arc-{hf_split}-{row['id']}",
                            "hf_split": hf_split,
                            "orig_labels": orig_labels,
                            "orig_answerKey": orig_key,
                            "mapped_answer_letter": mapped_key,
                            "question": row["question"],
                        }
                    )

            records.append(
                {
                    "qid": f"arc-{hf_split}-{row['id']}",
                    "dataset": "arc",
                    "hf_split": hf_split,
                    "question": row["question"],
                    "choices": ordered_choices,
                    "answer_idx": ans_idx,
                    "answer_letter": mapped_key,
                    "n_choices_original": n_orig,
                }
            )

        n_after = n_before - n_dropped
        stats[hf_split] = {
            "before": n_before,
            "after": n_after,
            "dropped": n_dropped,
            "numeric_mapped": n_numeric_mapped,
        }
        logger.info(
            "ARC %s: before=%d, after=%d, dropped=%d, numeric_mapped=%d",
            hf_split,
            n_before,
            n_after,
            n_dropped,
            n_numeric_mapped,
        )

    return records, {"per_split": stats, "numeric_examples": numeric_examples}


def assign_splits_for_seed(mmlu_records: list[dict], seed: int, train_frac: float, dev_frac: float) -> dict[str, str]:
    """Within each subject, shuffle qids with default_rng(seed) and assign floor(0.6n)/floor(0.2n)/rest."""
    rng = np.random.default_rng(seed)
    by_subject: dict[str, list[str]] = {}
    for r in mmlu_records:
        by_subject.setdefault(r["subject"], []).append(r["qid"])

    assignments: dict[str, str] = {}
    for subj in sorted(by_subject.keys()):
        qids = sorted(by_subject[subj])
        perm = rng.permutation(len(qids))
        n = len(qids)
        n_train = math.floor(train_frac * n)
        n_dev = math.floor(dev_frac * n)
        for pos, idx in enumerate(perm):
            qid = qids[idx]
            if pos < n_train:
                assignments[qid] = "train"
            elif pos < n_train + n_dev:
                assignments[qid] = "dev"
            else:
                assignments[qid] = "test"
    return assignments


def main() -> None:
    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging("data")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    mmlu_records = build_mmlu_records(logger)
    arc_records, arc_stats = build_arc_records(logger)

    ensure_dir(DATA_DIR)
    ensure_dir(SPLITS_DIR)

    mmlu_path = write_jsonl(DATA_DIR / "mmlu.jsonl", mmlu_records)
    arc_path = write_jsonl(DATA_DIR / "arc_challenge.jsonl", arc_records)

    train_frac = float(cfg["split_fracs"]["train"])
    dev_frac = float(cfg["split_fracs"]["dev"])
    s42 = assign_splits_for_seed(mmlu_records, cfg["seeds"]["main_split"], train_frac, dev_frac)
    s43 = assign_splits_for_seed(mmlu_records, cfg["seeds"]["robustness_splits"][0], train_frac, dev_frac)
    s44 = assign_splits_for_seed(mmlu_records, cfg["seeds"]["robustness_splits"][1], train_frac, dev_frac)

    rows = []
    for r in sorted(mmlu_records, key=lambda x: x["qid"]):
        qid = r["qid"]
        rows.append(
            {
                "qid": qid,
                "subject": r["subject"],
                "category": r["category"],
                "split_s42": s42[qid],
                "split_s43": s43[qid],
                "split_s44": s44[qid],
            }
        )
    split_df = pd.DataFrame(
        rows, columns=["qid", "subject", "category", "split_s42", "split_s43", "split_s44"]
    )

    csv_buf = io.StringIO()
    split_df.to_csv(csv_buf, index=False, lineterminator="\n")
    csv_bytes = csv_buf.getvalue().encode("utf-8")
    new_sha = hashlib.sha256(csv_bytes).hexdigest()

    split_path = SPLITS_DIR / "split_assignments.csv"
    if split_path.exists():
        old_sha = sha256_file(split_path)
        if old_sha != new_sha:
            raise RuntimeError(
                f"split_assignments.csv hash mismatch! existing={old_sha}, new={new_sha}. Refusing to overwrite."
            )
        logger.info("split_assignments.csv already exists with identical SHA-256: %s", old_sha)
    else:
        split_path.write_bytes(csv_bytes)
        logger.info("Wrote %s (SHA-256: %s)", split_path, new_sha)

    # Check expected counts (Section 8.3 & 8.4)
    cat_counts = Counter(split_df["category"])
    expected_cats = {"STEM": 3018, "humanities": 4705, "social_sciences": 3077, "other": 3242}
    if dict(cat_counts) != expected_cats:
        logger.warning("Category counts differ! actual=%s vs expected=%s", dict(cat_counts), expected_cats)
    else:
        logger.info("MMLU category counts match Section 8.3: %s", dict(cat_counts))

    prof_law_n = int((split_df["subject"] == "professional_law").sum())
    logger.info("professional_law count: %d", prof_law_n)

    for col in ("split_s42", "split_s43", "split_s44"):
        sc = dict(Counter(split_df[col]))
        assert sc == {"train": 8406, "dev": 2792, "test": 2844}, f"{col} counts mismatch: {sc}"
        logger.info("%s split counts: %s", col, sc)

    ct = pd.crosstab(split_df["category"], split_df["split_s42"])[["train", "dev", "test"]]
    logger.info("Per-category x split_s42 counts:\n%s", ct.to_string())
    expected_ct = {
        "STEM": (1807, 600, 611),
        "humanities": (2817, 936, 952),
        "social_sciences": (1842, 612, 623),
        "other": (1940, 644, 658),
    }
    for cat, (tr, dv, te) in expected_ct.items():
        actual = (int(ct.loc[cat, "train"]), int(ct.loc[cat, "dev"]), int(ct.loc[cat, "test"]))
        assert actual == (tr, dv, te), f"{cat} split mismatch: {actual} vs {(tr, dv, te)}"

    mmlu_letters = dict(sorted(Counter(r["answer_letter"] for r in mmlu_records).items()))
    expected_letters = {"A": 3222, "B": 3462, "C": 3582, "D": 3776}
    assert mmlu_letters == expected_letters, f"MMLU letters mismatch: {mmlu_letters}"
    logger.info("MMLU gold-letter distribution: %s", mmlu_letters)

    arc_letters = dict(sorted(Counter(r["answer_letter"] for r in arc_records).items()))
    logger.info("ARC gold-letter distribution (n=%d): %s", len(arc_records), arc_letters)

    # Print 3 random formatted prompts from each dataset
    tok = AutoTokenizer.from_pretrained(cfg["models"]["q15"]["hf_id"])
    rng = np.random.default_rng(cfg["seeds"]["global"])
    logger.info("=== 3 random MMLU prompts (Section 9.1) ===")
    for idx in rng.choice(len(mmlu_records), size=3, replace=False):
        r = mmlu_records[int(idx)]
        p = build_mc_prompt(tok, r["subject"], r["question"], r["choices"], cfg["prompt_format"])
        logger.info("[MMLU %s | gold=%s]\n%s", r["qid"], r["answer_letter"], p)

    logger.info("=== 3 random ARC prompts (Section 9.1) ===")
    for idx in rng.choice(len(arc_records), size=3, replace=False):
        r = arc_records[int(idx)]
        p = build_mc_prompt(tok, "science", r["question"], r["choices"], cfg["prompt_format"])
        logger.info("[ARC %s | gold=%s]\n%s", r["qid"], r["answer_letter"], p)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        DATA_DIR / "data_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={
            "mmlu": len(mmlu_records),
            "arc_total": len(arc_records),
            "arc_per_split": arc_stats["per_split"],
        },
        seeds={
            "global": cfg["seeds"]["global"],
            "main_split": cfg["seeds"]["main_split"],
            "robustness_splits": cfg["seeds"]["robustness_splits"],
        },
        extra={
            "split_assignments_sha256": new_sha,
            "mmlu_category_counts": dict(cat_counts),
            "mmlu_gold_letters": mmlu_letters,
            "arc_gold_letters": arc_letters,
            "arc_numeric_examples": arc_stats["numeric_examples"][:5],
            "log_file": str(log_path),
        },
    )
    logger.info("Phase 2 data preparation complete: %s, %s, %s", mmlu_path, arc_path, split_path)


if __name__ == "__main__":
    main()
