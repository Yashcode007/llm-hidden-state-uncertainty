"""Phase 5: Two-turn verbal confidence extraction (Section 9.2)."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    build_verbal_prompt,
    ensure_dir,
    load_config,
    read_jsonl,
    resolve_torch_dtype,
    seed_everything,
    setup_logging,
    write_meta_json,
)

INT_RE = re.compile(r"\d{1,3}")


def parse_verbal_confidence(raw_text: str) -> tuple[float, int]:
    """Parse first integer in [0, 100] from raw text, returning (conf_in_0_1, parsed_flag)."""
    m = INT_RE.search(raw_text)
    if m is None:
        return float("nan"), 0
    val = int(m.group(0))
    val = max(0, min(100, val))
    return val / 100.0, 1


def generate_verbal_for_rows(
    model,
    tokenizer,
    rows_to_run: list[dict],
    pred_letter_map: dict[str, str],
    desc: str,
) -> list[dict]:
    """Run greedy generation (max_new_tokens=10) for verbal confidence on given records."""
    results: list[dict] = []
    device = model.device
    for rec in tqdm(rows_to_run, desc=desc):
        qid = rec["qid"]
        subj = rec["subject"] if rec["dataset"] == "mmlu" else "science"
        pred_letter = pred_letter_map[qid]
        prompt = build_verbal_prompt(tokenizer, subj, rec["question"], rec["choices"], pred_letter)
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        conf, parsed = parse_verbal_confidence(raw_text)
        results.append(
            {
                "qid": qid,
                "verbal_raw": raw_text,
                "verbal_conf": conf,
                "parsed": parsed,
            }
        )
    return results


def summarize_verbal(df: pd.DataFrame, fwd_df: pd.DataFrame, label: str, logger, rng: np.random.Generator) -> dict:
    """Log parse rate, top-10 values, 10 random outputs, and mean conf by correctness."""
    merged = df.merge(fwd_df[["qid", "correct"]], on="qid", how="left")
    parse_rate = float(df["parsed"].mean())
    parsed_vals = df.loc[df["parsed"] == 1, "verbal_conf"]
    counts = Counter(parsed_vals.tolist())
    n_parsed = int(df["parsed"].sum())
    top10 = [(val, cnt, round(cnt / max(n_parsed, 1), 4)) for val, cnt in counts.most_common(10)]

    mean_corr = float(merged.loc[(merged["parsed"] == 1) & (merged["correct"] == 1), "verbal_conf"].mean())
    mean_wrong = float(merged.loc[(merged["parsed"] == 1) & (merged["correct"] == 0), "verbal_conf"].mean())

    logger.info("[%s] n=%d, parsed=%d (%.2f%%), mean_correct=%.4f, mean_wrong=%.4f", label, len(df), n_parsed, 100 * parse_rate, mean_corr, mean_wrong)
    logger.info("[%s] top-10 parsed values (val, count, share): %s", label, top10)

    sample_idx = rng.choice(len(df), size=min(10, len(df)), replace=False)
    logger.info("[%s] 10 random raw verbal outputs:", label)
    for idx in sample_idx:
        r = df.iloc[int(idx)]
        logger.info("  %s -> raw=%r | conf=%s | parsed=%d", r["qid"], r["verbal_raw"], r["verbal_conf"], r["parsed"])

    return {
        "n": len(df),
        "n_parsed": n_parsed,
        "parse_rate": parse_rate,
        "mean_correct": mean_corr,
        "mean_wrong": mean_wrong,
        "top10": top10,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract verbal confidence (Section 9.2).")
    parser.add_argument("--model", required=True, choices=["q15", "q05"])
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"verbal_{args.model}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])
    rng = np.random.default_rng(cfg["seeds"]["global"])

    m_cfg = cfg["models"][args.model]
    dtype = resolve_torch_dtype(cfg["dtype"])
    tokenizer = AutoTokenizer.from_pretrained(m_cfg["hf_id"])
    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["hf_id"],
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation="sdpa",
    )
    model.eval()

    out_dir = ensure_dir(RESULTS_DIR / args.model)
    fwd_mmlu = pd.read_csv(out_dir / "forward_mmlu.csv")
    fwd_arc = pd.read_csv(out_dir / "forward_arc.csv")
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")

    mmlu_records = sorted(read_jsonl(DATA_DIR / "mmlu.jsonl"), key=lambda x: x["qid"])
    arc_records = sorted(
        [r for r in read_jsonl(DATA_DIR / "arc_challenge.jsonl") if r["hf_split"] == "test"],
        key=lambda x: x["qid"],
    )

    pred_mmlu = dict(zip(fwd_mmlu["qid"], fwd_mmlu["pred_letter"]))
    pred_arc = dict(zip(fwd_arc["qid"], fwd_arc["pred_letter"]))

    # Mandatory 100-question dev gate before running full MMLU
    dev_qids = set(split_df.loc[split_df["split_s42"] == "dev", "qid"])
    dev_records = [r for r in mmlu_records if r["qid"] in dev_qids]
    gate_idx = sorted(rng.choice(len(dev_records), size=100, replace=False).tolist())
    gate_records = [dev_records[i] for i in gate_idx]
    gate_qids = {r["qid"] for r in gate_records}

    gate_results = generate_verbal_for_rows(model, tokenizer, gate_records, pred_mmlu, f"Verbal gate ({args.model}, 100 dev)")
    gate_df = pd.DataFrame(gate_results)
    gate_summary = summarize_verbal(gate_df, fwd_mmlu, f"{args.model}/dev100_gate", logger, rng)
    if gate_summary["parse_rate"] < 0.80:
        raise RuntimeError(
            f"Verbal parse rate on 100 dev questions is {gate_summary['parse_rate']:.3f} < 0.80. Stopping per Phase 5."
        )

    gate_map = {r["qid"]: r for r in gate_results}
    remaining_mmlu = [r for r in mmlu_records if r["qid"] not in gate_qids]
    rest_results = generate_verbal_for_rows(model, tokenizer, remaining_mmlu, pred_mmlu, f"Verbal MMLU ({args.model})")
    all_mmlu_map = {**gate_map, **{r["qid"]: r for r in rest_results}}
    mmlu_ordered = [all_mmlu_map[r["qid"]] for r in mmlu_records]
    mmlu_df = pd.DataFrame(mmlu_ordered)[["qid", "verbal_raw", "verbal_conf", "parsed"]]
    mmlu_df.to_csv(out_dir / "verbal_mmlu.csv", index=False)
    mmlu_summary = summarize_verbal(mmlu_df, fwd_mmlu, f"{args.model}/mmlu", logger, rng)
    if mmlu_summary["parse_rate"] < 0.80:
        raise RuntimeError(f"Full MMLU verbal parse rate {mmlu_summary['parse_rate']:.3f} < 0.80.")

    arc_results = generate_verbal_for_rows(model, tokenizer, arc_records, pred_arc, f"Verbal ARC test ({args.model})")
    arc_df = pd.DataFrame(arc_results)[["qid", "verbal_raw", "verbal_conf", "parsed"]]
    arc_df.to_csv(out_dir / "verbal_arc.csv", index=False)
    arc_summary = summarize_verbal(arc_df, fwd_arc, f"{args.model}/arc_test", logger, rng)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        out_dir / "verbal_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"mmlu": len(mmlu_df), "arc_test": len(arc_df)},
        seeds=cfg["seeds"],
        extra={
            "gate_100": gate_summary,
            "mmlu_summary": mmlu_summary,
            "arc_summary": arc_summary,
            "log_file": str(log_path),
        },
    )


if __name__ == "__main__":
    main()
