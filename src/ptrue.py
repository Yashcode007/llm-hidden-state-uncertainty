"""Phase 5 (P1): P(True) confidence extraction (Section 9.3)."""

from __future__ import annotations

import argparse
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
    build_ptrue_prompt,
    ensure_dir,
    load_config,
    read_jsonl,
    resolve_torch_dtype,
    seed_everything,
    setup_logging,
    write_meta_json,
)


def resolve_true_false_ids(tokenizer, logger) -> tuple[int, int]:
    """Resolve single token IDs (or first sub-token if multi-token) for 'True' and 'False'."""
    t_ids = tokenizer.encode("True", add_special_tokens=False)
    f_ids = tokenizer.encode("False", add_special_tokens=False)
    if len(t_ids) != 1:
        logger.warning("'True' tokenized to %s; using first sub-token %d", t_ids, t_ids[0])
    if len(f_ids) != 1:
        logger.warning("'False' tokenized to %s; using first sub-token %d", f_ids, f_ids[0])
    logger.info("P(True) token IDs: True=%d (%s), False=%d (%s)", t_ids[0], repr(tokenizer.decode([t_ids[0]])), f_ids[0], repr(tokenizer.decode([f_ids[0]])))
    return int(t_ids[0]), int(f_ids[0])


def run_ptrue(
    model,
    tokenizer,
    records: list[dict],
    fwd_df: pd.DataFrame,
    true_id: int,
    false_id: int,
    desc: str,
) -> pd.DataFrame:
    """Compute logit_true, logit_false, and conf_ptrue for each question."""
    pred_map = dict(zip(fwd_df["qid"], fwd_df["pred_letter"]))
    pred_idx_map = dict(zip(fwd_df["qid"], fwd_df["pred_idx"]))
    device = model.device
    rows = []

    for rec in tqdm(records, desc=desc):
        qid = rec["qid"]
        subj = rec["subject"] if rec["dataset"] == "mmlu" else "science"
        pred_letter = pred_map[qid]
        pred_idx = int(pred_idx_map[qid])
        pred_choice_text = rec["choices"][pred_idx]
        prompt = build_ptrue_prompt(tokenizer, subj, rec["question"], rec["choices"], pred_letter, pred_choice_text)
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            out = model(**inputs, use_cache=False)
        last_logits = out.logits[0, -1, :].float()
        lt = float(last_logits[true_id].item())
        lf = float(last_logits[false_id].item())
        mx = max(lt, lf)
        et, ef = np.exp(lt - mx), np.exp(lf - mx)
        conf_ptrue = float(et / (et + ef))
        rows.append(
            {
                "qid": qid,
                "logit_true": lt,
                "logit_false": lf,
                "conf_ptrue": conf_ptrue,
            }
        )
    return pd.DataFrame(rows)[["qid", "logit_true", "logit_false", "conf_ptrue"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract P(True) confidence (Section 9.3).")
    parser.add_argument("--model", required=True, choices=["q15", "q05"])
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"ptrue_{args.model}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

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

    true_id, false_id = resolve_true_false_ids(tokenizer, logger)
    out_dir = ensure_dir(RESULTS_DIR / args.model)

    fwd_mmlu = pd.read_csv(out_dir / "forward_mmlu.csv")
    fwd_arc = pd.read_csv(out_dir / "forward_arc.csv")

    mmlu_records = sorted(read_jsonl(DATA_DIR / "mmlu.jsonl"), key=lambda x: x["qid"])
    arc_records = sorted(
        [r for r in read_jsonl(DATA_DIR / "arc_challenge.jsonl") if r["hf_split"] == "test"],
        key=lambda x: x["qid"],
    )

    df_mmlu = run_ptrue(model, tokenizer, mmlu_records, fwd_mmlu, true_id, false_id, f"P(True) MMLU ({args.model})")
    df_mmlu.to_csv(out_dir / "ptrue_mmlu.csv", index=False)

    df_arc = run_ptrue(model, tokenizer, arc_records, fwd_arc, true_id, false_id, f"P(True) ARC test ({args.model})")
    df_arc.to_csv(out_dir / "ptrue_arc.csv", index=False)

    m_merged = df_mmlu.merge(fwd_mmlu[["qid", "correct"]], on="qid", how="left")
    a_merged = df_arc.merge(fwd_arc[["qid", "correct"]], on="qid", how="left")
    mmlu_stats = {
        "mean_correct": float(m_merged.loc[m_merged["correct"] == 1, "conf_ptrue"].mean()),
        "mean_wrong": float(m_merged.loc[m_merged["correct"] == 0, "conf_ptrue"].mean()),
    }
    arc_stats = {
        "mean_correct": float(a_merged.loc[a_merged["correct"] == 1, "conf_ptrue"].mean()),
        "mean_wrong": float(a_merged.loc[a_merged["correct"] == 0, "conf_ptrue"].mean()),
    }
    logger.info("MMLU P(True) %s", mmlu_stats)
    logger.info("ARC test P(True) %s", arc_stats)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        out_dir / "ptrue_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"mmlu": len(df_mmlu), "arc_test": len(df_arc)},
        seeds=cfg["seeds"],
        extra={
            "true_token_id": true_id,
            "false_token_id": false_id,
            "mmlu_stats": mmlu_stats,
            "arc_stats": arc_stats,
            "log_file": str(log_path),
        },
    )


if __name__ == "__main__":
    main()
