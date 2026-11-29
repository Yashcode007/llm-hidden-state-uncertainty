"""Phase 6: Temperature scaling fitted on dev split only (Section 11.6)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.common import (
    CONFIG_PATH,
    LETTERS,
    RESULTS_DIR,
    SPLITS_DIR,
    load_config,
    seed_everything,
    setup_logging,
    write_meta_json,
)
from src.metrics import (
    compute_accuracy,
    compute_ece,
    compute_nll,
    fit_temperature,
    softmax_logits,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit temperature scaling on dev split and apply to MMLU/ARC.")
    parser.add_argument("--model", required=True, choices=["q15", "q05"])
    parser.add_argument("--split_seed", type=int, default=42, choices=[42, 43, 44])
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"calibrate_{args.model}_s{args.split_seed}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    out_dir = RESULTS_DIR / args.model
    fwd_mmlu = pd.read_csv(out_dir / "forward_mmlu.csv")
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    split_col = f"split_s{args.split_seed}"
    merged = fwd_mmlu.merge(split_df[["qid", split_col]], on="qid", how="left")
    assert merged[split_col].isna().sum() == 0, "Missing split assignments!"

    # Select DEV rows ONLY for fitting T
    dev_mask = merged[split_col] == "dev"
    logit_cols = [f"logit_{l}" for l in LETTERS]
    dev_logits = merged.loc[dev_mask, logit_cols].to_numpy(dtype=np.float64)
    dev_gold = merged.loc[dev_mask, "answer_idx"].to_numpy(dtype=np.int64)
    dev_y = merged.loc[dev_mask, "correct"].to_numpy(dtype=np.int64)
    dev_conf_before = merged.loc[dev_mask, "conf_token"].to_numpy(dtype=np.float64)

    T = fit_temperature(dev_logits, dev_gold)
    n_bins = int(cfg["metrics"]["ece_bins"])
    dev_probs_after = softmax_logits(dev_logits, temperature=T)
    dev_conf_after = np.max(dev_probs_after, axis=1)

    dev_nll_before = compute_nll(dev_logits, dev_gold, temperature=1.0)
    dev_nll_after = compute_nll(dev_logits, dev_gold, temperature=T)
    dev_ece_before = compute_ece(dev_conf_before, dev_y, n_bins=n_bins)
    dev_ece_after = compute_ece(dev_conf_after, dev_y, n_bins=n_bins)

    # Apply fitted T to all MMLU rows (no argmax change)
    all_logits = merged[logit_cols].to_numpy(dtype=np.float64)
    all_probs_ts = softmax_logits(all_logits, temperature=T)
    all_conf_ts = np.max(all_probs_ts, axis=1)
    argmax_before = np.argmax(all_logits, axis=1)
    argmax_after = np.argmax(all_logits / T, axis=1)
    assert np.array_equal(argmax_before, argmax_after), "Temperature scaling altered argmax!"
    assert np.array_equal(argmax_before, merged["pred_idx"].to_numpy(dtype=int))

    acc_before = compute_accuracy(merged["correct"].to_numpy())
    acc_after = compute_accuracy((argmax_after == merged["answer_idx"].to_numpy()).astype(int))
    assert acc_before == acc_after

    cal_df = pd.DataFrame({"qid": merged["qid"], "conf_token_ts": all_conf_ts})
    cal_csv_path = out_dir / f"calibration_s{args.split_seed}.csv"
    cal_df.to_csv(cal_csv_path, index=False)

    # Also apply T (from MMLU dev) to ARC if forward_arc.csv exists
    arc_csv_path = out_dir / "forward_arc.csv"
    if arc_csv_path.exists():
        fwd_arc = pd.read_csv(arc_csv_path)
        arc_logits = fwd_arc[logit_cols].to_numpy(dtype=np.float64)
        arc_probs_ts = softmax_logits(arc_logits, temperature=T)
        arc_conf_ts = np.max(arc_probs_ts, axis=1)
        assert np.array_equal(np.argmax(arc_logits, axis=1), np.argmax(arc_logits / T, axis=1))
        pd.DataFrame({"qid": fwd_arc["qid"], "conf_token_ts": arc_conf_ts}).to_csv(
            out_dir / f"calibration_arc_s{args.split_seed}.csv", index=False
        )

    summary = {
        "model": args.model,
        "split_seed": args.split_seed,
        "n_dev": int(dev_mask.sum()),
        "T": T,
        "dev_nll_before": dev_nll_before,
        "dev_nll_after": dev_nll_after,
        "dev_ece_before": dev_ece_before,
        "dev_ece_after": dev_ece_after,
        "mmlu_accuracy_unchanged": True,
        "mmlu_accuracy": acc_before,
    }
    json_path = out_dir / f"calibration_s{args.split_seed}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Calibration summary: %s", json.dumps(summary, indent=2))

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        out_dir / f"calibration_s{args.split_seed}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"dev_fit": int(dev_mask.sum()), "mmlu_total": len(cal_df)},
        seeds={"global": cfg["seeds"]["global"], "split_seed": args.split_seed},
        extra={"T": T, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
