"""Phase 9: Quantitative analyses, breakdowns, confident errors, disagreement, and random examples."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    EXAMPLES_DIR,
    LETTERS,
    RESULTS_DIR,
    ensure_dir,
    load_config,
    read_jsonl,
    seed_everything,
    setup_logging,
    write_meta_json,
)
from src.metrics import compute_accuracy, compute_auroc, compute_ece


def run_confident_errors(test_df: pd.DataFrame, logger) -> pd.DataFrame:
    """Section 14.1: Confident-error catch rate and flag precision."""
    high_err_mask = (test_df["conf_token"] >= 0.8) & (test_df["correct"] == 0)
    n_conf_err = int(high_err_mask.sum())
    wrong_mask = test_df["correct"] == 0

    candidates = ["probe", "text", "verbal", "token_ts", "ptrue"]
    rows = []
    for m in candidates:
        col = f"conf_{m}"
        if col not in test_df.columns or test_df[col].isna().any():
            continue
        flagged = test_df[col] < 0.5
        n_caught = int((high_err_mask & flagged).sum())
        n_flagged = int(flagged.sum())
        n_flagged_wrong = int((flagged & wrong_mask).sum())
        rows.append(
            {
                "method": m,
                "n_confident_errors": n_conf_err,
                "n_caught": n_caught,
                "catch_rate": float(n_caught / n_conf_err) if n_conf_err > 0 else float("nan"),
                "n_flagged": n_flagged,
                "n_flagged_wrong": n_flagged_wrong,
                "flag_precision": float(n_flagged_wrong / n_flagged) if n_flagged > 0 else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    logger.info("Confident-error catch rate (n_conf_err=%d):\n%s", n_conf_err, df.to_string(index=False))
    return df


def run_breakdowns(test_df: pd.DataFrame, records_map: dict[str, dict], cfg: dict, logger) -> pd.DataFrame:
    """Section 14.2: AUROC and ECE of token vs probe by category, length quartile, and negation."""
    n_bins = int(cfg["metrics"]["ece_bins"])
    neg_kws = cfg["negation_keywords"]
    neg_pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in neg_kws) + r")\b")

    df = test_df.copy()
    df["q_len"] = df["qid"].map(lambda q: len(records_map[q]["question"].strip()))
    df["has_negation"] = df["qid"].map(
        lambda q: int(
            bool(
                neg_pat.search(
                    records_map[q]["question"].strip()
                    + " "
                    + " ".join(c.strip() for c in records_map[q]["choices"])
                )
            )
        )
    )
    # Quartiles of question character length on test
    df["length_quartile"] = pd.qcut(df["q_len"], q=4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])

    rows = []

    def add_group(g_type: str, g_val: str, sub: pd.DataFrame) -> None:
        y = sub["correct"].to_numpy(dtype=np.int64)
        p_tok = sub["conf_token"].to_numpy(dtype=np.float64)
        p_prb = sub["conf_probe"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "group_type": g_type,
                "group_value": g_val,
                "n": int(len(sub)),
                "accuracy": compute_accuracy(y),
                "auroc_token": compute_auroc(p_tok, y),
                "ece_token": compute_ece(p_tok, y, n_bins=n_bins),
                "auroc_probe": compute_auroc(p_prb, y),
                "ece_probe": compute_ece(p_prb, y, n_bins=n_bins),
            }
        )

    for cat in ("STEM", "humanities", "social_sciences", "other"):
        add_group("category", cat, df[df["category"] == cat])
    for q_lbl in ("Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"):
        add_group("length_quartile", q_lbl, df[df["length_quartile"] == q_lbl])
    for neg_val, neg_lbl in ((0, "absent"), (1, "present")):
        add_group("negation", neg_lbl, df[df["has_negation"] == neg_val])

    out = pd.DataFrame(rows)
    logger.info("Breakdowns:\n%s", out.to_string(index=False))
    return out


def run_disagreement(dev_df: pd.DataFrame, test_df: pd.DataFrame, logger) -> pd.DataFrame:
    """Section 14.3: 2x2 disagreement table using dev medians."""
    tok_med = float(dev_df["conf_token"].median())
    prb_med = float(dev_df["conf_probe"].median())

    rows = []
    n_test = len(test_df)
    for tok_high in (True, False):
        for prb_high in (True, False):
            m_tok = (test_df["conf_token"] >= tok_med) if tok_high else (test_df["conf_token"] < tok_med)
            m_prb = (test_df["conf_probe"] >= prb_med) if prb_high else (test_df["conf_probe"] < prb_med)
            sub = test_df[m_tok & m_prb]
            n = int(len(sub))
            n_corr = int(sub["correct"].sum())
            rows.append(
                {
                    "token_level": "high" if tok_high else "low",
                    "probe_level": "high" if prb_high else "low",
                    "token_dev_median": tok_med,
                    "probe_dev_median": prb_med,
                    "n": n,
                    "share": float(n / n_test),
                    "n_correct": n_corr,
                    "accuracy": float(n_corr / n) if n > 0 else float("nan"),
                }
            )
    out = pd.DataFrame(rows)
    logger.info("Disagreement 2x2:\n%s", out.to_string(index=False))
    return out


def run_letter_bias(fwd_mmlu: pd.DataFrame, test_qids: set[str], logger) -> pd.DataFrame:
    """Section 14.4: Predicted vs gold letter distribution and accuracy by gold letter."""
    rows = []
    for scope, sub in [("test", fwd_mmlu[fwd_mmlu["qid"].isin(test_qids)]), ("all_mmlu", fwd_mmlu)]:
        n = len(sub)
        for idx, ltr in enumerate(LETTERS):
            gold_m = sub["answer_idx"] == idx
            pred_m = sub["pred_idx"] == idx
            n_gold = int(gold_m.sum())
            n_pred = int(pred_m.sum())
            acc_gold = float(sub.loc[gold_m, "correct"].mean()) if n_gold > 0 else float("nan")
            rows.append(
                {
                    "scope": scope,
                    "letter": ltr,
                    "n_gold": n_gold,
                    "gold_share": float(n_gold / n),
                    "n_pred": n_pred,
                    "pred_share": float(n_pred / n),
                    "accuracy_on_gold_letter": acc_gold,
                }
            )
    out = pd.DataFrame(rows)
    logger.info("Letter bias:\n%s", out.to_string(index=False))
    return out


def run_random_examples(
    test_df: pd.DataFrame,
    fwd_mmlu: pd.DataFrame,
    records_map: dict[str, dict],
    seed: int,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Section 14.5: Sample up to 8 test questions per group with seed 0 and record group sizes."""
    df = test_df.merge(fwd_mmlu[["qid", "pred_letter", "answer_idx"]], on="qid", how="left")
    groups = {
        "a_probe_catches_error": (df["conf_token"] >= 0.8) & (df["correct"] == 0) & (df["conf_probe"] < 0.5),
        "b_both_fooled": (df["conf_token"] >= 0.8) & (df["correct"] == 0) & (df["conf_probe"] >= 0.5),
        "c_probe_rescues": (df["conf_token"] < 0.5) & (df["correct"] == 1) & (df["conf_probe"] >= 0.5),
        "d_verbal_overconfident_wrong": (df["conf_verbal"] >= 0.9) & (df["correct"] == 0),
    }
    rng = np.random.default_rng(seed)

    size_rows = []
    example_rows = []
    n_test = len(df)
    for g_name, mask in groups.items():
        sub = df[mask].sort_values("qid").reset_index(drop=True)
        n_grp = int(len(sub))
        k = min(8, n_grp)
        size_rows.append(
            {
                "group": g_name,
                "n_in_test": n_grp,
                "share_of_test": float(n_grp / n_test),
                "n_sampled": k,
            }
        )
        if k > 0:
            chosen = sorted(rng.choice(n_grp, size=k, replace=False).tolist())
            for idx in chosen:
                r = sub.iloc[idx]
                rec = records_map[r["qid"]]
                example_rows.append(
                    {
                        "group": g_name,
                        "qid": r["qid"],
                        "subject": r["subject"],
                        "question": rec["question"].strip(),
                        "choices": " | ".join(f"{l}. {c.strip()}" for l, c in zip(LETTERS, rec["choices"])),
                        "gold": LETTERS[int(r["answer_idx"])],
                        "pred": r["pred_letter"],
                        "conf_token": float(r["conf_token"]),
                        "conf_token_ts": float(r["conf_token_ts"]),
                        "conf_verbal": float(r["conf_verbal"]),
                        "conf_probe": float(r["conf_probe"]),
                        "conf_text": float(r["conf_text"]),
                    }
                )
    ex_df = pd.DataFrame(example_rows)
    sz_df = pd.DataFrame(size_rows)
    logger.info("Example group sizes (n_test=%d):\n%s", n_test, sz_df.to_string(index=False))
    return ex_df, sz_df


def run_verbal_distribution(test_df: pd.DataFrame, verbal_mmlu: pd.DataFrame, logger) -> tuple[pd.DataFrame, dict]:
    """Section 14.6: Top 10 most common verbal values on test and correlation with correctness."""
    vt = test_df[["qid", "correct"]].merge(verbal_mmlu[["qid", "verbal_conf", "parsed"]], on="qid", how="left")
    vp = vt[vt["parsed"] == 1].copy()
    n_parsed = len(vp)
    counts = Counter(vp["verbal_conf"].tolist())
    rows = []
    for val, cnt in counts.most_common(10):
        sub = vp[vp["verbal_conf"] == val]
        rows.append(
            {
                "verbal_conf": float(val),
                "count": int(cnt),
                "share": float(cnt / n_parsed) if n_parsed > 0 else 0.0,
                "accuracy": float(sub["correct"].mean()),
            }
        )
    r_p, p_p = pearsonr(vp["verbal_conf"], vp["correct"])
    r_s, p_s = spearmanr(vp["verbal_conf"], vp["correct"])
    corr_stats = {
        "n_test": int(len(vt)),
        "n_parsed_test": int(n_parsed),
        "parse_rate_test": float(n_parsed / len(vt)),
        "pearson_r": float(r_p),
        "pearson_p": float(p_p),
        "spearman_r": float(r_s),
        "spearman_p": float(p_s),
    }
    dist_df = pd.DataFrame(rows)
    logger.info("Verbal test distribution stats: %s\n%s", corr_stats, dist_df.to_string(index=False))
    return dist_df, corr_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 9 quantitative analysis and example sampling.")
    parser.add_argument("--model", default="q15", choices=["q15"])
    parser.add_argument("--split_seed", type=int, default=42)
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"analysis_{args.model}_s{args.split_seed}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    out_dir = RESULTS_DIR / args.model
    scores_df = pd.read_csv(out_dir / f"scores_s{args.split_seed}.csv")
    dev_df = scores_df[scores_df["split"] == "dev"].copy()
    test_df = scores_df[scores_df["split"] == "test"].copy()

    fwd_mmlu = pd.read_csv(out_dir / "forward_mmlu.csv")
    verbal_mmlu = pd.read_csv(out_dir / "verbal_mmlu.csv")
    records = read_jsonl(DATA_DIR / "mmlu.jsonl")
    records_map = {r["qid"]: r for r in records}

    ce_df = run_confident_errors(test_df, logger)
    ce_df.to_csv(out_dir / f"confident_errors_s{args.split_seed}.csv", index=False)

    bd_df = run_breakdowns(test_df, records_map, cfg, logger)
    bd_df.to_csv(out_dir / f"breakdowns_s{args.split_seed}.csv", index=False)

    dis_df = run_disagreement(dev_df, test_df, logger)
    dis_df.to_csv(out_dir / f"disagreement_s{args.split_seed}.csv", index=False)

    lb_df = run_letter_bias(fwd_mmlu, set(test_df["qid"]), logger)
    lb_df.to_csv(out_dir / f"letter_bias_s{args.split_seed}.csv", index=False)

    ensure_dir(EXAMPLES_DIR)
    ex_df, sz_df = run_random_examples(test_df, fwd_mmlu, records_map, int(cfg["seeds"]["global"]), logger)
    ex_df.to_csv(EXAMPLES_DIR / f"examples_s{args.split_seed}.csv", index=False)
    sz_df.to_csv(out_dir / f"example_group_sizes_s{args.split_seed}.csv", index=False)

    vdist_df, vcorr = run_verbal_distribution(test_df, verbal_mmlu, logger)
    vdist_df.to_csv(out_dir / f"verbal_dist_s{args.split_seed}.csv", index=False)
    (out_dir / f"verbal_corr_s{args.split_seed}.json").write_text(json.dumps(vcorr, indent=2), encoding="utf-8")

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        out_dir / f"analysis_s{args.split_seed}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={
            "confident_errors": len(ce_df),
            "breakdowns": len(bd_df),
            "disagreement": len(dis_df),
            "examples": len(ex_df),
        },
        seeds={"global": cfg["seeds"]["global"], "split_seed": args.split_seed},
        extra={"verbal_corr": vcorr, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
