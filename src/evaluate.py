"""Phase 8 (8a-8c): Main metrics, paired deltas, selective prediction, and within-subject analysis."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.common import (
    CONFIG_PATH,
    RESULTS_DIR,
    load_config,
    seed_everything,
    setup_logging,
    write_meta_json,
)
from src.metrics import (
    acc_at_coverage,
    accuracy_coverage_curve,
    bootstrap_ci,
    compute_accuracy,
    compute_ace,
    compute_aurc,
    compute_auroc,
    compute_brier,
    compute_ece,
    compute_oracle_curve,
    paired_bootstrap_delta_ci,
)

METHOD_COL_MAP = [
    ("token", "conf_token"),
    ("token_ts", "conf_token_ts"),
    ("verbal", "conf_verbal"),
    ("ptrue", "conf_ptrue"),
    ("subjprior", "conf_subjprior"),
    ("text", "conf_text"),
    ("probe", "conf_probe"),
    ("probe_shuf", "conf_probe_shuf"),
    ("probe_rand", "conf_probe_rand"),
]

CONTINUOUS_METHODS = {"token", "token_ts", "ptrue", "text", "probe"}
TIED_METHODS = {"verbal", "subjprior"}


def active_methods(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return list of (method_name, col_name) with non-missing values in df."""
    out = []
    for m_name, col in METHOD_COL_MAP:
        if col in df.columns and df[col].notna().all():
            out.append((m_name, col))
    return out


def compute_main_row(
    m_name: str,
    conf: np.ndarray,
    y: np.ndarray,
    n_bins: int,
    n_boot: int,
    boot_seed: int,
) -> dict:
    """Compute all main table metrics and bootstrap CIs for one method."""
    acc = compute_accuracy(y)
    ece, ece_lo, ece_hi = bootstrap_ci(
        y, conf, lambda c, yy: compute_ece(c, yy, n_bins=n_bins), n_resamples=n_boot, seed=boot_seed
    )
    ace = compute_ace(conf, y, n_bins=n_bins)
    brier, brier_lo, brier_hi = bootstrap_ci(y, conf, compute_brier, n_resamples=n_boot, seed=boot_seed)
    auroc, auroc_lo, auroc_hi = bootstrap_ci(y, conf, compute_auroc, n_resamples=n_boot, seed=boot_seed)
    aurc = compute_aurc(conf, y)
    acc50 = acc_at_coverage(conf, y, 0.50)
    acc80 = acc_at_coverage(conf, y, 0.80)
    return {
        "method": m_name,
        "n": int(len(y)),
        "accuracy": acc,
        "ece": ece,
        "ece_lo": ece_lo,
        "ece_hi": ece_hi,
        "ace": ace,
        "brier": brier,
        "brier_lo": brier_lo,
        "brier_hi": brier_hi,
        "auroc": auroc,
        "auroc_lo": auroc_lo,
        "auroc_hi": auroc_hi,
        "aurc": aurc,
        "acc_at_cov50": acc50,
        "acc_at_cov80": acc80,
    }


def run_8a_main_and_deltas(
    model_tag: str,
    split_seed: int,
    test_df: pd.DataFrame,
    methods: list[tuple[str, str]],
    cfg: dict,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute metrics_main and paired bootstrap deltas on test split."""
    n_bins = int(cfg["metrics"]["ece_bins"])
    n_boot = int(cfg["metrics"]["bootstrap_resamples"])
    boot_seed = int(cfg["seeds"]["bootstrap"])
    y = test_df["correct"].to_numpy(dtype=np.int64)

    rows = []
    for m_name, col in methods:
        conf = test_df[col].to_numpy(dtype=np.float64)
        rows.append(compute_main_row(m_name, conf, y, n_bins, n_boot, boot_seed))
    main_df = pd.DataFrame(rows)

    out_dir = RESULTS_DIR / model_tag
    main_df.to_csv(out_dir / f"metrics_main_s{split_seed}.csv", index=False)

    # Parsed-only verbal appendix CSV (Decision D4)
    verbal_path = out_dir / "verbal_mmlu.csv"
    if verbal_path.exists():
        v_raw = pd.read_csv(verbal_path)[["qid", "verbal_conf", "parsed"]]
        vt = test_df[["qid", "correct"]].merge(v_raw, on="qid", how="left")
        vt_parsed = vt[vt["parsed"] == 1]
        n_parsed = int(len(vt_parsed))
        parse_rate = float(n_parsed / len(vt)) if len(vt) > 0 else 0.0
        if n_parsed > 0:
            v_row = compute_main_row(
                "verbal_parsed_only",
                vt_parsed["verbal_conf"].to_numpy(dtype=np.float64),
                vt_parsed["correct"].to_numpy(dtype=np.int64),
                n_bins,
                n_boot,
                boot_seed,
            )
            v_row["n_parsed"] = n_parsed
            v_row["parse_rate"] = parse_rate
            pd.DataFrame([v_row]).to_csv(out_dir / f"verbal_parsed_only_s{split_seed}.csv", index=False)

    # Paired bootstrap deltas
    m_map = dict(methods)
    pairs = [
        ("probe", "token"),
        ("probe", "token_ts"),
        ("probe", "verbal"),
        ("probe", "ptrue"),
        ("probe", "text"),
        ("probe", "probe_rand"),
        ("text", "token"),
    ]
    delta_rows = []
    for a, b in pairs:
        if a not in m_map or b not in m_map:
            continue
        ca = test_df[m_map[a]].to_numpy(dtype=np.float64)
        cb = test_df[m_map[b]].to_numpy(dtype=np.float64)
        for metric_name, fn in [
            ("auroc", compute_auroc),
            ("ece", lambda c, yy: compute_ece(c, yy, n_bins=n_bins)),
        ]:
            d, lo, hi, sig = paired_bootstrap_delta_ci(
                y, ca, cb, fn, n_resamples=n_boot, seed=boot_seed
            )
            delta_rows.append(
                {
                    "comparison": f"{a} - {b}",
                    "metric": metric_name,
                    "delta": d,
                    "lo": lo,
                    "hi": hi,
                    "significant": sig,
                }
            )
    deltas_df = pd.DataFrame(delta_rows)
    deltas_df.to_csv(out_dir / f"deltas_s{split_seed}.csv", index=False)
    logger.info("Saved 8a metrics_main and deltas for %s (seed=%d)", model_tag, split_seed)
    return main_df, deltas_df


def run_8b_selective(
    model_tag: str,
    split_seed: int,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    methods: list[tuple[str, str]],
    cfg: dict,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Selective prediction with dev-quantile thresholds and fixed tau=0.5, plus coverage curves."""
    y_test = test_df["correct"].to_numpy(dtype=np.int64)
    accept_all_acc = float(np.mean(y_test))
    targets = [float(c) for c in cfg["metrics"]["coverage_targets"]]

    sel_rows = []
    for m_name, col in methods:
        if m_name == "probe_shuf":
            continue
        dev_conf = dev_df[col].to_numpy(dtype=np.float64)
        test_conf = test_df[col].to_numpy(dtype=np.float64)
        note = "ties" if m_name in TIED_METHODS else ""

        for c in targets:
            # Threshold selected strictly on DEV confidences
            tau = float(np.quantile(dev_conf, 1.0 - c))
            mask = test_conf >= tau
            n_acc = int(np.sum(mask))
            cov = float(n_acc / len(y_test))
            acc = float(np.mean(y_test[mask])) if n_acc > 0 else float("nan")
            sel_rows.append(
                {
                    "method": m_name,
                    "rule": f"coverage@{c:.1f}",
                    "threshold": tau,
                    "test_coverage": cov,
                    "test_accuracy": acc,
                    "n_accepted": n_acc,
                    "accept_all_accuracy": accept_all_acc,
                    "accuracy_gain": acc - accept_all_acc if n_acc > 0 else float("nan"),
                    "note": note,
                }
            )

        # Fixed tau = 0.5
        mask = test_conf >= 0.5
        n_acc = int(np.sum(mask))
        cov = float(n_acc / len(y_test))
        acc = float(np.mean(y_test[mask])) if n_acc > 0 else float("nan")
        sel_rows.append(
            {
                "method": m_name,
                "rule": "tau=0.5",
                "threshold": 0.5,
                "test_coverage": cov,
                "test_accuracy": acc,
                "n_accepted": n_acc,
                "accept_all_accuracy": accept_all_acc,
                "accuracy_gain": acc - accept_all_acc if n_acc > 0 else float("nan"),
                "note": note,
            }
        )

    sel_df = pd.DataFrame(sel_rows)
    out_dir = RESULTS_DIR / model_tag
    sel_df.to_csv(out_dir / f"selective_s{split_seed}.csv", index=False)

    # Full accuracy-coverage curves + oracle
    curve_frames = []
    for m_name, col in methods:
        covs, accs, _ = accuracy_coverage_curve(test_df[col].to_numpy(dtype=np.float64), y_test)
        curve_frames.append(pd.DataFrame({"method": m_name, "coverage": covs, "accuracy": accs}))
    o_covs, o_accs, _ = compute_oracle_curve(y_test)
    curve_frames.append(pd.DataFrame({"method": "oracle", "coverage": o_covs, "accuracy": o_accs}))

    curves_df = pd.concat(curve_frames, ignore_index=True)
    curves_df.to_csv(out_dir / f"coverage_curves_s{split_seed}.csv", index=False)
    logger.info("Saved 8b selective and coverage_curves for %s (seed=%d)", model_tag, split_seed)
    return sel_df, curves_df


def run_8c_within_subject(
    model_tag: str,
    split_seed: int,
    test_df: pd.DataFrame,
    methods: list[tuple[str, str]],
    cfg: dict,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-subject AUROC across test subjects meeting min_n and min_per_class."""
    ws_cfg = cfg["within_subject"]
    min_n = int(ws_cfg["min_n"])
    min_pc = int(ws_cfg["min_per_class"])

    subj_rows = []
    for subj, grp in test_df.groupby("subject"):
        n = len(grp)
        n_pos = int(grp["correct"].sum())
        n_neg = n - n_pos
        if n < min_n or min(n_pos, n_neg) < min_pc:
            continue
        y_s = grp["correct"].to_numpy(dtype=np.int64)
        row = {
            "subject": subj,
            "category": grp["category"].iloc[0],
            "n": n,
            "n_correct": n_pos,
            "accuracy": float(n_pos / n),
        }
        for m_name, col in methods:
            row[m_name] = compute_auroc(grp[col].to_numpy(dtype=np.float64), y_s)
        subj_rows.append(row)

    ws_df = pd.DataFrame(subj_rows).sort_values("subject").reset_index(drop=True)
    out_dir = RESULTS_DIR / model_tag
    ws_df.to_csv(out_dir / f"within_subject_s{split_seed}.csv", index=False)

    y_all = test_df["correct"].to_numpy(dtype=np.int64)
    weights = ws_df["n"].to_numpy(dtype=np.float64)
    sum_rows = []
    for m_name, col in methods:
        pooled = compute_auroc(test_df[col].to_numpy(dtype=np.float64), y_all)
        vals = ws_df[m_name].to_numpy(dtype=np.float64)
        w_mean = float(np.sum(weights * vals) / np.sum(weights))
        m_mean = float(np.mean(vals))
        sum_rows.append(
            {
                "method": m_name,
                "pooled_auroc": pooled,
                "within_auroc_weighted_mean": w_mean,
                "within_auroc_macro_mean": m_mean,
                "n_subjects_used": int(len(ws_df)),
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_dir / f"within_subject_summary_s{split_seed}.csv", index=False)

    sp_row = sum_df[sum_df["method"] == "subjprior"].iloc[0]
    assert abs(sp_row["within_auroc_weighted_mean"] - 0.5) < 1e-9, f"subjprior within AUROC != 0.5: {sp_row}"
    logger.info("Saved 8c within_subject (%d subjects) for %s (seed=%d)", len(ws_df), model_tag, split_seed)
    return ws_df, sum_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate metrics, selective prediction, and within-subject AUROC.")
    parser.add_argument("--model", required=True, choices=["q15", "q05"])
    parser.add_argument("--split_seed", type=int, default=42, choices=[42, 43, 44])
    parser.add_argument("--main-only", action="store_true", help="Only run 8a (for robustness seeds)")
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"evaluate_{args.model}_s{args.split_seed}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    scores_df = pd.read_csv(RESULTS_DIR / args.model / f"scores_s{args.split_seed}.csv")
    dev_df = scores_df[scores_df["split"] == "dev"].copy()
    test_df = scores_df[scores_df["split"] == "test"].copy()
    methods = active_methods(test_df)

    main_df, deltas_df = run_8a_main_and_deltas(args.model, args.split_seed, test_df, methods, cfg, logger)
    logger.info("Main metrics (%s s%d):\n%s", args.model, args.split_seed, main_df.to_string(index=False))

    row_counts = {"dev": len(dev_df), "test": len(test_df), "methods": len(methods)}
    if not args.main_only:
        sel_df, _ = run_8b_selective(args.model, args.split_seed, dev_df, test_df, methods, cfg, logger)
        ws_df, sum_df = run_8c_within_subject(args.model, args.split_seed, test_df, methods, cfg, logger)
        logger.info("Within-subject summary:\n%s", sum_df.to_string(index=False))
        row_counts["selective_rows"] = len(sel_df)
        row_counts["within_subjects_used"] = len(ws_df)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        RESULTS_DIR / args.model / f"evaluate_s{args.split_seed}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts=row_counts,
        seeds={"global": cfg["seeds"]["global"], "bootstrap": cfg["seeds"]["bootstrap"], "split_seed": args.split_seed},
        extra={"log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
