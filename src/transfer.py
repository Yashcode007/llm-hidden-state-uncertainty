"""Phase 8 (8d-8e): 4x4 MMLU category transfer and MMLU -> ARC transfer."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    LETTERS,
    RESULTS_DIR,
    SPLITS_DIR,
    load_config,
    read_jsonl,
    seed_everything,
    setup_logging,
    write_meta_json,
)
from src.metrics import (
    bootstrap_ci,
    compute_accuracy,
    compute_aurc,
    compute_auroc,
    compute_brier,
    compute_ece,
    fit_temperature,
    softmax_logits,
)
from src.text_baseline import build_text_and_numeric_df, fit_and_predict_text_baseline

CATEGORIES = ("STEM", "humanities", "social_sciences", "other")


def _fit_probe_layer_transfer(
    hidden_path_str: str,
    layer: int,
    train_idx: np.ndarray,
    dev_idx: np.ndarray,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    c_grid: list[float],
    max_iter: int,
    seed: int,
) -> dict:
    """Fit LR across C_grid at one layer for transfer selection on source dev."""
    hs = np.load(hidden_path_str, mmap_mode="r")
    X_layer = np.asarray(hs[:, layer, :], dtype=np.float32)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_layer[train_idx])
    X_dv = scaler.transform(X_layer[dev_idx])

    best_C = None
    best_auc = -1.0
    for C in sorted(float(c) for c in c_grid):
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, class_weight=None, random_state=seed)
        clf.fit(X_tr, y_train)
        auc = compute_auroc(clf.predict_proba(X_dv)[:, 1], y_dev)
        if auc > best_auc:
            best_auc = auc
            best_C = C
    return {"layer": layer, "C": best_C, "dev_auroc": best_auc}


def select_probe_on_source(
    hidden_path_str: str,
    train_idx: np.ndarray,
    dev_idx: np.ndarray,
    y_train: np.ndarray,
    y_dev: np.ndarray,
    cfg: dict,
    n_jobs: int,
) -> tuple[int, float, StandardScaler, LogisticRegression]:
    """Select (layer, C) on source dev and return refitted (layer, C, scaler, clf) on source train."""
    hs = np.load(hidden_path_str, mmap_mode="r")
    n_layers_plus_1 = hs.shape[1]
    del hs

    p_cfg = cfg["probe"]
    c_grid = [float(c) for c in p_cfg["C_grid"]]
    max_iter = int(p_cfg["max_iter"])
    seed = int(cfg["seeds"]["global"])

    res = Parallel(n_jobs=n_jobs)(
        delayed(_fit_probe_layer_transfer)(
            hidden_path_str, layer, train_idx, dev_idx, y_train, y_dev, c_grid, max_iter, seed
        )
        for layer in range(n_layers_plus_1)
    )
    best = max(res, key=lambda d: (d["dev_auroc"], -d["layer"]))
    best_layer = int(best["layer"])
    best_C = float(best["C"])

    hs = np.load(hidden_path_str, mmap_mode="r")
    X_layer = np.asarray(hs[:, best_layer, :], dtype=np.float32)
    del hs
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_layer[train_idx])
    clf = LogisticRegression(C=best_C, solver="lbfgs", max_iter=max_iter, class_weight=None, random_state=seed)
    clf.fit(X_tr, y_train)
    return best_layer, best_C, scaler, clf


def run_8d_category_transfer(model_tag: str, split_seed: int, cfg: dict, n_jobs: int, logger) -> pd.DataFrame:
    """4x4 category transfer matrix with equalized n_train per source category."""
    out_dir = RESULTS_DIR / model_tag
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    split_col = f"split_s{split_seed}"
    fwd_df = pd.read_csv(out_dir / "forward_mmlu.csv")
    idx_df = pd.read_csv(out_dir / "hidden_index_mmlu.csv")
    mmlu_records = sorted(read_jsonl(DATA_DIR / "mmlu.jsonl"), key=lambda x: x["qid"])

    merged = (
        idx_df.merge(fwd_df, on="qid", how="inner")
        .merge(split_df[["qid", "subject", "category", split_col]], on="qid", how="inner")
    )
    assert list(merged["row"]) == list(range(len(idx_df)))

    text_df = build_text_and_numeric_df(mmlu_records, fwd_df, cfg["negation_keywords"]).merge(
        split_df[["qid", "category", split_col]], on="qid", how="inner"
    )

    # Equalize training size to smallest category's train count
    train_counts = {
        cat: int(((merged["category"] == cat) & (merged[split_col] == "train")).sum())
        for cat in CATEGORIES
    }
    n_train_eq = min(train_counts.values())
    logger.info("8d category train counts=%s -> equalized n_train=%d", train_counts, n_train_eq)

    sub_rng = np.random.default_rng(int(cfg["seeds"]["subsample"]))
    n_bins = int(cfg["metrics"]["ece_bins"])
    logit_cols = [f"logit_{l}" for l in LETTERS]
    hs_path = str(out_dir / "hidden_mmlu.npy")

    # Precompute target test indices and labels
    target_test_idx = {
        t: np.flatnonzero((merged["category"] == t) & (merged[split_col] == "test"))
        for t in CATEGORIES
    }
    target_test_df = {
        t: text_df[(text_df["category"] == t) & (text_df[split_col] == "test")].copy()
        for t in CATEGORIES
    }

    rows = []
    for src in CATEGORIES:
        src_train_all = np.flatnonzero((merged["category"] == src) & (merged[split_col] == "train"))
        chosen_pos = np.sort(sub_rng.choice(len(src_train_all), size=n_train_eq, replace=False))
        src_train_idx = src_train_all[chosen_pos]
        src_train_qids = set(merged.loc[src_train_idx, "qid"])
        src_dev_idx = np.flatnonzero((merged["category"] == src) & (merged[split_col] == "dev"))

        y_tr = merged.loc[src_train_idx, "correct"].to_numpy(dtype=np.int64)
        y_dv = merged.loc[src_dev_idx, "correct"].to_numpy(dtype=np.int64)

        # 1. Probe (select layer and C on source dev)
        best_layer, best_C, scaler, clf = select_probe_on_source(
            hs_path, src_train_idx, src_dev_idx, y_tr, y_dv, cfg, n_jobs
        )
        hs = np.load(hs_path, mmap_mode="r")
        X_layer = np.asarray(hs[:, best_layer, :], dtype=np.float32)
        del hs
        for tgt in CATEGORIES:
            te_idx = target_test_idx[tgt]
            y_te = merged.loc[te_idx, "correct"].to_numpy(dtype=np.int64)
            p_te = clf.predict_proba(scaler.transform(X_layer[te_idx]))[:, 1]
            rows.append(
                {
                    "method": "probe",
                    "source": src,
                    "target": tgt,
                    "n_train": n_train_eq,
                    "layer": best_layer,
                    "C": best_C,
                    "auroc": compute_auroc(p_te, y_te),
                    "ece": compute_ece(p_te, y_te, n_bins=n_bins),
                    "brier": compute_brier(p_te, y_te),
                }
            )

        # 2. Text baseline (fit TF-IDF + scaler + OHE on source subsampled train, C on source dev)
        t_tr_df = text_df[text_df["qid"].isin(src_train_qids)].copy()
        t_dv_df = text_df[(text_df["category"] == src) & (text_df[split_col] == "dev")].copy()
        tb_preds, tb_info = fit_and_predict_text_baseline(t_tr_df, t_dv_df, target_test_df, cfg, logger)
        for tgt in CATEGORIES:
            y_te = target_test_df[tgt]["correct"].to_numpy(dtype=np.int64)
            p_te = tb_preds[tgt]
            rows.append(
                {
                    "method": "text",
                    "source": src,
                    "target": tgt,
                    "n_train": n_train_eq,
                    "layer": np.nan,
                    "C": tb_info["best_C"],
                    "auroc": compute_auroc(p_te, y_te),
                    "ece": compute_ece(p_te, y_te, n_bins=n_bins),
                    "brier": compute_brier(p_te, y_te),
                }
            )

        # 3. Token prob & token+TS (T fit on source dev)
        src_dev_logits = merged.loc[src_dev_idx, logit_cols].to_numpy(dtype=np.float64)
        src_dev_gold = merged.loc[src_dev_idx, "answer_idx"].to_numpy(dtype=np.int64)
        T_src = fit_temperature(src_dev_logits, src_dev_gold)
        for tgt in CATEGORIES:
            te_idx = target_test_idx[tgt]
            y_te = merged.loc[te_idx, "correct"].to_numpy(dtype=np.int64)
            p_tok = merged.loc[te_idx, "conf_token"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "method": "token",
                    "source": src,
                    "target": tgt,
                    "n_train": 0,
                    "layer": np.nan,
                    "C": np.nan,
                    "auroc": compute_auroc(p_tok, y_te),
                    "ece": compute_ece(p_tok, y_te, n_bins=n_bins),
                    "brier": compute_brier(p_tok, y_te),
                }
            )
            te_logits = merged.loc[te_idx, logit_cols].to_numpy(dtype=np.float64)
            p_ts = np.max(softmax_logits(te_logits, temperature=T_src), axis=1)
            rows.append(
                {
                    "method": "token_ts",
                    "source": src,
                    "target": tgt,
                    "n_train": 0,
                    "layer": np.nan,
                    "C": np.nan,
                    "auroc": compute_auroc(p_ts, y_te),
                    "ece": compute_ece(p_ts, y_te, n_bins=n_bins),
                    "brier": compute_brier(p_ts, y_te),
                }
            )

    tm_df = pd.DataFrame(rows)
    tm_df.to_csv(out_dir / f"transfer_matrix_s{split_seed}.csv", index=False)
    logger.info("Saved 8d transfer_matrix (%d rows) to %s", len(tm_df), out_dir)
    return tm_df


def run_8e_arc_transfer(
    model_tag: str,
    split_seed: int,
    cfg: dict,
    run_p1_arc: bool,
    n_jobs: int,
    logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MMLU -> ARC transfer (plus P1 ARC in-domain probe and size-matched MMLU probe)."""
    out_dir = RESULTS_DIR / model_tag
    n_bins = int(cfg["metrics"]["ece_bins"])
    n_boot = int(cfg["metrics"]["bootstrap_resamples"])
    boot_seed = int(cfg["seeds"]["bootstrap"])
    seed = int(cfg["seeds"]["global"])
    max_iter = int(cfg["probe"]["max_iter"])

    # Load MMLU train/dev data (STRICTLY NO ARC rows in MMLU training)
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    split_col = f"split_s{split_seed}"
    mmlu_fwd = pd.read_csv(out_dir / "forward_mmlu.csv")
    mmlu_idx = pd.read_csv(out_dir / "hidden_index_mmlu.csv")
    mmlu_merged = (
        mmlu_idx.merge(mmlu_fwd[["qid", "correct"]], on="qid", how="inner")
        .merge(split_df[["qid", "category", split_col]], on="qid", how="inner")
    )
    mmlu_train_idx = np.flatnonzero(mmlu_merged[split_col] == "train")
    mmlu_dev_idx = np.flatnonzero(mmlu_merged[split_col] == "dev")
    y_mmlu_train = mmlu_merged.loc[mmlu_train_idx, "correct"].to_numpy(dtype=np.int64)
    y_mmlu_dev = mmlu_merged.loc[mmlu_dev_idx, "correct"].to_numpy(dtype=np.int64)

    # Load ARC records + forward + hidden
    arc_records = sorted(read_jsonl(DATA_DIR / "arc_challenge.jsonl"), key=lambda x: x["qid"])
    arc_meta_df = pd.DataFrame([{"qid": r["qid"], "hf_split": r["hf_split"]} for r in arc_records])
    arc_fwd = pd.read_csv(out_dir / "forward_arc.csv")
    arc_idx = pd.read_csv(out_dir / "hidden_index_arc.csv")
    arc_cal = pd.read_csv(out_dir / f"calibration_arc_s{split_seed}.csv")
    arc_tb = pd.read_csv(out_dir / f"text_baseline_arc_s{split_seed}.csv")

    arc_merged = (
        arc_idx.merge(arc_meta_df, on="qid", how="inner")
        .merge(arc_fwd[["qid", "correct", "conf_token"]], on="qid", how="inner")
        .merge(arc_cal[["qid", "conf_token_ts"]], on="qid", how="left")
    )
    assert list(arc_merged["row"]) == list(range(len(arc_idx)))
    arc_test_mask = (arc_merged["hf_split"] == "test").to_numpy()
    arc_test_idx = np.flatnonzero(arc_test_mask)

    scores_arc = arc_merged.loc[arc_test_idx, ["qid", "correct", "conf_token", "conf_token_ts"]].copy()
    scores_arc = scores_arc.merge(arc_tb[["qid", "conf_text"]], on="qid", how="left")

    # Verbal on ARC test: impute unparsed using MMLU DEV-split median (Decision D1)
    verbal_arc_path = out_dir / "verbal_arc.csv"
    verbal_mmlu_path = out_dir / "verbal_mmlu.csv"
    if verbal_arc_path.exists() and verbal_mmlu_path.exists():
        v_mmlu = pd.read_csv(verbal_mmlu_path).merge(split_df[["qid", split_col]], on="qid", how="left")
        mmlu_dev_med = float(v_mmlu.loc[(v_mmlu[split_col] == "dev") & (v_mmlu["parsed"] == 1), "verbal_conf"].median())
        v_arc = pd.read_csv(verbal_arc_path)[["qid", "verbal_conf", "parsed"]]
        scores_arc = scores_arc.merge(v_arc, on="qid", how="left")
        arc_parse_rate = float(scores_arc["parsed"].mean())
        n_arc_unparsed = int((scores_arc["parsed"] == 0).sum())
        logger.info("ARC test verbal parse_rate=%.4f (%d unparsed -> MMLU dev median %.4f)", arc_parse_rate, n_arc_unparsed, mmlu_dev_med)
        scores_arc["conf_verbal"] = scores_arc["verbal_conf"].fillna(mmlu_dev_med)

        # Parsed-only ARC verbal CSV (Decision D4)
        vp = scores_arc[scores_arc["parsed"] == 1]
        if len(vp) > 0:
            yc = vp["correct"].to_numpy(dtype=np.int64)
            vc = vp["verbal_conf"].to_numpy(dtype=np.float64)
            ece, ece_lo, ece_hi = bootstrap_ci(yc, vc, lambda c, yy: compute_ece(c, yy, n_bins=n_bins), n_boot, boot_seed)
            brier, brier_lo, brier_hi = bootstrap_ci(yc, vc, compute_brier, n_boot, boot_seed)
            auroc, auroc_lo, auroc_hi = bootstrap_ci(yc, vc, compute_auroc, n_boot, boot_seed)
            pd.DataFrame(
                [
                    {
                        "method": "verbal_parsed_only",
                        "n": int(len(yc)),
                        "accuracy": compute_accuracy(yc),
                        "ece": ece,
                        "ece_lo": ece_lo,
                        "ece_hi": ece_hi,
                        "ace": float("nan"),
                        "brier": brier,
                        "brier_lo": brier_lo,
                        "brier_hi": brier_hi,
                        "auroc": auroc,
                        "auroc_lo": auroc_lo,
                        "auroc_hi": auroc_hi,
                        "aurc": compute_aurc(vc, yc),
                        "acc_at_cov50": float("nan"),
                        "acc_at_cov80": float("nan"),
                        "n_parsed": int(len(yc)),
                        "parse_rate": arc_parse_rate,
                    }
                ]
            ).to_csv(out_dir / f"verbal_parsed_only_arc_s{split_seed}.csv", index=False)

        scores_arc = scores_arc.drop(columns=["verbal_conf", "parsed"])
    else:
        scores_arc["conf_verbal"] = np.nan

    # P(True) on ARC test (if available)
    ptrue_arc_path = out_dir / "ptrue_arc.csv"
    if ptrue_arc_path.exists():
        pa = pd.read_csv(ptrue_arc_path)[["qid", "conf_ptrue"]]
        scores_arc = scores_arc.merge(pa, on="qid", how="left")
    else:
        scores_arc["conf_ptrue"] = np.nan

    # (i) Probe trained on all MMLU train with (l*, C*) from MMLU dev
    sel = json.loads((out_dir / f"probe_selection_s{split_seed}.json").read_text(encoding="utf-8"))
    best_layer = int(sel["best_layer"])
    best_C = float(sel["best_C"])

    hs_mmlu = np.load(out_dir / "hidden_mmlu.npy", mmap_mode="r")
    X_mmlu_tr = np.asarray(hs_mmlu[mmlu_train_idx, best_layer, :], dtype=np.float32)
    del hs_mmlu

    scaler_mmlu = StandardScaler()
    X_mmlu_tr_s = scaler_mmlu.fit_transform(X_mmlu_tr)
    clf_mmlu = LogisticRegression(C=best_C, solver="lbfgs", max_iter=max_iter, class_weight=None, random_state=seed)
    clf_mmlu.fit(X_mmlu_tr_s, y_mmlu_train)

    hs_arc = np.load(out_dir / "hidden_arc.npy", mmap_mode="r")
    X_arc_te_mmlu = np.asarray(hs_arc[arc_test_idx, best_layer, :], dtype=np.float32)
    del hs_arc
    scores_arc["conf_probe_mmlu"] = clf_mmlu.predict_proba(scaler_mmlu.transform(X_arc_te_mmlu))[:, 1]

    arc_train_idx = np.flatnonzero(arc_merged["hf_split"] == "train")
    arc_val_idx = np.flatnonzero(arc_merged["hf_split"] == "validation")

    arc_layer_in = np.nan
    arc_layer_sz = np.nan
    if run_p1_arc:
        # (ii) P1: ARC in-domain probe (train on ARC train, select on ARC validation, eval on ARC test)
        y_arc_tr = arc_merged.loc[arc_train_idx, "correct"].to_numpy(dtype=np.int64)
        y_arc_val = arc_merged.loc[arc_val_idx, "correct"].to_numpy(dtype=np.int64)
        arc_layer_in, _, sc_in, clf_in = select_probe_on_source(
            str(out_dir / "hidden_arc.npy"), arc_train_idx, arc_val_idx, y_arc_tr, y_arc_val, cfg, n_jobs
        )
        hs_arc = np.load(out_dir / "hidden_arc.npy", mmap_mode="r")
        X_arc_te_in = np.asarray(hs_arc[arc_test_idx, arc_layer_in, :], dtype=np.float32)
        del hs_arc
        scores_arc["conf_probe_arc"] = clf_in.predict_proba(sc_in.transform(X_arc_te_in))[:, 1]

        # (iii) P1: Uniform random subsample of MMLU train to ARC train size (Decision D3)
        sub_rng = np.random.default_rng(int(cfg["seeds"]["subsample"]))
        n_arc_tr = len(arc_train_idx)
        chosen = np.sort(sub_rng.choice(len(mmlu_train_idx), size=n_arc_tr, replace=False))
        mmlu_sub_idx = mmlu_train_idx[chosen]
        y_mmlu_sub = mmlu_merged.loc[mmlu_sub_idx, "correct"].to_numpy(dtype=np.int64)
        cat_mix = dict(Counter(mmlu_merged.loc[mmlu_sub_idx, "category"]))
        logger.info("8e size-matched MMLU subsample (n=%d) category mix: %s", n_arc_tr, cat_mix)

        arc_layer_sz, _, sc_sz, clf_sz = select_probe_on_source(
            str(out_dir / "hidden_mmlu.npy"), mmlu_sub_idx, mmlu_dev_idx, y_mmlu_sub, y_mmlu_dev, cfg, n_jobs
        )
        hs_arc = np.load(out_dir / "hidden_arc.npy", mmap_mode="r")
        X_arc_te_sz = np.asarray(hs_arc[arc_test_idx, arc_layer_sz, :], dtype=np.float32)
        del hs_arc
        scores_arc["conf_probe_mmlu_sizematched"] = clf_sz.predict_proba(sc_sz.transform(X_arc_te_sz))[:, 1]
    else:
        scores_arc["conf_probe_arc"] = np.nan
        scores_arc["conf_probe_mmlu_sizematched"] = np.nan

    score_cols = [
        "qid",
        "correct",
        "conf_token",
        "conf_token_ts",
        "conf_verbal",
        "conf_ptrue",
        "conf_text",
        "conf_probe_mmlu",
        "conf_probe_arc",
        "conf_probe_mmlu_sizematched",
    ]
    scores_arc = scores_arc[score_cols].sort_values("qid").reset_index(drop=True)
    scores_arc.to_csv(out_dir / f"scores_arc_s{split_seed}.csv", index=False)

    # Summarize into arc_results_s42.csv
    y_arc_test = scores_arc["correct"].to_numpy(dtype=np.int64)
    acc_arc = compute_accuracy(y_arc_test)
    specs = [
        ("token", "conf_token", "none", 0, np.nan),
        ("token_ts", "conf_token_ts", "mmlu_dev", int(len(mmlu_dev_idx)), np.nan),
        ("verbal", "conf_verbal", "none", 0, np.nan),
        ("ptrue", "conf_ptrue", "none", 0, np.nan),
        ("text", "conf_text", "mmlu_train", int(len(mmlu_train_idx)), np.nan),
        ("probe_mmlu", "conf_probe_mmlu", "mmlu_train", int(len(mmlu_train_idx)), best_layer),
        ("probe_arc", "conf_probe_arc", "arc_train", int(len(arc_train_idx)), arc_layer_in),
        ("probe_mmlu_sizematched", "conf_probe_mmlu_sizematched", "mmlu_train_sub", int(len(arc_train_idx)), arc_layer_sz),
    ]
    arc_rows = []
    for m_name, col, src_name, n_tr, layer_val in specs:
        if scores_arc[col].isna().any():
            continue
        c_arr = scores_arc[col].to_numpy(dtype=np.float64)
        auroc, lo, hi = bootstrap_ci(y_arc_test, c_arr, compute_auroc, n_resamples=n_boot, seed=boot_seed)
        arc_rows.append(
            {
                "method": m_name,
                "train_source": src_name,
                "n_train": n_tr,
                "layer": layer_val,
                "accuracy": acc_arc,
                "auroc": auroc,
                "auroc_lo": lo,
                "auroc_hi": hi,
                "ece": compute_ece(c_arr, y_arc_test, n_bins=n_bins),
                "brier": compute_brier(c_arr, y_arc_test),
                "aurc": compute_aurc(c_arr, y_arc_test),
            }
        )
    arc_res_df = pd.DataFrame(arc_rows)
    arc_res_df.to_csv(out_dir / f"arc_results_s{split_seed}.csv", index=False)
    logger.info("Saved 8e arc_results:\n%s", arc_res_df.to_string(index=False))
    return arc_res_df, scores_arc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run category transfer (8d) and MMLU->ARC transfer (8e).")
    parser.add_argument("--model", required=True, choices=["q15"])
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--skip-arc-p1", action="store_true", help="Skip P1 ARC in-domain and size-matched probes")
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"transfer_{args.model}_s{args.split_seed}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    tm_df = run_8d_category_transfer(args.model, args.split_seed, cfg, args.n_jobs, logger)
    arc_res_df, _ = run_8e_arc_transfer(args.model, args.split_seed, cfg, not args.skip_arc_p1, args.n_jobs, logger)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        RESULTS_DIR / args.model / f"transfer_s{args.split_seed}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"transfer_matrix": len(tm_df), "arc_results": len(arc_res_df)},
        seeds={"global": cfg["seeds"]["global"], "subsample": cfg["seeds"]["subsample"], "bootstrap": cfg["seeds"]["bootstrap"]},
        extra={"skip_arc_p1": args.skip_arc_p1, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
