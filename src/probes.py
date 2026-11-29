"""Phase 7: Per-layer hidden-state linear probes (real, shuffled, random-init)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.common import (
    CONFIG_PATH,
    RESULTS_DIR,
    SPLITS_DIR,
    load_config,
    seed_everything,
    setup_logging,
    write_meta_json,
)
from src.metrics import compute_auroc, compute_brier, compute_ece


def fit_single_layer(
    hidden_path_str: str,
    layer: int,
    train_idx: np.ndarray,
    dev_idx: np.ndarray,
    test_idx: np.ndarray,
    y_train_fit: np.ndarray,
    y_dev_fit: np.ndarray,
    y_test_true: np.ndarray,
    c_grid: list[float],
    max_iter: int,
    seed: int,
    n_bins: int,
) -> dict:
    """Fit L2 logistic regression across C_grid for one layer using StandardScaler on train only."""
    hs = np.load(hidden_path_str, mmap_mode="r")
    X_layer = np.asarray(hs[:, layer, :], dtype=np.float32)

    X_train = X_layer[train_idx]
    X_dev = X_layer[dev_idx]
    X_test = X_layer[test_idx]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_dev_s = scaler.transform(X_dev)
    X_test_s = scaler.transform(X_test)

    best_C = None
    best_dev_auroc = -1.0
    best_clf = None
    for C in sorted(float(c) for c in c_grid):
        clf = LogisticRegression(
            C=C, solver="lbfgs", max_iter=max_iter, class_weight=None, random_state=seed
        )
        clf.fit(X_train_s, y_train_fit)
        p_dev = clf.predict_proba(X_dev_s)[:, 1]
        auc_dev = compute_auroc(p_dev, y_dev_fit)
        if auc_dev > best_dev_auroc:
            best_dev_auroc = auc_dev
            best_C = C
            best_clf = clf

    p_dev_best = best_clf.predict_proba(X_dev_s)[:, 1]
    p_test_best = best_clf.predict_proba(X_test_s)[:, 1]
    test_auroc = compute_auroc(p_test_best, y_test_true)
    test_ece = compute_ece(p_test_best, y_test_true, n_bins=n_bins)
    test_brier = compute_brier(p_test_best, y_test_true)

    return {
        "layer": layer,
        "C": best_C,
        "dev_auroc": float(best_dev_auroc),
        "test_auroc": float(test_auroc),
        "test_ece": float(test_ece),
        "test_brier": float(test_brier),
        "p_dev": p_dev_best,
        "p_test": p_test_best,
    }


def run_variant(
    variant_name: str,
    hidden_path: str,
    index_csv: str,
    labels_df: pd.DataFrame,
    split_df: pd.DataFrame,
    split_col: str,
    cfg: dict,
    shuffle_labels: bool,
    n_jobs: int,
    logger,
) -> tuple[list[dict], int, float, dict[str, np.ndarray]]:
    """Run all layers for one probe variant and select best layer on dev AUROC."""
    idx_df = pd.read_csv(index_csv)
    # Explicit join on qid to align hidden row index, split, and labels
    merged = (
        idx_df.merge(labels_df[["qid", "correct"]], on="qid", how="inner")
        .merge(split_df[["qid", split_col]], on="qid", how="inner")
    )
    assert len(merged) == len(idx_df), "Row mismatch after qid join!"
    assert list(merged["row"]) == list(range(len(idx_df))), "Row indices not contiguous!"

    train_mask = (merged[split_col] == "train").to_numpy()
    dev_mask = (merged[split_col] == "dev").to_numpy()
    test_mask = (merged[split_col] == "test").to_numpy()

    train_idx = np.flatnonzero(train_mask)
    dev_idx = np.flatnonzero(dev_mask)
    test_idx = np.flatnonzero(test_mask)

    # Disjointness & completeness assertions
    s_tr = set(merged.loc[train_mask, "qid"])
    s_dv = set(merged.loc[dev_mask, "qid"])
    s_te = set(merged.loc[test_mask, "qid"])
    assert len(s_tr & s_dv) == 0 and len(s_tr & s_te) == 0 and len(s_dv & s_te) == 0
    assert s_tr == set(split_df.loc[split_df[split_col] == "train", "qid"])
    assert s_dv == set(split_df.loc[split_df[split_col] == "dev", "qid"])
    assert s_te == set(split_df.loc[split_df[split_col] == "test", "qid"])

    y_all = merged["correct"].to_numpy(dtype=np.int64)
    y_train_fit = y_all[train_idx].copy()
    y_dev_fit = y_all[dev_idx].copy()
    y_test_true = y_all[test_idx].copy()

    if shuffle_labels:
        shuf_rng = np.random.default_rng(int(cfg["seeds"]["shuffle_labels"]))
        y_train_fit = shuf_rng.permutation(y_train_fit)
        y_dev_fit = shuf_rng.permutation(y_dev_fit)

    hs_probe = np.load(hidden_path, mmap_mode="r")
    n_layers_plus_1 = hs_probe.shape[1]
    del hs_probe

    p_cfg = cfg["probe"]
    c_grid = [float(c) for c in p_cfg["C_grid"]]
    max_iter = int(p_cfg["max_iter"])
    seed = int(cfg["seeds"]["global"])
    n_bins = int(cfg["metrics"]["ece_bins"])

    logger.info("Running probe variant '%s' across %d layers (n_jobs=%d)...", variant_name, n_layers_plus_1, n_jobs)
    layer_results = Parallel(n_jobs=n_jobs)(
        delayed(fit_single_layer)(
            hidden_path,
            layer,
            train_idx,
            dev_idx,
            test_idx,
            y_train_fit,
            y_dev_fit,
            y_test_true,
            c_grid,
            max_iter,
            seed,
            n_bins,
        )
        for layer in range(n_layers_plus_1)
    )
    layer_results.sort(key=lambda d: d["layer"])

    # Choose best layer STRICTLY on DEV AUROC (ties -> smaller layer)
    best_entry = max(layer_results, key=lambda d: (d["dev_auroc"], -d["layer"]))
    best_layer = int(best_entry["layer"])
    best_C = float(best_entry["C"])
    logger.info(
        "Variant '%s' best_layer=%d, best_C=%g, dev_auroc=%.4f, test_auroc=%.4f",
        variant_name,
        best_layer,
        best_C,
        best_entry["dev_auroc"],
        best_entry["test_auroc"],
    )

    preds_by_layer = {}
    for entry in layer_results:
        dev_qids = merged.loc[dev_idx, "qid"].to_numpy()
        test_qids = merged.loc[test_idx, "qid"].to_numpy()
        q_map = dict(zip(dev_qids, entry["p_dev"]))
        q_map.update(dict(zip(test_qids, entry["p_test"])))
        preds_by_layer[entry["layer"]] = q_map

    rows_summary = [
        {
            "variant": variant_name,
            "layer": e["layer"],
            "C": e["C"],
            "dev_auroc": e["dev_auroc"],
            "test_auroc": e["test_auroc"],
            "test_ece": e["test_ece"],
            "test_brier": e["test_brier"],
        }
        for e in layer_results
    ]
    return rows_summary, best_layer, best_C, preds_by_layer


def assemble_scores_csv(
    model_tag: str,
    split_seed: int,
    include_randinit: bool,
    real_preds: dict[str, float],
    shuf_preds: dict[str, float],
    rand_preds: dict[str, float] | None,
    logger,
) -> pd.DataFrame:
    """Assemble central dev+test scores_s<seed>.csv with exact README Phase 7 schema."""
    out_dir = RESULTS_DIR / model_tag
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    split_col = f"split_s{split_seed}"
    fwd_df = pd.read_csv(out_dir / "forward_mmlu.csv")
    cal_df = pd.read_csv(out_dir / f"calibration_s{split_seed}.csv")
    tb_df = pd.read_csv(out_dir / f"text_baseline_s{split_seed}.csv")

    base = (
        split_df.loc[split_df[split_col].isin(["dev", "test"]), ["qid", split_col, "subject", "category"]]
        .rename(columns={split_col: "split"})
        .merge(fwd_df[["qid", "correct", "conf_token"]], on="qid", how="left")
        .merge(cal_df[["qid", "conf_token_ts"]], on="qid", how="left")
        .merge(tb_df[["qid", "conf_text", "conf_subjprior"]], on="qid", how="left")
        .sort_values("qid")
        .reset_index(drop=True)
    )

    # Verbal confidence (impute unparsed using DEV-split median only)
    verbal_path = out_dir / "verbal_mmlu.csv"
    if verbal_path.exists():
        v_df = pd.read_csv(verbal_path)[["qid", "verbal_conf", "parsed"]]
        base = base.merge(v_df, on="qid", how="left")
        dev_median = float(base.loc[(base["split"] == "dev") & (base["parsed"] == 1), "verbal_conf"].median())
        n_unparsed = int((base["parsed"] == 0).sum())
        logger.info("Imputing %d unparsed verbal values with dev median %.4f", n_unparsed, dev_median)
        base["conf_verbal"] = base["verbal_conf"].fillna(dev_median)
        base = base.drop(columns=["verbal_conf", "parsed"])
    else:
        base["conf_verbal"] = np.nan

    # P(True) confidence (P1; left empty if not yet run)
    ptrue_path = out_dir / "ptrue_mmlu.csv"
    if ptrue_path.exists():
        p_df = pd.read_csv(ptrue_path)[["qid", "conf_ptrue"]]
        base = base.merge(p_df, on="qid", how="left")
    else:
        base["conf_ptrue"] = np.nan

    base["conf_probe"] = base["qid"].map(real_preds)
    base["conf_probe_shuf"] = base["qid"].map(shuf_preds)

    cols = [
        "qid",
        "split",
        "subject",
        "category",
        "correct",
        "conf_token",
        "conf_token_ts",
        "conf_verbal",
        "conf_ptrue",
        "conf_text",
        "conf_subjprior",
        "conf_probe",
        "conf_probe_shuf",
    ]
    if include_randinit:
        base["conf_probe_rand"] = base["qid"].map(rand_preds or {})
        cols.append("conf_probe_rand")

    return base[cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train per-layer probes and assemble scores CSV.")
    parser.add_argument("--model", required=True, choices=["q15", "q05"])
    parser.add_argument("--split_seed", type=int, default=42, choices=[42, 43, 44])
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--no-randinit", action="store_true")
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"probes_{args.model}_s{args.split_seed}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    out_dir = RESULTS_DIR / args.model
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    split_col = f"split_s{args.split_seed}"
    fwd_df = pd.read_csv(out_dir / "forward_mmlu.csv")

    all_layer_rows: list[dict] = []

    real_rows, real_best_layer, real_best_C, real_preds_by_layer = run_variant(
        "real",
        str(out_dir / "hidden_mmlu.npy"),
        str(out_dir / "hidden_index_mmlu.csv"),
        fwd_df,
        split_df,
        split_col,
        cfg,
        shuffle_labels=False,
        n_jobs=args.n_jobs,
        logger=logger,
    )
    all_layer_rows.extend(real_rows)

    shuf_rows, shuf_best_layer, shuf_best_C, shuf_preds_by_layer = run_variant(
        "shuffled",
        str(out_dir / "hidden_mmlu.npy"),
        str(out_dir / "hidden_index_mmlu.csv"),
        fwd_df,
        split_df,
        split_col,
        cfg,
        shuffle_labels=True,
        n_jobs=args.n_jobs,
        logger=logger,
    )
    all_layer_rows.extend(shuf_rows)

    include_rand = (args.model == "q15") and (not args.no_randinit) and (RESULTS_DIR / "q15rand" / "hidden_mmlu.npy").exists()
    rand_preds_best = None
    rand_info = None
    if include_rand:
        rand_dir = RESULTS_DIR / "q15rand"
        # Labels come strictly from q15 forward_mmlu.csv, joined on qid inside run_variant!
        rand_rows, rand_best_layer, rand_best_C, rand_preds_by_layer = run_variant(
            "randinit",
            str(rand_dir / "hidden_mmlu.npy"),
            str(rand_dir / "hidden_index_mmlu.csv"),
            fwd_df,
            split_df,
            split_col,
            cfg,
            shuffle_labels=False,
            n_jobs=args.n_jobs,
            logger=logger,
        )
        all_layer_rows.extend(rand_rows)
        rand_preds_best = rand_preds_by_layer[rand_best_layer]
        rand_best_entry = next(r for r in rand_rows if r["layer"] == rand_best_layer)
        rand_info = {
            "best_layer": rand_best_layer,
            "best_C": rand_best_C,
            "dev_auroc": rand_best_entry["dev_auroc"],
            "test_auroc": rand_best_entry["test_auroc"],
        }

    layers_df = pd.DataFrame(all_layer_rows)
    layers_df.to_csv(out_dir / f"probe_layers_s{args.split_seed}.csv", index=False)

    real_best_entry = next(r for r in real_rows if r["layer"] == real_best_layer)
    selection = {
        "model": args.model,
        "split_seed": args.split_seed,
        "best_layer": real_best_layer,
        "best_C": real_best_C,
        "dev_auroc": real_best_entry["dev_auroc"],
        "test_auroc": real_best_entry["test_auroc"],
        "shuffled_best_layer_on_perm_dev": shuf_best_layer,
        "shuffled_best_C": shuf_best_C,
    }
    if rand_info is not None:
        selection["randinit"] = rand_info
    (out_dir / f"probe_selection_s{args.split_seed}.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    scores_df = assemble_scores_csv(
        args.model,
        args.split_seed,
        include_randinit=include_rand,
        real_preds=real_preds_by_layer[real_best_layer],
        shuf_preds=shuf_preds_by_layer[real_best_layer],  # README: use real probe's l* in main table
        rand_preds=rand_preds_best,
        logger=logger,
    )
    scores_df.to_csv(out_dir / f"scores_s{args.split_seed}.csv", index=False)
    logger.info("Saved probe_layers, probe_selection, and scores (%d rows) to %s", len(scores_df), out_dir)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        out_dir / f"probes_s{args.split_seed}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"layers": len(layers_df), "scores_dev_test": len(scores_df)},
        seeds={"global": cfg["seeds"]["global"], "split_seed": args.split_seed, "shuffle_labels": cfg["seeds"]["shuffle_labels"]},
        extra={"selection": selection, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
