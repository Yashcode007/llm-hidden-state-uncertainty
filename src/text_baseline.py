"""Phase 7: Question-text baseline (conf_text) and subject prior (conf_subjprior)."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    load_config,
    read_jsonl,
    seed_everything,
    setup_logging,
    write_meta_json,
)
from src.metrics import compute_auroc


def build_text_and_numeric_df(
    records: list[dict],
    fwd_df: pd.DataFrame,
    neg_keywords: list[str],
) -> pd.DataFrame:
    """Build text, numeric surface features, and metadata dataframe aligned on qid."""
    neg_pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in neg_keywords) + r")\b")
    tok_map = dict(zip(fwd_df["qid"], fwd_df["n_prompt_tokens"]))
    corr_map = dict(zip(fwd_df["qid"], fwd_df["correct"]))

    rows = []
    for r in records:
        qid = r["qid"]
        q_txt = r["question"].strip()
        c_txt = " ".join(c.strip() for c in r["choices"])
        full_txt = f"{q_txt} {c_txt}"
        has_neg = int(bool(neg_pattern.search(full_txt)))
        rows.append(
            {
                "qid": qid,
                "subject": r.get("subject", "science"),
                "text": full_txt,
                "log_q_len": float(np.log1p(len(q_txt))),
                "log_c_len": float(np.log1p(sum(len(c.strip()) for c in r["choices"]))),
                "n_prompt_tokens": float(tok_map[qid]),
                "has_negation_keyword": float(has_neg),
                "correct": int(corr_map[qid]),
            }
        )
    return pd.DataFrame(rows)


def fit_and_predict_text_baseline(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    eval_dfs: dict[str, pd.DataFrame],
    cfg: dict,
    logger,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit TF-IDF + numeric + subject LR on train_df, choose C on dev_df AUROC."""
    tb_cfg = cfg["text_baseline"]
    tfidf_cfg = tb_cfg["tfidf"]
    seed = int(cfg["seeds"]["global"])

    # Fit ALL preprocessors on TRAIN rows ONLY
    vec = TfidfVectorizer(
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        min_df=int(tfidf_cfg["min_df"]),
        max_features=int(tfidf_cfg["max_features"]),
        sublinear_tf=bool(tfidf_cfg["sublinear_tf"]),
    )
    X_tr_tfidf = vec.fit_transform(train_df["text"])
    X_dv_tfidf = vec.transform(dev_df["text"])

    num_cols = ["log_q_len", "log_c_len", "n_prompt_tokens", "has_negation_keyword"]
    scaler = StandardScaler()
    X_tr_num = csr_matrix(scaler.fit_transform(train_df[num_cols].to_numpy(dtype=np.float64)))
    X_dv_num = csr_matrix(scaler.transform(dev_df[num_cols].to_numpy(dtype=np.float64)))

    ohe = OneHotEncoder(handle_unknown="ignore")
    X_tr_subj = ohe.fit_transform(train_df[["subject"]])
    X_dv_subj = ohe.transform(dev_df[["subject"]])

    X_train = hstack([X_tr_tfidf, X_tr_num, X_tr_subj]).tocsr()
    X_dev = hstack([X_dv_tfidf, X_dv_num, X_dv_subj]).tocsr()

    y_train = train_df["correct"].to_numpy(dtype=np.int64)
    y_dev = dev_df["correct"].to_numpy(dtype=np.int64)

    best_C = None
    best_dev_auroc = -1.0
    best_clf = None
    for C in sorted(float(c) for c in tb_cfg["C_grid"]):
        clf = LogisticRegression(
            C=C, solver="lbfgs", max_iter=5000, class_weight=None, random_state=seed
        )
        clf.fit(X_train, y_train)
        p_dev = clf.predict_proba(X_dev)[:, 1]
        auc_dev = compute_auroc(p_dev, y_dev)
        logger.info("Text baseline C=%g -> dev AUROC=%.4f", C, auc_dev)
        if auc_dev > best_dev_auroc:
            best_dev_auroc = auc_dev
            best_C = C
            best_clf = clf

    preds: dict[str, np.ndarray] = {}
    for name, edf in eval_dfs.items():
        X_e = hstack(
            [
                vec.transform(edf["text"]),
                csr_matrix(scaler.transform(edf[num_cols].to_numpy(dtype=np.float64))),
                ohe.transform(edf[["subject"]]),
            ]
        ).tocsr()
        preds[name] = best_clf.predict_proba(X_e)[:, 1]

    info = {"best_C": best_C, "dev_auroc": best_dev_auroc, "n_features": int(X_train.shape[1])}
    return preds, info


def compute_subject_prior(train_df: pd.DataFrame, target_df: pd.DataFrame) -> np.ndarray:
    """Laplace-smoothed train accuracy per subject: (correct + 1) / (n + 2)."""
    stats = train_df.groupby("subject")["correct"].agg(["sum", "count"])
    prior_map = ((stats["sum"] + 1.0) / (stats["count"] + 2.0)).to_dict()
    return target_df["subject"].map(lambda s: prior_map.get(s, 0.5)).to_numpy(dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit text baseline and subject prior.")
    parser.add_argument("--model", required=True, choices=["q15", "q05"])
    parser.add_argument("--split_seed", type=int, default=42, choices=[42, 43, 44])
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging(f"text_baseline_{args.model}_s{args.split_seed}")
    cfg = load_config(CONFIG_PATH)
    seed_everything(cfg["seeds"]["global"])

    out_dir = RESULTS_DIR / args.model
    fwd_mmlu = pd.read_csv(out_dir / "forward_mmlu.csv")
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    split_col = f"split_s{args.split_seed}"

    mmlu_records = sorted(read_jsonl(DATA_DIR / "mmlu.jsonl"), key=lambda x: x["qid"])
    df = build_text_and_numeric_df(mmlu_records, fwd_mmlu, cfg["negation_keywords"])
    df = df.merge(split_df[["qid", split_col]], on="qid", how="left")

    train_df = df[df[split_col] == "train"].copy()
    dev_df = df[df[split_col] == "dev"].copy()
    test_df = df[df[split_col] == "test"].copy()

    eval_dfs = {"mmlu": df}
    arc_fwd_path = out_dir / "forward_arc.csv"
    arc_test_df = None
    if arc_fwd_path.exists():
        fwd_arc = pd.read_csv(arc_fwd_path)
        arc_records = sorted(
            [r for r in read_jsonl(DATA_DIR / "arc_challenge.jsonl") if r["hf_split"] == "test"],
            key=lambda x: x["qid"],
        )
        arc_test_df = build_text_and_numeric_df(arc_records, fwd_arc, cfg["negation_keywords"])
        eval_dfs["arc_test"] = arc_test_df

    preds, info = fit_and_predict_text_baseline(train_df, dev_df, eval_dfs, cfg, logger)

    df["conf_text"] = preds["mmlu"]
    df["conf_subjprior"] = compute_subject_prior(train_df, df)

    dev_auroc_check = compute_auroc(
        df.loc[df[split_col] == "dev", "conf_text"].to_numpy(),
        df.loc[df[split_col] == "dev", "correct"].to_numpy(),
    )
    test_auroc = compute_auroc(
        df.loc[df[split_col] == "test", "conf_text"].to_numpy(),
        df.loc[df[split_col] == "test", "correct"].to_numpy(),
    )
    subj_test_auroc = compute_auroc(
        df.loc[df[split_col] == "test", "conf_subjprior"].to_numpy(),
        df.loc[df[split_col] == "test", "correct"].to_numpy(),
    )
    logger.info(
        "Text baseline best_C=%g | dev AUROC=%.4f | test AUROC=%.4f | subjprior test AUROC=%.4f",
        info["best_C"],
        dev_auroc_check,
        test_auroc,
        subj_test_auroc,
    )

    df[["qid", "conf_text", "conf_subjprior"]].to_csv(
        out_dir / f"text_baseline_s{args.split_seed}.csv", index=False
    )
    if arc_test_df is not None:
        arc_out = pd.DataFrame({"qid": arc_test_df["qid"], "conf_text": preds["arc_test"]})
        arc_out.to_csv(out_dir / f"text_baseline_arc_s{args.split_seed}.csv", index=False)

    summary = {
        "model": args.model,
        "split_seed": args.split_seed,
        **info,
        "test_auroc": test_auroc,
        "subjprior_test_auroc": subj_test_auroc,
    }
    (out_dir / f"text_baseline_s{args.split_seed}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        out_dir / f"text_baseline_s{args.split_seed}_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"train": len(train_df), "dev": len(dev_df), "test": len(test_df)},
        seeds={"global": cfg["seeds"]["global"], "split_seed": args.split_seed},
        extra={"summary": summary, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
