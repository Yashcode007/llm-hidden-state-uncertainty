"""Phase 9: Generate CSV and booktabs LaTeX tables (README Section 13)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import (
    CONFIG_PATH,
    DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    TABLES_DIR,
    ensure_dir,
    load_config,
    read_jsonl,
    setup_logging,
    write_meta_json,
)

METHOD_LABELS = {
    "token": "Token prob",
    "token_ts": "Token + TS",
    "verbal": "Verbal",
    "ptrue": "P(True)",
    "subjprior": "Subject prior",
    "text": "Text baseline",
    "probe": "Probe (ℓ*)",
    "probe_rand": "Probe (rand-init)",
    "probe_shuf": "Probe (shuffled)",
    "probe_mmlu": "Probe (MMLU-trained)",
    "probe_arc": "Probe (ARC-trained)",
    "probe_mmlu_sizematched": "Probe (MMLU size-matched)",
}


def fmt3(x: float) -> str:
    if pd.isna(x):
        return "--"
    return f"{float(x):.3f}"


def fmt_ci(val: float, lo: float, hi: float) -> str:
    if pd.isna(val):
        return "--"
    return f"{float(val):.3f} [{float(lo):.3f}, {float(hi):.3f}]"


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("ℓ*", r"$\ell^*$")
        .replace("→", r"$\rightarrow$")
        .replace("Δ", r"$\Delta$")
    )


def save_table(df: pd.DataFrame, stem: str, col_align: str | None = None) -> tuple[Path, Path]:
    """Save table as tables/<stem>.csv and tables/<stem>.tex using booktabs."""
    ensure_dir(TABLES_DIR)
    csv_path = TABLES_DIR / f"{stem}.csv"
    tex_path = TABLES_DIR / f"{stem}.tex"
    df.to_csv(csv_path, index=False)

    if col_align is None:
        col_align = "l" + "r" * (len(df.columns) - 1)
    headers = " & ".join(_tex_escape(c) for c in df.columns) + r" \\"
    body_lines = []
    for _, row in df.iterrows():
        cells = [_tex_escape(row[c]) if not pd.isna(row[c]) else "--" for c in df.columns]
        body_lines.append(" & ".join(cells) + r" \\")

    tex_content = "\n".join(
        [
            rf"\begin{{tabular}}{{{col_align}}}",
            r"\toprule",
            headers,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    tex_path.write_text(tex_content, encoding="utf-8")
    return csv_path, tex_path


def build_tab1() -> pd.DataFrame:
    """tab1_data_accuracy: dataset counts and model accuracies."""
    split_df = pd.read_csv(SPLITS_DIR / "split_assignments.csv")
    q15_mmlu = pd.read_csv(RESULTS_DIR / "q15" / "forward_mmlu.csv").merge(
        split_df[["qid", "category", "split_s42"]], on="qid", how="left"
    )
    rand_mmlu = pd.read_csv(RESULTS_DIR / "q15rand" / "forward_mmlu.csv").merge(
        split_df[["qid", "category", "split_s42"]], on="qid", how="left"
    )
    q05_path = RESULTS_DIR / "q05" / "forward_mmlu.csv"
    q05_mmlu = (
        pd.read_csv(q05_path).merge(split_df[["qid", "category", "split_s42"]], on="qid", how="left")
        if q05_path.exists()
        else None
    )

    rows = []
    for cat in ("STEM", "humanities", "social_sciences", "other", "all"):
        if cat == "all":
            sub15, subr = q15_mmlu, rand_mmlu
            sub05 = q05_mmlu
            label = "MMLU (all)"
        else:
            sub15 = q15_mmlu[q15_mmlu["category"] == cat]
            subr = rand_mmlu[rand_mmlu["category"] == cat]
            sub05 = q05_mmlu[q05_mmlu["category"] == cat] if q05_mmlu is not None else None
            label = f"MMLU {cat}"
        row = {
            "Dataset / Category": label,
            "n": int(len(sub15)),
            "n_train": int((sub15["split_s42"] == "train").sum()),
            "n_dev": int((sub15["split_s42"] == "dev").sum()),
            "n_test": int((sub15["split_s42"] == "test").sum()),
            "acc_q15": fmt3(sub15["correct"].mean()),
        }
        if sub05 is not None:
            row["acc_q05"] = fmt3(sub05["correct"].mean())
        row["acc_q15rand"] = fmt3(subr["correct"].mean())
        rows.append(row)

    # ARC test row
    arc_recs = read_jsonl(DATA_DIR / "arc_challenge.jsonl")
    arc_split_map = {r["qid"]: r["hf_split"] for r in arc_recs}
    n_arc_tr = sum(1 for v in arc_split_map.values() if v == "train")
    n_arc_val = sum(1 for v in arc_split_map.values() if v == "validation")
    n_arc_te = sum(1 for v in arc_split_map.values() if v == "test")

    q15_arc = pd.read_csv(RESULTS_DIR / "q15" / "forward_arc.csv")
    q15_arc["hf_split"] = q15_arc["qid"].map(arc_split_map)
    q15_arc_te = q15_arc[q15_arc["hf_split"] == "test"]

    rand_arc = pd.read_csv(RESULTS_DIR / "q15rand" / "forward_arc.csv")
    rand_arc["hf_split"] = rand_arc["qid"].map(arc_split_map)
    rand_arc_te = rand_arc[rand_arc["hf_split"] == "test"]

    arc_row = {
        "Dataset / Category": "ARC-Challenge (test)",
        "n": int(len(q15_arc_te)),
        "n_train": int(n_arc_tr),
        "n_dev": int(n_arc_val),
        "n_test": int(n_arc_te),
        "acc_q15": fmt3(q15_arc_te["correct"].mean()),
    }
    q05_arc_path = RESULTS_DIR / "q05" / "forward_arc.csv"
    if q05_mmlu is not None:
        if q05_arc_path.exists():
            q05_arc = pd.read_csv(q05_arc_path)
            q05_arc["hf_split"] = q05_arc["qid"].map(arc_split_map)
            arc_row["acc_q05"] = fmt3(q05_arc.loc[q05_arc["hf_split"] == "test", "correct"].mean())
        else:
            arc_row["acc_q05"] = "--"
    arc_row["acc_q15rand"] = fmt3(rand_arc_te["correct"].mean())
    rows.append(arc_row)

    return pd.DataFrame(rows)


def build_tab2() -> pd.DataFrame:
    """tab2_main_results: main test results for q15 (and q05 block if present)."""
    frames = []
    for tag in ("q15", "q05"):
        p = RESULTS_DIR / tag / "metrics_main_s42.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            frames.append(
                {
                    "Model": tag,
                    "Method": METHOD_LABELS.get(r["method"], r["method"]),
                    "ECE": fmt3(r["ece"]),
                    "Brier": fmt3(r["brier"]),
                    "AUROC [95% CI]": fmt_ci(r["auroc"], r["auroc_lo"], r["auroc_hi"]),
                    "AURC": fmt3(r["aurc"]),
                    "Acc@cov80": fmt3(r["acc_at_cov80"]),
                }
            )
    return pd.DataFrame(frames)


def build_tab3() -> pd.DataFrame:
    """tab3_controls_deltas: paired bootstrap deltas for AUROC and ECE."""
    d_df = pd.read_csv(RESULTS_DIR / "q15" / "deltas_s42.csv")
    comps = list(dict.fromkeys(d_df["comparison"].tolist()))
    rows = []
    for comp in comps:
        sub = d_df[d_df["comparison"] == comp]
        au = sub[sub["metric"] == "auroc"].iloc[0]
        ec = sub[sub["metric"] == "ece"].iloc[0]
        rows.append(
            {
                "Comparison": comp,
                "ΔAUROC [95% CI]": fmt_ci(au["delta"], au["lo"], au["hi"]),
                "ΔECE [95% CI]": fmt_ci(ec["delta"], ec["lo"], ec["hi"]),
                "Significant (AUROC / ECE)": f"{bool(au['significant'])} / {bool(ec['significant'])}",
            }
        )
    return pd.DataFrame(rows)


def build_tab4() -> pd.DataFrame:
    """tab4_selective: threshold vs accept-all selective prediction."""
    sel_df = pd.read_csv(RESULTS_DIR / "q15" / "selective_s42.csv")
    accept_acc = float(sel_df["accept_all_accuracy"].iloc[0])
    rows = [
        {
            "Method": "Accept-all",
            "Rule": "all",
            "Threshold": "0.000",
            "Coverage": "1.000",
            "Accuracy": fmt3(accept_acc),
            "Gain": "0.000",
            "Note": "",
        }
    ]
    for _, r in sel_df.iterrows():
        rows.append(
            {
                "Method": METHOD_LABELS.get(r["method"], r["method"]),
                "Rule": r["rule"],
                "Threshold": fmt3(r["threshold"]),
                "Coverage": fmt3(r["test_coverage"]),
                "Accuracy": fmt3(r["test_accuracy"]),
                "Gain": fmt3(r["accuracy_gain"]),
                "Note": "" if pd.isna(r["note"]) else str(r["note"]),
            }
        )
    return pd.DataFrame(rows)


def build_tab5() -> pd.DataFrame:
    """tab5_transfer: in-domain MMLU, STEM<->humanities, MMLU->ARC, ARC in-domain."""
    main_df = pd.read_csv(RESULTS_DIR / "q15" / "metrics_main_s42.csv").set_index("method")
    tm_df = pd.read_csv(RESULTS_DIR / "q15" / "transfer_matrix_s42.csv")
    arc_df = pd.read_csv(RESULTS_DIR / "q15" / "arc_results_s42.csv").set_index("method")

    def tm_val(method: str, src: str, tgt: str, col: str) -> str:
        sub = tm_df[(tm_df["method"] == method) & (tm_df["source"] == src) & (tm_df["target"] == tgt)]
        return fmt3(sub.iloc[0][col]) if len(sub) > 0 else "--"

    rows = [
        {
            "Regime": "In-domain MMLU",
            "Token AUROC": fmt3(main_df.loc["token", "auroc"]),
            "Token ECE": fmt3(main_df.loc["token", "ece"]),
            "Text AUROC": fmt3(main_df.loc["text", "auroc"]),
            "Text ECE": fmt3(main_df.loc["text", "ece"]),
            "Probe AUROC": fmt3(main_df.loc["probe", "auroc"]),
            "Probe ECE": fmt3(main_df.loc["probe", "ece"]),
        },
        {
            "Regime": "STEM → humanities",
            "Token AUROC": tm_val("token", "STEM", "humanities", "auroc"),
            "Token ECE": tm_val("token", "STEM", "humanities", "ece"),
            "Text AUROC": tm_val("text", "STEM", "humanities", "auroc"),
            "Text ECE": tm_val("text", "STEM", "humanities", "ece"),
            "Probe AUROC": tm_val("probe", "STEM", "humanities", "auroc"),
            "Probe ECE": tm_val("probe", "STEM", "humanities", "ece"),
        },
        {
            "Regime": "humanities → STEM",
            "Token AUROC": tm_val("token", "humanities", "STEM", "auroc"),
            "Token ECE": tm_val("token", "humanities", "STEM", "ece"),
            "Text AUROC": tm_val("text", "humanities", "STEM", "auroc"),
            "Text ECE": tm_val("text", "humanities", "STEM", "ece"),
            "Probe AUROC": tm_val("probe", "humanities", "STEM", "auroc"),
            "Probe ECE": tm_val("probe", "humanities", "STEM", "ece"),
        },
        {
            "Regime": "MMLU → ARC test",
            "Token AUROC": fmt3(arc_df.loc["token", "auroc"]),
            "Token ECE": fmt3(arc_df.loc["token", "ece"]),
            "Text AUROC": fmt3(arc_df.loc["text", "auroc"]),
            "Text ECE": fmt3(arc_df.loc["text", "ece"]),
            "Probe AUROC": fmt3(arc_df.loc["probe_mmlu", "auroc"]),
            "Probe ECE": fmt3(arc_df.loc["probe_mmlu", "ece"]),
        },
    ]
    if "probe_arc" in arc_df.index:
        rows.append(
            {
                "Regime": "ARC in-domain",
                "Token AUROC": fmt3(arc_df.loc["token", "auroc"]),
                "Token ECE": fmt3(arc_df.loc["token", "ece"]),
                "Text AUROC": "--",
                "Text ECE": "--",
                "Probe AUROC": fmt3(arc_df.loc["probe_arc", "auroc"]),
                "Probe ECE": fmt3(arc_df.loc["probe_arc", "ece"]),
            }
        )
    if "probe_mmlu_sizematched" in arc_df.index:
        rows.append(
            {
                "Regime": "MMLU (size-matched) → ARC",
                "Token AUROC": "--",
                "Token ECE": "--",
                "Text AUROC": "--",
                "Text ECE": "--",
                "Probe AUROC": fmt3(arc_df.loc["probe_mmlu_sizematched", "auroc"]),
                "Probe ECE": fmt3(arc_df.loc["probe_mmlu_sizematched", "ece"]),
            }
        )
    return pd.DataFrame(rows)


def build_tab6() -> pd.DataFrame:
    """tab6_within_subject: pooled vs within-subject weighted AUROC."""
    ws = pd.read_csv(RESULTS_DIR / "q15" / "within_subject_summary_s42.csv")
    rows = []
    for _, r in ws.iterrows():
        drop = float(r["pooled_auroc"]) - float(r["within_auroc_weighted_mean"])
        rows.append(
            {
                "Method": METHOD_LABELS.get(r["method"], r["method"]),
                "Pooled AUROC": fmt3(r["pooled_auroc"]),
                "Within AUROC (weighted)": fmt3(r["within_auroc_weighted_mean"]),
                "Drop": fmt3(drop),
                "Subjects": int(r["n_subjects_used"]),
            }
        )
    return pd.DataFrame(rows)


def build_tab7() -> pd.DataFrame | None:
    """tab7_robustness (P1): mean +- std over seeds 42/43/44."""
    rob_path = RESULTS_DIR / "q15" / "robustness.csv"
    if not rob_path.exists():
        return None
    rob = pd.read_csv(rob_path)
    methods = list(dict.fromkeys(rob["method"].tolist()))
    rows = []
    for m in methods:
        sub = rob[rob["method"] == m].set_index("metric")
        au_str = f"{sub.loc['auroc', 'mean']:.3f} +/- {sub.loc['auroc', 'std']:.3f}" if "auroc" in sub.index else "--"
        ec_str = f"{sub.loc['ece', 'mean']:.3f} +/- {sub.loc['ece', 'std']:.3f}" if "ece" in sub.index else "--"
        rows.append(
            {
                "Method": METHOD_LABELS.get(m, m),
                "AUROC (mean +/- std)": au_str,
                "ECE (mean +/- std)": ec_str,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSV and LaTeX tables.")
    parser.add_argument("--split_seed", type=int, default=42)
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging("tables")
    cfg = load_config(CONFIG_PATH)

    written = []
    for stem, builder in [
        ("tab1_data_accuracy", build_tab1),
        ("tab2_main_results", build_tab2),
        ("tab3_controls_deltas", build_tab3),
        ("tab4_selective", build_tab4),
        ("tab5_transfer", build_tab5),
        ("tab6_within_subject", build_tab6),
        ("tab7_robustness", build_tab7),
    ]:
        df = builder()
        if df is not None:
            c_path, t_path = save_table(df, stem)
            written.append(str(c_path))
            written.append(str(t_path))
            logger.info("Wrote %s (%d rows) and %s", c_path, len(df), t_path)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        TABLES_DIR / "tables_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"tables_written": len(written) // 2},
        seeds=cfg["seeds"],
        extra={"files": written, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
