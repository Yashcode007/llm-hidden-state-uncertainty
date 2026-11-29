"""Phase 9: Generate RESULTS_DIGEST.md (facts, numbers, verdicts, and file paths only)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.common import (
    CONFIG_PATH,
    FIGURES_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    TABLES_DIR,
    load_config,
    setup_logging,
    write_meta_json,
)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored markdown table without external dependencies."""
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in df.columns:
            v = row[c]
            if pd.isna(v):
                vals.append("--")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def verdict_h1(mm: pd.DataFrame) -> tuple[str, str]:
    p = mm.loc["probe"]
    t = mm.loc["token"]
    ok = (p["auroc"] > t["auroc"])
    verdict = "supported" if ok else "not supported"
    detail = (
        f"Probe AUROC={p['auroc']:.3f} [{p['auroc_lo']:.3f}, {p['auroc_hi']:.3f}] vs "
        f"Token AUROC={t['auroc']:.3f} [{t['auroc_lo']:.3f}, {t['auroc_hi']:.3f}] "
        "(results/q15/metrics_main_s42.csv)."
    )
    return verdict, detail


def verdict_h2(mm: pd.DataFrame, deltas: pd.DataFrame) -> tuple[str, str]:
    p = mm.loc["probe"]
    tx = mm.loc["text"]
    d_row = deltas[(deltas["comparison"] == "probe - text") & (deltas["metric"] == "auroc")].iloc[0]
    verdict = "supported" if (p["auroc"] > tx["auroc"] and bool(d_row["significant"])) else ("mixed" if p["auroc"] > tx["auroc"] else "not supported")
    detail = (
        f"Probe AUROC={p['auroc']:.3f} vs Text AUROC={tx['auroc']:.3f}; "
        f"delta={d_row['delta']:.3f} [{d_row['lo']:.3f}, {d_row['hi']:.3f}], sig={bool(d_row['significant'])} "
        "(results/q15/metrics_main_s42.csv, results/q15/deltas_s42.csv)."
    )
    return verdict, detail


def verdict_h3(ws: pd.DataFrame) -> tuple[str, str]:
    ws_i = ws.set_index("method")
    p_w = float(ws_i.loc["probe", "within_auroc_weighted_mean"])
    t_w = float(ws_i.loc["token", "within_auroc_weighted_mean"])
    p_p = float(ws_i.loc["probe", "pooled_auroc"])
    if p_w > 0.5 and p_w > t_w:
        verdict = "supported"
    elif p_w > 0.5:
        verdict = "mixed"
    else:
        verdict = "not supported"
    detail = (
        f"Within-subject weighted AUROC: Probe={p_w:.3f} (pooled={p_p:.3f}, drop={p_p - p_w:.3f}) vs "
        f"Token={t_w:.3f} across {int(ws_i.loc['probe', 'n_subjects_used'])} subjects "
        "(results/q15/within_subject_summary_s42.csv)."
    )
    return verdict, detail


def verdict_h4(mm: pd.DataFrame, tm: pd.DataFrame, arc: pd.DataFrame) -> tuple[str, str]:
    in_auc = float(mm.loc["probe", "auroc"])
    in_ece = float(mm.loc["probe", "ece"])
    s2h = tm[(tm["method"] == "probe") & (tm["source"] == "STEM") & (tm["target"] == "humanities")].iloc[0]
    h2s = tm[(tm["method"] == "probe") & (tm["source"] == "humanities") & (tm["target"] == "STEM")].iloc[0]
    arc_p = arc.set_index("method").loc["probe_mmlu"]
    auc_drops = (s2h["auroc"] < in_auc) and (h2s["auroc"] < in_auc) and (arc_p["auroc"] < in_auc)
    ece_degrades = (s2h["ece"] > in_ece) and (h2s["ece"] > in_ece) and (arc_p["ece"] > in_ece)
    verdict = "supported" if (auc_drops and ece_degrades) else ("mixed" if (auc_drops or ece_degrades) else "not supported")
    detail = (
        f"In-domain Probe AUROC={in_auc:.3f}, ECE={in_ece:.3f}; "
        f"STEM->humanities AUROC={s2h['auroc']:.3f}, ECE={s2h['ece']:.3f}; "
        f"humanities->STEM AUROC={h2s['auroc']:.3f}, ECE={h2s['ece']:.3f}; "
        f"MMLU->ARC AUROC={arc_p['auroc']:.3f}, ECE={arc_p['ece']:.3f} "
        "(results/q15/transfer_matrix_s42.csv, results/q15/arc_results_s42.csv)."
    )
    return verdict, detail


def verdict_h5(mm: pd.DataFrame, layers: pd.DataFrame) -> tuple[str, str]:
    sh = layers[layers["variant"] == "shuffled"]["test_auroc"]
    sh_min, sh_max = float(sh.min()), float(sh.max())
    pr_auc = float(mm.loc["probe_rand", "auroc"])
    tx_auc = float(mm.loc["text", "auroc"])
    sh_ok = (0.45 <= sh_min) and (sh_max <= 0.55)
    rand_ok = pr_auc <= (tx_auc + 0.05)
    verdict = "supported" if (sh_ok and rand_ok) else ("mixed" if (sh_ok or rand_ok) else "not supported")
    detail = (
        f"Shuffled test AUROC range=[{sh_min:.3f}, {sh_max:.3f}]; "
        f"Rand-init Probe AUROC={pr_auc:.3f} vs Text AUROC={tx_auc:.3f} "
        "(results/q15/probe_layers_s42.csv, results/q15/metrics_main_s42.csv)."
    )
    return verdict, detail


def verdict_h6(mm: pd.DataFrame, vdist: pd.DataFrame, vmeta: dict) -> tuple[str, str]:
    v = mm.loc["verbal"]
    hi_share = float(vdist.loc[vdist["verbal_conf"] >= 0.80, "share"].sum())
    verdict = "supported" if (v["ece"] > 0.15 and v["auroc"] < 0.65) else ("mixed" if v["auroc"] < 0.65 or v["ece"] > 0.15 else "not supported")
    detail = (
        f"Verbal test AUROC={v['auroc']:.3f}, ECE={v['ece']:.3f}, Pearson r={vmeta['pearson_r']:.3f}; "
        f"top-10 values >=0.80 share={hi_share:.3f} "
        "(results/q15/metrics_main_s42.csv, results/q15/verbal_dist_s42.csv, results/q15/verbal_corr_s42.json)."
    )
    return verdict, detail


def verdict_h7(cal: dict, mm: pd.DataFrame) -> tuple[str, str]:
    t_ece = float(mm.loc["token", "ece"])
    ts_ece = float(mm.loc["token_ts", "ece"])
    ok = (ts_ece < t_ece) and bool(cal["mmlu_accuracy_unchanged"])
    verdict = "supported" if ok else "not supported"
    detail = (
        f"T={cal['T']:.3f} (dev ECE {cal['dev_ece_before']:.3f}->{cal['dev_ece_after']:.3f}); "
        f"test ECE {t_ece:.3f}->{ts_ece:.3f}; accuracy unchanged={cal['mmlu_accuracy_unchanged']} "
        "(results/q15/calibration_s42.json, results/q15/metrics_main_s42.csv)."
    )
    return verdict, detail


def main() -> None:
    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging("digest")
    cfg = load_config(CONFIG_PATH)

    q15_dir = RESULTS_DIR / "q15"
    mm = pd.read_csv(q15_dir / "metrics_main_s42.csv").set_index("method")
    deltas = pd.read_csv(q15_dir / "deltas_s42.csv")
    ws = pd.read_csv(q15_dir / "within_subject_summary_s42.csv")
    tm = pd.read_csv(q15_dir / "transfer_matrix_s42.csv")
    arc = pd.read_csv(q15_dir / "arc_results_s42.csv")
    layers = pd.read_csv(q15_dir / "probe_layers_s42.csv")
    sel = json.loads((q15_dir / "probe_selection_s42.json").read_text(encoding="utf-8"))
    cal = json.loads((q15_dir / "calibration_s42.json").read_text(encoding="utf-8"))
    gate = json.loads((q15_dir / "gate.json").read_text(encoding="utf-8"))
    vdist = pd.read_csv(q15_dir / "verbal_dist_s42.csv")
    vcorr = json.loads((q15_dir / "verbal_corr_s42.json").read_text(encoding="utf-8"))
    ce = pd.read_csv(q15_dir / "confident_errors_s42.csv")
    dis = pd.read_csv(q15_dir / "disagreement_s42.csv")
    sz = pd.read_csv(q15_dir / "example_group_sizes_s42.csv")

    h_rows = [
        ("H1 (in-domain)", *verdict_h1(mm)),
        ("H2 (beyond surface)", *verdict_h2(mm, deltas)),
        ("H3 (within-subject)", *verdict_h3(ws)),
        ("H4 (shift)", *verdict_h4(mm, tm, arc)),
        ("H5 (controls)", *verdict_h5(mm, layers)),
        ("H6 (verbal)", *verdict_h6(mm, vdist, vcorr)),
        ("H7 (temperature)", *verdict_h7(cal, mm)),
    ]

    lines = [
        "# Results Digest (Facts and Numbers Only)",
        "",
        "## 1. Setup Actually Run",
        f"- Models: `q15` (`Qwen/Qwen2.5-1.5B-Instruct`, 28 layers, D=1536), `q15rand` (random-init seed 1234)"
        + (", `q05` (`Qwen/Qwen2.5-0.5B-Instruct`, 24 layers, D=896)" if (RESULTS_DIR / "q05" / "metrics_main_s42.csv").exists() else ""),
        f"- Prompt format: `{gate['chosen_format']}` (dev-200 gate: letter_mass={gate['primary']['mean_letter_mass']:.4f}, top1_is_letter={gate['primary']['top1_is_letter_rate']:.4f}, `results/q15/gate.json`)",
        f"- Probe selection (`q15` seed 42): best_layer `ℓ*={sel['best_layer']}`, best_C=`{sel['best_C']}`, dev_auroc=`{sel['dev_auroc']:.4f}` (`results/q15/probe_selection_s42.json`)",
        f"- Temperature scaling (`q15` seed 42): `T={cal['T']:.4f}`, dev NLL `{cal['dev_nll_before']:.4f} -> {cal['dev_nll_after']:.4f}`, dev ECE `{cal['dev_ece_before']:.4f} -> {cal['dev_ece_after']:.4f}` (`results/q15/calibration_s42.json`)",
        f"- Verbal test parse rate (`q15`): `{vcorr['parse_rate_test']:.4f}` (`{vcorr['n_parsed_test']}/{vcorr['n_test']}`, `results/q15/verbal_corr_s42.json`)",
        "",
        "## 2. Hypotheses H1–H7",
    ]
    for h_name, verd, det in h_rows:
        lines.append(f"- **{h_name}**: **{verd}** — {det}")

    lines.extend(["", "## 3. Key Tables (from `tables/*.csv`)"])
    for stem in ("tab1_data_accuracy", "tab2_main_results", "tab3_controls_deltas", "tab5_transfer", "tab6_within_subject", "tab7_robustness"):
        tp = TABLES_DIR / f"{stem}.csv"
        if tp.exists():
            tdf = pd.read_csv(tp)
            lines.append(f"### `{stem}` (`tables/{stem}.csv`)")
            lines.append(df_to_markdown(tdf))
            lines.append("")

    lines.extend(
        [
            "## 4. Analysis Highlights",
            "### Confident-error catch rate (`results/q15/confident_errors_s42.csv`)",
            df_to_markdown(ce),
            "",
            "### Disagreement 2x2 (`results/q15/disagreement_s42.csv`)",
            df_to_markdown(dis),
            "",
            "### Example group sizes (`results/q15/example_group_sizes_s42.csv`)",
            df_to_markdown(sz),
            "",
            "## 5. Anomalies and Decisions",
            Path(ROOT_DIR / "DECISIONS.md").read_text(encoding="utf-8").strip(),
            "",
            "## 6. Generated Figures and Tables",
        ]
    )

    for p in sorted(FIGURES_DIR.glob("fig*")):
        lines.append(f"- `figures/{p.name}`")
    for p in sorted(TABLES_DIR.glob("tab*")):
        lines.append(f"- `tables/{p.name}`")

    digest_path = ROOT_DIR / "RESULTS_DIGEST.md"
    digest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", digest_path)

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        ROOT_DIR / "logs" / "digest_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"hypotheses": len(h_rows)},
        seeds=cfg["seeds"],
        extra={"log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
