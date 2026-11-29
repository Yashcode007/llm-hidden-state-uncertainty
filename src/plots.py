"""Phase 9: Generate all publication figures (.pdf, .png, .txt) using Matplotlib only."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import (
    CONFIG_PATH,
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_dir,
    load_config,
    setup_logging,
    write_meta_json,
)

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
    }
)

COLORS = {
    "token": "#1f77b4",
    "token_ts": "#6baed6",
    "verbal": "#ff7f0e",
    "ptrue": "#9467bd",
    "text": "#7f7f7f",
    "subjprior": "#bcbd22",
    "probe": "#2ca02c",
    "probe_rand": "#8c564b",
    "probe_shuf": "#000000",
    "oracle": "#444444",
}

LABELS = {
    "token": "Token prob",
    "token_ts": "Token + TS",
    "verbal": "Verbal",
    "ptrue": "P(True)",
    "text": "Text baseline",
    "subjprior": "Subject prior",
    "probe": "Probe",
    "probe_rand": "Probe (rand-init)",
    "probe_shuf": "Probe (shuffled)",
    "probe_mmlu": "Probe (MMLU)",
    "probe_arc": "Probe (ARC)",
    "probe_mmlu_sizematched": "Probe (MMLU sub)",
}


def save_fig(fig: plt.Figure, stem: str, caption_text: str, logger) -> list[str]:
    """Save PDF, 300-dpi PNG, and factual .txt caption in figures/."""
    ensure_dir(FIGURES_DIR)
    pdf_p = FIGURES_DIR / f"{stem}.pdf"
    png_p = FIGURES_DIR / f"{stem}.png"
    txt_p = FIGURES_DIR / f"{stem}.txt"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    txt_p.write_text(caption_text.strip() + "\n", encoding="utf-8")
    logger.info("Saved %s (.pdf, .png, .txt)", stem)
    return [str(pdf_p), str(png_p), str(txt_p)]


def plot_fig1_layer_auroc(logger) -> list[str]:
    """fig1_layer_auroc: per-layer probe AUROC vs baselines (q15, plus q05 if available)."""
    tags = ["q15"] + (["q05"] if (RESULTS_DIR / "q05" / "probe_layers_s42.csv").exists() else [])
    n_panels = len(tags)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5, 2.7 if n_panels == 1 else 2.6), sharey=True)
    if n_panels == 1:
        axes = [axes]

    desc_parts = []
    for ax, tag in zip(axes, tags):
        pl = pd.read_csv(RESULTS_DIR / tag / "probe_layers_s42.csv")
        sel = json.loads((RESULTS_DIR / tag / "probe_selection_s42.json").read_text(encoding="utf-8"))
        mm = pd.read_csv(RESULTS_DIR / tag / "metrics_main_s42.csv").set_index("method")
        n_test = int(mm["n"].iloc[0])
        best_l = int(sel["best_layer"])

        real_df = pl[pl["variant"] == "real"].sort_values("layer")
        shuf_df = pl[pl["variant"] == "shuffled"].sort_values("layer")
        rand_df = pl[pl["variant"] == "randinit"].sort_values("layer")

        ax.plot(real_df["layer"], real_df["test_auroc"], color=COLORS["probe"], lw=1.6, label="Probe (test)")
        ax.plot(real_df["layer"], real_df["dev_auroc"], color=COLORS["probe"], lw=0.8, alpha=0.55, ls="-", label="Probe (dev)")
        if len(rand_df) > 0:
            ax.plot(rand_df["layer"], rand_df["test_auroc"], color=COLORS["probe_rand"], lw=1.2, label=LABELS["probe_rand"])
        ax.plot(shuf_df["layer"], shuf_df["test_auroc"], color=COLORS["probe_shuf"], lw=1.1, ls="--", label=LABELS["probe_shuf"])

        # Star at best_layer chosen on dev
        best_test_auc = float(real_df.loc[real_df["layer"] == best_l, "test_auroc"].iloc[0])
        ax.scatter([best_l], [best_test_auc], marker="*", s=85, color=COLORS["probe"], edgecolor="black", zorder=5, label=f"ℓ*={best_l}")

        # Baseline horizontal dashed lines
        for m in ("token", "verbal", "ptrue", "text"):
            if m in mm.index:
                ax.axhline(float(mm.loc[m, "auroc"]), color=COLORS[m], ls=":", lw=1.1, label=f"{LABELS[m]} ({mm.loc[m, 'auroc']:.3f})")

        ax.set_xlabel("Layer index")
        ax.set_title(f"{tag} (n={n_test}, ℓ*={best_l})")
        ax.grid(alpha=0.25)
        desc_parts.append(f"{tag} (n={n_test}, ℓ*={best_l}, test AUROC={best_test_auc:.3f})")

    axes[0].set_ylabel("Test AUROC")
    axes[-1].legend(loc="lower right", fontsize=6.5, ncol=1, framealpha=0.9)
    fig.tight_layout()
    caption = (
        f"Per-layer test AUROC of linear probes (real, random-init if present, shuffled) and dev AUROC across transformer layers for {', '.join(desc_parts)}, "
        "compared against horizontal reference lines for token probability, verbal confidence, P(True) (if run), and the question-text baseline. "
        "The star marks layer ℓ* selected on dev AUROC. Source: results/<tag>/probe_layers_s42.csv, probe_selection_s42.json, metrics_main_s42.csv."
    )
    return save_fig(fig, "fig1_layer_auroc", caption, logger)


def plot_fig2_reliability(logger) -> list[str]:
    """fig2_reliability: 15-bin reliability diagrams + confidence histograms on test."""
    scores = pd.read_csv(RESULTS_DIR / "q15" / "scores_s42.csv")
    test_df = scores[scores["split"] == "test"]
    mm = pd.read_csv(RESULTS_DIR / "q15" / "metrics_main_s42.csv").set_index("method")
    n_test = len(test_df)

    candidates = [("token", "conf_token"), ("token_ts", "conf_token_ts"), ("verbal", "conf_verbal"), ("ptrue", "conf_ptrue"), ("probe", "conf_probe")]
    panels = [(m, c) for m, c in candidates if c in test_df.columns and test_df[c].notna().all()]
    k = len(panels)
    fig = plt.figure(figsize=(5.5, 2.5))
    gs = fig.add_gridspec(2, k, height_ratios=[3, 1], hspace=0.12, wspace=0.28)
    edges = np.linspace(0.0, 1.0, 16)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    y = test_df["correct"].to_numpy(dtype=np.float64)

    for idx, (m, col) in enumerate(panels):
        ax_top = fig.add_subplot(gs[0, idx])
        ax_bot = fig.add_subplot(gs[1, idx], sharex=ax_top)
        conf = test_df[col].to_numpy(dtype=np.float64)
        ece_val = float(mm.loc[m, "ece"])

        bin_accs = np.zeros(15)
        bin_confs = np.zeros(15)
        non_empty = np.zeros(15, dtype=bool)
        for b in range(15):
            mask = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == 0 else (conf > edges[b]) & (conf <= edges[b + 1])
            if np.any(mask):
                non_empty[b] = True
                bin_accs[b] = float(np.mean(y[mask]))
                bin_confs[b] = float(np.mean(conf[mask]))

        ax_top.bar(centers[non_empty], bin_accs[non_empty], width=width * 0.9, color=COLORS[m], alpha=0.75, edgecolor="black", linewidth=0.4, label="Accuracy")
        # Gap shading between bar top and bin confidence/diagonal
        for b in np.flatnonzero(non_empty):
            lo_y = min(bin_accs[b], centers[b])
            hi_y = max(bin_accs[b], centers[b])
            ax_top.bar(centers[b], hi_y - lo_y, bottom=lo_y, width=width * 0.9, color="#ff9999", alpha=0.45, hatch="//", edgecolor="red", linewidth=0.3)

        ax_top.plot([0, 1], [0, 1], "k--", lw=0.9)
        ax_top.set_xlim(0, 1)
        ax_top.set_ylim(0, 1)
        ax_top.set_title(f"{LABELS[m]}\nECE={ece_val:.3f}", fontsize=8)
        ax_top.tick_params(labelbottom=False)
        if idx == 0:
            ax_top.set_ylabel("Accuracy")
        else:
            ax_top.tick_params(labelleft=False)

        ax_bot.hist(conf, bins=edges, color=COLORS[m], alpha=0.8, edgecolor="black", linewidth=0.3)
        ax_bot.set_xlim(0, 1)
        ax_bot.set_xlabel("Conf.")
        if idx == 0:
            ax_bot.set_ylabel("Count")
        ax_bot.tick_params(labelsize=6.5)

    caption = (
        f"15-bin reliability diagrams (top) and confidence histograms (bottom) on the MMLU seed-42 test split for q15 (n={n_test}). "
        "Diagonal dashed lines show perfect calibration; hatched red regions mark calibration gaps. Titles report test ECE from results/q15/metrics_main_s42.csv. "
        "Source: results/q15/scores_s42.csv, results/q15/metrics_main_s42.csv."
    )
    return save_fig(fig, "fig2_reliability", caption, logger)


def plot_fig3_coverage(logger) -> list[str]:
    """fig3_coverage: Accuracy vs coverage curves + oracle + accept-all + coverage@80%."""
    curves = pd.read_csv(RESULTS_DIR / "q15" / "coverage_curves_s42.csv")
    sel = pd.read_csv(RESULTS_DIR / "q15" / "selective_s42.csv")
    mm = pd.read_csv(RESULTS_DIR / "q15" / "metrics_main_s42.csv").set_index("method")
    n_test = int(mm["n"].iloc[0])
    accept_acc = float(sel["accept_all_accuracy"].iloc[0])

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    order = ["oracle", "probe", "token_ts", "token", "ptrue", "text", "subjprior", "verbal", "probe_rand"]
    for m in order:
        sub = curves[curves["method"] == m]
        if len(sub) == 0:
            continue
        ls = ":" if m == "oracle" else "-"
        lw = 1.8 if m == "probe" else 1.2
        ax.plot(sub["coverage"], sub["accuracy"], color=COLORS.get(m, "#333333"), ls=ls, lw=lw, label=LABELS.get(m, m))

    # Mark coverage@0.8 operating points from selective_s42.csv
    cov80 = sel[sel["rule"] == "coverage@0.8"]
    for _, r in cov80.iterrows():
        m = r["method"]
        if m in COLORS:
            ax.scatter([r["test_coverage"]], [r["test_accuracy"]], color=COLORS[m], edgecolor="black", s=30, zorder=5)

    ax.axhline(accept_acc, color="black", ls="--", lw=0.9, label=f"Accept-all ({accept_acc:.3f})")
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Selective accuracy")
    ax.set_xlim(0.05, 1.02)
    ax.set_title(f"Selective accuracy vs. coverage on MMLU test (q15, n={n_test})")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=6.8, ncol=2, framealpha=0.9)
    fig.tight_layout()

    caption = (
        f"Selective accuracy vs. coverage curves on MMLU seed-42 test split for q15 (n={n_test}), compared against the oracle upper bound and the accept-all baseline ({accept_acc:.3f}). "
        "Circular markers highlight the dev-selected coverage@0.8 operating points. Source: results/q15/coverage_curves_s42.csv, results/q15/selective_s42.csv."
    )
    return save_fig(fig, "fig3_coverage", caption, logger)


def plot_fig4_transfer_heatmap(logger) -> list[str]:
    """fig4_transfer_heatmap: 4x4 probe AUROC and (probe - token) AUROC heatmaps."""
    tm = pd.read_csv(RESULTS_DIR / "q15" / "transfer_matrix_s42.csv")
    cats = ["STEM", "humanities", "social_sciences", "other"]
    short = ["STEM", "Hum.", "SocSci", "Other"]

    p_mat = np.zeros((4, 4))
    d_mat = np.zeros((4, 4))
    for i, s in enumerate(cats):
        for j, t in enumerate(cats):
            pa = float(tm[(tm["method"] == "probe") & (tm["source"] == s) & (tm["target"] == t)]["auroc"].iloc[0])
            ta = float(tm[(tm["method"] == "token") & (tm["source"] == s) & (tm["target"] == t)]["auroc"].iloc[0])
            p_mat[i, j] = pa
            d_mat[i, j] = pa - ta

    n_train = int(tm[tm["method"] == "probe"]["n_train"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5))

    im0 = axes[0].imshow(p_mat, cmap="YlGn", vmin=0.55, vmax=max(0.85, float(p_mat.max())))
    axes[0].set_title("(a) Probe AUROC")
    im1 = axes[1].imshow(d_mat, cmap="RdBu_r", vmin=-0.10, vmax=0.10)
    axes[1].set_title("(b) Probe − Token AUROC")

    for ax, mat in ((axes[0], p_mat), (axes[1], d_mat)):
        ax.set_xticks(range(4), short, rotation=20)
        ax.set_yticks(range(4), short)
        ax.set_xlabel("Test category")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="black")
    axes[0].set_ylabel("Train category")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()

    caption = (
        f"4x4 category transfer heatmaps for q15 with equalized training size n_train={n_train} per source category (n_test=2,844 total across the 4 test categories). "
        "(a) Probe test AUROC; (b) Probe AUROC minus Token probability AUROC. Source: results/q15/transfer_matrix_s42.csv."
    )
    return save_fig(fig, "fig4_transfer_heatmap", caption, logger)


def plot_fig5_within_subject(logger) -> list[str]:
    """fig5_within_subject: pooled vs within-subject bars + per-subject scatter."""
    ws_sum = pd.read_csv(RESULTS_DIR / "q15" / "within_subject_summary_s42.csv").set_index("method")
    ws_per = pd.read_csv(RESULTS_DIR / "q15" / "within_subject_s42.csv")
    n_subj = len(ws_per)

    bar_methods = [m for m in ("token", "token_ts", "text", "subjprior", "probe", "probe_rand") if m in ws_sum.index]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6))

    x = np.arange(len(bar_methods))
    w = 0.36
    pooled_vals = [float(ws_sum.loc[m, "pooled_auroc"]) for m in bar_methods]
    within_vals = [float(ws_sum.loc[m, "within_auroc_weighted_mean"]) for m in bar_methods]
    axes[0].bar(x - w / 2, pooled_vals, width=w, color="#4c72b0", label="Pooled")
    axes[0].bar(x + w / 2, within_vals, width=w, color="#55a868", label="Within-subject")
    axes[0].axhline(0.5, color="black", ls="--", lw=0.8)
    axes[0].set_xticks(x, [LABELS.get(m, m).replace(" ", "\n") for m in bar_methods], fontsize=6.5)
    axes[0].set_ylabel("AUROC")
    axes[0].set_ylim(0.45, 0.85)
    axes[0].set_title(f"(a) Pooled vs. within ({n_subj} subjs)")
    axes[0].legend(fontsize=6.5)
    axes[0].grid(axis="y", alpha=0.25)

    sizes = ws_per["n"].to_numpy() * 1.1
    axes[1].scatter(ws_per["token"], ws_per["probe"], s=sizes, color=COLORS["probe"], alpha=0.7, edgecolor="black", linewidth=0.4)
    axes[1].plot([0.3, 1.0], [0.3, 1.0], "k--", lw=0.9)
    axes[1].set_xlim(0.35, 0.95)
    axes[1].set_ylim(0.35, 0.95)
    axes[1].set_xlabel("Within-subject Token AUROC")
    axes[1].set_ylabel("Within-subject Probe AUROC")
    axes[1].set_title("(b) Per-subject Probe vs. Token")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()

    caption = (
        f"Within-subject AUROC analysis across {n_subj} MMLU test subjects meeting n >= 20 and >= 3 examples per class. "
        "(a) Pooled test AUROC vs. sample-weighted mean within-subject AUROC (subject prior drops to 0.500 by construction). "
        "(b) Per-subject probe vs. token AUROC sized by subject test count n. Source: results/q15/within_subject_summary_s42.csv, results/q15/within_subject_s42.csv."
    )
    return save_fig(fig, "fig5_within_subject", caption, logger)


def plot_fig6_arc_transfer(logger) -> list[str]:
    """fig6_arc_transfer: AUROC (with CIs) and ECE on ARC test."""
    arc = pd.read_csv(RESULTS_DIR / "q15" / "arc_results_s42.csv")
    mm = pd.read_csv(RESULTS_DIR / "q15" / "metrics_main_s42.csv").set_index("method")
    in_domain_probe = float(mm.loc["probe", "auroc"])
    n_arc = int(pd.read_csv(RESULTS_DIR / "q15" / "scores_arc_s42.csv").shape[0])

    order = [m for m in ("token", "token_ts", "verbal", "ptrue", "text", "probe_mmlu", "probe_arc", "probe_mmlu_sizematched") if m in arc["method"].values]
    sub = arc.set_index("method").loc[order].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7))
    x = np.arange(len(sub))
    bar_colors = [COLORS.get(m, "#2ca02c") for m in sub["method"]]

    yerr_lo = sub["auroc"] - sub["auroc_lo"]
    yerr_hi = sub["auroc_hi"] - sub["auroc"]
    axes[0].bar(x, sub["auroc"], color=bar_colors, edgecolor="black", linewidth=0.4)
    axes[0].errorbar(x, sub["auroc"], yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    axes[0].axhline(in_domain_probe, color=COLORS["probe"], ls="--", lw=1.0, label=f"MMLU probe ({in_domain_probe:.3f})")
    axes[0].set_ylabel("ARC Test AUROC")
    axes[0].set_xticks(x, [LABELS.get(m, m) for m in sub["method"]], rotation=30, ha="right", fontsize=6.5)
    axes[0].set_ylim(0.45, 0.90)
    axes[0].set_title(f"(a) AUROC (n={n_arc})")
    axes[0].legend(fontsize=6.5)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, sub["ece"], color=bar_colors, edgecolor="black", linewidth=0.4)
    axes[1].set_ylabel("ARC Test ECE (lower is better)")
    axes[1].set_xticks(x, [LABELS.get(m, m) for m in sub["method"]], rotation=30, ha="right", fontsize=6.5)
    axes[1].set_title(f"(b) ECE (n={n_arc})")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()

    caption = (
        f"MMLU-to-ARC-Challenge transfer on ARC test (n={n_arc}, q15). (a) Test AUROC with 95% bootstrap CIs and MMLU in-domain probe reference line ({in_domain_probe:.3f}); "
        "(b) Test ECE (15 bins). Source: results/q15/arc_results_s42.csv, results/q15/metrics_main_s42.csv."
    )
    return save_fig(fig, "fig6_arc_transfer", caption, logger)


def plot_fig7_conf_hist(logger) -> list[str]:
    """fig7_conf_hist: overlaid confidence histograms for correct vs wrong on test."""
    scores = pd.read_csv(RESULTS_DIR / "q15" / "scores_s42.csv")
    test_df = scores[scores["split"] == "test"]
    n_test = len(test_df)

    candidates = [("token", "conf_token"), ("token_ts", "conf_token_ts"), ("verbal", "conf_verbal"), ("ptrue", "conf_ptrue"), ("text", "conf_text"), ("probe", "conf_probe")]
    panels = [(m, c) for m, c in candidates if c in test_df.columns and test_df[c].notna().all()]
    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5, 2.0 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(0.0, 1.0, 21)

    corr_mask = test_df["correct"] == 1
    for i, (m, col) in enumerate(panels):
        ax = axes[i]
        ax.hist(test_df.loc[corr_mask, col], bins=bins, density=True, alpha=0.55, color="#2ca02c", label="Correct")
        ax.hist(test_df.loc[~corr_mask, col], bins=bins, density=True, alpha=0.55, color="#d62728", label="Wrong")
        ax.set_title(LABELS[m], fontsize=8)
        if i % ncols == 0:
            ax.set_ylabel("Density")
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Confidence")
    for j in range(len(panels), len(axes)):
        axes[j].axis("off")
    axes[0].legend(fontsize=6.5)
    fig.suptitle(f"Confidence distributions by correctness on MMLU test (q15, n={n_test})", fontsize=9)
    fig.tight_layout()

    caption = (
        f"Overlaid density histograms of predicted confidence for correct vs. wrong answers on MMLU seed-42 test split (q15, n={n_test}). "
        "Source: results/q15/scores_s42.csv."
    )
    return save_fig(fig, "fig7_conf_hist", caption, logger)


def plot_fig8_breakdowns(logger) -> list[str]:
    """fig8_breakdowns (P1): token vs probe AUROC by length quartile, negation, and category."""
    bd_path = RESULTS_DIR / "q15" / "breakdowns_s42.csv"
    if not bd_path.exists():
        return []
    bd = pd.read_csv(bd_path)
    n_total = int(bd[bd["group_type"] == "category"]["n"].sum())

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.4), sharey=True)
    specs = [("length_quartile", "(a) Question length"), ("negation", "(b) Negation keyword"), ("category", "(c) Category")]
    for ax, (gtype, title) in zip(axes, specs):
        sub = bd[bd["group_type"] == gtype].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["auroc_token"], width=w, color=COLORS["token"], label="Token")
        ax.bar(x + w / 2, sub["auroc_probe"], width=w, color=COLORS["probe"], label="Probe")
        lbls = [f"{r['group_value']}\n(n={int(r['n'])})" for _, r in sub.iterrows()]
        ax.set_xticks(x, lbls, rotation=22, ha="right", fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0.5, 0.90)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test AUROC")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()

    caption = (
        f"Test AUROC of token probability vs. linear probe across (a) question-length quartiles, (b) uppercase negation keyword presence, and (c) MMLU category for q15 (n={n_total}). "
        "Source: results/q15/breakdowns_s42.csv."
    )
    return save_fig(fig, "fig8_breakdowns", caption, logger)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all project figures.")
    parser.add_argument("--split_seed", type=int, default=42)
    args = parser.parse_args()

    start_time = datetime.now(timezone.utc)
    logger, log_path = setup_logging("plots")
    cfg = load_config(CONFIG_PATH)

    files: list[str] = []
    files.extend(plot_fig1_layer_auroc(logger))
    files.extend(plot_fig2_reliability(logger))
    files.extend(plot_fig3_coverage(logger))
    files.extend(plot_fig4_transfer_heatmap(logger))
    files.extend(plot_fig5_within_subject(logger))
    files.extend(plot_fig6_arc_transfer(logger))
    files.extend(plot_fig7_conf_hist(logger))
    files.extend(plot_fig8_breakdowns(logger))

    end_time = datetime.now(timezone.utc)
    write_meta_json(
        FIGURES_DIR / "plots_meta.json",
        config=cfg,
        start_time=start_time,
        end_time=end_time,
        row_counts={"figures_files": len(files)},
        seeds=cfg["seeds"],
        extra={"files": files, "log_file": str(log_path)},
    )


if __name__ == "__main__":
    main()
