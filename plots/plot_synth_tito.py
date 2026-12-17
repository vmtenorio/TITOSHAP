"""
plot_synth_tito.py — Regenerate figures for the synthetic TITO metric-validation
experiment from saved artifacts only (outputs/synth_tito/results.json).

Does NOT run the model or recompute any attribution/metric — pure visualization,
kept independent from exp_synth_tito.py per the project's experiment-style rules.

Usage:
    python plot_synth_tito.py
Outputs (written next to the results):
    outputs/synth_tito/faithfulness_bar.png
    outputs/synth_tito/recovery_aggregated_bar.png
    outputs/synth_tito/recovery_per_output_step_bar.png
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(BASE, "outputs/synth_tito")
RESULTS_JSON = os.path.join(OUT_DIR, "results.json")

METHOD_COLORS = {
    "App1":        "#1f77b4",
    "App1_cell":   "#17becf",
    "App2":        "#ff7f0e",
    "App3":        "#2ca02c",
    "App4":        "#d62728",
    "KernelSHAP":  "#9467bd",
    "IntGrad":     "#8c564b",
    "GradxInput":  "#e377c2",
    "Random":      "#7f7f7f",
}


def _bar_with_err(ax, methods, means, stds, ylabel, title, colors):
    x = np.arange(len(methods))
    ax.bar(x, means, yerr=stds, capsize=3,
           color=[colors.get(m, "#333333") for m in methods], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)


def main():
    with open(RESULTS_JSON) as fh:
        results = json.load(fh)

    summary = results["summary"]
    methods = results["metadata"]["methods"]

    # ---- Faithfulness: AUDC (lower better) + AUIC (higher better) ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    audc_means = [summary[m]["audc"]["mean"] for m in methods]
    audc_stds = [summary[m]["audc"]["std"] for m in methods]
    auic_means = [summary[m]["auic"]["mean"] for m in methods]
    auic_stds = [summary[m]["auic"]["std"] for m in methods]

    _bar_with_err(axes[0], methods, audc_means, audc_stds,
                  "AUDC (lower = better)", "Temporal deletion faithfulness", METHOD_COLORS)
    _bar_with_err(axes[1], methods, auic_means, auic_stds,
                  "AUIC (higher = better)", "Temporal insertion faithfulness", METHOD_COLORS)
    fig.suptitle("Synthetic TITO — temporal faithfulness (all output steps)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "faithfulness_bar.png"), dpi=150)
    plt.close(fig)

    # ---- Recovery: aggregated ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key, label in zip(
        axes, ["prec_k", "ap", "spearman"], ["Precision@K", "Average Precision", "Spearman rho"]
    ):
        means = [summary[m]["recovery_aggregated"][key]["mean"] for m in methods]
        stds = [summary[m]["recovery_aggregated"][key]["std"] for m in methods]
        _bar_with_err(ax, methods, means, stds, label, f"Aggregated recovery — {label}", METHOD_COLORS)
    fig.suptitle("Synthetic TITO — ground-truth recovery (aggregated over time)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "recovery_aggregated_bar.png"), dpi=150)
    plt.close(fig)

    # ---- Recovery: per-output-step (the time-resolved claim) ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key, label in zip(
        axes, ["prec_k", "ap", "spearman"], ["Precision@K", "Average Precision", "Spearman rho"]
    ):
        means = [summary[m]["recovery_per_output_step"][key]["mean"] for m in methods]
        stds = [summary[m]["recovery_per_output_step"][key]["std"] for m in methods]
        _bar_with_err(ax, methods, means, stds, label, f"Per-output-step recovery — {label}", METHOD_COLORS)
    fig.suptitle("Synthetic TITO — ground-truth recovery (per output timestep, averaged)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "recovery_per_output_step_bar.png"), dpi=150)
    plt.close(fig)

    print(f"[plot_synth_tito] Saved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
