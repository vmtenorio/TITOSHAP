"""
plot_new_metrics.py — Figures for the metric family added 2026-09-24, from saved
artifacts only (outputs/<ds>_tito/results.json).

Does NOT run the model or recompute anything — pure visualization, kept independent from
the experiment drivers per the project's experiment-style rules.

Usage:
    DS=synth python plot_new_metrics.py
    DS=amr   python plot_new_metrics.py
Outputs (written next to the results):
    outputs/<ds>_tito/deletion_operator_sensitivity.png
    outputs/<ds>_tito/hrx_margin.png
    outputs/<ds>_tito/coherence_tcc.png
    outputs/<ds>_tito/sensitivity_n.png

What each figure is for:
  deletion_operator_sensitivity — the same rankings scored under three deletion operators.
      Under "mean" the metric's perturbation coincides with Occlusion's definition, so
      Occlusion is the metric's oracle rather than a competitor; "ffill" and "road" break
      that coincidence. If the leaderboard reorders across panels, the leaderboard was
      measuring the operator, not the methods (Rong et al. ICML 2022; Picard et al.
      arXiv:2512.11433).
  hrx_margin — g_shuffled - g_own. Positive means a step's own attribution row explains
      that step better than another step's row does. Methods with no output axis sit at
      exactly 0 by construction; that zero line is the paper's premise, drawn.
  coherence_tcc — raw output-axis coherence (x) against its prediction-conditioned form
      (y). The (1.0, 0.0) corner is where collapsed methods land: perfectly "coherent"
      because they never change, and worthless because they never track the model.
  sensitivity_n — correlation between summed attributions and the true deletion effect,
      swept over coalition size. Single-cell occlusion is exact at n=1 by definition and
      decays; the curve, not any single n, is the comparison.
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS = os.environ.get("DS", "synth")
# OUT_SUFFIX matches the drivers (e.g. "_tuned" -> outputs/<ds>_tito_tuned).
OUT_DIR = os.path.join(BASE, "outputs", f"{DS}_tito" + os.environ.get("OUT_SUFFIX", ""))
RESULTS_JSON = os.path.join(OUT_DIR, "results.json")

# Ours vs. native-per-output baselines vs. collapsed workarounds — the three groups the
# paper argues about, kept visually separable in every figure.
OURS = {"App1", "App1_cell", "App2", "App2_cell", "App3", "App4"}
COLLAPSED = {"Occlusion_mean", "Occlusion_last", "Random"}

PRETTY = {
    "App1": "TITO-KS", "App1_cell": "TITO-KSc", "App2": "TITO-CAU",
    "App2_cell": "TITO-CAUc", "App3": "TITO-SMO", "App4": "TITO-LR",
    "Occlusion_mean": "Occl-mean", "Occlusion_last": "Occl-last",
    "GradxInput": "Grad x Input",
}


def _color(m):
    if m in OURS:
        return "#1f77b4"
    if m in COLLAPSED:
        return "#7f7f7f"
    return "#d62728"


def _label(m):
    return PRETTY.get(m, m)


def _load():
    with open(RESULTS_JSON) as fh:
        res = json.load(fh)
    summary = res["summary"]
    meta = res.get("metadata", res.get("meta", {}))
    methods = meta.get("methods") or list(summary.keys())
    return summary, meta, [m for m in methods if m in summary], res.get("raw", {})


def _sem(raw, m, key):
    """Standard error of the mean, NOT the sample standard deviation.

    Every method is scored on the same instances, so the spread across instances is mostly
    "how hard is this instance", which is shared by all methods and cancels in a comparison.
    Bars drawn with the sample std make every difference look insignificant; see
    analyze_paired.py for the paired test that actually decides them.
    """
    v = np.asarray(raw.get(m, {}).get(key, []), dtype=float)
    v = v[~np.isnan(v)]
    return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0


def _tied_with_best(key):
    """Methods statistically indistinguishable from the best, per analyze_paired.py."""
    p = os.path.join(OUT_DIR, "paired_stats.json")
    if not os.path.exists(p):
        return set()
    with open(p) as fh:
        st = json.load(fh)
    return set(st.get("metrics", {}).get(key, {}).get("tied_with_best", []))


def fig_deletion_operators(summary, meta, methods, raw):
    ops = meta.get("deletion_ops") or ["mean"]
    ops = [o for o in ops if f"audc_{o}" in summary[methods[0]]]
    if not ops:
        return
    # Order methods by the LAST operator (the one whose perturbation does not coincide
    # with any baseline method's definition), so the reordering against "mean" is visible.
    order = sorted(methods, key=lambda m: summary[m][f"audc_{ops[-1]}"]["mean"])
    fig, axes = plt.subplots(1, len(ops), figsize=(5.2 * len(ops), 5.0), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, op in zip(axes, ops):
        means = [summary[m][f"audc_{op}"]["mean"] for m in order]
        sems = [_sem(raw, m, f"audc_{op}") for m in order]
        tied = _tied_with_best(f"audc_{op}")
        y = np.arange(len(order))
        # Methods tied with the best get a heavy outline: with N=50 that tie is what can
        # honestly be claimed, and the bar heights alone would suggest a strict ordering.
        ax.barh(y, means, xerr=sems, capsize=2,
                color=[_color(m) for m in order], alpha=0.85,
                edgecolor=["k" if m in tied else "none" for m in order],
                linewidth=[1.6 if m in tied else 0 for m in order])
        ax.set_yticks(y)
        ax.set_yticklabels([("* " if m in tied else "") + _label(m) for m in order],
                           fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.6)
        note = " (= Occlusion's own definition)" if op == "mean" else ""
        ax.set_title(f"delete -> {op}{note}", fontsize=10)
        ax.set_xlabel("AUDC per output step (lower = better), bars = SEM", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"{DS}: the same attributions, scored under three deletion operators\n"
                 "* = statistically tied with the best method (paired Wilcoxon, p >= 0.05)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(OUT_DIR, "deletion_operator_sensitivity.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


def fig_hrx(summary, meta, methods, raw):
    key = next((k for k in summary[methods[0]] if k.startswith("hrx_margin_")), None)
    if key is None:
        return
    order = sorted(methods, key=lambda m: -summary[m][key]["mean"])
    means = [summary[m][key]["mean"] for m in order]
    stds = [_sem(raw, m, key) for m in order]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(order))
    ax.bar(x, means, yerr=stds, capsize=3,
           color=[_color(m) for m in order], alpha=0.85)
    ax.axhline(0, color="k", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels([_label(m) for m in order], rotation=30,
                                         ha="right", fontsize=8)
    ax.set_ylabel("g_shuffled - g_own   (higher = own row is better), bars = SEM",
                  fontsize=9)
    ax.set_title(f"{DS}: HRX margin — does an output step's own attribution row beat "
                 "another step's?", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.annotate("methods with no output axis are pinned to 0 by construction",
                xy=(0.98, 0.04), xycoords="axes fraction", ha="right", fontsize=8,
                color="#555555")
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "hrx_margin.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


def fig_coherence(summary, methods):
    if "tcc" not in summary[methods[0]]:
        return
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    for m in methods:
        xv = summary[m]["coherence"]["mean"]
        yv = summary[m]["tcc"]["mean"]
        ax.scatter(xv, yv, s=70, color=_color(m), alpha=0.85, zorder=3)
        ax.annotate(_label(m), (xv, yv), textcoords="offset points", xytext=(6, 4),
                    fontsize=8)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("coherence: mean cos(Phi[t], Phi[t+1])  — 1.0 also means 'never changes'",
                  fontsize=9)
    ax.set_ylabel("tcc: corr(explanation change, prediction change)  — higher = better",
                  fontsize=9)
    ax.set_title(f"{DS}: raw output-axis coherence vs. its prediction-conditioned form",
                 fontsize=11)
    ax.grid(alpha=0.3)
    # The dead corner: perfectly stable and completely uninformative.
    ax.annotate("collapsed methods land here:\nperfectly 'coherent', zero tracking",
                xy=(1.0, 0.0), xytext=(-12, 34), textcoords="offset points",
                ha="right", fontsize=8, color="#555555",
                arrowprops=dict(arrowstyle="->", color="#999999", lw=0.8))
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "coherence_tcc.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


def fig_sensitivity_n(summary, methods):
    curves = {m: summary[m].get("sensitivity_n") or {} for m in methods}
    if not any(curves.values()):
        return
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for m in methods:
        c = curves[m]
        if not c:
            continue
        ns = sorted(int(k) for k in c)
        ax.plot(ns, [c[str(n)] for n in ns], marker="o", ms=3.5, lw=1.4,
                color=_color(m), alpha=0.8, label=_label(m))
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("coalition size n (cells deleted at once, log scale)", fontsize=9)
    ax.set_ylabel("corr( sum of attributions over S ,  true effect of deleting S )",
                  fontsize=9)
    ax.set_title(f"{DS}: Sensitivity-n swept over coalition size", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "sensitivity_n.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print("wrote", p)


def main():
    summary, meta, methods, raw = _load()
    fig_deletion_operators(summary, meta, methods, raw)
    fig_hrx(summary, meta, methods, raw)
    fig_coherence(summary, methods)
    fig_sensitivity_n(summary, methods)


if __name__ == "__main__":
    main()
