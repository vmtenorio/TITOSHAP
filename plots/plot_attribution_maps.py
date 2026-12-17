"""plot_attribution_maps.py — qualitative attribution figures. Consumes ONLY the artifacts
written by exp_attribution_maps.py; never loads a model.

Three figures per dataset:

 (A) temporal_support.png — THE diagnostic plot. One panel per method, each a T_o x T_i
     image of sum_f |Phi[t_o, t, f]| (row-normalised). The model is a unidirectional RNN, so
     output step t_o can only depend on input steps t <= t_o: everything strictly above the
     drawn diagonal is provably impossible. On the synthetic data the TRUE dependence is a
     narrow band of width w=3 hugging the diagonal, drawn as dashed lines. This single plot
     shows at a glance whether a method (i) respects causality, (ii) recovers the sliding
     window, or (iii) just broadcasts one map across every output step.

 (B) cells_by_output_step.png — the T_i x F heatmap per output step, for a few output steps,
     with the exact ground-truth cells boxed in red and the causal boundary marked. This is
     the view described in the original request.

 (C) feature_by_output_step.png — F x T_o heatmap of sum_t |Phi[t_o, t, f]|, i.e. "which
     variable drove the prediction on day t_o", with feature names. This is the view a
     clinician reads for ICU/AMR; the top-k features per method are printed alongside.

Usage:  DS=synth python3 plot_attribution_maps.py
"""
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NICE = {"App1": "TITO-KS", "App1_cell": "TITO-KSc", "App2": "TITO-CAU",
        "App2_cell": "TITO-CAUc", "App3": "TITO-SMO", "App4": "TITO-LR",
        "Occlusion": "Occlusion", "Occlusion_last": "Occl_last",
        "Occlusion_mean": "Occl_mean", "IntGrad": "IntGrad",
        "GradxInput": "GradxInput", "Random": "Random", "WinTSR": "WinTSR"}
OURS = {"App1", "App1_cell", "App2", "App2_cell", "App3", "App4"}

# Draw order: ours first, then native per-output baselines, then collapsed controls.
ORDER = ["App2", "App2_cell", "App1", "App1_cell", "App4", "App3",
         "Occlusion", "WinTSR", "IntGrad", "GradxInput",
         "Occlusion_mean", "Occlusion_last", "Random"]


def _norm_rows(M):
    """Scale each output step by its OWN maximum.

    Sum-normalisation was tried first and hides the structure: attribution magnitude decays
    with t_o and later rows have more causal cells to share the mass, so every late row goes
    uniformly dark regardless of its shape. Dividing by the row max keeps the SHAPE of each
    output step's dependence visible, which is the whole point of the figure. A row of zeros
    stays zero.
    """
    mx = M.max(axis=1, keepdims=True)
    return np.divide(M, mx, out=np.zeros_like(M), where=mx > 0)


def fig_temporal_support(store, meta, out_path):
    idx = meta["instances"][0]
    attr = store[idx]["attr"]
    T_o, T_i, F = attr[ORDER[0]].shape
    gt = meta.get("ground_truth") or {}
    w = gt.get("causal_window_w")

    methods = [m for m in ORDER if m in attr]
    ncol = 5
    nrow = int(np.ceil(len(methods) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.1 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, m in zip(axes, methods):
        M = _norm_rows(np.abs(attr[m]).sum(axis=2))          # (T_o, T_i)
        # fixed 0-1 scale: without it, a map that is flat over t (App1 broadcasts one value
        # per feature over every input step) has float-level noise stretched to full range.
        ax.imshow(M, aspect="auto", cmap="viridis", origin="upper", vmin=0, vmax=1,
                  extent=[-0.5, T_i - 0.5, T_o - 0.5, -0.5])
        # causal boundary: t = t_o. Above-right of this line is provably impossible.
        ax.plot([-0.5, T_o - 0.5], [-0.5, T_o - 0.5], color="red", lw=1.2)
        if w:
            ax.plot([-0.5 - (w - 1), T_o - 0.5 - (w - 1)], [-0.5, T_o - 0.5],
                    color="red", lw=1.0, ls="--")
        leak = float(sum(np.abs(attr[m])[t, t + 1:, :].sum() for t in range(T_o))
                     / max(np.abs(attr[m]).sum(), 1e-12))
        title = NICE.get(m, m) + ("  *" if m in OURS else "")
        ax.set_title(f"{title}\nleak={leak:.3f}", fontsize=9,
                     fontweight="bold" if m in OURS else "normal")
        ax.set_xlabel("input step $t$", fontsize=8)
        ax.set_ylabel("output step $t_o$", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(methods):]:
        ax.axis("off")

    sub = ("solid red = causal boundary $t=t_o$ (anything above it is impossible); "
           + (f"dashed = true window start $t_o-{w-1}$" if w else "")) 
    fig.suptitle(f"Temporal support of the attribution, $\\sum_f |\\Phi[t_o,t,f]|$ "
                 f"(row-normalised) — instance {idx}\n{sub}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("saved", out_path)


def fig_cells_by_output_step(store, meta, out_path, steps=None):
    idx = meta["instances"][0]
    attr = store[idx]["attr"]
    T_o, T_i, F = attr[ORDER[0]].shape
    gt = meta.get("ground_truth") or {}
    imp = gt.get("important_features")
    w = gt.get("causal_window_w")
    if steps is None:
        steps = [max(1, T_o // 5), T_o // 2, (3 * T_o) // 4, T_o - 1]
    methods = [m for m in ORDER if m in attr]

    fig, axes = plt.subplots(len(methods), len(steps),
                             figsize=(2.5 * len(steps), 1.55 * len(methods)))
    axes = np.atleast_2d(axes)
    for r, m in enumerate(methods):
        A = np.abs(attr[m])
        for c, t_o in enumerate(steps):
            ax = axes[r, c]
            # Normalise per panel: magnitudes shrink with t_o, so a shared scale would leave
            # the late output steps uniformly black and unreadable. We compare SHAPE here.
            panel = A[t_o]
            pmax = panel.max()
            panel = panel / pmax if pmax > 0 else panel
            ax.imshow(panel.T, aspect="auto", cmap="viridis", vmin=0, vmax=1,
                      origin="upper", extent=[-0.5, T_i - 0.5, F - 0.5, -0.5])
            ax.axvline(t_o + 0.5, color="red", lw=1.0)          # causal boundary
            if imp and w:                                        # exact ground-truth cells
                t0 = max(0, t_o - w + 1)
                ax.add_patch(Rectangle((t0 - 0.5, min(imp) - 0.5), (t_o - t0 + 1),
                                       (max(imp) - min(imp) + 1),
                                       fill=False, edgecolor="red", lw=1.6, ls="--"))
            if r == 0:
                ax.set_title(f"$t_o={t_o}$", fontsize=9)
            if c == 0:
                ax.set_ylabel(NICE.get(m, m), fontsize=8,
                              fontweight="bold" if m in OURS else "normal")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Attribution over (input step, feature) per output step — instance {idx}\n"
                 "red line = causal boundary; dashed box = exact ground-truth cells",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("saved", out_path)


def fig_feature_by_output_step(store, meta, out_path, top_k=15):
    idx = meta["instances"][0]
    attr = store[idx]["attr"]
    names = meta["feature_names"]
    methods = [m for m in ORDER if m in attr]
    ncol = 5
    nrow = int(np.ceil(len(methods) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 4.2 * nrow))
    axes = np.atleast_1d(axes).ravel()

    # Rank features by total attribution under the cell-level causal variant, and show that
    # same feature order for every method so the panels are directly comparable.
    ref = "App2_cell" if "App2_cell" in attr else methods[0]
    order_f = np.argsort(np.abs(attr[ref]).sum(axis=(0, 1)))[::-1][:top_k]

    for ax, m in zip(axes, methods):
        M = np.abs(attr[m]).sum(axis=1)[:, order_f].T          # (top_k, T_o)
        s = M.sum(axis=0, keepdims=True)
        M = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
        ax.imshow(M, aspect="auto", cmap="magma", origin="upper")
        ax.set_yticks(range(len(order_f)))
        ax.set_yticklabels([names[i] for i in order_f], fontsize=6)
        ax.set_xlabel("output step $t_o$", fontsize=8)
        ax.set_title(NICE.get(m, m), fontsize=9,
                     fontweight="bold" if m in OURS else "normal")
        ax.tick_params(axis="x", labelsize=7)
    for ax in axes[len(methods):]:
        ax.axis("off")
    fig.suptitle(f"Which variable drove the prediction at each output step — instance {idx}\n"
                 f"(feature order fixed by {NICE.get(ref, ref)}; each column normalised)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("saved", out_path)


def main():
    ds = os.environ.get("DS", "synth")
    d = os.path.join(BASE, "outputs", f"attrmaps_{ds}")
    with open(os.path.join(d, "results.pkl"), "rb") as fh:
        blob = pickle.load(fh)
    meta, store = blob["metadata"], blob["instances"]
    fig_temporal_support(store, meta, os.path.join(d, "temporal_support.png"))
    fig_cells_by_output_step(store, meta, os.path.join(d, "cells_by_output_step.png"))
    fig_feature_by_output_step(store, meta, os.path.join(d, "feature_by_output_step.png"))


if __name__ == "__main__":
    main()
