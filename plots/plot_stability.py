"""
plot_stability.py — plots for the attribution-stability-under-noise experiment
(exp_stability_tito.py), consuming ONLY outputs/stability_<DS>/results.json (no model, no
recompute). Usage: DS=synth python plot_stability.py (or DS=hapt). Writes
outputs/stability_<DS>/stability.png into the same directory.
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

METRICS = [
    ("spearman_agg", "Spearman rho (aggregated (T,F) map)"),
    ("spearman_perstep", "mean per-output-step Spearman rho"),
    ("jaccard_topk", "Jaccard overlap, top-10% cells"),
]


def main():
    ds = os.environ.get("DS", sys.argv[1] if len(sys.argv) > 1 else None)
    if not ds:
        raise SystemExit("Set DS=<synth|hapt>")
    out_dir = os.path.join(BASE, "outputs", f"stability_{ds}")
    with open(os.path.join(out_dir, "results.json")) as fh:
        d = json.load(fh)
    summary = d["summary"]
    meta = d["metadata"]
    methods = list(summary.keys())
    sigma_keys = sorted(summary[methods[0]].keys(), key=float)
    sigmas = [float(s) for s in sigma_keys]

    colors = {}
    cmap = plt.get_cmap("tab20")
    for i, m in enumerate(methods):
        colors[m] = "#888888" if m == "Random" else cmap(i / max(1, len(methods) - 1))

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.2))

    for ax, (key, title) in zip(axes[:3], METRICS):
        for m in methods:
            ys = [summary[m][sk][key]["mean"] for sk in sigma_keys]
            es = [summary[m][sk][key]["std"] for sk in sigma_keys]
            style = "--" if m == "Random" else "-"
            marker = "x" if m == "Random" else "o"
            ax.errorbar(sigmas, ys, yerr=es, label=m, color=colors[m], marker=marker,
                        linestyle=style, capsize=3, linewidth=1.6 if m != "Random" else 1.2)
        ax.set_xlabel("sigma (multiple of per-feature std)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.set_xticks(sigmas)
        ax.grid(alpha=0.3)

    # Sanity-check panel: how much the model's own prediction moved.
    ax = axes[3]
    pdel = d.get("pred_delta_by_sigma", {})
    pdel_keys = sorted(pdel.keys(), key=float) if pdel else sigma_keys
    if pdel:
        ys = [pdel[sk]["mean"] for sk in pdel_keys]
        es = [pdel[sk]["std"] for sk in pdel_keys]
        xs = [float(s) for s in pdel_keys]
    else:
        # fall back to the (duplicated) per-method pred_delta of the first method.
        ys = [summary[methods[0]][sk]["pred_delta"]["mean"] for sk in sigma_keys]
        es = [summary[methods[0]][sk]["pred_delta"]["std"] for sk in sigma_keys]
        xs = sigmas
    ax.errorbar(xs, ys, yerr=es, color="#c00000", marker="s", capsize=3)
    ax.set_xlabel("sigma (multiple of per-feature std)")
    ax.set_ylabel("pred_delta = mean_t |p(x)-p(x+eps)|")
    ax.set_title("SANITY CHECK: model prediction movement")
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(methods), 8),
               bbox_to_anchor=(0.5, 1.10), fontsize=9)
    fig.suptitle(
        f"Attribution stability under input noise — {ds}  "
        f"(N={meta['N_explain']}, R={meta['R']}"
        + (", STOPPED EARLY" if meta.get("stopped_early") else "") + ")",
        y=1.18, fontsize=13,
    )
    fig.tight_layout()
    p = os.path.join(out_dir, "stability.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"[plot_stability] saved {p}")


if __name__ == "__main__":
    main()
