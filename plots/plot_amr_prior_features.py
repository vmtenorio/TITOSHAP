"""plot_amr_prior_features.py — does each method rank the a-priori AMR risk factors highly?

Consumes ONLY outputs/attrmaps_<DS>/results.pkl written by exp_attribution_maps.py; never
loads a model.

A-priori groups are the established ICU risk factors for acquiring multidrug-resistant
bacteria (colonisation pressure, prior antibiotic exposure, invasive devices). They are
fixed here BEFORE looking at the attributions, so the enrichment check is not circular.

Figures (written next to the artifact):
 (A) prior_heatmap.png — per method, a (feature x output step) heatmap of
     sum_t |Phi[t_o, t, f]| averaged over instances, each column normalised. Rows are the
     union of every method's top-k features; row labels are coloured by a-priori group.
 (B) prior_ranking.png — per method, the percentile rank of every a-priori feature in the
     instance-averaged global importance, grouped; the dashed line is the 50% chance level.
Also writes prior_enrichment.json (mean percentile per group and method; chance = 0.5).

Usage:  DS=amr_tuned python3 plot_amr_prior_features.py
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_attribution_maps import NICE, OURS, BASE

PRIOR_GROUPS = {
    "colonisation pressure": ["acinet_pc", "enterob_pc", "enteroc_pc", "pseud_pc",
                              "staph_pc", "stenot_pc", "n_pat_MR"],
    "prior antibiotics": ["AMG", "CAR", "CF1", "CF3", "CF4", "GLI", "LIN", "LIP", "MAC",
                          "NTI", "OXA", "PAP", "PEN", "POL", "QUI", "SUL"],
    "invasive devices": ["hoursVM", "hoursTracheo", "n_catheters", "C01_PIVC1", "C01_PIVC2",
                         "C02_CVC_YD", "C02_CVC_SD", "C02_CVC_SI", "C02_CVC_FD",
                         "C02_CVC_YI", "C02_CVC_FI"],
}
GROUP_COLOR = {"colonisation pressure": "#c0392b", "prior antibiotics": "#1f6fb4",
               "invasive devices": "#2e8b57"}
METHODS = ["App2", "App2_cell", "App1", "App4", "App3", "Occlusion", "IntGrad", "Random"]


def provisional_names(names, F):
    """The 72-name AMR list is one short of the 73 data columns (experiment.py has the same
    list). Column statistics (X_tr) show columns 0-26 match the list (17 binary antibiotic
    flags, continuous hoursVM at 17, binary *_pc, continuous n_pat_atb, count n_pat_MR),
    while from column 46 on the data is one column to the right of the list: column 46 is a
    9-valued, 93%-non-zero count (n_pat_ttl, which the list puts at an always-zero 45) and
    column 72 is a count (n_catheters). The missing name is somewhere in the *_n block
    (27-45); the always-zero column 45 is the best guess, so it is labelled '?'. PROVISIONAL
    until the true column order is confirmed.
    """
    if len(names) == F:
        return list(names)
    assert len(names) == F - 1 == 72, (len(names), F)
    print("WARNING: 72 names for 73 columns; using provisional alignment (col 45 = '?')")
    return list(names[:45]) + ["UNK_col45"] + list(names[45:])


def group_of(name):
    for g, fs in PRIOR_GROUPS.items():
        if name in fs:
            return g
    return None


def per_step_importance(store, m):
    """Instance-mean of sum_t |Phi[t_o, t, f]| with each (instance, t_o) normalised to sum 1,
    so no single patient or output step dominates. Returns (F, T_o)."""
    mats = []
    for d in store.values():
        M = np.abs(d["attr"][m]).sum(axis=1)                  # (T_o, F)
        s = M.sum(axis=1, keepdims=True)
        mats.append(np.divide(M, s, out=np.zeros_like(M), where=s > 0))
    return np.mean(mats, axis=0).T


def fig_heatmap(store, names, methods, out_path, top_k=12):
    imps = {m: per_step_importance(store, m) for m in methods}
    rows = []
    for m in methods:
        if m == "Random":
            continue
        for f in np.argsort(imps[m].sum(axis=1))[::-1][:top_k]:
            if f not in rows:
                rows.append(int(f))
    # order rows by a-priori group, then by mean importance over our methods
    ours = [m for m in methods if m in OURS]
    score = np.mean([imps[m].sum(axis=1) for m in ours], axis=0)
    gkey = {g: i for i, g in enumerate(PRIOR_GROUPS)}
    rows.sort(key=lambda f: (gkey.get(group_of(names[f]), 99), -score[f]))

    fig, axes = plt.subplots(1, len(methods), figsize=(2.1 * len(methods) + 1.2,
                                                       0.2 * len(rows) + 1.8), sharey=True)
    for ax, m in zip(axes, methods):
        M = imps[m][rows]
        M = M / M.max(axis=0, keepdims=True).clip(1e-12)
        im = ax.imshow(M, aspect="auto", cmap="magma", vmin=0, vmax=1, origin="upper")
        ax.set_title(NICE.get(m, m), fontsize=9,
                     fontweight="bold" if m in OURS else "normal")
        ax.set_xlabel("output day $t_o$", fontsize=8)
        ax.tick_params(axis="x", labelsize=6)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([names[f] for f in rows], fontsize=7)
    for lab, f in zip(axes[0].get_yticklabels(), rows):
        g = group_of(names[f])
        lab.set_color(GROUP_COLOR.get(g, "0.35"))
        if g:
            lab.set_fontweight("bold")
    handles = [plt.Line2D([], [], color=c, lw=6) for c in GROUP_COLOR.values()]
    fig.legend(handles, list(GROUP_COLOR), loc="lower center", ncol=3, fontsize=8,
               frameon=False)
    fig.suptitle(f"Feature importance per output day (mean over {len(store)} patients, "
                 "each column scaled to its max); a-priori risk factors coloured", fontsize=10)
    fig.subplots_adjust(left=0.1, right=0.93, bottom=0.12, top=0.9, wspace=0.08)
    cax = fig.add_axes([0.945, 0.3, 0.008, 0.45])
    fig.colorbar(im, cax=cax, label="relative importance")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved", out_path)


def fig_ranking(store, names, methods, out_path):
    enrich = {}
    fig, ax = plt.subplots(figsize=(1.1 * len(methods) + 2, 4.2))
    width = 0.8 / len(PRIOR_GROUPS)
    for j, m in enumerate(methods):
        glob = per_step_importance(store, m).sum(axis=1)
        pct = np.argsort(np.argsort(glob)) / (len(glob) - 1)   # 1 = most important
        enrich[m] = {}
        for k, (g, fs) in enumerate(PRIOR_GROUPS.items()):
            p = np.array([pct[names.index(f)] for f in fs if f in names])
            enrich[m][g] = {"mean_percentile": float(p.mean()),
                            "features": {f: float(pct[names.index(f)]) for f in fs}}
            x = j + (k - 1) * width
            ax.scatter(np.full(len(p), x), p, s=10, color=GROUP_COLOR[g], alpha=0.5)
            ax.plot([x - width / 2.5, x + width / 2.5], [p.mean()] * 2,
                    color=GROUP_COLOR[g], lw=2.5)
    ax.axhline(0.5, color="0.4", ls="--", lw=1)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([NICE.get(m, m) for m in methods], fontsize=8, rotation=20)
    for lab, m in zip(ax.get_xticklabels(), methods):
        if m in OURS:
            lab.set_fontweight("bold")
    ax.set_ylabel("percentile rank of feature\n(1 = most important of 73)")
    ax.set_ylim(-0.02, 1.02)
    handles = [plt.Line2D([], [], color=c, lw=3) for c in GROUP_COLOR.values()]
    ax.legend(handles, list(GROUP_COLOR), fontsize=8, loc="lower left", frameon=False)
    ax.set_title("Where the a-priori risk factors land in each method's global ranking "
                 "(bar = group mean; dashed = chance)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved", out_path)
    return enrich


def main():
    ds = os.environ.get("DS", "amr_tuned")
    d = os.path.join(BASE, "outputs", f"attrmaps_{ds}")
    with open(os.path.join(d, "results.pkl"), "rb") as fh:
        blob = pickle.load(fh)
    meta, store = blob["metadata"], blob["instances"]
    names = provisional_names(meta["feature_names"], meta["F"])
    methods = [m for m in METHODS if m in next(iter(store.values()))["attr"]]
    fig_heatmap(store, names, methods, os.path.join(d, "prior_heatmap.png"))
    fig_cells_labelled(store, names, os.path.join(d, "cells_labelled.png"))
    enrich = fig_ranking(store, names, methods, os.path.join(d, "prior_ranking.png"))
    with open(os.path.join(d, "prior_enrichment.json"), "w") as fh:
        json.dump({"source": os.path.join(d, "results.pkl"), "instances": meta["instances"],
                   "prior_groups": PRIOR_GROUPS, "chance_mean_percentile": 0.5,
                   "enrichment": enrich}, fh, indent=2)
    print("saved", os.path.join(d, "prior_enrichment.json"))



def fig_cells_labelled(store, names, out_path, methods=("App2_cell", "App1_cell", "Occlusion",
                                                         "IntGrad"), top_k=10):
    """(C) input day x feature map, one row per patient, one column per (method, t_o).

    This is the view with T_i. For each output day t_o the panel is |Phi[t_o, :, f]| for the
    top-k features, scaled to the panel max. The first day the patient's label turns positive
    (t*) and the output day t*+5 are shown, so both the onset and a later day are visible.
    White dots mark cells where the raw input is non-zero (the patient actually has the
    feature that day); red line = causal boundary t_i = t_o.
    """
    insts = list(store)
    cols = [(m, k) for m in methods for k in ("onset", "later")]
    fig, axes = plt.subplots(len(insts), len(cols),
                             figsize=(2.0 * len(cols) + 1.0, 2.3 * len(insts)), squeeze=False)
    for r, idx in enumerate(insts):
        d = store[idx]
        lab = d["label"]
        t_star = int(np.argmax(lab > 0.5)) if (lab > 0.5).any() else len(lab) // 2
        # features ranked by the reference method at the onset day
        ref = np.abs(d["attr"][methods[0]][t_star]).sum(axis=0)
        feats = np.argsort(ref)[::-1][:top_k]
        for c, (m, k) in enumerate(cols):
            ax = axes[r, c]
            t_o = t_star if k == "onset" else min(t_star + 5, lab.shape[0] - 1)
            P = np.abs(d["attr"][m][t_o][:, feats]).T              # (top_k, T_i)
            P = P / max(P.max(), 1e-12)
            ax.imshow(P, aspect="auto", cmap="magma", vmin=0, vmax=1, origin="upper")
            yy, xx = np.nonzero(np.abs(d["x"][:, feats].T) > 1e-6)
            ax.scatter(xx, yy, s=4, c="white", marker="o", linewidths=0)
            ax.axvline(t_o + 0.5, color="red", lw=1.0)
            ax.set_xticks(range(0, P.shape[1], 2))
            ax.tick_params(axis="x", labelsize=6)
            ax.set_yticks(range(len(feats)))
            ax.set_yticklabels([names[f] for f in feats] if c == 0 else [], fontsize=6)
            if c == 0:
                for lb, f in zip(ax.get_yticklabels(), feats):
                    lb.set_color(GROUP_COLOR.get(group_of(names[f]), "0.35"))
                ax.set_ylabel(f"patient {idx}\n(label=1 from day {t_star})", fontsize=7)
            ax.set_title(f"{NICE.get(m, m)}, $t_o$={t_o}", fontsize=8,
                         fontweight="bold" if m in OURS else "normal")
            if r == len(insts) - 1:
                ax.set_xlabel("input day $t_i$", fontsize=7)
    fig.suptitle("Which input cells (day $t_i$, feature) explain output day $t_o$ "
                 "— at label onset and 5 days later\nwhite dot = feature non-zero that day; "
                 "red line = causal boundary; each panel scaled to its max", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("saved", out_path)


if __name__ == "__main__":
    main()
