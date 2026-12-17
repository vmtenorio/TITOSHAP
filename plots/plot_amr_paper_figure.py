"""plot_amr_paper_figure.py — compact AMR qualitative figure for the paper, from saved artifacts
only (outputs/attrmaps_amr/results.pkl). Rows = the two explained patients; columns = five methods
(TITO-KS, TITO-CAU, Occlusion [= KSc = CAUc], IntGrad, collapsed Occlusion_last). Each panel:
feature x output step, sum_t' |Phi| normalised per output step, feature order fixed by Occlusion.
Feature names: provisional alignment (72 names for 73 columns; see plot_amr_prior_features.py).
Row labels of columns >= 27 carry a dagger (name alignment unconfirmed).
Output: outputs/attrmaps_amr/paper_feature_by_output_step.png"""
import os, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_amr_prior_features import provisional_names

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = os.path.join(BASE, "outputs", "attrmaps_amr")
blob = pickle.load(open(os.path.join(d, "results.pkl"), "rb"))
meta, store = blob["metadata"], blob["instances"]
F = next(iter(store.values()))["attr"]["Occlusion"].shape[2]
names = provisional_names(meta["feature_names"], F)
METHODS = [("App1", "TITO-KS"), ("App2", "TITO-CAU"), ("Occlusion", "Occlusion\n(= KSc = CAUc)"),
           ("IntGrad", "IntGrad"), ("Occlusion_last", "Occlusion$_{last}$\n(scalar-collapsed)")]
TOPK = 8
inst = list(meta["instances"])[:2]
fig, axes = plt.subplots(len(inst), len(METHODS), figsize=(7.2, 2.0 * len(inst) + 0.6))
for r, idx in enumerate(inst):
    attr = store[idx]["attr"]
    order = np.argsort(np.abs(attr["Occlusion"]).sum(axis=(0, 1)))[::-1][:TOPK]
    for c, (m, title) in enumerate(METHODS):
        ax = axes[r, c]
        M = np.abs(attr[m]).sum(axis=1)[:, order].T
        s = M.sum(axis=0, keepdims=True)
        M = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
        ax.imshow(M, aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_yticks(range(TOPK))
        ax.set_yticklabels([names[i] + ("$^\\dagger$" if i >= 27 else "") for i in order] if c == 0 else [""] * TOPK, fontsize=6)
        ax.tick_params(axis="x", labelsize=6)
        if r == 0: ax.set_title(title, fontsize=7)
        if r == len(inst) - 1: ax.set_xlabel("output day $t_o$", fontsize=7)
    axes[r, 0].set_ylabel(f"patient {idx}", fontsize=7)
fig.tight_layout()
out = os.path.join(d, "paper_feature_by_output_step.png")
fig.savefig(out, dpi=220); print("saved", out)
