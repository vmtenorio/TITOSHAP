"""
plot_paretos.py — the two paper Pareto figures, from saved artifacts only (no recompute):
  (1) App4 compression: Kronecker rank -> #parameters vs feature-recovery P@K (synthetic).
  (2) Efficiency frontier: #model-evaluations vs faithfulness AUDC (synthetic).
App3 is excluded from the comparison per the July-4 decision (optional regularizer, not benchmarked).
Outputs -> outputs/paretos/{compression,efficiency}.png
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "outputs/paretos"); os.makedirs(OUT, exist_ok=True)
T, F = 20, 10  # synthetic

# methods shown in the comparison (App3 excluded)
OURS = {"App1", "App1_cell", "App2", "App2_cell", "App4"}
# analytical model-evaluation cost per method (number of forward passes / model queries)
EVALS = {
    "App1": F, "App2": F, "App4": F,                 # feature-column masking
    "App1_cell": T * F, "App2_cell": T * F,          # cell-level masking
    "Occlusion": T * F, "Occlusion_last": T * F, "Occlusion_mean": T * F,
    "IntGrad": 50, "GradxInput": 1, "Random": 0,
}

# ---- Fig 1: App4 compression ----
abl = json.load(open(os.path.join(BASE, "outputs/ablations_tito/results.json")))
ranks = sorted(int(r) for r in abl["app4_rank"])
pk = [abl["app4_rank"][str(r)]["agg_prec_k"]["mean"] for r in ranks]
params = [r * (T * T + T * F) for r in ranks]          # R*(T_o*T_i + T_o*F)
full_params = T * T * F                                 # dense attribution tensor
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(params, pk, "o-", color="#1f77b4", lw=2, ms=8)
for r, x, y in zip(ranks, params, pk):
    ax.annotate(f"R={r}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=9, ha="center")
ax.axvline(full_params, color="#c00", ls="--", lw=1.2, label=f"dense tensor ({full_params} params)")
ax.set_xscale("log"); ax.set_xlabel("attribution parameters (log)")
ax.set_ylabel("feature-recovery P@K"); ax.set_ylim(0, 1.05)
ax.set_title("App4 compression: rank-1 Kronecker retains full recovery")
ax.grid(alpha=0.3); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "compression.png"), dpi=140, bbox_inches="tight")

# ---- Fig 2: efficiency frontier (#model-evals vs AUDC) ----
syn = json.load(open(os.path.join(BASE, "outputs/synth_tito/results.json")))["summary"]
methods = [m for m in syn if m != "App3" and m != "Random" and m in EVALS and EVALS[m] > 0]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m in methods:
    x = EVALS[m]; y = syn[m]["audc"]["mean"]
    is_ours = m in OURS
    ax.scatter(x, y, s=90, color=("#1f77b4" if is_ours else "#888"),
               marker=("o" if is_ours else "s"), zorder=3,
               edgecolor="k", linewidth=0.5)
    ax.annotate(m, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
ax.axhline(syn["Random"]["audc"]["mean"], color="#c00", ls=":", lw=1, label="Random")
ax.set_xscale("log"); ax.set_xlabel("# model evaluations per instance (log)")
ax.set_ylabel("AUDC (lower = more faithful)")
ax.set_title("Efficiency frontier: feature-level variants (ours) competitive at F vs T·F cost")
ax.scatter([], [], color="#1f77b4", marker="o", label="IT-SHAP (ours)")
ax.scatter([], [], color="#888", marker="s", label="baselines")
ax.grid(alpha=0.3); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "efficiency.png"), dpi=140, bbox_inches="tight")
print("[plot_paretos] saved:", os.listdir(OUT))
