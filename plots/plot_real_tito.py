"""
plot_real_tito.py — faithfulness bar charts for real TITO datasets, consuming ONLY the
saved artifacts in outputs/<ds>_tito/results.json (no recompute). Usage: DS=hapt python
plot_real_tito.py  (or amr / mimic_os). Writes faithfulness_bar.png into the same dir.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ds = os.environ.get("DS", sys.argv[1] if len(sys.argv) > 1 else None)
    if not ds:
        raise SystemExit("Set DS=<hapt|amr|mimic_os>")
    out_dir = os.path.join(BASE, "outputs", f"{ds}_tito")
    with open(os.path.join(out_dir, "results.json")) as fh:
        d = json.load(fh)
    s = d["summary"]
    methods = list(s.keys())
    audc = [s[m]["audc"]["mean"] for m in methods]
    audc_e = [s[m]["audc"]["std"] for m in methods]
    auic = [s[m]["auic"]["mean"] for m in methods]
    auic_e = [s[m]["auic"]["std"] for m in methods]
    colors = ["#888" if m == "Random" else "#1f77b4" for m in methods]

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].bar(methods, audc, yerr=audc_e, color=colors, capsize=3)
    ax[0].set_title(f"{ds}: AUDC (lower = better)")
    ax[0].axhline(s["Random"]["audc"]["mean"], color="#c00", ls="--", lw=1, label="Random")
    ax[0].legend()
    ax[1].bar(methods, auic, yerr=auic_e, color=colors, capsize=3)
    ax[1].set_title(f"{ds}: AUIC (higher = better)")
    ax[1].axhline(s["Random"]["auic"]["mean"], color="#c00", ls="--", lw=1, label="Random")
    ax[1].legend()
    for a in ax:
        a.tick_params(axis="x", rotation=45)
        a.grid(axis="y", alpha=0.3)
    fig.suptitle(f"IT-SHAP temporal faithfulness — {ds}  (N={d['metadata']['N_explain']})")
    fig.tight_layout()
    p = os.path.join(out_dir, "faithfulness_bar.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print(f"[plot_real_tito] saved {p}")


if __name__ == "__main__":
    main()
