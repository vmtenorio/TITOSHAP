"""
analyze_paired.py — Paired significance analysis of the faithfulness metrics, from saved
artifacts only (outputs/<ds>_tito/results.json). Writes outputs/<ds>_tito/paired_stats.json.

WHY PAIRED. Every method is evaluated on the SAME instances, so the sample standard
deviation across instances is the wrong uncertainty to quote: it is dominated by how hard
each instance is, which is shared by all methods and cancels in a comparison. Quoting it
makes every difference look insignificant. The right test is the paired one — per-instance
differences, Wilcoxon signed-rank (no normality assumption on AUDC differences) — plus the
standard error of the mean rather than the sample standard deviation for the bars.

Reported per metric:
    mean, sem, and against the best-scoring method: delta, win rate, Wilcoxon p, and
    whether the method is statistically INDISTINGUISHABLE from the best at alpha=0.05.

The "tied with best" set is the honest headline: with N=50 instances it is what can be
claimed, and it is what the paper should claim.

Usage:
    DS=synth python analyze_paired.py
    DS=amr   python analyze_paired.py
"""
import os
import json

import numpy as np
from scipy.stats import wilcoxon

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS = os.environ.get("DS", "synth")
# OUT_SUFFIX matches the drivers (e.g. "_tuned" -> outputs/<ds>_tito_tuned).
OUT_DIR = os.path.join(BASE, "outputs", f"{DS}_tito" + os.environ.get("OUT_SUFFIX", ""))
ALPHA = 0.05

# Lower-is-better metrics vs higher-is-better ones.
LOWER_BETTER = {"audc_mean", "audc_ffill", "audc_road", "audc_perstep", "audc"}


def _analyse(raw, methods, key, lower_better):
    vals = {}
    for m in methods:
        v = np.asarray(raw[m].get(key, []), dtype=float)
        v = v[~np.isnan(v)]
        if v.size:
            vals[m] = v
    if len(vals) < 2:
        return None
    n = min(len(v) for v in vals.values())
    vals = {m: v[:n] for m, v in vals.items()}
    best = min(vals, key=lambda m: vals[m].mean() if lower_better else -vals[m].mean())
    out = {"metric": key, "n": int(n), "lower_is_better": bool(lower_better),
           "best": best, "methods": {}}
    for m, v in vals.items():
        b = vals[best]
        sem = float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        entry = {"mean": float(v.mean()), "sem": sem}
        if m == best:
            entry.update(delta_vs_best=0.0, win_rate_of_best=float("nan"),
                         p_value=float("nan"), tied_with_best=True)
        else:
            # A constant-zero difference (e.g. two methods both pinned at 0) makes Wilcoxon
            # undefined; treat that as an exact tie rather than crashing.
            d = v - b
            if np.allclose(d, 0.0):
                p = 1.0
            else:
                p = float(wilcoxon(v, b).pvalue)
            wins = float((b < v).mean()) if lower_better else float((b > v).mean())
            entry.update(delta_vs_best=float(v.mean() - b.mean()),
                         win_rate_of_best=wins, p_value=p,
                         tied_with_best=bool(p >= ALPHA))
        out["methods"][m] = entry
    out["tied_with_best"] = sorted(m for m, e in out["methods"].items() if e["tied_with_best"])
    return out


def main():
    with open(os.path.join(OUT_DIR, "results.json")) as fh:
        res = json.load(fh)
    raw = res["raw"]
    meta = res.get("metadata", {})
    methods = [m for m in (meta.get("methods") or list(raw)) if m in raw]
    ops = meta.get("deletion_ops") or ["mean"]

    keys = [f"audc_{op}" for op in ops] + ["tcc", "coherence"]
    keys += [k for k in raw[methods[0]] if k.startswith("hrx_margin_")]

    report = {"dataset": DS, "alpha": ALPHA, "metrics": {}}
    for k in keys:
        r = _analyse(raw, methods, k, k in LOWER_BETTER)
        if r:
            report["metrics"][k] = r

    p = os.path.join(OUT_DIR, "paired_stats.json")
    with open(p, "w") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", p)

    for k, r in report["metrics"].items():
        arrow = "lower=better" if r["lower_is_better"] else "higher=better"
        print(f"\n--- {k}  (N={r['n']}, {arrow}) ---")
        print(f"  best: {r['best']}")
        print(f"  statistically tied with best (p >= {ALPHA}): {', '.join(r['tied_with_best'])}")
        order = sorted(r["methods"], key=lambda m: r["methods"][m]["mean"],
                       reverse=not r["lower_is_better"])
        for m in order:
            e = r["methods"][m]
            tie = " =" if e["tied_with_best"] else "  "
            pv = "" if np.isnan(e["p_value"]) else f"p={e['p_value']:.1e}"
            print(f"   {tie} {m:<16}{e['mean']:>9.4f} +- {e['sem']:.4f}  {pv}")


if __name__ == "__main__":
    main()
