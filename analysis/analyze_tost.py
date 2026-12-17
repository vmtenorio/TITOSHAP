"""analyze_tost.py — equivalence (TOST) of our cheap methods vs Occlusion and IntGrad on the
per-instance AUDC, from saved artifacts (outputs/<ds>_tito[ _tuned]/results.json).

WHY. "Not significantly different" (Wilcoxon p>=0.05) does not establish equivalence. TOST
(Schuirmann 1987) tests H0: |mean diff| >= delta against H1: |mean diff| < delta, with two
one-sided paired t-tests; equivalence is claimed at alpha=0.05 if BOTH one-sided p < 0.05
(equivalently the 90% CI of the mean paired difference lies inside (-delta, +delta)).

MARGIN. delta must be fixed before looking at the data and be meaningful: we express it as a
fraction f of the gap between Random and the best method on the same dataset/operator
(f = 0.10 and 0.20), i.e. "differences below f of the whole usable metric range are
negligible". Reported for both, plus the raw CI so a reader can pick another margin.
Usage: python analyze_tost.py [suffix]   (suffix "" or "_tuned")
"""
import os, sys, json
import numpy as np
from scipy import stats
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
OURS = ["App1", "App2", "App3", "App4"]   # KS, CAU, SMO, LR
REFS = ["Occlusion", "IntGrad"]
FRACS = (0.10, 0.20)
res = {}
for ds in ["synth", "sepsis", "mimic_os", "hapt"]:
    p = os.path.join(BASE, "outputs", f"{ds}_tito{SUF}", "results.json")
    if not os.path.exists(p): continue
    raw = json.load(open(p))["raw"]; res[ds] = {}
    for op in ("mean", "ffill", "road"):
        k = f"audc_{op}"
        a = {m: np.asarray(raw[m][k], float) for m in raw if k in raw[m] and len(raw[m][k])}
        best = min(a[m].mean() for m in a if m != "Random")
        gap = a["Random"].mean() - best
        res[ds][op] = {"random_minus_best": float(gap), "pairs": {}}
        for o in OURS:
            for r in REFS:
                if o not in a or r not in a: continue
                d = a[o] - a[r]; n = len(d); se = d.std(ddof=1) / np.sqrt(n); mu = d.mean()
                ci90 = stats.t.interval(0.90, n - 1, loc=mu, scale=se)
                row = {"mean_diff": float(mu), "ci90": [float(ci90[0]), float(ci90[1])], "n": n}
                for f in FRACS:
                    dl = f * gap
                    p_lo = 1 - stats.t.cdf((mu + dl) / se, n - 1)   # H0: diff <= -delta
                    p_hi = stats.t.cdf((mu - dl) / se, n - 1)       # H0: diff >= +delta
                    row[f"f{f}"] = {"delta": float(dl), "p_tost": float(max(p_lo, p_hi)),
                                    "equivalent": bool(max(p_lo, p_hi) < 0.05)}
                res[ds][op]["pairs"][f"{o}_vs_{r}"] = row
    json.dump(res[ds], open(os.path.join(BASE, "outputs", f"{ds}_tito{SUF}", "tost_stats.json"), "w"), indent=2)
    for op, v in res[ds].items():
        print(f"\n== {ds}{SUF} / {op}  (Random-best gap {v['random_minus_best']:.4f})")
        for pr, row in v["pairs"].items():
            e = " ".join(f"f{f}:{'EQ ' if row[f'f{f}']['equivalent'] else 'no '}(p={row[f'f{f}']['p_tost']:.3f})" for f in FRACS)
            print(f"  {pr:<20} d={row['mean_diff']:+.4f} CI90=[{row['ci90'][0]:+.4f},{row['ci90'][1]:+.4f}]  {e}")
