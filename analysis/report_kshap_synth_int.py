"""
report_tables_int.py -- tables/tests for the SYNTH-INT run of our harness, from
outputs/kshap_shared_causal/synth_int/results.pkl ONLY. Writes outputs/kshap_shared_causal/tables_int.md.
Reuses recovery_table() of report_kshap_shared.py (unchanged): per-step AP / P@K, aggregated AP, Leak, AUDC (mean/ffill/road),
s/inst, paired Wilcoxon vs Occlusion and IntGrad, causal vs non-causal. Adds: completeness-gap table and win counts.
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report_kshap_shared as R

res = R.load("synth_int")
assert res is not None
R.recovery_table(res, "(3) SYNTH-INT (colleague's generator, rebuilt model; DATA_SYNTH_INT)")
P = R.P; raw = res["raw"]; N = res["metadata"]["N"]
P("### Completeness gap (max_t |sum_cells phi_t - (f(X)-f(B))|, mean over instances; sampled methods only, others are not exact-efficient by design)")
P("| method | mean gap | worst gap |"); P("|---|---|---|")
for k, v in res["efficiency_maxabs_vs_independent_forward"].items():
    P(f"| {k} | {np.mean(v):.2e} | {np.max(v):.2e} |")
P()
P(f"### Win counts out of {N} instances (higher per-instance seed-mean pstep_ap / pstep_prec_k wins; ties split not counted)")
P("SKc-kern = TITO-SHAP-SC (causal, kernel proposal); KSnc-kern = TITO-SHAP-S (non-causal); SKc-unif = SC with uniform proposal. Perm-shared is not part of this harness (see her-protocol tables).")
mult = sorted({m.split("@")[1] for m in raw if "@" in m}, key=lambda s: int(s[:-1]))
for k in ("pstep_ap", "pstep_prec_k", "audc_road"):
    P(f"metric {k}:")
    for mu in mult:
        for a, b in (("SKc-kern", "KSnc-kern"), ("SKc-unif", "KSnc-kern"), ("SKc-kern", "Occlusion"), ("SKc-kern", "IntGrad")):
            x = R.inst_mean(raw[a if a in raw else f"{a}@{mu}"][k]) if a in raw else R.inst_mean(raw[f"{a}@{mu}"][k])
            y = R.inst_mean(raw[b][k]) if b in raw else R.inst_mean(raw[f"{b}@{mu}"][k])
            sgn = -1 if k.startswith("audc") else 1
            P(f"  @{mu}: {a} vs {b}: wins {(sgn*(x-y) > 0).sum()}, losses {(sgn*(x-y) < 0).sum()}, p={R.wil(x, y):.3g}")
open(f"{R.ROOT}/tables_int.md", "w").write("\n".join(R.lines))
