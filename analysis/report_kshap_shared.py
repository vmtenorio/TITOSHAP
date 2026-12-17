"""
report_tables.py -- regenerate all tables/tests for the shared-causal-KernelSHAP test from the saved
artifacts in outputs/kshap_shared_causal/{validation,synth,synth_int_local,exact}/results.pkl ONLY.
Writes outputs/kshap_shared_causal/tables.md and prints it.
"""
import os, pickle, itertools
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.join(os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "outputs", "kshap_shared_causal")
lines = []


def P(s=""):
    lines.append(s); print(s)


def load(n):
    p = f"{ROOT}/{n}/results.pkl"
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def inst_mean(v):
    a = np.asarray(v, float)
    return a.mean(1) if a.ndim == 2 else a


def inst_seedstd(v):
    a = np.asarray(v, float)
    return a.std(1).mean() if a.ndim == 2 else 0.0


def wil(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="zsplit").pvalue)


def recovery_table(res, title):
    raw = res["raw"]; N = res["metadata"]["N"]; S = res["metadata"]["S_sampling_seeds"]
    P(f"### {title}  (N={N} instances, S={S} sampling seeds for sampled methods; mean +- std over instances;"
      " 'sd_seed' = mean within-instance std over sampling seeds)")
    mets = ["pstep_prec_k", "pstep_ap", "agg_prec_k", "agg_ap", "leak", "audc_mean", "audc_ffill", "audc_road"]
    P("| method | evals | s/inst | " + " | ".join(mets) + " |")
    P("|---|---|---|" + "---|" * len(mets))
    for m in raw:
        cells = []
        for k in mets:
            a = inst_mean(raw[m][k]); sd = inst_seedstd(raw[m][k])
            cells.append(f"{np.nanmean(a):.3f}+-{np.nanstd(a):.3f}" + (f" (sd_seed {sd:.3f})" if sd > 0 else ""))
        ev = res["n_evals"].get(m, "")
        P(f"| {m} | {ev} | {np.mean(res['seconds_per_instance'][m]):.2f} | " + " | ".join(cells) + " |")
    P()
    P(f"Paired Wilcoxon (two-sided) on per-instance values (sampled methods: mean over seeds). "
      "Entry: mean diff (method - ref) / p.  Recovery: positive diff = better; AUDC: negative = better.")
    for ref in ("Occlusion", "IntGrad"):
        P(f"vs {ref}:")
        P("| method | " + " | ".join(["pstep_ap", "pstep_prec_k", "agg_ap", "audc_mean", "audc_ffill", "audc_road"]) + " |")
        P("|---|" + "---|" * 6)
        for m in raw:
            if not m.startswith(("SK", "KS")):
                continue
            row = []
            for k in ["pstep_ap", "pstep_prec_k", "agg_ap", "audc_mean", "audc_ffill", "audc_road"]:
                a, b = inst_mean(raw[m][k]), inst_mean(raw[ref][k])
                row.append(f"{np.mean(a - b):+.3f} / p={wil(a, b):.3g}")
            P(f"| {m} | " + " | ".join(row) + " |")
    P()
    P("Causal (SKc-*) vs non-causal KS-shared (KSnc-kern) at the SAME budget (diff = SKc - KSnc; paired Wilcoxon):")
    P("| pair | pstep_ap | pstep_prec_k | agg_ap | audc_mean | audc_ffill | audc_road |")
    P("|---|---|---|---|---|---|---|")
    mult = sorted({m.split("@")[1] for m in raw if "@" in m})
    for c in ("SKc-unif", "SKc-kern"):
        for mu in mult:
            row = []
            for k in ["pstep_ap", "pstep_prec_k", "agg_ap", "audc_mean", "audc_ffill", "audc_road"]:
                a, b = inst_mean(raw[f"{c}@{mu}"][k]), inst_mean(raw[f"KSnc-kern@{mu}"][k])
                row.append(f"{np.mean(a - b):+.3f} / p={wil(a, b):.3g}")
            P(f"| {c}@{mu} - KSnc-kern@{mu} | " + " | ".join(row) + " |")
    P()
    P("Efficiency (max_t |sum_cells phi_t - (f(X)-f(B))|, independent forward pass; worst over instances & seeds):")
    for k, v in res["efficiency_maxabs_vs_independent_forward"].items():
        P(f"  {k}: {max(v):.2e}")
    P()


def exact_table(res):
    md = res["metadata"]; N, R = md["N"], md["R_sampling_seeds"]; bud = md["budgets_total_evals"]
    names = list(md["configs"]) + ["Perm"]
    err = res["rel_err"]
    P(f"### Exact-Shapley error, d={md['d']} (T={md['T']},F={md['F']}), exact = 2^d = {md['exact_cost_evals']} evals; N={N} instances, R={R} seeds")
    P(f"Relative Frobenius error ||Phi_hat-Phi||/||Phi||; mean +- std over instances of the seed-mean error. Occlusion (signed LOO, {md['occlusion_cost_evals']} evals): "
      f"{res['occlusion_rel_err'].mean():.3f}+-{res['occlusion_rel_err'].std():.3f}")
    P("| budget (evals) | " + " | ".join(names) + " |"); P("|---|" + "---|" * len(names))
    for b in bud:
        P(f"| {b} | " + " | ".join(f"{err[f'{n}@{b}'].mean(1).mean():.3f}+-{err[f'{n}@{b}'].mean(1).std():.3f}" for n in names) + " |")
    P()
    P("Leakage share of |phi| on future cells (mean):")
    P("| budget | " + " | ".join(names) + " |"); P("|---|" + "---|" * len(names))
    for b in bud:
        P(f"| {b} | " + " | ".join(f"{res['leak_share'][f'{n}@{b}'].mean():.3f}" for n in names) + " |")
    P()
    P(f"Win counts out of {N} instances (lower seed-mean error wins; in brackets: wins over all {N*R} instance-seed pairs).")
    trios = [("SKc-unif", "KSnc-kern", "Perm"), ("SKc-kern", "KSnc-kern", "Perm"), ("SKc-unif", "KSnc-unif", "Perm")]
    for trio in trios:
        P(f"3-way {trio}:")
        for b in bud:
            E = np.stack([err[f"{n}@{b}"] for n in trio])             # (3,N,R)
            w = np.bincount(E.mean(2).argmin(0), minlength=3)
            wp = np.bincount(E.transpose(1, 2, 0).reshape(-1, 3).argmin(1), minlength=3)
            P(f"  budget {b}: " + ", ".join(f"{n}: {w[i]} [{wp[i]}]" for i, n in enumerate(trio)))
    P("Pairwise: SKc-unif / SKc-kern vs each other method (wins of the causal method, seed-mean error):")
    for c in ("SKc-unif", "SKc-kern"):
        for o in ("KSnc-kern", "KSnc-unif", "Perm"):
            P(f"  {c} vs {o}: " + ", ".join(
                f"b={b}: {(err[f'{c}@{b}'].mean(1) < err[f'{o}@{b}'].mean(1)).sum()}/{N} (Wilcoxon p={wil(err[f'{c}@{b}'].mean(1), err[f'{o}@{b}'].mean(1)):.2g})" for b in bud))
    P("Wall-clock per estimate (s, mean):")
    P("| budget | " + " | ".join(names) + " |"); P("|---|" + "---|" * len(names))
    for b in bud:
        P(f"| {b} | " + " | ".join(f"{res['seconds'][f'{n}@{b}'].mean():.3f}" for n in names) + " |")
    P()


if __name__ == "__main__":
    for key, title in [("synth", "(1) Existing synthetic (DATA_SYNTH)"), ("synth_int_local", "(2) SYNTH-INT-local")]:
        r = load(key)
        if r is not None:
            recovery_table(r, title)
    r = load("exact")
    if r is not None:
        exact_table(r)
    open(f"{ROOT}/tables.md", "w").write("\n".join(lines))
