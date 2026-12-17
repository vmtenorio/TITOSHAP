import json, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

def load(tag):
    df = pd.DataFrame([json.loads(l) for l in open(f"res_{tag}.jsonl")])
    return df

out = {}
for tag in ["ORIG", "INT"]:
    df = load(tag); n = df.inst.nunique()
    cols = [c for c in ["rel", "spear", "ap", "patk", "leak", "gap", "mass_f2", "ap_add", "ap_int"] if c in df]
    print(f"\n################ {tag}  n_inst={n}")
    rn = df[df.method == "Ref-noise"]
    print("Ref-noise: rel %.3f  spear %.3f" % (rn.rel.mean(), rn.spear.mean()))
    per = df[df.method != "Ref-noise"].groupby(["method", "B", "inst"])[cols].mean().reset_index()
    g = per.groupby(["method", "B"])[cols]
    m, sd = g.mean(), g.std()
    ci = 1.96 * sd / np.sqrt(n)
    tab = m.round(3).astype(str) + " ±" + ci.round(3).astype(str)
    print(tab.to_string())
    out[tag] = dict(mean=m, ci=ci, per=per, n=n)
    piv = per.pivot_table(index="inst", columns=["method", "B"], values="rel")
    print("\n-- paired rel: SC minus other (mean diff, 95% CI, wins, Wilcoxon p)")
    for B in [402, 2010, 8040]:
        a = piv[("TITO-SHAP-SC", B)]
        for o in ["TITO-SHAP-S", "Perm-shared", "KS-loop", "KS-loop-causal"]:
            d = a - piv[(o, B)]
            p = wilcoxon(d).pvalue
            print(f"B={B:5d} vs {o:15s} {d.mean():+.3f} ±{1.96*d.std()/np.sqrt(n):.3f}  wins {int((d<0).sum())}/{n}  p={p:.1e}")
    # budget equivalence: smallest B of SC beating other methods at 8040
    print("\n-- SC@B vs others@8040 (rel)")
    for B in [402, 2010]:
        for o in ["TITO-SHAP-S", "Perm-shared", "KS-loop", "KS-loop-causal"]:
            d = piv[("TITO-SHAP-SC", B)] - piv[(o, 8040)]
            print(f"SC@{B} - {o}@8040: {d.mean():+.3f}  wins {int((d<0).sum())}/{n}  p={wilcoxon(d).pvalue:.1e}")
    # ground-truth comparisons
    for col in [c for c in ["ap", "patk", "ap_add", "ap_int"] if c in per]:
        pv = per.pivot_table(index="inst", columns=["method", "B"], values=col)
        print(f"\n-- paired {col}: SC minus other")
        for B in [2010, 8040]:
            a = pv[("TITO-SHAP-SC", B)]
            for key in [("Occlusion", 201), ("IG", 1000), ("GradxInput", 20), ("Shapley-ref", 241200), ("TITO-SHAP-S", B), ("Perm-shared", B)]:
                if key not in pv: continue
                d = a - pv[key]
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                print(f"SC@{B} - {key[0]:12s}: {d.mean():+.3f} ±{1.96*d.std()/np.sqrt(n):.3f}  p={p:.1e}")
        for ref in [("Occlusion", 201), ("IG", 1000), ("GradxInput", 20)]:
            d = pv[("Shapley-ref", 241200)] - pv[ref]
            print(f"Ref - {ref[0]:12s}: {d.mean():+.3f}  p={wilcoxon(d).pvalue:.1e}")
pd.to_pickle(out, "agg.pkl")
