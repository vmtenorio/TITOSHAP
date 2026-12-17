"""Builds the LaTeX tables of the Shapley-estimation study from res_ORIG.jsonl and res_INT.jsonl."""
import json, numpy as np, pandas as pd

def per_instance(tag):
    df = pd.DataFrame([json.loads(l) for l in open(f"res_{tag}.jsonl")])
    cols = [c for c in ["rel", "spear", "ap", "patk", "leak", "gap", "mass_f2", "ap_add", "ap_int"] if c in df]
    per = df.groupby(["method", "B", "inst"])[cols].mean().reset_index()
    return per

P = {t: per_instance(t) for t in ["ORIG", "INT"]}
N = {t: P[t].inst.nunique() for t in P}

def stat(t, method, B, col):
    x = P[t][(P[t].method == method) & (P[t].B == B)][col]
    return x.mean(), 1.96 * x.std() / np.sqrt(len(x)), len(x)

A = lambda x: r"\add{%s}" % x
f3 = lambda v: f"{v:.3f}"

# ---------------- Table: estimation error vs budget
est = ["TITO-SHAP-SC", "TITO-SHAP-S", "Perm-shared", "KS-loop-causal", "KS-loop"]
Bs = [402, 2010, 8040]
lines = []
best = {(t, B): min(stat(t, m, B, "rel")[0] for m in est) for t in P for B in Bs}
for m in est:
    cells = [m]
    for t in ["ORIG", "INT"]:
        for B in Bs:
            v, ci, _ = stat(t, m, B, "rel")
            s = f3(v)
            if round(v,3) == round(best[(t, B)],3): s = r"\textbf{%s}" % s
            cells.append(s)
    lines.append(" & ".join(A(c) for c in cells) + r" \\")
occ = [A("Occlusion ($K=d+1$)")] + [A(f3(stat("ORIG", "Occlusion", 201, "rel")[0]))] + [A("--")] * 2 + [A(f3(stat("INT", "Occlusion", 201, "rel")[0]))] + [A("--")] * 2
lines.append(r"\midrule")
lines.append(" & ".join(occ) + r" \\")
noise = {t: P[t][P[t].method == "Ref-noise"].rel.mean() for t in P}
maxci = max(stat(t, m, B, "rel")[1] for t in P for m in est for B in Bs if not m.startswith("KS-loop"))
tab_est = r"""\begin{table}[t]
\centering
\caption{\add{Relative error $\|\ccalA-\ccalA_{\mathrm{ref}}\|_F/\|\ccalA_{\mathrm{ref}}\|_F$ (lower is better) of the sampled estimators at budgets of $K$ model evaluations, $N=%d$ instances, two sampling seeds each. Half-widths of the 95\%% confidence intervals are at most %.3f for the shared estimators. Two references with independent seeds differ by %.3f (synthetic) and %.3f (SYNTH-INT), which is the resolution of the comparison. Bold: lowest per column.}}
\label{tab:shapest}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{\add{Synthetic}} & \multicolumn{3}{c}{\add{SYNTH-INT}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
\add{Estimator} & \add{402} & \add{2010} & \add{8040} & \add{402} & \add{2010} & \add{8040} \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (N["ORIG"], maxci, noise["ORIG"], noise["INT"], "\n".join(lines))

# ---------------- Table: ground truth and properties
rows = [("Shapley (reference)", "Shapley-ref", 241200, "120{,}600"),
        ("TITO-SHAP-SC", "TITO-SHAP-SC", 2010, "2010"),
        ("TITO-SHAP-SC", "TITO-SHAP-SC", 8040, "8040"),
        ("TITO-SHAP-S", "TITO-SHAP-S", 8040, "8040"),
        ("Perm-shared", "Perm-shared", 8040, "8040"),
        ("Occlusion", "Occlusion", 201, "201"),
        ("Int.\\ Gradients", "IG", 1000, "$50\\,T_o$ backward"),
        ("Grad\\texttimes Input", "GradxInput", 20, "$T_o$ backward")]
cols = [("ORIG", "ap"), ("ORIG", "patk"), ("INT", "ap"), ("INT", "patk"), ("INT", "ap_add"), ("INT", "ap_int"), ("INT", "spear"), ("INT", "leak"), ("INT", "gap")]
lines = []
bestcol = {}
for c in cols[:6]:
    bestcol[c] = max(stat(c[0], m, B, c[1])[0] for _, m, B, _ in rows[1:])
for i, (lab, m, B, ev) in enumerate(rows):
    cells = [lab]
    for c in cols:
        v = stat(c[0], m, B, c[1])[0]
        s = f3(v) if c[1] not in ("leak",) else (f"{v:.2f}")
        if c in bestcol and i > 0 and round(v,3) == round(bestcol[c],3): s = r"\textbf{%s}" % s
        cells.append(s)
    cells.append(ev)
    lines.append(" & ".join(A(x) for x in cells) + r" \\")
    if i == 0: lines.append(r"\midrule")
tab_gt = r"""\begin{table*}[t]
\centering
\caption{\add{Ground-truth recovery and properties on the synthetic benchmarks ($N=%d$). AP: average precision per output step; AP$_{\text{add}}$ and AP$_{\text{int}}$: AP of the additive (feature 0) and interaction (features 3 and 4) cells of SYNTH-INT; $\rho$: Spearman correlation with the reference over causal cells; Gap: efficiency gap. Higher is better except Leak and Gap. Bold: best among the non-reference methods. The reference is not a competitor: it uses 60 times the largest budget.}}
\label{tab:shapgt}
\footnotesize
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{2}{c}{\add{Synthetic}} & \multicolumn{7}{c}{\add{SYNTH-INT}} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-10}
\add{Method} & \add{AP} & \add{P@K$_{\text{step}}$} & \add{AP} & \add{P@K$_{\text{step}}$} & \add{AP$_{\text{add}}$} & \add{AP$_{\text{int}}$} & \add{$\rho$} & \add{Leak} & \add{Gap} & \add{Evals} \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}""" % (N["INT"], "\n".join(lines))

open("tab_shapest.tex", "w").write(tab_est)
open("tab_shapgt.tex", "w").write(tab_gt)
print(tab_est); print(tab_gt)
