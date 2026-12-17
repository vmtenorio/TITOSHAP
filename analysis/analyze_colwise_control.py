"""analyze_colwise_control.py — paired analysis of outputs/colwise_control/<ds>/results.json
(from exp_colwise_control.py). Artifacts only. Writes colwise_stats.json next to the input.
AUDC lower = better. Wilcoxon signed-rank, each control vs KS and vs Occ_cell, per operator."""
import os, json, sys
import numpy as np
from scipy.stats import wilcoxon
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = {}
for ds in sys.argv[1:] or ["sepsis", "mimic_os", "hapt"]:
    p = os.path.join(BASE, "outputs", "colwise_control", ds, "results.json")
    if not os.path.exists(p):
        continue
    R = json.load(open(p)); raw = R["raw"]; names = R["metadata"]["methods"]
    out[ds] = {"n": len(raw["KS"]["audc_mean"]), "meta": {k: R["metadata"][k] for k in
               ("app1_equals_column_occlusion_maxdiff", "ks_reproduction_maxdiff")}, "ops": {}}
    print(f"\n=== {ds} (n={out[ds]['n']}) | App1-vs-colOcc maxdiff {out[ds]['meta']['app1_equals_column_occlusion_maxdiff']:.1e}")
    for op in R["metadata"]["deletion_ops"]:
        k = f"audc_{op}"; ks = np.asarray(raw["KS"][k]); oc = np.asarray(raw["Occ_cell"][k])
        print(f"  [{op}]  {'method':<15}{'mean':>8}{'vs KS: d':>10}{'p':>9}{'   vs Occ_cell: d':>17}{'p':>9}")
        row = {}
        for m in names:
            v = np.asarray(raw[m][k])
            def t(a, b):
                d = a - b
                return (float(d.mean()), float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0)
            dk, pk = t(v, ks); do, po = t(v, oc)
            row[m] = dict(mean=float(v.mean()), d_vs_KS=dk, p_vs_KS=pk, d_vs_Occ=do, p_vs_Occ=po)
            print(f"        {m:<15}{v.mean():>8.4f}{dk:>+10.4f}{pk:>9.3g}{do:>+17.4f}{po:>9.3g}")
        out[ds]["ops"][op] = row
    json.dump(out[ds], open(os.path.join(BASE, "outputs", "colwise_control", ds, "colwise_stats.json"), "w"), indent=2)
