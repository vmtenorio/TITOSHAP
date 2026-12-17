"""
analyze_gate_tcc.py — The two AMR diagnostics of 2026-09-25 (analyze_tito_gated.py and
diagnose_tcc_confound.py), generalised to any real dataset in exp_real_tito.CONFIGS.

1. Prediction-range gate. Restricts the paired AUDC comparison to instances whose model
   prediction actually moves over the output steps (ptp(p) > thr). The gate reads the
   model output only, never a method's score. Reported at several thresholds so a
   knife-edge shows up as a flip between adjacent rows.
2. tcc confound. Spearman(coherence, tcc) across the methods with non-degenerate tcc.
   A strongly positive rho means tcc is ranking methods by how CONSTANT their explanation
   is, not by whether it tracks the prediction.

Reads outputs/<DS>_tito/results.json and the model; writes outputs/<DS>_tito/gated_stats.json.

Usage:
    DS=sepsis python analyze_gate_tcc.py
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import json
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from tensorflow.keras.models import load_model

import metrics_tito as mt
from exp_real_tito import CONFIGS, _load_amr


DS = os.environ.get("DS", "sepsis")
SUFFIX = os.environ.get("OUT_SUFFIX", "")
THRESHOLDS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
OPS = ("mean", "ffill", "road")
ALPHA = 0.05
MIN_N = 8


def tied_set(A, methods):
    best = min(methods, key=lambda m: A[m].mean())
    tied = []
    for m in methods:
        d = A[m] - A[best]
        p = 1.0 if m == best or np.allclose(d, 0) else float(wilcoxon(A[m], A[best]).pvalue)
        if p >= ALPHA:
            tied.append(m)
    return best, sorted(tied)


def main():
    cfg = CONFIGS[DS]
    data_dir = os.path.join(BASE, "data", cfg["dir"])
    if cfg.get("loader") == "amr":
        X, _, _ = _load_amr(data_dir, cfg["T"], cfg["F"])
    else:
        X = np.load(os.path.join(data_dir, "X_te_norm.npy")).astype(np.float32)
    model = load_model(os.path.join(data_dir, cfg["model"]), compile=False)

    r = json.load(open(os.path.join(BASE, "outputs", f"{DS}_tito{SUFFIX}", "results.json")))
    meta, raw = r["metadata"], r["raw"]
    idx = meta["sample_indices"]
    methods = meta["methods"]
    idx = json.loads(idx) if isinstance(idx, str) else idx
    methods = eval(methods) if isinstance(methods, str) else methods

    prange = np.array([np.ptp(mt._predict_seq(model, X[int(i)])) for i in idx])
    print(f"[{DS}] prediction range over {len(idx)} explained instances: "
          f"median={np.median(prange):.3f} frac>0.2={np.mean(prange > 0.2):.2f}")

    out = {"dataset": f"{DS}{SUFFIX}", "alpha": ALPHA, "prediction_range": prange.tolist(),
           "gate": {}, "tcc_confound": {}}
    live = [m for m in methods if np.array(raw[m]["tcc"], float).mean() != 0.0]
    for thr in THRESHOLDS:
        keep = prange > thr
        n = int(keep.sum())
        if n < MIN_N:
            continue
        row = {"n": n}
        for op in OPS:
            A = {m: np.array(raw[m][f"audc_{op}"], float)[keep] for m in methods}
            best, tied = tied_set(A, methods)
            row[op] = {"best": best, "tied_with_best": tied,
                       "occl_last_tied": "Occlusion_last" in tied,
                       "occl_mean_tied": "Occlusion_mean" in tied}
        out["gate"][str(thr)] = row

        tcc = {m: float(np.array(raw[m]["tcc"], float)[keep].mean()) for m in live}
        coh = {m: float(np.array(raw[m]["coherence"], float)[keep].mean()) for m in live}
        rho, p = spearmanr([coh[m] for m in live], [tcc[m] for m in live])
        out["tcc_confound"][str(thr)] = {"n": n, "spearman_rho": float(rho), "p": float(p),
                                         "tcc": tcc, "coherence": coh}

        print(f"\n  range>{thr:<4} n={n:<3} spearman(coh,tcc)={rho:+.3f} (p={p:.3f})  "
              f"tcc top3: {', '.join(sorted(live, key=lambda m: -tcc[m])[:3])}")
        for op in OPS:
            b = row[op]
            print(f"    {op:<6} best={b['best']:<15} Occl_last tied={b['occl_last_tied']!s:<5} "
                  f"Occl_mean tied={b['occl_mean_tied']!s:<5} tied={b['tied_with_best']}")

    path = os.path.join(BASE, "outputs", f"{DS}_tito{SUFFIX}", "gated_stats.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
