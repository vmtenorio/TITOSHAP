"""
sweep_hparams.py — Hyperparameter selection for every method that HAS hyperparameters,
on a split DISJOINT from the one results are reported on.

METHODOLOGICAL NOTE, which belongs in the paper and not just here. Tuning our methods while
leaving the baselines at their defaults would reintroduce, on the method side, exactly the
asymmetry that the deletion-operator change removed on the metric side: it would make the
comparison measure "who got tuned" rather than "which method is better". This script
therefore sweeps EVERY method with a knob, ours and the baselines alike:

    TITO-LR   (App4)   rank, lr, num_iter    <- ours, the most consequential knob
    TITO-SMO  (App3)   lam_grid              <- ours (already auto-selects per instance)
    IntGrad            steps                 <- baseline
    (Occlusion, WinTSR, Occlusion_*, Random, App1/App1_cell/App2/App2_cell have none)

and it selects on SPLIT=tune, which shares no instances with SPLIT=eval. Report the
protocol, the grid, and the selected values.

Selection metric: AUDC under the `road` deletion operator (the primary metric, and the one
whose perturbation coincides with no method's definition). Lower is better.

Usage:  DS=sepsis python sweep_hparams.py
Output: outputs/hparam_sweep_<ds>/results.json  (every config)
        outputs/hparam_sweep_<ds>/tuned.json    (the selected kwargs per method)
"""
import os
import sys
import json
import time
import itertools

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from tensorflow.keras.models import load_model

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import metrics_tito as mt

SEED = 42
DS = os.environ.get("DS", "sepsis")
N_TUNE = int(os.environ.get("N_TUNE", 15))
T_O_STRIDE = int(os.environ.get("T_O_STRIDE", 1))
STEP_PCT = 0.05
SEL_OP = os.environ.get("SEL_OP", "road")

CONFIGS = {
    "hapt":     dict(dir="DATA_HAPT", model="model_hapt_gru.keras", T=128, F=6),
    "mimic_os": dict(dir="DATA_MIMIC_OS", model="model_mimic_organsupport_gru.keras", T=24, F=6),
    "sepsis":   dict(dir="DATA_SEPSIS", model="model_sepsis_gru.keras", T=24, F=6),
    "synth":    dict(dir="DATA_SYNTH", model="model_synth_gru.keras", T=20, F=10),
}

# The grids. Kept small and explicit so they are auditable and so the sweep finishes.
GRIDS = {
    "App4": [dict(rank=r, lr=lr, num_iter=ni)
             for r, lr, ni in itertools.chain(
                 [(r, 5e-3, 1500) for r in (1, 2, 4, 8, 16)],      # rank is the real knob
                 [(4, lr, ni) for lr in (2e-2,) for ni in (1500, 4000)])],
    "App3": [dict(lam_grid=g) for g in ((1e-3, 1e-2, 1e-1),
                                        (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
                                        (1e-2, 1e-1, 1.0, 10.0))],
    "IntGrad": [dict(steps=s) for s in (25, 50, 200)],
}


def main():
    cfg = CONFIGS[DS]
    data_dir = os.path.join(BASE, "data", cfg["dir"])
    T, F = cfg["T"], cfg["F"]
    X = np.load(os.path.join(data_dir, "X_te_norm.npy")).astype(np.float32)
    Y = np.load(os.path.join(data_dir, "Y_te_seq.npy")).astype(np.float32)
    model = load_model(os.path.join(data_dir, cfg["model"]), compile=False)

    mu_f = X.mean(axis=(0, 1)).astype(np.float32)
    mu_cell = np.tile(mu_f[np.newaxis, :], (T, 1))

    # SAME partition rule as exp_real_tito.py's SPLIT=tune, so the two never overlap.
    perm = np.random.RandomState(SEED + 7).permutation(len(X))
    tune_pool = perm[:len(perm) // 2]
    labels = Y[:, :, 0]
    ever_pos = labels.max(axis=1) > 0.5
    rng = np.random.RandomState(SEED)
    pos = [i for i in tune_pool if ever_pos[i]]
    neg = [i for i in tune_pool if not ever_pos[i]]
    rng.shuffle(pos); rng.shuffle(neg)
    idx = sorted(pos[:N_TUNE // 2] + neg[:N_TUNE - N_TUNE // 2])
    print(f"[{DS}] tuning on {len(idx)} instances from the disjoint tune split", flush=True)

    out_dir = os.path.join(BASE, "outputs", f"hparam_sweep_{DS}")
    os.makedirs(out_dir, exist_ok=True)

    results, tuned = {}, {}
    for method, grid in GRIDS.items():
        results[method] = []
        for kw in grid:
            t0 = time.time()
            scores = []
            for i in idx:
                x = X[int(i)]
                try:
                    full, _ = mt.method_cell_attr(method, x, model, T, F, mu_f=mu_f,
                                                  label_vec=Y[int(i), :, 0],
                                                  rng=np.random.RandomState(SEED + int(i)), **kw)
                    a, _ = mt.audc_auic_per_output_step_op(
                        x, model, T, F, mu_cell, full, step_pct=STEP_PCT, op=SEL_OP,
                        seed=SEED * 10_000 + int(i), t_o_stride=T_O_STRIDE)
                    scores.append(a)
                except Exception as e:                      # a bad config must not kill the sweep
                    print(f"  [{DS}] {method} {kw} FAILED on idx {i}: {type(e).__name__}: {e}",
                          flush=True)
                    scores = []
                    break
            if not scores:
                continue
            m = float(np.mean(scores))
            results[method].append({"kwargs": kw, f"audc_{SEL_OP}": m,
                                    "sem": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
                                    "seconds": round(time.time() - t0, 1)})
            print(f"  [{DS}] {method:<9} {str(kw):<52} audc_{SEL_OP}={m:+.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if results[method]:
            best = min(results[method], key=lambda r: r[f"audc_{SEL_OP}"])
            tuned[method] = best["kwargs"]
            print(f"  [{DS}] -> {method} selected {best['kwargs']}", flush=True)

    payload = {"dataset": DS, "n_tune": len(idx), "tune_indices": [int(i) for i in idx],
               "selection_metric": f"audc_{SEL_OP}", "t_o_stride": T_O_STRIDE,
               "split": "tune (disjoint from eval)", "grids": {k: [str(g) for g in v]
                                                               for k, v in GRIDS.items()},
               "results": results, "tuned": tuned}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    with open(os.path.join(out_dir, "tuned.json"), "w") as fh:
        json.dump(tuned, fh, indent=2)
    print(f"[{DS}] wrote {out_dir}/tuned.json -> {tuned}", flush=True)


if __name__ == "__main__":
    main()
