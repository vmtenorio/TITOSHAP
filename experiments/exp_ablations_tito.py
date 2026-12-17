"""
exp_ablations_tito.py — Ablations on the SYNTHETIC TITO dataset (data/DATA_SYNTH/), using
its exact planted ground truth to justify hyperparameter choices. Replaces the retired
constant-output ablations (an earlier single-output design), which were invalid.

Two ablations:
  A) App4 Kronecker rank R in {1,2,4,8,16}: recovery (agg + per-output-step P@K/AP/Spearman)
     and mean per-sample wall-time vs rank.
  B) App3 temporal-smoothness lambda in a grid: recovery + attribution temporal-smoothness
     (mean ||a_t - a_{t+1}|| over output steps) vs lambda.

Outputs -> outputs/ablations_tito/results.json + results.pkl (+ metadata). Plot separately.
Env: my_env, CUDA_VISIBLE_DEVICES=1, SEED=42.
"""
import os, sys, json, pickle, time, warnings, datetime

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
warnings.filterwarnings("ignore")

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))

import numpy as np
import torch
from tensorflow.keras.models import load_model
import metrics_tito as mt

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)

DATA_DIR = os.path.join(BASE, "data", "DATA_SYNTH")
OUT_DIR = os.path.join(BASE, "outputs/ablations_tito")
os.makedirs(OUT_DIR, exist_ok=True)

T, F = 20, 10
N_EXPLAIN = int(os.environ.get("N_EXPLAIN", 30))
RANKS = [1, 2, 4, 8, 16]
# Corrected SMO (2026-12-17) uses a min-norm eigen Sylvester solve, so lambda=0 is well posed
# (= min-norm App1-style solution). The 2026-12-17 patch (rerun_smo_patch_20261217.py) adds 0.0.
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def _mean_std(v):
    a = np.array(v, float); a = a[~np.isnan(a)]
    return {"mean": float(a.mean()), "std": float(a.std())} if len(a) else {"mean": float("nan"), "std": float("nan")}


def _smoothness(full_attr):
    """mean over output steps of ||a_t - a_{t+1}||_2, on the (T_o, T_i*F) attribution."""
    A = full_attr.reshape(full_attr.shape[0], -1)
    return float(np.mean(np.linalg.norm(A[1:] - A[:-1], axis=1))) if A.shape[0] > 1 else float("nan")


def main():
    X_te = np.load(os.path.join(DATA_DIR, "X_te_norm.npy")).astype(np.float32)
    Y_te = np.load(os.path.join(DATA_DIR, "Y_te_seq.npy")).astype(np.float32)
    gt_agg = np.load(os.path.join(DATA_DIR, "gt_mask_agg.npy")).astype(np.float32)
    gt_pstep = np.load(os.path.join(DATA_DIR, "gt_mask_per_tout.npy")).astype(np.float32)
    model = load_model(os.path.join(DATA_DIR, "model_synth_gru.keras"), compile=False)
    mu_f = X_te.mean(axis=(0, 1)).astype(np.float32)

    rng = np.random.RandomState(SEED)
    idx = np.sort(rng.choice(len(X_te), size=min(N_EXPLAIN, len(X_te)), replace=False))

    def eval_method(name, **kw):
        rec_agg = {"prec_k": [], "spearman": []}
        rec_ps = {"prec_k": [], "spearman": []}
        smooth, times = [], []
        for i in idx:
            x = X_te[i].astype(np.float32); lab = Y_te[i, :, 0]
            t0 = time.time()
            try:
                full, agg = mt.method_cell_attr(name, x, model, T, F, mu_f=mu_f, label_vec=lab, **kw)
            except Exception as e:
                print(f"    [warn] {name} {kw} sample {i} failed: {e!r}")
                continue
            times.append(time.time() - t0)
            ra = mt.recovery_aggregated(agg, gt_agg); rp = mt.recovery_per_output_step(full, gt_pstep)
            rec_agg["prec_k"].append(ra["prec_k"]); rec_agg["spearman"].append(ra["spearman"])
            rec_ps["prec_k"].append(rp["prec_k"]); rec_ps["spearman"].append(rp["spearman"])
            smooth.append(_smoothness(full))
        return {
            "agg_prec_k": _mean_std(rec_agg["prec_k"]), "agg_spearman": _mean_std(rec_agg["spearman"]),
            "pstep_prec_k": _mean_std(rec_ps["prec_k"]), "pstep_spearman": _mean_std(rec_ps["spearman"]),
            "smoothness": _mean_std(smooth), "time_s": _mean_std(times),
        }

    print(f"[ablations] App4 rank sweep {RANKS} on {len(idx)} synthetic samples ...")
    app4 = {}
    for R in RANKS:
        app4[R] = eval_method("App4", rank=R, lr=5e-3, num_iter=1500)
        print(f"  R={R:2d}: aggP@K={app4[R]['agg_prec_k']['mean']:.3f} "
              f"pstepP@K={app4[R]['pstep_prec_k']['mean']:.3f} time={app4[R]['time_s']['mean']:.2f}s")

    print(f"[ablations] App3 lambda sweep {LAMBDAS} ...")
    app3 = {}
    for lam in LAMBDAS:
        app3[lam] = eval_method("App3", lam=lam)
        print(f"  lam={lam:<6}: aggP@K={app3[lam]['agg_prec_k']['mean']:.3f} "
              f"pstepP@K={app3[lam]['pstep_prec_k']['mean']:.3f} smooth={app3[lam]['smoothness']['mean']:.4f}")

    results = {
        "metadata": {
            "experiment_id": "ablations_tito", "timestamp": datetime.datetime.now().isoformat(),
            "seed": SEED, "dataset": "DATA_SYNTH", "N_explain": len(idx), "T": T, "F": F,
            "ranks": RANKS, "lambdas": LAMBDAS,
            "app4_kwargs": {"lr": 5e-3, "num_iter": 1500},
            "note": "Recovery uses exact synthetic ground truth. smoothness=mean_t ||a_t-a_{t+1}||.",
        },
        "app4_rank": {str(k): v for k, v in app4.items()},
        "app3_lambda": {str(k): v for k, v in app3.items()},
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(OUT_DIR, "results.pkl"), "wb") as fh:
        pickle.dump(results, fh)
    print(f"[ablations] saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
