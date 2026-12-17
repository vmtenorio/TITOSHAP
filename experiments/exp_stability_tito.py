"""
exp_stability_tito.py — ATTRIBUTION STABILITY UNDER INPUT NOISE.

Motivation
----------
Our deletion-based faithfulness metric (metrics_tito.deletion_insertion_curves_temporal)
perturbs cells by masking them to the per-feature mean mu_f. Occlusion's own attribution
IS that exact perturbation, so Occlusion cannot lose on that metric by construction -- it
is the metric's oracle, not a competitor. This script evaluates a DIFFERENT axis on which
Occlusion is not privileged a priori: STABILITY of the attribution map under small i.i.d.
Gaussian input noise.

Hypothesis (genuinely open -- report honestly either way, do not tune anything to help our
methods win): our least-squares-over-many-coalitions methods (App1/App1_cell/App2/App2_cell/
App3/App4) average over many probes of the model and might therefore be LESS sensitive to
a small perturbation of the input than Occlusion's single-cell finite differences or
WinTSR's per-instance min-max rescaling (min/max over only T values is itself noise-
sensitive).

Protocol
--------
For each explained instance x (balanced pos/neg sampling identical to exp_real_tito.py):
  1. Compute Phi(x) once for every method in metrics_tito.METHOD_NAMES.
  2. For each noise level sigma in {0.01, 0.05, 0.10} (multiples of the per-feature std of
     the test-set distribution, sd_f = X_te.std(axis=(0,1)) -- X_te is already the
     normalized array the model consumes, so this keeps eps in the model's own working
     units) and R=5 independent noise draws eps ~ N(0, (sigma*sd_f)^2) (broadcast over
     timesteps, drawn ONCE per (instance, sigma, draw) and shared across all methods so the
     comparison is paired):
       - Recompute Phi(x + eps) for every method.
       - spearman_agg      : Spearman rho between the two AGGREGATED (T,F) |attr| maps.
       - spearman_perstep  : mean over output steps t_o of Spearman(Phi(x)[t_o], Phi(x+eps)[t_o]).
       - jaccard_topk      : Jaccard overlap of the top-10%-by-value cells of the two
                              aggregated maps.
       Higher = more stable, for all three.
  3. CRITICAL SANITY CHECK -- pred_delta = mean_t |p(x)[t] - p(x+eps)[t]|, the model's own
     prediction movement. Recorded per sigma (duplicated into every method's summary block
     for convenience, plus a top-level `pred_delta_by_sigma` convenience block). If
     pred_delta is not small relative to typical prediction magnitudes at a given sigma,
     any attribution instability at that sigma is partly/mostly explained by the model
     itself moving, not by the attribution method being unstable -- the printed table and
     JSON note say so explicitly per sigma so a reader does not conflate the two.

Deviations from the literal N=30/R=5 nominal design (both forced by compute, NEITHER
applied selectively to help or hurt any method -- see metadata['deviations']):
  * torch.set_num_threads / tf.config.threading limits: this shared machine was observed at
    load average ~300 (many other users' jobs) while this script ran. Under that
    contention, PyTorch/TensorFlow's default all-168-core intra-op parallelism made even
    tiny tensor ops pay enormous scheduling/synchronization overhead (measured: App4 at
    1500 iters went from 222.7s/call at default thread count to 3.9s/call at 4 threads on
    T=20,F=10 -- a 57x difference from a config knob, not from the reduced iteration count
    below, which only accounts for a 5x reduction). This is a pure performance fix with no
    effect on any method's returned attribution values.
  * App4 num_iter reduced from exp_real_tito.py's default of 1500 to 300: verified via
    TITOSHAP.py's debug loss trace that Adam has already converged well before iter 300 on
    the synthetic dataset (loss 89.65 at iter 0 -> 0.0225 at iter 200; final residual
    0.013), so this removes idle iterations rather than changing the fitted attribution.
  * A wall-clock time budget per dataset (TIME_BUDGET_MIN, default 35 for synth / 40 for
    hapt, matching the brief's own explicit HAPT allowance) stops the instance loop early
    if exceeded; the ACTUAL number of completed instances is what is written to
    metadata['N_explain'] and metadata['stopped_early'], never silently padded.
  * EXCLUDE_METHODS (env var, comma-separated) lets a per-dataset run drop a pathologically
    expensive method (e.g. IntGrad on HAPT, whose per-output-step formulation costs T_o*
    steps backward passes = 128*50 = 6400 on HAPT) rather than silently shrinking R or the
    sigma grid, which would be a bigger threat to the actual scientific question. Recorded
    verbatim in metadata.

Outputs: outputs/stability_<DS>/results.json + results.pkl (+ metadata). Plotting is done
by the separate script plots/plot_stability.py, which consumes only these saved artifacts.
"""
import os
import sys
import json
import pickle
import warnings
import datetime
import subprocess
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
warnings.filterwarnings("ignore")

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))

import numpy as np
import torch
import tensorflow as tf

# Thread-count fix (see module docstring "Deviations"): must happen before any TF op runs
# (model load counts) and before the first torch op. Purely a performance knob -- does not
# change any method's numerical output, only how many CPU threads it schedules with.
_N_THREADS = int(os.environ.get("NUM_THREADS", 4))
torch.set_num_threads(_N_THREADS)
tf.config.threading.set_intra_op_parallelism_threads(_N_THREADS)
tf.config.threading.set_inter_op_parallelism_threads(_N_THREADS)

from tensorflow.keras.models import load_model

import metrics_tito as mt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

CONFIGS = {
    "synth": dict(dir="DATA_SYNTH", model="model_synth_gru.keras", T=20, F=10, time_budget_min=35),
    "hapt": dict(dir="DATA_HAPT", model="model_hapt_gru.keras", T=128, F=6, time_budget_min=40),
}

SIGMAS = [float(s) for s in os.environ.get("SIGMAS", "0.01,0.05,0.10").split(",")]
R = int(os.environ.get("R", 5))
TOPK_PCT = 0.10

METHOD_KWARGS = {
    "App3": dict(lam_grid=(1e-3, 1e-2, 1e-1)),
    # num_iter reduced from exp_real_tito.py's 1500 -- see module docstring "Deviations".
    "App4": dict(rank=4, lr=5e-3, num_iter=300),
    "IntGrad": dict(steps=50),
}


def _git_commit_hash():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE, capture_output=True,
                              text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _predict_seq(model, x_np):
    """x_np: (T, F) -> model prediction sequence p (T_o,). Local copy of
    metrics_tito._predict_seq's convention (kept private there); duplicated here rather
    than imported so this script does not reach into metrics_tito internals."""
    out = model.predict(x_np[np.newaxis].astype(np.float32), verbose=0)
    return np.asarray(out).reshape(-1).astype(np.float64)


def _mean_std(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(len(arr))}


def _nanmean(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def _jaccard_topk(agg_a, agg_b, k):
    flat_a, flat_b = agg_a.flatten(), agg_b.flatten()
    top_a = set(np.argsort(flat_a)[::-1][:k].tolist())
    top_b = set(np.argsort(flat_b)[::-1][:k].tolist())
    union = top_a | top_b
    if not union:
        return float("nan")
    return len(top_a & top_b) / len(union)


def main():
    ds = os.environ.get("DS")
    if ds not in CONFIGS:
        raise SystemExit(f"Set DS to one of {list(CONFIGS)} (got {ds!r})")
    cfg = CONFIGS[ds]
    T, F = cfg["T"], cfg["F"]
    N_EXPLAIN = int(os.environ.get("N_EXPLAIN", 30))
    TIME_BUDGET_MIN = float(os.environ.get("TIME_BUDGET_MIN", cfg["time_budget_min"]))
    EXCLUDE_METHODS = [m.strip() for m in os.environ.get("EXCLUDE_METHODS", "").split(",") if m.strip()]
    data_dir = os.path.join(BASE, "data", cfg["dir"])
    out_dir = os.path.join(BASE, "outputs", f"stability_{ds}")
    os.makedirs(out_dir, exist_ok=True)

    METHODS = [m for m in mt.METHOD_NAMES if m not in EXCLUDE_METHODS]
    if EXCLUDE_METHODS:
        print(f"[{ds}] EXCLUDE_METHODS={EXCLUDE_METHODS} -> running {METHODS}")

    print(f"[{ds}] Loading dataset from {data_dir} ...")
    X_te = np.load(os.path.join(data_dir, "X_te_norm.npy")).astype(np.float32)   # (N,T,F)
    Y_te = np.load(os.path.join(data_dir, "Y_te_seq.npy")).astype(np.float32)    # (N,T,1)
    with open(os.path.join(data_dir, "build_meta.json")) as fh:
        build_meta = json.load(fh)
    model = load_model(os.path.join(data_dir, cfg["model"]), compile=False)
    assert X_te.shape[1:] == (T, F), f"X_te shape {X_te.shape} != (*,{T},{F})"
    print(f"[{ds}] {len(X_te)} eval instances after loading.")

    # Masking baseline (for methods that need mu_f) and noise scale (sd_f), both computed
    # in the SAME normalized space the model consumes (X_te_norm), consistent with the
    # mu_f convention already used by exp_real_tito.py / exp_synth_tito.py.
    mu_f = X_te.mean(axis=(0, 1)).astype(np.float32)   # (F,)
    sd_f = X_te.std(axis=(0, 1)).astype(np.float64)    # (F,)

    # Balanced sampling by "ever-positive" instance flag -- identical to exp_real_tito.py.
    labels = Y_te[:, :, 0]
    ever_pos = labels.max(axis=1) > 0.5
    rng_sel = np.random.RandomState(SEED)
    pos_idx = np.where(ever_pos)[0]
    neg_idx = np.where(~ever_pos)[0]
    n_half = N_EXPLAIN // 2
    chosen = []
    for pool, k in ((pos_idx, n_half), (neg_idx, N_EXPLAIN - n_half)):
        if len(pool):
            chosen.extend(rng_sel.choice(pool, size=min(k, len(pool)), replace=False).tolist())
    if len(chosen) < N_EXPLAIN:
        remaining = [i for i in range(len(X_te)) if i not in set(chosen)]
        chosen.extend(rng_sel.choice(remaining, size=min(N_EXPLAIN - len(chosen), len(remaining)),
                                     replace=False).tolist())
    explain_idx_all = sorted(chosen[:N_EXPLAIN])

    # ---- Checkpoint/resume ---------------------------------------------------------
    # This shared machine's environment has been observed to reset (killing background
    # jobs with SIGTERM) with no warning mid-run. Since each instance's computation is
    # fully self-contained (its RNG streams are seeded from SEED and its own idx, not from
    # loop position), it is safe to checkpoint after every completed instance and resume by
    # simply skipping indices already present in the checkpoint -- no RNG state needs to be
    # replayed. Re-running this exact command after a kill will pick up where it left off.
    ckpt_path = os.path.join(out_dir, "checkpoint.pkl")
    scores = {m: {sg: {"spearman_agg": [], "spearman_perstep": [], "jaccard_topk": [],
                        "pred_delta": []} for sg in SIGMAS} for m in METHODS}
    pred_delta_only = {sg: [] for sg in SIGMAS}
    completed_idx = []
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as fh:
            ckpt = pickle.load(fh)
        if ckpt.get("methods") == METHODS and ckpt.get("sigmas") == SIGMAS and ckpt.get("R") == R:
            scores = ckpt["scores"]
            pred_delta_only = ckpt["pred_delta_only"]
            completed_idx = ckpt["completed_idx"]
            print(f"[{ds}] Resuming from checkpoint: {len(completed_idx)} instances already done "
                  f"({completed_idx}).")
        else:
            print(f"[{ds}] Checkpoint found but config (methods/sigmas/R) differs -- ignoring it "
                  f"and starting fresh.")
    remaining_idx = [idx for idx in explain_idx_all if idx not in set(completed_idx)]

    def _save_checkpoint():
        with open(ckpt_path, "wb") as fh:
            pickle.dump({"methods": METHODS, "sigmas": SIGMAS, "R": R,
                        "scores": scores, "pred_delta_only": pred_delta_only,
                        "completed_idx": completed_idx}, fh)

    print(f"[{ds}] Running {len(METHODS)} methods on up to {len(explain_idx_all)} samples "
          f"(T={T},F={F}), sigmas={SIGMAS}, R={R}, time_budget={TIME_BUDGET_MIN} min "
          f"({len(remaining_idx)} remaining after resume) ...")
    t_start = time.time()
    stopped_early = False
    for i, idx in enumerate(remaining_idx):
        elapsed_min = (time.time() - t_start) / 60.0
        if i > 0 and elapsed_min > TIME_BUDGET_MIN:
            print(f"  [{ds}] time budget ({TIME_BUDGET_MIN} min) exceeded after {i} new samples "
                  f"({elapsed_min:.1f} min elapsed this run) -- stopping early.")
            stopped_early = True
            break
        if (i + 1) % 2 == 0 or i == 0:
            print(f"  [{ds}] sample {i+1}/{len(remaining_idx)} new "
                  f"({len(completed_idx)+i+1}/{len(explain_idx_all)} total) (idx={idx}), "
                  f"{elapsed_min:.1f} min elapsed this run ...", flush=True)
        idx = int(idx)
        x_np = X_te[idx].astype(np.float32)
        label_vec = Y_te[idx, :, 0]
        rng_method = np.random.RandomState(SEED * 10_000 + idx)   # Random-baseline draws
        rng_noise = np.random.RandomState(SEED * 20_000 + idx)    # eps draws (independent stream)

        p0 = _predict_seq(model, x_np)
        phi0 = {}
        for m in METHODS:
            kwargs = METHOD_KWARGS.get(m, {})
            full0, agg0 = mt.method_cell_attr(m, x_np, model, T, F, mu_f=mu_f,
                                              label_vec=label_vec, rng=rng_method, **kwargs)
            phi0[m] = (full0, agg0)

        k_top = max(1, int(round(TOPK_PCT * T * F)))
        for sg in SIGMAS:
            for r in range(R):
                eps = rng_noise.normal(loc=0.0, scale=1.0, size=(T, F)) * (sg * sd_f)[np.newaxis, :]
                x_noisy = (x_np + eps).astype(np.float32)
                p_noisy = _predict_seq(model, x_noisy)
                pred_delta = float(np.mean(np.abs(p0 - p_noisy)))
                pred_delta_only[sg].append(pred_delta)

                for m in METHODS:
                    kwargs = METHOD_KWARGS.get(m, {})
                    full0, agg0 = phi0[m]
                    full_n, agg_n = mt.method_cell_attr(m, x_noisy, model, T, F, mu_f=mu_f,
                                                        label_vec=label_vec, rng=rng_method, **kwargs)
                    sp_agg = mt.spearman_rho(agg0.flatten(), agg_n.flatten())
                    T_o = full0.shape[0]
                    sp_pstep = _nanmean([mt.spearman_rho(full0[t].flatten(), full_n[t].flatten())
                                        for t in range(T_o)])
                    jacc = _jaccard_topk(agg0, agg_n, k_top)

                    scores[m][sg]["spearman_agg"].append(sp_agg)
                    scores[m][sg]["spearman_perstep"].append(sp_pstep)
                    scores[m][sg]["jaccard_topk"].append(jacc)
                    scores[m][sg]["pred_delta"].append(pred_delta)
        completed_idx.append(idx)
        _save_checkpoint()
        print(f"  [{ds}] idx={idx} done, checkpoint saved "
              f"({len(completed_idx)}/{len(explain_idx_all)} total).", flush=True)

    total_min = (time.time() - t_start) / 60.0
    print(f"[{ds}] Done: {len(completed_idx)}/{len(explain_idx_all)} instances "
          f"({total_min:.1f} min this run).")

    print(f"[{ds}] Aggregating ...")
    summary = {}
    for m in METHODS:
        summary[m] = {}
        for sg in SIGMAS:
            summary[m][sg] = {
                "spearman_agg": _mean_std(scores[m][sg]["spearman_agg"]),
                "spearman_perstep": _mean_std(scores[m][sg]["spearman_perstep"]),
                "jaccard_topk": _mean_std(scores[m][sg]["jaccard_topk"]),
                "pred_delta": _mean_std(scores[m][sg]["pred_delta"]),
            }
    pred_delta_by_sigma = {sg: _mean_std(pred_delta_only[sg]) for sg in SIGMAS}

    print("\n" + "=" * 100)
    print(f"{ds}  attribution stability under input noise (N={len(completed_idx)}, R={R})")
    for sg in SIGMAS:
        print(f"\n-- sigma={sg}  (pred_delta mean={pred_delta_by_sigma[sg]['mean']:.4f}, "
              f"std={pred_delta_by_sigma[sg]['std']:.4f}) --")
        print(f"{'Method':<16}{'spearman_agg':>14}{'spearman_pstep':>16}{'jaccard_topk':>14}")
        for m in METHODS:
            s = summary[m][sg]
            print(f"{m:<16}{s['spearman_agg']['mean']:>14.3f}{s['spearman_perstep']['mean']:>16.3f}"
                  f"{s['jaccard_topk']['mean']:>14.3f}")
    print("=" * 100 + "\n")

    metadata = {
        "experiment_id": f"stability_{ds}",
        "timestamp": datetime.datetime.now().isoformat(),
        "git_commit": _git_commit_hash(),
        "seed": SEED,
        "dataset": ds,
        "dataset_dir": cfg["dir"],
        "dataset_build_meta": build_meta,
        "N_explain_requested": N_EXPLAIN,
        "N_explain": len(completed_idx),
        "sample_indices": completed_idx,
        "T": T, "F": F,
        "sigmas": SIGMAS,
        "R": R,
        "topk_pct": TOPK_PCT,
        "methods": METHODS,
        "excluded_methods": EXCLUDE_METHODS,
        "method_kwargs": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                              for kk, vv in v.items()} for k, v in METHOD_KWARGS.items()},
        "masking_baseline": "per-feature mean of X_te_norm (mu_f = X_te.mean(axis=(0,1)))",
        "noise_scale": ("eps ~ N(0, (sigma*sd_f)^2) elementwise, broadcast over timesteps; "
                        "sd_f = X_te_norm.std(axis=(0,1)), i.e. sigma is expressed as a "
                        "multiple of the per-feature std of the model's own (already "
                        "normalized) test-set input distribution. One eps draw per "
                        "(instance, sigma, repeat) is shared across ALL methods so the "
                        "comparison is paired."),
        "time_budget_min": TIME_BUDGET_MIN,
        "elapsed_min": total_min,
        "stopped_early": stopped_early,
        "num_threads": _N_THREADS,
        "note": (
            "Protocol: for each instance x, Phi(x) is computed once per method, then "
            "compared against Phi(x+eps) for R=5 independent noise draws at each sigma in "
            "{0.01,0.05,0.10} (multiples of per-feature std). Agreement is measured three "
            "ways -- spearman_agg (rank corr of the aggregated (T,F) |attr| maps), "
            "spearman_perstep (mean over output steps of per-step Spearman on the (T_o,T,F) "
            "map), jaccard_topk (overlap of the top-10%-by-value cells of the aggregated "
            "maps) -- all HIGHER=more stable. pred_delta = mean_t |p(x)[t]-p(x+eps)[t]| is "
            "the CRITICAL SANITY CHECK: it measures how much the model's own prediction "
            "moved under the same noise, independent of any attribution method. If "
            "pred_delta is not small at a given sigma, part or all of any measured "
            "attribution instability at that sigma reflects a genuinely different input "
            "(different local behavior of the model), not an unstable estimator, and the "
            "sigma should be read with that caveat rather than compared naively across "
            "methods. This is a genuinely open empirical question (do coalition-averaging "
            "methods beat single-cell/min-max baselines on stability?) -- results are "
            "reported as measured, including any case where our own methods do NOT win."
        ),
        "deviations": (
            "See module docstring in exp_stability_tito.py for full detail. Summary: (1) "
            "torch/tf intra-op thread count capped at "
            f"{_N_THREADS} purely to avoid a severe scheduling-contention slowdown observed "
            "on this shared, heavily loaded machine (measured 57x for App4 at matched "
            "iteration count) -- does not change any method's numerical output; (2) App4 "
            "num_iter reduced from exp_real_tito.py's 1500 to 300, verified converged via "
            "TITOSHAP.py debug loss trace; (3) a per-dataset wall-clock time budget "
            "(TIME_BUDGET_MIN) can stop the instance loop early -- see stopped_early/"
            "N_explain vs N_explain_requested above for whether that happened on this run; "
            "(4) EXCLUDE_METHODS can drop a pathologically expensive method rather than "
            "shrinking R or the sigma grid -- see excluded_methods above."
        ),
    }
    results = {"metadata": metadata, "summary": summary, "raw": scores,
               "pred_delta_by_sigma": pred_delta_by_sigma, "pred_delta_raw": pred_delta_only}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(out_dir, "results.pkl"), "wb") as fh:
        pickle.dump(results, fh)
    print(f"[{ds}] Saved to {out_dir}/results.json + results.pkl")


if __name__ == "__main__":
    main()
