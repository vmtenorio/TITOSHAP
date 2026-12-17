"""
exp_real_tito.py — Run the validated temporal faithfulness harness (metrics_tito.py) on a
REAL TITO dataset that follows the dataset contract in README.md (X_*_norm.npy (N,T,F), Y_*_seq.npy
(N,T,1), model_<name>_gru.keras). Real datasets have no planted ground-truth mask, so only
temporal deletion/insertion faithfulness (AUDC/AUIC) is computed — NOT recovery.

Select the dataset with env var DS (one of CONFIGS below). N_EXPLAIN and CUDA_VISIBLE_DEVICES
are also read from the environment. Outputs go to outputs/<DS>_tito/ (results.json + .pkl +
metadata). Plotting is done separately by plot_real_tito.py (consumes only saved artifacts).

All attribution/faithfulness logic lives in metrics_tito.py (batched, verified identical to
the unbatched TITOSHAP implementations on the synthetic dataset). This runner only handles
data loading, balanced sampling, aggregation, and persistence.
"""
import os
import sys
import json
import pickle
import warnings
import datetime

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
np.random.seed(SEED)
torch.manual_seed(SEED)

# Dataset registry — all follow the dataset contract in README.md.
CONFIGS = {
    "hapt": dict(dir="DATA_HAPT", model="model_hapt_gru.keras", T=128, F=6),
    "mimic_os": dict(dir="DATA_MIMIC_OS", model="model_mimic_organsupport_gru.keras", T=24, F=6),
    # PhysioNet/CinC 2019 sepsis. Previously set aside for a weak model (test AUC 0.706),
    # not for a TITO-validity failure: its median per-instance prediction range is 0.457
    # and 98% of instances exceed 0.2, both far better than ICU/AMR (0.095, 44%). It is also
    # one of the two datasets Delta-XAI (arXiv:2511.23036) evaluates on, so including it
    # puts this work head to head with the closest prior method on its own benchmark.
    "sepsis": dict(dir="DATA_SEPSIS", model="model_sepsis_gru.keras", T=24, F=6),
    # In-house ICU/AMR: X_te.npy (700,14,73) in [0,1] with 666-padding; per-day labels in
    # y_te.csv. We keep only full-length patients (no 666 padding) — matching experiment.py —
    # so masking is not confounded by the padding sentinel.
    "amr": dict(dir="DATA_AMR", model="model_gru.keras", T=14, F=73, loader="amr"),
}


def _load_amr(data_dir, T, F):
    import pandas as pd
    X = np.load(os.path.join(data_dir, "X_te.npy")).astype(np.float32)      # (700,14,73)
    y = pd.read_csv(os.path.join(data_dir, "y_te.csv"))["label"].values.reshape(-1, T)
    full = ~((X == 666).any(axis=2)).any(axis=1)                            # no padding anywhere
    X_te = X[full]
    Y_te = y[full][:, :, np.newaxis].astype(np.float32)                     # (n,T,1)
    build_meta = {"note": "ICU/AMR in-house; full-length (no-666) test patients only",
                  "n_full_patients": int(full.sum()), "T": T, "F": F}
    return X_te, Y_te, build_meta

STEP_PCT = 0.05

# Deletion operators for the primary faithfulness metric (see metrics_tito.impute_cells).
# "mean" is what every run before 2026-09-24 used; it is also the operator that makes
# Occlusion the metric's own oracle, so we report all three and headline the ones that
# do not coincide with a baseline method's definition.
DELETION_OPS = tuple(os.environ.get("DELETION_OPS", "mean,ffill,road").split(","))
# Operator used for the HRX margin (one is enough, see the loop below).
# Per-output-step metric cost is linear in T_o. HAPT has T_o=128; scoring an evenly
# spaced subsample estimates the same quantity far cheaper. 1 = exact.
T_O_STRIDE = int(os.environ.get("T_O_STRIDE", 1))
HRX_OP = os.environ.get("HRX_OP", DELETION_OPS[0])
SENS_N_SAMPLES = int(os.environ.get("SENS_N_SAMPLES", 128))
# OFF by default: Sensitivity-n and Completeness both SUM attributions, and every
# _attr_* in metrics_tito returns magnitudes (|Phi|), not signed Phi. See
# metrics_tito._is_magnitude_only. Turning this on without first making the
# attribution functions signed produces NaNs, by design.
RUN_SENSITIVITY_N = os.environ.get("RUN_SENSITIVITY_N", "0") == "1"
METHODS = list(mt.METHOD_NAMES)
METHOD_KWARGS = {
    "App3": dict(lam_grid=(1e-3, 1e-2, 1e-1)),
    "App4": dict(rank=4, lr=5e-3, num_iter=1500),
    "IntGrad": dict(steps=50),
}


def _agg_sens_n(list_of_dicts):
    """Sensitivity-n is a curve, not a scalar: average each coalition size across samples
    and return {n: mean correlation}. Empty when RUN_SENSITIVITY_N=0."""
    if not list_of_dicts:
        return {}
    ns = sorted(list_of_dicts[0].keys())
    return {str(n): float(np.nanmean([d[n] for d in list_of_dicts])) for n in ns}


def _mean_std(vals):
    arr = np.array(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def main():
    ds = os.environ.get("DS")
    if ds not in CONFIGS:
        raise SystemExit(f"Set DS to one of {list(CONFIGS)} (got {ds!r})")
    cfg = CONFIGS[ds]
    T, F = cfg["T"], cfg["F"]
    N_EXPLAIN = int(os.environ.get("N_EXPLAIN", 50))
    data_dir = os.path.join(BASE, "data", cfg["dir"])
    # TUNED_HPARAMS points at a tuned.json from sweep_hparams.py (selected on the disjoint
    # tune split). Its entries override METHOD_KWARGS for the methods it names.
    _tuned_path = os.environ.get("TUNED_HPARAMS", "")
    if _tuned_path and os.path.exists(_tuned_path):
        with open(_tuned_path) as fh:
            _tuned = json.load(fh)
        for _m, _kw in _tuned.items():
            METHOD_KWARGS.setdefault(_m, {})
            METHOD_KWARGS[_m] = {**METHOD_KWARGS[_m], **_kw}
        print(f"[{ds}] applied tuned hyperparameters from {_tuned_path}: {_tuned}")

    out_dir = os.path.join(BASE, "outputs",
                           f"{ds}_tito" + os.environ.get("OUT_SUFFIX", ""))
    os.makedirs(out_dir, exist_ok=True)

    print(f"[{ds}] Loading dataset from {data_dir} ...")
    if cfg.get("loader") == "amr":
        X_te, Y_te, build_meta = _load_amr(data_dir, T, F)
    else:
        X_te = np.load(os.path.join(data_dir, "X_te_norm.npy")).astype(np.float32)  # (N,T,F)
        Y_te = np.load(os.path.join(data_dir, "Y_te_seq.npy")).astype(np.float32)   # (N,T,1)
        with open(os.path.join(data_dir, "build_meta.json")) as fh:
            build_meta = json.load(fh)
    model = load_model(os.path.join(data_dir, cfg["model"]), compile=False)
    assert X_te.shape[1:] == (T, F), f"X_te shape {X_te.shape} != (*,{T},{F})"
    print(f"[{ds}] {len(X_te)} eval instances after loading.")

    # Masking baseline: per-feature mean of X_te_norm (same convention as synthetic runner).
    mu_f = X_te.mean(axis=(0, 1)).astype(np.float32)          # (F,)
    mu_cell = np.tile(mu_f[np.newaxis, :], (T, 1))            # (T, F)

    # Balanced sampling by "ever-positive" instance flag (so both classes are represented).
    labels = Y_te[:, :, 0]                                     # (N, T)
    ever_pos = labels.max(axis=1) > 0.5
    rng_sel = np.random.RandomState(SEED)

    # SPLIT partitions the instance pool into two disjoint halves so that hyperparameters
    # can be chosen on "tune" and reported on "eval". Selecting hyperparameters on the same
    # instances a result is reported on would reintroduce, on the method side, exactly the
    # asymmetry the deletion-operator change removed on the metric side.
    split = os.environ.get("SPLIT", "eval")
    if split not in ("eval", "tune", "all"):
        raise ValueError(f"SPLIT must be eval|tune|all, got {split!r}")
    if split != "all":
        perm = np.random.RandomState(SEED + 7).permutation(len(X_te))
        half = len(perm) // 2
        keep = np.zeros(len(X_te), dtype=bool)
        keep[perm[:half] if split == "tune" else perm[half:]] = True
        ever_pos = ever_pos & keep
        not_pos = (~labels.max(axis=1).astype(bool)) & keep
    else:
        not_pos = ~ever_pos
    print(f"[{ds}] SPLIT={split}: {int(ever_pos.sum())} ever-positive, "
          f"{int(not_pos.sum())} never-positive available.")

    pos_idx = np.where(ever_pos)[0]
    neg_idx = np.where(not_pos)[0]
    n_half = N_EXPLAIN // 2
    chosen = []
    for pool, k in ((pos_idx, n_half), (neg_idx, N_EXPLAIN - n_half)):
        if len(pool):
            chosen.extend(rng_sel.choice(pool, size=min(k, len(pool)), replace=False).tolist())
    # top up if one class was short
    if len(chosen) < N_EXPLAIN:
        remaining = [i for i in range(len(X_te)) if i not in set(chosen)]
        chosen.extend(rng_sel.choice(remaining, size=min(N_EXPLAIN - len(chosen), len(remaining)),
                                     replace=False).tolist())
    explain_idx = sorted(chosen[:N_EXPLAIN])

    scores = {m: {"audc_perstep": [], "auic_perstep": [],
                  "audc": [], "auic": [], "acausal_leakage": [], "smoothness": [],
                  # Primary metric under each deletion operator (2026-09-24).
                  **{f"audc_{op}": [] for op in DELETION_OPS},
                  **{f"auic_{op}": [] for op in DELETION_OPS},
                  # HRX g_margin: does a step's own attribution row beat another step's?
                  **{f"hrx_margin_{HRX_OP}": []},
                  # Output-axis coherence + its prediction-conditioned form (tcc).
                  "coherence": [], "tcc": [], "completeness_err": [], "sens_n": []}
              for m in METHODS}

    print(f"[{ds}] Running {len(METHODS)} methods on {len(explain_idx)} samples (T={T},F={F}) ...")
    for i, idx in enumerate(explain_idx):
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  [{ds}] sample {i+1}/{len(explain_idx)} (idx={idx}) ...")
        x_np = X_te[idx].astype(np.float32)
        label_vec = Y_te[idx, :, 0]
        rng_sample = np.random.RandomState(SEED * 10_000 + idx)
        _attrs_this_sample = {}
        for m in METHODS:
            kwargs = METHOD_KWARGS.get(m, {})
            full, agg = mt.method_cell_attr(m, x_np, model, T, F, mu_f=mu_f,
                                            label_vec=label_vec, rng=rng_sample, **kwargs)
            # LEGACY: collapsed ranking (argsort of the output-averaged map). Kept only so
            # the regression against the old numbers is visible; it cannot reward
            # per-output-step resolution (see audc_auic_per_output_step docstring).
            sorted_flat = mt.rank_desc(agg)
            deletion, insertion = mt.deletion_insertion_curves_temporal(
                x_np, model, T, F, mu_cell, sorted_flat, step_pct=STEP_PCT)
            audc, auic = mt.audc_auic(deletion, insertion)
            scores[m]["audc"].append(audc)
            scores[m]["auic"].append(auic)
            scores[m]["acausal_leakage"].append(mt.acausal_leakage(full))
            scores[m]["smoothness"].append(mt.smoothness(full))

            # Same protocol under each deletion operator. The ranking is unchanged; only
            # the perturbation used to score it differs, which is exactly the confound
            # Rong et al. (ICML 2022) and Picard et al. (arXiv:2512.11433) identify.
            audc_ps = auic_ps = float("nan")
            metric_seed = SEED * 10_000 + int(idx)
            for op in DELETION_OPS:
                a_op, i_op = mt.audc_auic_per_output_step_op(
                    x_np, model, T, F, mu_cell, full, step_pct=STEP_PCT, op=op, seed=metric_seed,
                    t_o_stride=T_O_STRIDE)
                scores[m][f"audc_{op}"].append(a_op)
                scores[m][f"auic_{op}"].append(i_op)
                if op == "mean":
                    # Kept under its historical name so the new runs stay directly
                    # comparable to every result recorded before 2026-09-24.
                    audc_ps, auic_ps = a_op, i_op
                if op == HRX_OP:
                    # g_own is the AUDC just computed, so only g_shuffled is paid for. The
                    # margin answers "does this step's own row beat another step's row?",
                    # which does not depend on the scoring operator, so one op suffices.
                    g_shuf = mt.perstep_audc_shuffled(
                        x_np, model, T, F, mu_cell, full, step_pct=STEP_PCT, op=op,
                        seed=metric_seed, t_o_stride=T_O_STRIDE)
                    scores[m][f"hrx_margin_{op}"].append(g_shuf - a_op)

            scores[m]["audc_perstep"].append(audc_ps)
            scores[m]["auic_perstep"].append(auic_ps)

            coh = mt.output_step_coherence(full, mt._predict_seq(model, x_np))
            scores[m]["coherence"].append(coh["coherence"])
            scores[m]["tcc"].append(coh["tcc"])
            scores[m]["completeness_err"].append(
                (mt.completeness_error(x_np, model, T, F, mu_cell, full, seed=metric_seed)
                 if RUN_SENSITIVITY_N else float("nan")))
            if RUN_SENSITIVITY_N:
                scores[m]["sens_n"].append(
                    mt.sensitivity_n(x_np, model, T, F, mu_cell, full,
                                     n_samples=SENS_N_SAMPLES, seed=metric_seed))
            _attrs_this_sample[m] = full

        # Guard: two distinct methods must never return identical tensors (see
        # mt.assert_methods_distinct -- added after a silent GPU gradient failure).
        mt.assert_methods_distinct(_attrs_this_sample)

    print(f"[{ds}] Aggregating ...")
    summary = {m: {"audc_perstep": _mean_std(scores[m]["audc_perstep"]),
                   "auic_perstep": _mean_std(scores[m]["auic_perstep"]),
                   "audc": _mean_std(scores[m]["audc"]), "auic": _mean_std(scores[m]["auic"]),
                   "acausal_leakage": _mean_std(scores[m]["acausal_leakage"]),
                   "smoothness": _mean_std(scores[m]["smoothness"]),
                   **{f"audc_{op}": _mean_std(scores[m][f"audc_{op}"]) for op in DELETION_OPS},
                   **{f"auic_{op}": _mean_std(scores[m][f"auic_{op}"]) for op in DELETION_OPS},
                   **{f"hrx_margin_{HRX_OP}": _mean_std(scores[m][f"hrx_margin_{HRX_OP}"])},
                   "coherence": _mean_std(scores[m]["coherence"]),
                   "tcc": _mean_std(scores[m]["tcc"]),
                   "completeness_err": _mean_std(scores[m]["completeness_err"]),
                   "sensitivity_n": _agg_sens_n(scores[m]["sens_n"])}
               for m in METHODS}

    print("\n" + "=" * 60)
    print(f"{ds}  faithfulness (N={len(explain_idx)})")
    hdr = f"{'Method':<14}" + "".join(f"{'AUDC/'+op:>11}" for op in DELETION_OPS)
    hdr += f"{'HRXmargin':>11}{'tcc':>8}{'coh':>7}{'Leak':>8}"
    print(hdr)
    # AUDC lower=better; HRXmargin and tcc higher=better. HRXmargin is reported under the
    # first operator in DELETION_OPS to keep the table one screen wide; the rest is in JSON.
    op0 = HRX_OP
    for m in METHODS:
        row = f"{m:<14}" + "".join(f"{summary[m]['audc_'+op]['mean']:>11.4f}" for op in DELETION_OPS)
        row += (f"{summary[m]['hrx_margin_'+op0]['mean']:>11.4f}"
                f"{summary[m]['tcc']['mean']:>8.3f}{summary[m]['coherence']['mean']:>7.3f}"
                f"{summary[m]['acausal_leakage']['mean']:>8.3f}")
        print(row)
    print("=" * 60 + "\n")

    metadata = {
        "experiment_id": f"{ds}_tito",
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": SEED,
        "dataset": ds,
        "dataset_dir": cfg["dir"],
        "dataset_build_meta": build_meta,
        "N_explain": len(explain_idx),
        "sample_indices": explain_idx,
        "T": T, "F": F, "step_pct": STEP_PCT,
        "deletion_ops": list(DELETION_OPS), "t_o_stride": T_O_STRIDE,
        "split": os.environ.get("SPLIT", "eval"),
        "sens_n_samples": SENS_N_SAMPLES if RUN_SENSITIVITY_N else None,
        "methods": METHODS,
        "method_kwargs": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                              for kk, vv in v.items()} for k, v in METHOD_KWARGS.items()},
        "masking_baseline": "per-feature mean of X_te_norm (mu_f = X_te.mean(axis=(0,1)))",
        "faithfulness_convention": (
            "PRIMARY audc_perstep/auic_perstep: per-output-step deletion/insertion (AOPCR "
            "protocol, cf. WinTSR Sec 4.4) -- each output step is ranked by its OWN Phi "
            "slice and scored at that step only. LEGACY audc/auic: single collapsed "
            "argsort(mean_over_outputs |Phi|) ranking; retained for regression only, it "
            "cannot reward per-output-step resolution. Both LOWER=better / HIGHER=better."),
        "masking_baseline_note": (
            "All TITOSHAP variants now mask to mu_f (was hard-coded 0 before 2026-09-15), "
            "matching the Occlusion/WinTSR baselines and the deletion metric."),
        "gradient_baseline_note": (
            "IntGrad/GradxInput now attribute to EACH output step (literal per-target "
            "definition); previously they differentiated the mean over outputs and were "
            "broadcast, which made their leakage/per-step numbers artifacts."),
        "note": "Real dataset: no planted ground truth, so recovery metrics are not computed.",
    }
    results = {"metadata": metadata, "summary": summary, "raw": scores}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(out_dir, "results.pkl"), "wb") as fh:
        pickle.dump(results, fh)
    print(f"[{ds}] Saved to {out_dir}/results.json + results.pkl")


if __name__ == "__main__":
    main()
