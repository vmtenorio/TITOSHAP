"""
exp_synth_tito.py — Validate the TEMPORAL faithfulness + ground-truth-recovery metric
module (metrics_tito.py) on the synthetic TITO dataset in data/DATA_SYNTH/.

Background
----------
The retired single-target harness (constant-output evaluation) scored
attributions using only the model's LAST output timestep. data/DATA_SYNTH/ is a genuine
Temporal-Input -> Temporal-Output (TITO) dataset (label_varies_frac=1.0, mean-over-time
test AUC~0.999) with a causal sliding-window ground truth:
    y[n,t] = 1{ mean(X[n, max(0,t-w+1):t+1, important_features]) > 0 },  w=3
so different output timesteps are driven by different (overlapping) input-cell windows —
exactly the structure needed to demonstrate that per-output-step recovery is meaningful.

This script runs every method in metrics_tito.METHOD_NAMES on N_EXPLAIN test samples and
computes:
  - Temporal deletion/insertion faithfulness (AUDC/AUIC, signed-confidence convention;
    see metrics_tito.deletion_insertion_curves_temporal docstring).
  - Ground-truth recovery: AGGREGATED (attr (T_i,F) vs gt_mask_agg (T,F)) and
    PER-OUTPUT-STEP (attr (T_o,T_i,F) vs gt_mask_per_tout (T_o,T_i,F), averaged over T_o).

Masking baseline: mu_f = per-feature mean of X_te_norm (documented choice — using the
test-set mean rather than mu.npy/X_tr_norm mean avoids any train/test normalization-stat
mismatch and matches the fix applied to the MIMIC dataset, see
an earlier single-output design).

Outputs: outputs/synth_tito/results.pkl + results.json (+ metadata). Plotting is done by
the separate script plots/plot_synth_tito.py, which consumes only these saved artifacts.
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import json
import pickle
import warnings
import datetime
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))

import numpy as np
import torch
from tensorflow.keras.models import load_model

import metrics_tito as mt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


DATA_DIR = os.path.join(BASE, "data", "DATA_SYNTH")
OUT_SUFFIX = os.environ.get("OUT_SUFFIX", "")
OUT_DIR = os.path.join(BASE, "outputs/synth_tito" + OUT_SUFFIX)
os.makedirs(OUT_DIR, exist_ok=True)

N_EXPLAIN = int(os.environ.get("N_EXPLAIN", 50))
T, F = 20, 10
STEP_PCT = 0.05

# Deletion operators for the primary faithfulness metric (see metrics_tito.impute_cells).
# "mean" is what every run before 2026-09-24 used; it is also the operator that makes
# Occlusion the metric's own oracle, so we report all three and headline the ones that
# do not coincide with a baseline method's definition.
DELETION_OPS = tuple(os.environ.get("DELETION_OPS", "mean,ffill,road").split(","))
# Sensitivity-n coalition sizes are set as fractions of T*F inside the loop.
# Operator used for the HRX margin (one is enough, see the loop below).
HRX_OP = os.environ.get("HRX_OP", DELETION_OPS[0])
SENS_N_SAMPLES = int(os.environ.get("SENS_N_SAMPLES", 128))
# OFF by default: Sensitivity-n and Completeness both SUM attributions, and every
# _attr_* in metrics_tito returns magnitudes (|Phi|), not signed Phi. See
# metrics_tito._is_magnitude_only. Turning this on without first making the
# attribution functions signed produces NaNs, by design.
RUN_SENSITIVITY_N = os.environ.get("RUN_SENSITIVITY_N", "0") == "1"

METHODS = list(mt.METHOD_NAMES)

# Per-method extra kwargs (kept explicit + small so they are easy to audit/reuse).
METHOD_KWARGS = {
    "App3": dict(lam_grid=(1e-3, 1e-2, 1e-1)),
    "App4": dict(rank=4, lr=5e-3, num_iter=1500),
    "IntGrad": dict(steps=50),
}


def _git_commit_hash():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BASE, capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def main():
    print("[synth_tito] Loading dataset ...")
    X_te = np.load(os.path.join(DATA_DIR, "X_te_norm.npy")).astype(np.float32)
    Y_te = np.load(os.path.join(DATA_DIR, "Y_te_seq.npy")).astype(np.float32)  # (N,T,1)
    gt_mask_agg = np.load(os.path.join(DATA_DIR, "gt_mask_agg.npy")).astype(np.float32)         # (T,F)
    gt_mask_per_tout = np.load(os.path.join(DATA_DIR, "gt_mask_per_tout.npy")).astype(np.float32)  # (T_o,T_i,F)
    model = load_model(os.path.join(DATA_DIR, "model_synth_gru.keras"), compile=False)

    with open(os.path.join(DATA_DIR, "build_meta.json")) as fh:
        build_meta = json.load(fh)

    assert X_te.shape[1:] == (T, F), f"unexpected X_te shape {X_te.shape}"
    assert gt_mask_agg.shape == (T, F)
    assert gt_mask_per_tout.shape == (T, T, F)

    # Masking baseline: per-feature mean of X_te_norm (documented choice, see module docstring).
    mu_f = X_te.mean(axis=(0, 1)).astype(np.float32)  # (F,)
    mu_cell = np.tile(mu_f[np.newaxis, :], (T, 1))    # (T, F)

    rng_select = np.random.RandomState(SEED)
    explain_idx = rng_select.choice(len(X_te), size=min(N_EXPLAIN, len(X_te)), replace=False)
    explain_idx.sort()

    # Per-method RNG (Random baseline) seeded deterministically per sample for reproducibility.
    per_method_scores = {
        m: {
            "audc_perstep": [], "auic_perstep": [],
            # Primary metric under each deletion operator (2026-09-24).
            **{f"audc_{op}": [] for op in DELETION_OPS},
            **{f"auic_{op}": [] for op in DELETION_OPS},
            # HRX g_margin: does a step's own attribution row beat another step's?
            **{f"hrx_margin_{HRX_OP}": []},
            # Output-axis coherence + its prediction-conditioned form (tcc).
            "coherence": [], "tcc": [], "completeness_err": [],
            "sens_n": [],
            "audc": [], "auic": [], "acausal_leakage": [], "smoothness": [],
            "agg_prec_k": [], "agg_ap": [], "agg_spearman": [],
            "pstep_prec_k": [], "pstep_ap": [], "pstep_spearman": [],
        }
        for m in METHODS
    }
    rep_attr_agg = {}  # first sample's aggregated attribution, for optional plotting

    print(f"[synth_tito] Running {len(METHODS)} methods on {len(explain_idx)} samples ...")
    for i, idx in enumerate(explain_idx):
        idx = int(idx)
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  sample {i + 1}/{len(explain_idx)} (test idx={idx}) ...")

        x_np = X_te[idx]                      # (T, F)
        label_vec = Y_te[idx, :, 0]            # (T,)
        rng_sample = np.random.RandomState(SEED * 10_000 + idx)  # deterministic per-sample RNG

        _attrs_this_sample = {}
        for m in METHODS:
            kwargs = METHOD_KWARGS.get(m, {})
            full, agg = mt.method_cell_attr(
                m, x_np, model, T, F, mu_f=mu_f, label_vec=label_vec, rng=rng_sample, **kwargs
            )

            if i == 0:
                rep_attr_agg[m] = agg.tolist()

            # ---- temporal faithfulness ----

            # Same protocol under each deletion operator. The ranking is unchanged; only
            # the perturbation used to score it differs, which is exactly the confound
            # Rong et al. (ICML 2022) and Picard et al. (arXiv:2512.11433) identify.
            audc_ps = auic_ps = float("nan")
            metric_seed = SEED * 10_000 + idx
            for op in DELETION_OPS:
                a_op, i_op = mt.audc_auic_per_output_step_op(
                    x_np, model, T, F, mu_cell, full, step_pct=STEP_PCT, op=op, seed=metric_seed
                )
                per_method_scores[m][f"audc_{op}"].append(a_op)
                per_method_scores[m][f"auic_{op}"].append(i_op)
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
                        seed=metric_seed)
                    per_method_scores[m][f"hrx_margin_{op}"].append(g_shuf - a_op)

            coh = mt.output_step_coherence(full, mt._predict_seq(model, x_np))
            per_method_scores[m]["coherence"].append(coh["coherence"])
            per_method_scores[m]["tcc"].append(coh["tcc"])
            per_method_scores[m]["completeness_err"].append(
                (mt.completeness_error(x_np, model, T, F, mu_cell, full, seed=metric_seed)
                 if RUN_SENSITIVITY_N else float("nan"))
            )
            if RUN_SENSITIVITY_N:
                per_method_scores[m]["sens_n"].append(
                    mt.sensitivity_n(x_np, model, T, F, mu_cell, full,
                                     n_samples=SENS_N_SAMPLES, seed=metric_seed)
                )
            # LEGACY: collapsed ranking (argsort of the output-averaged map). Kept only so
            # the regression against the old numbers is visible; it cannot reward
            # per-output-step resolution (see audc_auic_per_output_step docstring).
            sorted_flat = mt.rank_desc(agg)
            deletion, insertion = mt.deletion_insertion_curves_temporal(
                x_np, model, T, F, mu_cell, sorted_flat, step_pct=STEP_PCT
            )
            audc, auic = mt.audc_auic(deletion, insertion)
            per_method_scores[m]["audc_perstep"].append(audc_ps)
            per_method_scores[m]["auic_perstep"].append(auic_ps)
            per_method_scores[m]["audc"].append(audc)
            per_method_scores[m]["auic"].append(auic)
            per_method_scores[m]["acausal_leakage"].append(mt.acausal_leakage(full))
            per_method_scores[m]["smoothness"].append(mt.smoothness(full))

            # ---- recovery: aggregated ----
            rec_agg = mt.recovery_aggregated(agg, gt_mask_agg)
            per_method_scores[m]["agg_prec_k"].append(rec_agg["prec_k"])
            per_method_scores[m]["agg_ap"].append(rec_agg["ap"])
            per_method_scores[m]["agg_spearman"].append(rec_agg["spearman"])

            # ---- recovery: per-output-step ----
            rec_pstep = mt.recovery_per_output_step(full, gt_mask_per_tout)
            per_method_scores[m]["pstep_prec_k"].append(rec_pstep["prec_k"])
            per_method_scores[m]["pstep_ap"].append(rec_pstep["ap"])
            per_method_scores[m]["pstep_spearman"].append(rec_pstep["spearman"])
            _attrs_this_sample[m] = full

        # Guard: two distinct methods must never return identical tensors (see
        # mt.assert_methods_distinct -- added after a silent GPU gradient failure).
        mt.assert_methods_distinct(_attrs_this_sample)

    print("[synth_tito] Explanations done. Aggregating ...")

    def _agg_sens_n(list_of_dicts):
        """Sensitivity-n is a curve, not a scalar: average each coalition size across
        samples and return {n: mean correlation}. Empty when RUN_SENSITIVITY_N=0."""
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

    summary = {}
    for m in METHODS:
        s = per_method_scores[m]
        summary[m] = {
            "audc_perstep": _mean_std(s["audc_perstep"]),
            "auic_perstep": _mean_std(s["auic_perstep"]),
            **{f"audc_{op}": _mean_std(s[f"audc_{op}"]) for op in DELETION_OPS},
            **{f"auic_{op}": _mean_std(s[f"auic_{op}"]) for op in DELETION_OPS},
            **{f"hrx_margin_{HRX_OP}": _mean_std(s[f"hrx_margin_{HRX_OP}"])},
            "coherence": _mean_std(s["coherence"]),
            "tcc": _mean_std(s["tcc"]),
            "completeness_err": _mean_std(s["completeness_err"]),
            "sensitivity_n": _agg_sens_n(s["sens_n"]),
            "audc": _mean_std(s["audc"]),
            "auic": _mean_std(s["auic"]),
            "acausal_leakage": _mean_std(s["acausal_leakage"]),
            "smoothness": _mean_std(s["smoothness"]),
            "recovery_aggregated": {
                "prec_k": _mean_std(s["agg_prec_k"]),
                "ap": _mean_std(s["agg_ap"]),
                "spearman": _mean_std(s["agg_spearman"]),
            },
            "recovery_per_output_step": {
                "prec_k": _mean_std(s["pstep_prec_k"]),
                "ap": _mean_std(s["pstep_ap"]),
                "spearman": _mean_std(s["pstep_spearman"]),
            },
        }

    # ---- print human-readable table ----
    print("\n" + "=" * 100)
    hdr = f"{'Method':<12}" + "".join(f"{'AUDC/'+op:>11}" for op in DELETION_OPS)
    hdr += f"{'HRXmarg':>9}{'tcc':>8}{'coh':>7}{'Leak':>7}{'PStepP@K':>10}{'PStepAP':>9}"
    print(hdr)
    print("-" * 100)
    # AUDC lower = better; HRXmarg and tcc higher = better.
    for m in METHODS:
        r = summary[m]
        row = f"{m:<12}" + "".join(f"{r['audc_'+op]['mean']:>11.4f}" for op in DELETION_OPS)
        row += (f"{r['hrx_margin_'+HRX_OP]['mean']:>9.4f}"
                f"{r['tcc']['mean']:>8.3f}"
                f"{r['coherence']['mean']:>7.3f}"
                f"{r['acausal_leakage']['mean']:>7.3f}"
                f"{r['recovery_per_output_step']['prec_k']['mean']:>10.3f}"
                f"{r['recovery_per_output_step']['ap']['mean']:>9.3f}")
        print(row)
    print("=" * 100)

    # ---- validation checks ----
    checks = {}
    checks["app1_cell_beats_random_recovery_pstep_prec_k"] = (
        summary["App1_cell"]["recovery_per_output_step"]["prec_k"]["mean"]
        > summary["Random"]["recovery_per_output_step"]["prec_k"]["mean"]
    )
    checks["app1_cell_beats_random_recovery_pstep_spearman_positive"] = (
        summary["App1_cell"]["recovery_per_output_step"]["spearman"]["mean"] > 0
    )
    checks["app1_cell_beats_random_recovery_pstep_spearman_gt_random"] = (
        summary["App1_cell"]["recovery_per_output_step"]["spearman"]["mean"]
        > summary["Random"]["recovery_per_output_step"]["spearman"]["mean"]
    )
    checks["random_near_chance_pstep_spearman"] = (
        abs(summary["Random"]["recovery_per_output_step"]["spearman"]["mean"]) < 0.15
    )
    checks["app1_cell_beats_random_audc"] = (
        summary["App1_cell"]["audc"]["mean"] < summary["Random"]["audc"]["mean"]
    )
    checks["app1_cell_beats_random_auic"] = (
        summary["App1_cell"]["auic"]["mean"] > summary["Random"]["auic"]["mean"]
    )
    all_passed = all(checks.values())

    print("\n[synth_tito] VALIDATION CHECKS:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"[synth_tito] ALL CHECKS PASSED: {all_passed}")
    if not all_passed:
        print("[synth_tito] WARNING: validation failed — inspect the harness before trusting results.")

    # ---- persist ----
    timestamp = datetime.datetime.now().isoformat()
    metadata = {
        "experiment_id": "synth_tito",
        "timestamp": timestamp,
        "seed": SEED,
        "dataset": "DATA_SYNTH",
        "dataset_build_meta": build_meta,
        "commit_hash": _git_commit_hash(),
        "N_explain": len(explain_idx),
        "T": T,
        "F": F,
        "step_pct": STEP_PCT, "deletion_ops": list(DELETION_OPS),
        "sens_n_samples": SENS_N_SAMPLES if RUN_SENSITIVITY_N else None,
        "masking_baseline": "per-feature mean of X_te_norm (mu_f = X_te.mean(axis=(0,1)))",
        "methods": METHODS,
        "method_kwargs": METHOD_KWARGS,
        "faithfulness_convention": (
            "AUDC = trapz(deletion)/n_steps (LOWER=better); "
            "AUIC = trapz(insertion)/n_steps (HIGHER=better); "
            "deletion/insertion use signed-confidence d[t]=sign(p0[t]-0.5) averaged over "
            "ALL output timesteps t (see metrics_tito.deletion_insertion_curves_temporal)."
        ),
        "recovery_convention": (
            "recovery_aggregated compares agg attribution (T_i,F) to gt_mask_agg (T,F). "
            "recovery_per_output_step compares full attribution (T_o,T_i,F) to "
            "gt_mask_per_tout (T_o,T_i,F) row-by-row and averages over T_o -- this is the "
            "metric that demonstrates time-resolved recovery."
        ),
        "method_quirks": {
            "App1": "Feature-column masking; attribution is redundant across time within "
                    "a feature by construction (expected, not a bug).",
            "App2": "Progressive/causal: entry t only covers input steps [0..t]; embedded "
                    "into full[t, :t+1, :], later input rows for that output step are left "
                    "at 0 (undefined under this method's coalition structure).",
            "App3": "SMO (corrected 2026-12-17): first-difference smoothness over output steps, "
                    "weights w_t=1 iff the MODEL's thresholded predictions at steps t,t+1 agree "
                    "(all steps, not only the first switch); min-norm eigen Sylvester solve. "
                    "Ground-truth labels (label_vec) are no longer used by the explainer.",
            "IntGrad_GradxInput": "Underlying implementations target the MEAN over all "
                    "output timesteps (see baselines_gradient.py docstrings); they return "
                    "one (T,F) map that we broadcast across T_o for API uniformity, so "
                    "their per-output-step recovery numbers are not expected to be "
                    "time-resolved.",
        },
        "validation_checks": checks,
        "validation_all_passed": all_passed,
    }

    results = {
        "metadata": metadata,
        "summary": summary,
        "raw": {
            # "sens_n" holds one {n: corr} dict per sample; everything else is scalars.
            m: {k: (v if k == "sens_n" else [float(x) for x in v])
                for k, v in per_method_scores[m].items()}
            for m in METHODS
        },
        "sample_indices": [int(i) for i in explain_idx],
        "rep_attr_agg_sample0": rep_attr_agg,
        "gt_mask_agg": gt_mask_agg.tolist(),
    }

    pkl_path = os.path.join(OUT_DIR, "results.pkl")
    json_path = os.path.join(OUT_DIR, "results.json")
    with open(pkl_path, "wb") as fh:
        pickle.dump(results, fh)
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n[synth_tito] Saved -> {pkl_path}")
    print(f"[synth_tito] Saved -> {json_path}")
    return results


if __name__ == "__main__":
    main()
