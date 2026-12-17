"""
metrics_tito.py — reusable TEMPORAL faithfulness + ground-truth-recovery metrics for TITOSHAP.

This module fixes the core flaw of the retired single-target metric (see
an earlier single-output design): the old deletion/insertion curves scored the
model's prediction at the LAST output timestep only (`_last_step_pred`). For a genuine
Temporal-Input -> Temporal-Output (TITO) model the prediction is a sequence p[0..T_o-1],
and an attribution method must be scored against ALL output timesteps, not just the last.
Every metric in this module aggregates (or reports per-step) over the full output sequence.

Two families of metrics are provided:

1. Temporal deletion/insertion faithfulness (`deletion_insertion_curves_temporal`,
   `audc_auic`): cells are ranked by aggregated |attribution| and progressively masked
   in / revealed from a per-feature-mean baseline. Because the model outputs T_o
   probabilities per sample, we cannot naively average p_k[t] across output steps (a
   class-0 sample's correct prediction goes toward 0, a class-1 sample's goes toward 1,
   which would cancel out in a raw average). We instead align by SIGNED CONFIDENCE
   relative to the original per-step prediction: d[t] = sign(p0[t] - 0.5). See the
   docstring on `deletion_insertion_curves_temporal` for the exact convention.

2. Ground-truth recovery (`precision_at_k`, `average_precision`, `spearman_rho`, and the
   `recovery_*` wrappers): compares an attribution map against a known planted binary
   mask, either aggregated over time (`recovery_aggregated`) or PER OUTPUT STEP
   (`recovery_per_output_step`) — the per-step variant is what demonstrates that
   attribution correctly time-resolves which input cells drove which output step.

All attribution dispatch happens through `method_cell_attr`, which wraps every TITOSHAP
approach (App1, App1_cell_by_cell, App2, App3/Sylvester, App4) plus baselines
(cell-level KernelSHAP, Integrated Gradients, Gradient x Input, Random) behind one
signature, always returning both the full (T_o, T_i, F) tensor (when available) and the
(T_i, F) aggregate used for ranking/deletion/insertion/recovery.
"""
from __future__ import annotations

import contextlib
import io
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

import TITOSHAP
from baselines_gradient import (integrated_gradients, gradient_x_input,
                                integrated_gradients_per_output,
                                gradient_x_input_per_output)

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)

METHOD_NAMES = [
    "App1", "App1_cell", "App2", "App2_cell", "App3", "App4",
    "Occlusion", "Occlusion_last", "Occlusion_mean",
    "IntGrad", "GradxInput", "Random",
    "WinTSR",
]
# Naming: App1_cell IS our multi-output KernelSHAP (Shapley-consistent: for its leave-one-out
# coalition design the Shapley-kernel weights are uniform, so the unweighted solve = the
# Shapley-weighted solution). "Occlusion" = marginal single-cell perturbation (full output
# sequence). "Occlusion_last"/"Occlusion_mean" = scalar-reduced occlusion, emulating how
# scalar-output methods (TimeSHAP/WindowSHAP) must collapse the temporal output.


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32)


def _predict_seq(model, x_np: np.ndarray) -> np.ndarray:
    """x_np: (T, F) -> model prediction sequence p (T_o,)."""
    out = model.predict(x_np[np.newaxis], verbose=0)
    return np.asarray(out).reshape(-1).astype(np.float64)


def rank_desc(values: np.ndarray) -> np.ndarray:
    """Indices of `values` (flattened) sorted descending, with DETERMINISTIC tie-breaking.

    ADDED 2026-10-01. Every ranking used `np.argsort(v)[::-1]`. That sort is unstable, so
    exactly tied cells (common: Occlusion values are differences of float32 predictions)
    were ordered arbitrarily. Ties are now broken by ascending flat index (t-major: earlier
    input step first), the same rule for every method. No rounding is applied. A first
    version quantised to 1e-6*max|v| and erased WinTSR's genuine sub-1e-6 ranking
    information (synthetic AUDC +0.004 -> -0.069).
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    return np.lexsort((np.arange(v.size), -v))


def _batch_predict_seqs(model, variants: np.ndarray) -> np.ndarray:
    """variants: (n, T, F) -> (n, T_o) predictions in ONE forward pass.

    Numerically identical to looping `_predict_seq` (inference is deterministic: no
    dropout/batchnorm state), but ~T*F times faster for the cell-level methods that
    would otherwise issue T*F sequential model.predict calls. Reused across datasets."""
    out = np.asarray(model.predict(variants.astype(np.float32), verbose=0))
    n = variants.shape[0]
    return out.reshape(n, -1).astype(np.float64)


@contextlib.contextmanager
def _silence_stdout():
    """Suppress noisy print() calls inside TITOSHAP.py (App3/App4/get_YX use bare
    prints, not a logger). Does not modify TITOSHAP.py; purely a call-site wrapper."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


# ---------------------------------------------------------------------------
# Phi (T_o, T*F+1) -> cell attribution helpers
# ---------------------------------------------------------------------------

def phi_to_full_and_agg(phi, T: int, F: int, order: str = "ft") -> Tuple[np.ndarray, np.ndarray]:
    """phi: (T_o, T*F+1) array/tensor -> (full (T_o,T_i,F) abs, agg (T_i,F) mean-abs-over-T_o).

    `order` specifies how the first T*F columns of phi are laid out, which DIFFERS by
    method (verified empirically on the synthetic dataset where features {0,1} are the
    only relevant ones):
      * "ft" (feature-major): column index j -> (f = j // T, t = j % T). This is how
        App1 / App3 / App4 build their coalition matrix, via
        `Z.permute((1,0,2)).reshape(T*F, F)` in TITOSHAP.get_YX. Reshape as (T_o, F, T)
        then transpose to (T_o, T_i, F).
      * "tf" (t-major): column index j -> (t = j // F, f = j % F). This is App1_cell's
        layout (its loop is `for t: for f:`). Reshape directly as (T_o, T_i, F).
    Using the wrong order scrambles each feature's attribution across all features,
    collapsing recovery to base rate — the bug that made App1/App3/App4 look random.
    """
    phi_np = phi.detach().numpy() if hasattr(phi, "detach") else np.asarray(phi)
    T_o = phi_np.shape[0]
    cells = np.abs(phi_np[:, : T * F])
    if order == "ft":
        full = cells.reshape(T_o, F, T).transpose(0, 2, 1)  # (T_o, T_i, F)
    elif order == "tf":
        full = cells.reshape(T_o, T, F)
    else:
        raise ValueError(f"order must be 'ft' or 'tf', got {order!r}")
    agg = full.mean(axis=0)
    return full, agg


def _broadcast_feat_to_full(feat_imp: np.ndarray, T_o: int, T: int) -> np.ndarray:
    """feat_imp: (F,) -> full (T_o, T_i, F) by broadcasting over both time axes."""
    F = feat_imp.shape[0]
    cell = np.tile(feat_imp[np.newaxis, :], (T, 1))  # (T_i, F)
    return np.tile(cell[np.newaxis, :, :], (T_o, 1, 1))  # (T_o, T_i, F)


def _broadcast_cell_to_full(cell_attr: np.ndarray, T_o: int) -> np.ndarray:
    """cell_attr: (T_i, F) -> full (T_o, T_i, F) by repeating across output steps."""
    return np.tile(cell_attr[np.newaxis, :, :], (T_o, 1, 1))


# ---------------------------------------------------------------------------
# Method-specific attribution: each returns (full (T_o,T_i,F), agg (T_i,F))
# ---------------------------------------------------------------------------

def _attr_app1(x_np, model, T, F, mu_f=None, **kw) -> Tuple[np.ndarray, np.ndarray]:
    """App1: feature-column masking (F+1 forward passes). Attribution is redundant
    across time within a feature by construction — expected behaviour, not a bug."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    X_t = _to_tensor(x_np)
    phi = TITOSHAP.TITOSHAP_App1(X_t, model, T, F, mask_value=mu_f)
    return phi_to_full_and_agg(phi, T, F, order="ft")


def _attr_app1_cell(x_np, model, T, F, mu_f=None, **kw) -> Tuple[np.ndarray, np.ndarray]:
    """TITO-SHAP-KSc: cell-level leave-one-out coalitions plus the full coalition.

    That system is square, so its unique solution is closed form: phi_j = y_full - y_{-j},
    i.e. exactly Occlusion. We evaluate the closed form, not pinv. The pinv solve
    (TITOSHAP.TITOSHAP_App1_cell_by_cell) agrees to ~1e-13 (test_solvers.py), but that
    round-off breaks Occlusion's exact float32 ties in random directions and made the
    deletion metric score two identical methods differently (2026-10-01)."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    p0, preds = _occlusion_preds(x_np, model, T, F, mu_f)   # p0 (T_o,), preds (T,F,T_o)
    full = np.abs(p0[np.newaxis, np.newaxis, :] - preds).transpose(2, 0, 1)  # (T_o,T_i,F)
    return full, full.mean(axis=0)


def _attr_app2_cell(x_np, model, T, F, mu_f=None, **kw) -> Tuple[np.ndarray, np.ndarray]:
    """TITO-SHAP-CAUc: KSc restricted, for each output step t_o, to the causal cells
    t' <= t_o. Same closed form as KSc on the causal cells (phi_j = y_full[t_o] - y_{-j}[t_o]),
    exact zeros on future cells. Reuses KSc's/Occlusion's T*F forward passes."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    p0, preds = _occlusion_preds(x_np, model, T, F, mu_f)   # preds (T_i, F, T_o)
    full = np.abs(p0[np.newaxis, np.newaxis, :] - preds).transpose(2, 0, 1)  # (T_o,T_i,F)
    T_o = full.shape[0]
    causal = np.arange(T)[np.newaxis, :] <= np.arange(T_o)[:, np.newaxis]   # (T_o, T_i)
    full = np.where(causal[:, :, np.newaxis], full, 0.0)
    return full, full.mean(axis=0)


def _attr_app2(x_np, model, T, F, mu_f=None, **kw) -> Tuple[np.ndarray, np.ndarray]:
    """App2: progressive attribution. Returns a list of length T; entry t (0-indexed)
    is a vector of length (t+1)*F+1 — attribution of input steps [0..t] on output step t
    (causal: output step t only "sees" input up to t by construction of the coalition).
    We embed entry t into full[t, :t+1, :] (rows t+1..T-1 stay zero: not covered/undefined
    for that output step under this method), and use the SAME embedding for the aggregate
    (mean over T_o, zeros included) so agg reflects that later inputs are only ever
    explained by later outputs.
    """
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    X_t = _to_tensor(x_np)
    with _silence_stdout():
        phi_list = TITOSHAP.TITOSHAP_App2(X_t, model, T, F, mask_value=mu_f)
    T_o = len(phi_list)
    full = np.zeros((T_o, T, F), dtype=np.float64)
    for t_idx, phi_ts in enumerate(phi_list):
        ts = t_idx + 1  # number of input steps covered = t_idx+1
        phi_np = phi_ts.detach().numpy() if hasattr(phi_ts, "detach") else np.asarray(phi_ts)
        # App2's coalition (TITOSHAP_App2) is feature-major: Z[f*ts:f*ts+ts, f]=0, so the
        # length-(ts*F) vector is laid out (f outer, t inner) -> index f*ts + t. Reshape
        # as (F, ts) then transpose to (ts, F) to match the (T_i, F) convention.
        inner = np.abs(phi_np[: ts * F]).reshape(F, ts).T  # (ts, F)
        full[t_idx, :ts, :] = inner
    agg = full.mean(axis=0)  # (T_i, F)
    return full, agg


def _attr_app3(x_np, model, T, F, label_vec=None, lam_grid=(1e-3, 1e-2, 1e-1), lam=None,
               mu_f=None, **kw):
    """App3 / TITO-SHAP-SMO: Sylvester-regularised attribution with a first-difference
    smoothness penalty over output steps (corrected 2026-12-17, see TITOSHAP.smo_chain_laplacian).

    Omega(Phi) = lam * ||diag(w) D Phi||_F^2, w_t = 1 iff output steps t, t+1 have the same
    class, for ALL t. DECISION: the class sequence is the MODEL's own thresholded prediction
    (p > 0.5 per output step), NOT the ground-truth `label_vec` that the experiment runners
    pass in (before the fix the runners' ground-truth labels were used, so the explainer
    peeked at labels). `label_vec` is accepted for API compatibility and ignored. If `lam` is
    given, skip the per-sample lambda search and use it directly."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    X_t = _to_tensor(x_np)
    cls = (_predict_seq(model, np.asarray(x_np, dtype=np.float32))[:T] > 0.5).astype(int)
    with _silence_stdout():
        Y, X_mat = TITOSHAP.get_YX(X_t, model, T, F, mask_value=mu_f)
        if lam is None:
            best_lam, A = TITOSHAP.optimize_lambda_by_sylvester(Y, X_mat, cls, T, F, list(lam_grid))
        else:
            A, _, _ = TITOSHAP.sylvester_funct(Y, X_mat, cls, T, F, lam)
    return phi_to_full_and_agg(A, T, F, order="ft")


def _attr_app4(x_np, model, T, F, rank=4, lr=5e-3, num_iter=1500, mu_f=None, **kw):
    """App4: rank-R Kronecker low-rank attribution."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    X_t = _to_tensor(x_np)
    with _silence_stdout():
        _, _, phi = TITOSHAP.TITOSHAP_App4(X_t, model, T, F, rank=rank, lr=lr,
                                           num_iter=num_iter, mask_value=mu_f)
    return phi_to_full_and_agg(phi, T, F, order="ft")


def _occlusion_preds(x_np, model, T, F, mu_f):
    """Shared single-cell occlusion: mask each (t,f) cell to mu_f[f] and predict, in ONE
    batched forward pass. Returns p0 (T_o,) and preds (T, F, T_o) [t-major cell layout]."""
    x_np = np.asarray(x_np, dtype=np.float32)
    p0 = _predict_seq(model, x_np)  # (T_o,)
    T_o = p0.shape[0]
    TF = T * F
    variants = np.repeat(x_np[np.newaxis], TF, axis=0)  # (TF, T, F), t-major
    j = 0
    for t in range(T):
        for f in range(F):
            variants[j, t, f] = mu_f[f]
            j += 1
    preds = _batch_predict_seqs(model, variants)          # (TF, T_o)
    return p0, preds.reshape(T, F, T_o)                   # (T,F,T_o)


def _attr_kernelshap_cell(x_np, model, T, F, mu_f=None, **kw):
    """Cell-level occlusion attribution using the FULL output sequence: for each cell (t,f)
    the abs prediction change is recorded at EVERY output timestep. This is a strong
    (near-oracle) perturbation baseline that, like our method, resolves attribution per
    output step. (Ported/generalized from an earlier single-output design)"""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    p0, preds = _occlusion_preds(x_np, model, T, F, mu_f)   # p0 (T_o,), preds (T,F,T_o)
    full = np.abs(p0[np.newaxis, np.newaxis, :] - preds)    # (T,F,T_o)
    full = full.transpose(2, 0, 1)                          # (T_o, T_i, F)
    return full, full.mean(axis=0)


def _attr_kernelshap_last(x_np, model, T, F, mu_f=None, **kw):
    """SCALAR-REDUCED occlusion targeting only the LAST output step (as scalar-output
    methods like TimeSHAP/KernelSHAP must be applied to a temporal-output model). Produces
    ONE (T_i,F) map broadcast across all output steps -> cannot time-resolve attribution,
    which is exactly the limitation our per-output-step methods overcome."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    p0, preds = _occlusion_preds(x_np, model, T, F, mu_f)   # preds (T,F,T_o)
    attr = np.abs(p0[-1] - preds[:, :, -1])                 # (T_i, F), last output step
    return _broadcast_cell_to_full(attr, p0.shape[0]), attr


def _attr_kernelshap_mean(x_np, model, T, F, mu_f=None, **kw):
    """SCALAR-REDUCED occlusion targeting the MEAN over output steps (another way scalar
    methods are applied to temporal output). ONE (T_i,F) map broadcast across output steps."""
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    p0, preds = _occlusion_preds(x_np, model, T, F, mu_f)
    attr = np.abs(p0.mean() - preds.mean(axis=2))           # (T_i, F), mean output
    return _broadcast_cell_to_full(attr, p0.shape[0]), attr


def _attr_intgrad(x_np, model, T, F, mu_f=None, steps=50, **kw):
    """Integrated Gradients, attributed to EACH output timestep separately.

    CHANGED 2026-09-15. The previous version differentiated tf.reduce_mean(out), i.e. it
    collapsed the T_o outputs to their mean BEFORE attributing, and broadcast the single
    (T,F) map across output steps. That collapse was an adaptation of ours, not something
    in Sundararajan et al. 2017 -- IG is defined for a scalar target and is applied per
    output component (per class) in the original paper. Targeting p[t_o] for each t_o is
    the literal definition, so that is what we now benchmark. It makes IG a STRONGER
    baseline on faithfulness and gives it real (not broadcast-artifact) leakage and
    per-output-step recovery numbers. Cost rises to T_o*steps backward passes -- unlike a
    masked forward pass, a backward pass does not yield the whole output vector at once."""
    if mu_f is None:
        baseline = None
    else:
        baseline = np.tile(mu_f[np.newaxis, :], (T, 1)).astype(np.float32)
    full = integrated_gradients_per_output(x_np.astype(np.float32), model,
                                           steps=steps, baseline=baseline)
    return full, full.mean(axis=0)


def _attr_gradxinput(x_np, model, T, F, **kw):
    """Gradient x Input, attributed to EACH output timestep separately (see _attr_intgrad
    for why the previous mean-collapsed version was replaced). Cost: T_o backward passes."""
    full = gradient_x_input_per_output(x_np.astype(np.float32), model)
    return full, full.mean(axis=0)


def _attr_wintsr(x_np, model, T, F, mu_f=None, **kw):
    """WinTSR (Islam & Fox 2024, arXiv:2412.04532, "Windowed Temporal Saliency Rescaling"),
    built on TSR (Ismail et al. 2020, NeurIPS: "Benchmarking Deep Learning Interpretability
    in Time Series Predictions"). Reconstructed from the arXiv HTML (Algorithm 1, Sec 3.2)
    and the official implementation (github.com/khairulislam/Timeseries-Explained,
    attrs/winTSR.py + utils/explainer.py::compute_attr). Two-stage occlusion scheme:

      (1) TIME-Relevance Score: for each input timestep l, mask the WHOLE timestep (all F
          features set to the baseline) and record
              Delta_time[l] = |f(X) - f(X \\ x_{:,l})|
          i.e. the abs. change in the model's prediction from masking that timestep. Then
          min-max normalize Delta_time over l ("to stabilize the temporal scaling", per the
          paper) -- this is part of Algorithm 1 itself, not the optional speed trick below.
      (2) FEATURE-Relevance Score: for each cell (l, j), mask only that single feature and
          record Delta_feature[l, j] = |f(X) - f(X \\ x_{j,l})| (identical perturbation to
          our Occlusion baseline; reuses `_occlusion_preds`).
      (3) Rescale: phi[l, j] = Delta_feature[l, j] * Delta_time_norm[l] (broadcast over j).

    Cost: T + T*F masked forward passes, batched via `_batch_predict_seqs` -> matches the
    paper's stated O(L + L*J) time complexity (Sec 5.3).

    PER-OUTPUT-STEP FIDELITY (read this before citing WinTSR's numbers per output step):
    WinTSR is perturbation-based (not gradient-based), so a single masked forward pass gives
    the FULL T_o-length prediction-change vector "for free" -- exactly like our Occlusion
    baseline. The paper's own multi-horizon regression benchmark (Electricity/Traffic,
    tau_max=24) keeps one relevance score PER FORECAST-HORIZON STEP (their tau axis; see
    utils/tools.py::reshape_over_output_horizon in the reference repo, which reshapes
    attributions to include an explicit tau/n_output dimension) -- structurally identical to
    our T_o axis (both index multiple predictions produced by ONE forward pass over ONE
    input window). We therefore implement WinTSR as a genuine (T_o, T_i, F) method here --
    NOT collapsed/broadcast to a single map -- unlike our IntGrad/GradxInput baselines, whose
    underlying gradient-attribution implementation only targets the MEAN output and must be
    broadcast. This is the most faithful adaptation the method supports; we did not have to
    weaken or strengthen it to reach this conclusion, it falls directly out of computing the
    |p0 - p_masked| difference elementwise over the T_o vector rather than reducing it first.

    DEVIATIONS from the reference implementation, applied for fairness with the rest of this
    harness (documented, not tuned to help or hurt WinTSR):
      * Masking baseline: the paper/code perturb with i.i.d. N(0,1) samples ("feature_
        generator", see get_baseline(mode='random') in the reference repo). We use mu_f
        (per-feature mean of the input), matching every other cell-level method in this file
        (App2_cell, Occlusion*), so the comparison isn't confounded by baseline choice.
      * We omit the reference code's runtime-only optimization that skips feature-relevance
        computation at timesteps whose normalized time-relevance falls below a quantile
        threshold (their default threshold=0.5). That gating is a speed trick absent from
        the paper's Algorithm 1 formula itself (confirmed against the arXiv pseudocode); we
        already batch every masked pass into 2 model.predict calls, so there is no speed to
        gain, and skipping would zero out cells the core formula does not zero out.
    """
    if mu_f is None:
        mu_f = np.asarray(x_np, dtype=np.float32).mean(axis=0)
    x_np = np.asarray(x_np, dtype=np.float32)

    # ---- Stage 2 first (reuses the shared helper, and gives us p0 for free) ----
    p0, preds_cell = _occlusion_preds(x_np, model, T, F, mu_f)   # p0 (T_o,), preds_cell (T,F,T_o)
    delta_feature = np.abs(p0[np.newaxis, np.newaxis, :] - preds_cell)  # (T, F, T_o)
    delta_feature = delta_feature.transpose(2, 0, 1)                    # (T_o, T, F)

    # ---- Stage 1: Time-Relevance Score (mask whole timestep l -> mu_f, all features) ----
    variants_t = np.repeat(x_np[np.newaxis], T, axis=0)   # (T, T, F)
    for l in range(T):
        variants_t[l, l, :] = mu_f
    preds_t = _batch_predict_seqs(model, variants_t)       # (T, T_o)
    delta_time = np.abs(p0[np.newaxis, :] - preds_t).T     # (T_o, T)  [t_o, l]
    dmin = delta_time.min(axis=1, keepdims=True)
    dmax = delta_time.max(axis=1, keepdims=True)
    delta_time_norm = (delta_time - dmin) / (dmax - dmin + 1e-12)   # (T_o, T), min-max over l

    # ---- Stage 3: Rescale ----
    full = delta_feature * delta_time_norm[:, :, np.newaxis]   # (T_o, T, F)
    return full, full.mean(axis=0)


def _attr_random(x_np, model, T, F, rng=None, **kw):
    if rng is None:
        rng = np.random.RandomState(0)
    agg = rng.uniform(0, 1, size=(T, F)).astype(np.float64)
    T_o = _predict_seq(model, x_np).shape[0]
    full = _broadcast_cell_to_full(agg, T_o)
    return full, agg


_DISPATCH: Dict[str, Callable] = {
    "App1": _attr_app1,
    "App1_cell": _attr_app1_cell,
    "App2": _attr_app2,
    "App2_cell": _attr_app2_cell,
    "App3": _attr_app3,
    "App4": _attr_app4,
    "Occlusion": _attr_kernelshap_cell,
    "Occlusion_last": _attr_kernelshap_last,
    "Occlusion_mean": _attr_kernelshap_mean,
    "IntGrad": _attr_intgrad,
    "GradxInput": _attr_gradxinput,
    "Random": _attr_random,
    "WinTSR": _attr_wintsr,
}


# Pairs that are mathematically identical since the full-coalition fix (2026-10-01):
# KSc/CAUc with the leave-one-out + full coalition design ARE Occlusion (square system,
# phi_j = y_full - y_{-j}). A bitwise tie between them is expected, not a failure.
_EXPECTED_EQUAL = {frozenset(p) for p in [("App1_cell", "Occlusion"),
                                          ("App2_cell", "Occlusion"),
                                          ("App1_cell", "App2_cell")]}


def assert_methods_distinct(attrs: Dict[str, np.ndarray], atol: float = 0.0) -> None:
    """Fail loudly if two different methods produced identical attribution tensors.

    ADDED 2026-09-15 after a silent GPU failure: the per-output-step IntGrad and
    GradxInput baselines returned BIT-IDENTICAL attributions across all 50 synthetic
    instances (audc_perstep max|diff| = 0.0) while being visibly different on CPU. The
    run completed, wrote results.json, and printed a plausible table -- nothing flagged
    it. Two distinct methods agreeing to the last bit is a bug, never a result, so the
    experiment should now stop rather than publish it.
    """
    names = list(attrs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = attrs[names[i]], attrs[names[j]]
            if frozenset((names[i], names[j])) in _EXPECTED_EQUAL:
                continue
            if a.shape != b.shape:
                continue
            if np.array_equal(a, b) or (atol > 0 and np.allclose(a, b, atol=atol, rtol=0)):
                raise RuntimeError(
                    f"Methods '{names[i]}' and '{names[j]}' returned identical attribution "
                    f"tensors (shape {a.shape}). Two distinct methods cannot agree bitwise; "
                    f"this indicates a silent computation failure, not a result. Aborting "
                    f"rather than writing results."
                )


def method_cell_attr(
    name: str,
    x_np: np.ndarray,
    model,
    T: int,
    F: int,
    mu_f: Optional[np.ndarray] = None,
    label_vec: Optional[np.ndarray] = None,
    rng: Optional[np.random.RandomState] = None,
    **method_kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dispatch to the requested attribution method.

    Parameters
    ----------
    name        : one of METHOD_NAMES.
    x_np        : (T, F) float32/float64 input sample.
    model       : Keras model, called as model.predict(x=(1,T,F)) internally.
    T, F        : input timesteps / features.
    mu_f        : (F,) masking baseline for KernelSHAP/IntGrad (per-feature mean).
    label_vec   : (T,) per-step label array, used by App3.
    rng         : np.random.RandomState for the Random baseline.
    method_kwargs: forwarded to the underlying method (e.g. rank/lr/num_iter for App4,
                   lam/lam_grid for App3, steps for IntGrad).

    Returns
    -------
    full : (T_o, T_i, F) abs attribution (per-output-step, when the method supports it;
           broadcast/embedded otherwise — see each _attr_* docstring for the exact
           semantics of "full" for that method).
    agg  : (T_i, F) mean(|attr|) over T_o — the array used for ranking cells in
           deletion/insertion and for aggregated recovery metrics.
    """
    if name not in _DISPATCH:
        raise ValueError(f"Unknown method '{name}'. Valid: {METHOD_NAMES}")
    fn = _DISPATCH[name]
    return fn(x_np, model, T, F, mu_f=mu_f, label_vec=label_vec, rng=rng, **method_kwargs)


# ---------------------------------------------------------------------------
# Temporal deletion / insertion faithfulness
# ---------------------------------------------------------------------------

def deletion_insertion_curves_temporal(
    x_np: np.ndarray,
    model,
    T: int,
    F: int,
    mu_cell: np.ndarray,
    sorted_flat_idx: np.ndarray,
    step_pct: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Temporal (all-output-step) deletion/insertion curves.

    Convention (documented here and echoed in experiment metadata):
      Let p0[t] = model's full-input predicted probability at output step t.
      Let d[t]  = sign(p0[t] - 0.5)  (+1 if the model originally leans class-1 at
                  step t, -1 if it leans class-0). This makes "moving toward the
                  model's original decision" comparable and summable across output
                  steps regardless of each step's class.
      Deletion curve value at step k:
          deletion[k] = mean_t( d[t] * (p_k[t] - 0.5) )
      where p_k is the model's prediction sequence after masking the top-k ranked
      cells (by |attribution|) to the per-feature-mean baseline `mu_cell`.
      A FAITHFUL method should make deletion[k] DROP fast as k grows (removing truly
      important cells destroys the model's original confident decision at every step
      it actually influenced).

      Insertion curve is the mirror: start from the all-baseline input and reveal the
      top-k cells (restore their true values); a faithful method should make
      insertion[k] RISE fast.

      AUDC = trapz(deletion)/n_steps  (LOWER = better).
      AUIC = trapz(insertion)/n_steps (HIGHER = better).

    Parameters
    ----------
    x_np            : (T, F) original input sample.
    mu_cell         : (T, F) masking baseline (broadcast per-feature mean).
    sorted_flat_idx : argsort of flattened (T, F) attribution, descending, length T*F.
    step_pct        : fraction of T*F cells removed/added per step.

    Returns
    -------
    deletion, insertion : each shape (n_steps+1,), values pre-centered by the sign
    alignment above (so the interesting comparison point is "far below/above the curve's
    starting value" rather than absolute probability).
    """
    TF = T * F
    step = max(1, int(round(step_pct * TF)))
    n_steps = TF // step

    x_np = np.asarray(x_np, dtype=np.float32)
    p0 = _predict_seq(model, x_np)  # (T_o,)
    d = np.sign(p0 - 0.5)
    d[d == 0] = 1.0  # tie-break: treat exactly-0.5 as leaning positive

    # Precompute all cumulative deletion/insertion states (deterministic given the
    # ranking) so the whole curve is scored in 2 batched forward passes instead of
    # 2*(n_steps+1) sequential ones.
    del_states = np.empty((n_steps + 1, T, F), dtype=np.float32)
    ins_states = np.empty((n_steps + 1, T, F), dtype=np.float32)
    x_del = x_np.copy()
    x_ins = mu_cell.astype(np.float32).copy()
    del_states[0] = x_del
    ins_states[0] = x_ins
    for k in range(1, n_steps + 1):
        start = (k - 1) * step
        end = min(k * step, TF)
        rows, cols = np.unravel_index(sorted_flat_idx[start:end], (T, F))
        x_del = x_del.copy(); x_del[rows, cols] = mu_cell[rows, cols]
        x_ins = x_ins.copy(); x_ins[rows, cols] = x_np[rows, cols]
        del_states[k] = x_del
        ins_states[k] = x_ins

    del_p = _batch_predict_seqs(model, del_states)  # (n_steps+1, T_o)
    ins_p = _batch_predict_seqs(model, ins_states)
    deletion = np.mean(d[np.newaxis, :] * (del_p - 0.5), axis=1)   # (n_steps+1,)
    insertion = np.mean(d[np.newaxis, :] * (ins_p - 0.5), axis=1)
    return deletion, insertion


def audc_auic_per_output_step(
    x_np: np.ndarray,
    model,
    T: int,
    F: int,
    mu_cell: np.ndarray,
    full_attr: np.ndarray,
    step_pct: float = 0.05,
) -> Tuple[float, float]:
    """PER-OUTPUT-STEP deletion/insertion faithfulness. THIS IS THE PRIMARY METRIC.

    WHY THIS EXISTS (added 2026-09-15). `deletion_insertion_curves_temporal` is driven by
    `sorted_flat_idx`, which every runner built as `argsort(agg)` where agg = mean over
    output steps of |Phi|. That collapses the (T_o, T_i, F) tensor to ONE (T_i, F) ranking
    and applies ONE deletion sequence to the whole instance. Its ranking therefore has no
    output axis at all, so it is structurally unable to reward per-output-step resolution:
    a method that only ever produces one broadcast map loses nothing under it. Measured on
    synthetic, IntGrad / Occlusion_mean / Random score IDENTICALLY under the collapsed and
    the per-step metric (delta = 0.0000), while TITOSHAP_App2 improves by 51%.

    This function instead follows the protocol actually published in this literature --
    AOPCR in WinTSR (Islam & Fox 2024, Sec 4.4), which "calculates the change in prediction
    for each output o and prediction horizon tau by masking top k% features for each k then
    takes the average", i.e. one ranking and one deletion curve PER OUTPUT STEP:

        for each output step t_o:
            rank cells by |Phi[t_o, :, :]|   (that output step's OWN attribution)
            progressively mask the top-k to mu_cell
            record the signed-confidence change AT t_o ONLY
        AUDC_perstep = mean over t_o of trapz(curve)/n_steps      (LOWER = better)
        AUIC_perstep = mean over t_o of trapz(insertion)/n_steps  (HIGHER = better)

    Sign convention is the same as the collapsed version: d[t_o] = sign(p0[t_o] - 0.5).

    Cost: 2 * T_o * (n_steps+1) forward passes, batched into 2 model calls.
    """
    x_np = np.asarray(x_np, dtype=np.float32)
    p0 = _predict_seq(model, x_np)                     # (T_o,)
    T_o = p0.shape[0]
    d = np.sign(p0 - 0.5); d[d == 0] = 1.0
    TF = T * F
    step = max(1, int(round(step_pct * TF)))
    n_steps = TF // step

    del_states = np.empty((T_o * (n_steps + 1), T, F), dtype=np.float32)
    ins_states = np.empty((T_o * (n_steps + 1), T, F), dtype=np.float32)
    w = 0
    for t_o in range(T_o):
        order = rank_desc(np.abs(full_attr[t_o]))
        x_del = x_np.copy()
        x_ins = mu_cell.astype(np.float32).copy()
        del_states[w] = x_del; ins_states[w] = x_ins; w += 1
        for k in range(1, n_steps + 1):
            sl = order[(k - 1) * step: min(k * step, TF)]
            r, c = np.unravel_index(sl, (T, F))
            x_del = x_del.copy(); x_del[r, c] = mu_cell[r, c]
            x_ins = x_ins.copy(); x_ins[r, c] = x_np[r, c]
            del_states[w] = x_del; ins_states[w] = x_ins; w += 1

    del_p = _batch_predict_seqs(model, del_states)      # (T_o*(n_steps+1), T_o)
    ins_p = _batch_predict_seqs(model, ins_states)

    audcs, auics = [], []
    for t_o in range(T_o):
        sl = slice(t_o * (n_steps + 1), (t_o + 1) * (n_steps + 1))
        dc = d[t_o] * (del_p[sl, t_o] - 0.5)
        ic = d[t_o] * (ins_p[sl, t_o] - 0.5)
        audcs.append(_trapz(dc) / n_steps)
        auics.append(_trapz(ic) / n_steps)
    return float(np.mean(audcs)), float(np.mean(auics))


def audc_auic(deletion_curve: np.ndarray, insertion_curve: np.ndarray) -> Tuple[float, float]:
    """AUDC = trapz(deletion)/n_steps (lower=better); AUIC = trapz(insertion)/n_steps
    (higher=better). See deletion_insertion_curves_temporal docstring for sign convention."""
    n = len(deletion_curve) - 1
    audc = float(_trapz(deletion_curve) / n)
    auic = float(_trapz(insertion_curve) / n)
    return audc, auic


# ---------------------------------------------------------------------------
# Ground-truth recovery metrics
# ---------------------------------------------------------------------------

def precision_at_k(attr_flat: np.ndarray, gt_flat: np.ndarray, k: int) -> float:
    """Fraction of the top-k ranked cells (by |attr|) that are truly relevant."""
    if k <= 0:
        return float("nan")
    top_k = rank_desc(attr_flat)[:k]
    return float(np.sum(gt_flat[top_k])) / k


def average_precision(attr_flat: np.ndarray, gt_flat: np.ndarray) -> float:
    """Standard (non-interpolated) average precision over the full ranking."""
    order = rank_desc(attr_flat)
    n_rel = int(gt_flat.sum())
    if n_rel == 0:
        return 0.0
    hits, ap = 0, 0.0
    for rank_i, idx in enumerate(order, start=1):
        if gt_flat[idx] == 1:
            hits += 1
            ap += hits / rank_i
    return ap / n_rel


def spearman_rho(attr_flat: np.ndarray, gt_flat: np.ndarray) -> float:
    """Spearman rank correlation between attribution and binary GT mask. Returns nan
    if gt_flat (or attr_flat) is constant (undefined correlation)."""
    if np.all(gt_flat == gt_flat[0]) or np.all(attr_flat == attr_flat[0]):
        return float("nan")
    rho = spearmanr(attr_flat, gt_flat.astype(float))[0]
    return float(rho)


def acausal_leakage(full_attr: np.ndarray) -> float:
    """Share of total |attribution| that a method places on FUTURE inputs (t' > t_o) when
    explaining output step t_o. For a unidirectional (causal) RNN, output t_o cannot depend
    on inputs after t_o, so any such mass is provably unfaithful. Requires the output-step
    axis and input-step axis to be aligned (T_o == T_i), which holds for our per-timestep
    datasets. Returns leakage in [0,1]; 0 = perfectly causal (App2 by construction)."""
    T_o, T_i, F = full_attr.shape
    if T_o != T_i:
        return float("nan")
    total = float(np.abs(full_attr).sum())
    if total == 0:
        return float("nan")
    future = 0.0
    for t_o in range(T_o):
        if t_o + 1 < T_i:
            future += float(np.abs(full_attr[t_o, t_o + 1:, :]).sum())
    return future / total


def smoothness(full_attr: np.ndarray) -> float:
    """Temporal coherence of attributions: mean over consecutive output steps of
    ||a_t - a_{t+1}||_2 on the flattened (T_i*F) attribution row. Lower = smoother (App3's
    objective). Reported alongside faithfulness to expose the smoothness-vs-faithfulness Pareto."""
    A = full_attr.reshape(full_attr.shape[0], -1)
    return float(np.mean(np.linalg.norm(A[1:] - A[:-1], axis=1))) if A.shape[0] > 1 else float("nan")


def recovery_aggregated(agg_attr: np.ndarray, gt_mask_agg: np.ndarray) -> Dict[str, float]:
    """agg_attr, gt_mask_agg: both (T_i, F). K = number of true cells in gt_mask_agg."""
    attr_flat = agg_attr.flatten()
    gt_flat = gt_mask_agg.flatten().astype(float)
    k = int(gt_flat.sum())
    return {
        "prec_k": precision_at_k(attr_flat, gt_flat, k),
        "ap": average_precision(attr_flat, gt_flat),
        "spearman": spearman_rho(attr_flat, gt_flat),
    }


def recovery_per_output_step(full_attr: np.ndarray, gt_mask_per_tout: np.ndarray) -> Dict[str, float]:
    """full_attr: (T_o, T_i, F). gt_mask_per_tout: (T_o, T_i, F) (mask[t_out] gives the
    input cells that causally drive output step t_out). Computes P@K/AP/Spearman for
    each output step's row against its own GT mask, then averages over T_o. This is the
    metric that proves the TIME-RESOLVED claim: it fails for any method whose
    attribution ignores which output step is being explained (e.g. static/broadcast
    baselines are not automatically penalized here — that's a property of the ground
    truth structure, not this metric — but they will fail whenever gt_mask_per_tout
    genuinely differs across t_out, which is the case for the synthetic sliding-window
    dataset)."""
    T_o = full_attr.shape[0]
    per_step = {"prec_k": [], "ap": [], "spearman": []}
    for t_o in range(T_o):
        attr_flat = full_attr[t_o].flatten()
        gt_flat = gt_mask_per_tout[t_o].flatten().astype(float)
        k = int(gt_flat.sum())
        per_step["prec_k"].append(precision_at_k(attr_flat, gt_flat, k) if k > 0 else float("nan"))
        per_step["ap"].append(average_precision(attr_flat, gt_flat))
        per_step["spearman"].append(spearman_rho(attr_flat, gt_flat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return {k_: float(np.nanmean(v)) for k_, v in per_step.items()}


# ===========================================================================
# Deletion operators, and the metric family added 2026-09-24
# ===========================================================================
#
# WHY THIS SECTION EXISTS. The primary faithfulness metric used up to this point
# (`audc_auic_per_output_step`) deletes a cell by setting it to the per-feature mean
# `mu_cell[t, f]`. That is EXACTLY the perturbation that the Occlusion baseline measures
# exhaustively, one cell at a time. Occlusion is therefore not a competitor under that
# metric, it is the metric's oracle: its ranking is a direct readout of the quantity the
# metric integrates. No attribution method can be expected to beat it, and a leaderboard
# built on it says more about the choice of deletion operator than about the methods.
#
# This is a known and published failure mode, not a convenient excuse:
#   * Rong et al., "A Consistent and Efficient Evaluation Strategy for Attribution
#     Methods" (ICML 2022) — retraining-free deletion metrics are confounded by the
#     class information leaked by the mask itself; they propose ROAD's noisy linear
#     imputation as the fix.
#   * Picard et al. (arXiv:2512.11433) — the baseline choice in deletion-style metrics
#     "can be manipulated to favour particular methods"; Deletion rankings are unstable
#     across baselines while Insertion rankings are comparatively stable.
#
# So we make the deletion operator a first-class, swappable knob and report the primary
# metric under all of them. `mean` is kept (it is what the previous runs used, and it is
# the operator that makes Occlusion the oracle); `ffill` and `road` break that coupling.

def impute_cells(
    x_np: np.ndarray,
    del_mask: np.ndarray,
    mu_cell: np.ndarray,
    op: str = "mean",
    rng: Optional[np.random.RandomState] = None,
    noise_scale: float = 0.01,
) -> np.ndarray:
    """Replace the cells flagged in `del_mask` according to deletion operator `op`.

    Parameters
    ----------
    x_np      : (T, F) original input.
    del_mask  : (T, F) bool; True = this cell is deleted / treated as unknown.
    mu_cell   : (T, F) per-feature-mean baseline (the fallback for every operator).
    op        : one of
        "mean"  : x[t,f] <- mu_cell[t,f]. The original operator. Single-cell marginal
                  effect under this operator is precisely what Occlusion computes, which
                  is why Occlusion is unbeatable here.
        "ffill" : last-observation-carried-forward along time within each feature channel
                  (leading deleted cells are back-filled from the first observed value;
                  a fully deleted channel falls back to mu_cell). This is the standard
                  missing-data convention for clinical time series, and it is what
                  Delta-XAI (arXiv:2511.23036) argues for over zero/mean, which push the
                  input off the data manifold.
        "road"  : ROAD-style noisy linear imputation (Rong et al., ICML 2022) adapted to
                  the 1-D time axis. ROAD imputes a masked element as the weighted average
                  of its unmasked neighbours, obtained by solving a Laplacian system; on a
                  1-D chain that system's exact solution is LINEAR INTERPOLATION between
                  the nearest observed values on either side (flat extrapolation at the
                  ends). We solve it in closed form and add the small Gaussian noise ROAD
                  uses to stop the imputation from being perfectly predictable from the
                  mask.
    rng       : RandomState for the "road" noise. Required for reproducibility; a fresh
                seeded one is created if None.

    Returns
    -------
    (T, F) float32 perturbed input.
    """
    x_np = np.asarray(x_np, dtype=np.float32)
    del_mask = np.asarray(del_mask, dtype=bool)
    out = x_np.copy()
    if not del_mask.any():
        return out
    if op == "mean":
        out[del_mask] = mu_cell[del_mask]
        return out
    if op not in ("ffill", "road"):
        raise ValueError(f"unknown deletion operator {op!r} (mean|ffill|road)")
    if rng is None:
        rng = np.random.RandomState(0)

    T, F = x_np.shape
    t_idx = np.arange(T)
    for f in range(F):
        dm = del_mask[:, f]
        if not dm.any():
            continue
        obs = ~dm
        if not obs.any():
            # Every timestep of this channel is deleted: nothing to carry or interpolate
            # from, so fall back to the marginal baseline.
            out[:, f] = mu_cell[:, f]
            if op == "road":
                out[:, f] += rng.normal(0.0, noise_scale * (x_np[:, f].std() + 1e-8), size=T)
            continue
        if op == "ffill":
            # Standard numpy LOCF idiom: index of the most recent observed position.
            src = np.where(obs, t_idx, 0)
            np.maximum.accumulate(src, out=src)
            filled = x_np[src, f]
            # Leading deleted cells have no predecessor -> back-fill from the first observed.
            first_obs = int(np.argmax(obs))
            filled[:first_obs] = x_np[first_obs, f]
            out[dm, f] = filled[dm]
        else:  # road
            # Exact solution of the 1-D Laplacian with the observed cells as Dirichlet
            # boundary conditions; np.interp extrapolates flat outside the observed range,
            # which matches ROAD's behaviour at the border of the mask.
            out[dm, f] = np.interp(t_idx[dm], t_idx[obs], x_np[obs, f])
            sigma = noise_scale * (x_np[obs, f].std() + 1e-8)
            out[dm, f] += rng.normal(0.0, sigma, size=int(dm.sum()))
    return out.astype(np.float32)


def _derangement(n: int, rng: np.random.RandomState) -> np.ndarray:
    """Random permutation with no fixed point (n >= 2), by rejection sampling."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2")
    for _ in range(1000):
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p
    # Rejection is overwhelmingly likely to succeed (P(derangement) -> 1/e), but stay total.
    return (np.arange(n) + 1) % n


def _perstep_del_ins(
    x_np: np.ndarray,
    model,
    T: int,
    F: int,
    mu_cell: np.ndarray,
    rank_attr: np.ndarray,
    step_pct: float,
    op: str,
    rng: np.random.RandomState,
    t_o_stride: int = 1,
) -> Tuple[float, float]:
    """Core of the per-output-step AOPCR protocol, with a pluggable deletion operator.

    `rank_attr` is (T_o, T, F): `rank_attr[t_o]` is the map used to RANK cells when scoring
    output step t_o. Passing `full_attr` gives the honest metric; passing a row-permuted
    copy gives HRX's shuffled control (see `hrx_margin`).
    """
    x_np = np.asarray(x_np, dtype=np.float32)
    p0 = _predict_seq(model, x_np)
    T_o = p0.shape[0]
    d = np.sign(p0 - 0.5); d[d == 0] = 1.0
    TF = T * F
    step = max(1, int(round(step_pct * TF)))
    n_steps = TF // step

    # Cost is linear in the number of output steps scored, which is prohibitive when T_o is
    # large (HAPT has T_o = 128, nine times AMR). Scoring an evenly spaced subsample of
    # output steps estimates the same mean-over-t_o at a fraction of the cost; stride 1 is
    # the exact protocol and stays the default.
    scored = list(range(0, T_o, max(1, int(t_o_stride))))
    n_scored = len(scored)

    del_states = np.empty((n_scored * (n_steps + 1), T, F), dtype=np.float32)
    ins_states = np.empty((n_scored * (n_steps + 1), T, F), dtype=np.float32)
    w = 0
    for t_o in scored:
        order = rank_desc(np.abs(rank_attr[t_o]))
        del_mask = np.zeros((T, F), dtype=bool)
        for k in range(n_steps + 1):
            if k > 0:
                sl = order[(k - 1) * step: min(k * step, TF)]
                r, c = np.unravel_index(sl, (T, F))
                del_mask[r, c] = True
            # Deletion: the top-k cells are unknown. Insertion: everything EXCEPT the
            # top-k is unknown. Both go through the same operator, so the two directions
            # stay comparable.
            del_states[w] = impute_cells(x_np, del_mask, mu_cell, op, rng)
            ins_states[w] = impute_cells(x_np, ~del_mask, mu_cell, op, rng)
            w += 1

    del_p = _batch_predict_seqs(model, del_states)
    ins_p = _batch_predict_seqs(model, ins_states)

    audcs, auics = [], []
    for j, t_o in enumerate(scored):
        sl = slice(j * (n_steps + 1), (j + 1) * (n_steps + 1))
        audcs.append(_trapz(d[t_o] * (del_p[sl, t_o] - 0.5)) / n_steps)
        auics.append(_trapz(d[t_o] * (ins_p[sl, t_o] - 0.5)) / n_steps)
    return float(np.mean(audcs)), float(np.mean(auics))


def audc_auic_per_output_step_op(
    x_np, model, T, F, mu_cell, full_attr, step_pct: float = 0.05,
    op: str = "mean", seed: int = 0, t_o_stride: int = 1,
) -> Tuple[float, float]:
    """`audc_auic_per_output_step` with a choice of deletion operator (see `impute_cells`).

    op="mean" reproduces `audc_auic_per_output_step` up to floating-point ordering.
    AUDC lower = better, AUIC higher = better. `t_o_stride` subsamples the output steps
    scored; see `_perstep_del_ins`.
    """
    return _perstep_del_ins(x_np, model, T, F, mu_cell, full_attr, step_pct, op,
                            np.random.RandomState(seed), t_o_stride)


def hrx_margin(
    x_np, model, T, F, mu_cell, full_attr, step_pct: float = 0.05,
    op: str = "mean", seed: int = 0,
) -> Dict[str, float]:
    """Does a given output step's OWN attribution row explain that step better than some
    OTHER step's row? This is the premise of the whole paper, stated as a measurement.

    Protocol follows HRX (arXiv:2609.12639), which scores `g_own` (each unit explained by
    its own attribution) against `g_shuffled` (explanations permuted across units) and
    reports `g_margin = g_own - g_shuffled`. It is, as far as we have found, the only
    published metric that directly tests whether a per-unit explanation beats a single
    collapsed one. We instantiate the "unit" as the output timestep and `g` as the
    per-step deletion AUDC, so:

        g_own      = AUDC scoring step t_o with rank map Phi[t_o]
        g_shuffled = AUDC scoring step t_o with rank map Phi[pi(t_o)], pi a derangement
        margin     = g_shuffled - g_own      (POSITIVE = the own row is genuinely better)

    Sign note: AUDC is lower-is-better, so the margin is defined as shuffled MINUS own,
    which keeps "higher margin = better" like HRX's.

    Any method whose attribution does not vary along the output axis (Occlusion_mean,
    Occlusion_last, and any broadcast of a scalar-output explainer) has Phi[t_o] identical
    for all t_o, so its margin is exactly 0 BY CONSTRUCTION. That is the point: the metric
    is blind to how good a collapsed explanation is, and only sees whether output
    resolution buys anything.
    """
    T_o = full_attr.shape[0]
    if T_o < 2:
        return {"g_own": float("nan"), "g_shuffled": float("nan"), "margin": float("nan")}
    rng = np.random.RandomState(seed)
    perm = _derangement(T_o, rng)
    g_own, _ = _perstep_del_ins(x_np, model, T, F, mu_cell, full_attr, step_pct, op,
                                np.random.RandomState(seed))
    g_shuf, _ = _perstep_del_ins(x_np, model, T, F, mu_cell, full_attr[perm], step_pct, op,
                                 np.random.RandomState(seed))
    return {"g_own": float(g_own), "g_shuffled": float(g_shuf),
            "margin": float(g_shuf - g_own)}


def _is_magnitude_only(full_attr) -> bool:
    """True when the tensor carries |Phi| rather than signed Phi.

    Every `_attr_*` in this module stores MAGNITUDES (see the np.abs calls in
    `_attr_app2_cell`, `_attr_kernelshap_cell`, `phi_to_full_and_agg`, `_attr_wintsr`, ...),
    because the metrics that existed first -- deletion ranking, precision@k, leakage --
    only ever need |Phi|. Any metric that sums attributions instead of ranking them is
    therefore UNDEFINED on this harness, and silently returns a number that looks fine.
    Callers use this to refuse rather than mislead.
    """
    a = np.asarray(full_attr)
    return bool(a.size) and float(a.min()) >= 0.0


def sensitivity_n(
    x_np, model, T, F, mu_cell, full_attr,
    n_list: Optional[List[int]] = None, n_samples: int = 48,
    op: str = "mean", seed: int = 0,
) -> Dict[int, float]:
    """Sensitivity-n (Ancona et al., ICLR 2018), per output step.

    For a random subset S of |S| = n input cells, an exactly additive attribution satisfies

        sum_{i in S} Phi[t_o, i]  ==  f(x)[t_o] - f(x_{S deleted})[t_o].

    We draw `n_samples` random subsets per n and report the Pearson correlation between
    the two sides, averaged over output steps. Higher = better; 1.0 means the attribution
    is exactly additive at that coalition size.

    WHY IT IS INFORMATIVE HERE, and why we sweep n rather than fixing it. Single-cell
    occlusion is by definition the exact answer at n = 1 and degrades as n grows, because
    it never observes an interaction: it measures F(x) - F(x_{i deleted}) independently
    per cell. A method that solves a least-squares problem over multi-cell coalitions
    (which is what every TITOSHAP variant does) trades accuracy at n = 1 for accuracy at
    larger n. The single number "correlation at n = 1" hides that trade; the curve over n
    is the actual comparison. Reported as a dict n -> correlation so the sweep can be
    plotted directly.

    Note the SIGNED sum is used, not |Phi|, so this also checks that attribution signs are
    right -- something no deletion/insertion ranking metric ever looks at.
    """
    if _is_magnitude_only(full_attr):
        # Sensitivity-n correlates the SIGNED sum of attributions over a coalition with the
        # signed change in the prediction. Summing |Phi| instead gives an always-positive
        # left-hand side against a right-hand side whose sign follows the instance's class,
        # which destroys the correlation and yields ~0 for every method INCLUDING a correct
        # one. Refuse rather than report that as a finding.
        warnings.warn("sensitivity_n: attribution tensor is magnitude-only; metric is "
                      "undefined without signed attributions. Returning NaN.")
        return {int(n): float("nan") for n in (n_list or [])} or {}
    x_np = np.asarray(x_np, dtype=np.float32)
    TF = T * F
    if n_list is None:
        n_list = sorted({max(1, int(round(frac * TF))) for frac in
                         (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)})
    rng = np.random.RandomState(seed)
    p0 = _predict_seq(model, x_np)                       # (T_o,)
    T_o = p0.shape[0]
    flat_attr = full_attr.reshape(T_o, TF)

    out: Dict[int, float] = {}
    for n in n_list:
        n = int(min(n, TF))
        subsets = np.empty((n_samples, n), dtype=np.int64)
        states = np.empty((n_samples, T, F), dtype=np.float32)
        for s in range(n_samples):
            idx = rng.choice(TF, size=n, replace=False)
            subsets[s] = idx
            m = np.zeros(TF, dtype=bool); m[idx] = True
            states[s] = impute_cells(x_np, m.reshape(T, F), mu_cell, op, rng)
        preds = _batch_predict_seqs(model, states)       # (n_samples, T_o)
        corrs = []
        for t_o in range(T_o):
            a = flat_attr[t_o][subsets].sum(axis=1)      # (n_samples,)
            b = p0[t_o] - preds[:, t_o]
            if a.std() < 1e-12 or b.std() < 1e-12:
                continue
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
        out[n] = float(np.mean(corrs)) if corrs else float("nan")
    return out


def completeness_error(
    x_np, model, T, F, mu_cell, full_attr, op: str = "mean", seed: int = 0,
) -> float:
    """Relative violation of completeness (efficiency), per output step.

    Completeness is the Shapley efficiency axiom and Integrated Gradients' defining
    property: the attributions for output step t_o must sum to the change in that output
    between the baseline and the input,

        sum_{t,f} Phi[t_o, t, f]  =  f(x)[t_o] - f(baseline)[t_o].

    Reported as mean_{t_o} |sum Phi - Delta| / (|Delta| + eps). LOWER = better; 0 = exact.

    Free to compute (one extra forward pass on the all-deleted input) and it is a property
    our least-squares formulations target directly, whereas single-cell occlusion has no
    reason to satisfy it once cells interact.
    """
    if _is_magnitude_only(full_attr):
        # Same defect as sensitivity_n: sum(|Phi|) cannot equal a signed f(x) - f(base).
        warnings.warn("completeness_error: attribution tensor is magnitude-only; metric is "
                      "undefined without signed attributions. Returning NaN.")
        return float("nan")
    x_np = np.asarray(x_np, dtype=np.float32)
    p0 = _predict_seq(model, x_np)
    base = impute_cells(x_np, np.ones((T, F), dtype=bool), mu_cell, op,
                        np.random.RandomState(seed))
    pb = _predict_seq(model, base)
    T_o = p0.shape[0]
    errs = []
    for t_o in range(T_o):
        delta = float(p0[t_o] - pb[t_o])
        s = float(full_attr[t_o].sum())
        errs.append(abs(s - delta) / (abs(delta) + 1e-6))
    return float(np.mean(errs))


def output_step_coherence(full_attr: np.ndarray, p0: np.ndarray) -> Dict[str, float]:
    """Does the explanation move along the output axis the way the PREDICTION does?

    Two numbers, both over adjacent output steps:

      coherence  = mean_{t_o} cos( vec Phi[t_o], vec Phi[t_o+1] )
          Raw stability of the explanation along the output axis. This is the
          "Saliency Consistency" quantity used in the time-series literature, and it has a
          known defect its own users note: a method that outputs the SAME map at every
          output step scores a perfect 1.0. Alone it rewards exactly the collapsed
          behaviour we are arguing against, so we never report it alone.

      tcc        = corr_{t_o}( 1 - cos(Phi[t_o], Phi[t_o+1]),  |p0[t_o+1] - p0[t_o]| )
          Temporal Coherence of Contributions. The explanation is ALLOWED to change
          between adjacent output steps -- it SHOULD change, exactly when the model's
          prediction changes, and it should hold still when the prediction holds still.
          tcc measures that alignment. It fixes the defect above:
            * a broadcast/collapsed method has cos == 1 everywhere, zero variance, tcc = 0;
            * a noisy method changes at random, uncorrelated with the prediction, tcc ~ 0;
            * only a method that tracks WHY the output moved scores tcc > 0.
          HIGHER = better, range [-1, 1].

    NOTE ON SIGNS. Every method in this module returns MAGNITUDES, so the cosine below is
    computed between non-negative vectors and lands in [0, 1]. Both numbers are therefore
    statements about how the *magnitude pattern* moves along the output axis, which is what
    we want here, and they stay well defined either way. Unlike sensitivity_n and
    completeness_error, this metric ranks/compares rather than sums, so it needs no guard.

    We have not found this conditional form published: the closest is the unconditional
    Saliency Consistency above, and the Co-12 "Continuity" property (Nauta et al., ACM
    Computing Surveys 2023) stated for perturbed INPUTS rather than along an output axis.
    Delta-XAI (arXiv:2511.23036) couples adjacent output steps in its METHOD but evaluates
    the coupling only through a qualitative case study.
    """
    T_o = full_attr.shape[0]
    if T_o < 2:
        return {"coherence": float("nan"), "tcc": float("nan")}
    V = full_attr.reshape(T_o, -1).astype(np.float64)
    nrm = np.linalg.norm(V, axis=1)
    cos = np.empty(T_o - 1, dtype=np.float64)
    for t in range(T_o - 1):
        den = nrm[t] * nrm[t + 1]
        cos[t] = float(V[t] @ V[t + 1] / den) if den > 1e-12 else 0.0
    dissim = 1.0 - cos
    dp = np.abs(np.diff(np.asarray(p0, dtype=np.float64)))
    if dissim.std() < 1e-12 or dp.std() < 1e-12:
        # Constant-along-output attribution (or a model whose output never moves):
        # there is nothing to align, which is itself the finding. Report 0, not NaN.
        tcc = 0.0
    else:
        tcc = float(np.corrcoef(dissim, dp)[0, 1])
    return {"coherence": float(np.mean(cos)), "tcc": tcc}


def perstep_audc_shuffled(
    x_np, model, T, F, mu_cell, full_attr, step_pct: float = 0.05,
    op: str = "mean", seed: int = 0, t_o_stride: int = 1,
) -> float:
    """`g_shuffled` alone (see `hrx_margin`), so a driver that has already computed
    `g_own` as its primary AUDC does not pay for it twice. The derangement is drawn from
    `seed`, so this and `hrx_margin` agree exactly for the same seed."""
    T_o = full_attr.shape[0]
    if T_o < 2:
        return float("nan")
    perm = _derangement(T_o, np.random.RandomState(seed))
    g, _ = _perstep_del_ins(x_np, model, T, F, mu_cell, full_attr[perm], step_pct, op,
                            np.random.RandomState(seed), t_o_stride)
    return float(g)
