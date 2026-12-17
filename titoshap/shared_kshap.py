"""
shared_kshap.py -- shared, sampled, (optionally) causal KernelSHAP for temporal-output models.

Players: the d = T_i*F input cells (t-major: cell j = t*F + f). Masking: h_X(z) = z*X + (1-z)*B,
B = per-feature mean matrix. One masked forward pass returns all T_o outputs, so ONE set of K
coalitions is shared by every output row.

Estimator for output row t (players C_t, d_c = |C_t|):
    min_phi  sum_k w_k ( y_t(z_k) - y_t(B) - z_k[C_t] . phi )^2     s.t.  1 . phi = y_t(X) - y_t(B)
  * the equality constraint (= the full coalition, exactly) is enforced by eliminating the last
    player (phi_last = Delta - sum others), so sum_cells phi_t = y_t(X) - y_t(B) holds to machine
    precision; the empty coalition is the reference y_t(B) (intercept fixed, not fitted).
  * non-causal: C_t = all d cells.  causal: C_t = cells t' <= t (first (t+1)*F cells); future cells
    get EXACTLY 0.  The Shapley kernel of the causal sub-game uses the coalition size counted on the
    causal cells only.  Coalitions whose causal parts coincide are NOT merged explicitly: merging
    duplicates just sums their weights, which is algebraically identical to the weighted sum used here.
  * Coalitions are sampled with a size proposal p(s), s = 1..d-1 ('kernel': p ~ 1/(s(d-s)), the
    standard KernelSHAP sampler; 'uniform': p ~ 1 i.e. uniform size), then a uniform subset of that
    size; optional antithetic pairing (z and 1-z; p is symmetric so marginals are unchanged).
  * Row weights are IMPORTANCE weights w = pi_c(s_c) / q_c(s_c) where pi_c is the Shapley kernel of the
    d_c-player sub-game and q_c(z_c) is the exact marginal probability of the causal part of a sampled
    coalition under the proposal (hypergeometric mixture).  For the non-causal row and the 'kernel'
    proposal this reduces to constant weights (standard KernelSHAP with unit weights).
    With ALL 2^d coalitions enumerated (weights='exact') the solve is the exact Shapley value.

Also provided: permutation (Monte-Carlo) Shapley with shared permutations, exact brute-force Shapley
by 2^d enumeration, and the batched masked-prediction helper.  CPU only.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

# ----------------------------------------------------------------------------------------------
# Coalition sampling
# ----------------------------------------------------------------------------------------------

def _size_proposal(d: int, proposal: str) -> np.ndarray:
    """p(s) for s = 1..d-1 (index s-1), normalised."""
    s = np.arange(1, d)
    if proposal == "kernel":
        p = 1.0 / (s * (d - s))
    elif proposal == "uniform":
        p = np.ones(d - 1)
    else:
        raise ValueError(proposal)
    return p / p.sum()


def sample_coalitions(d: int, n: int, rng: np.random.RandomState, proposal: str = "uniform",
                      paired: bool = True) -> np.ndarray:
    """Return Z (2*ceil(n/2) if paired else n, d) bool.  n = requested number of coalitions;
    when paired, n is rounded DOWN to an even number (n//2 pairs)."""
    n_draw = n // 2 if paired else n
    p = _size_proposal(d, proposal)
    sizes = rng.choice(np.arange(1, d), size=n_draw, p=p)
    Z = np.zeros((n_draw, d), dtype=bool)
    for i, s in enumerate(sizes):
        Z[i, rng.choice(d, size=s, replace=False)] = True
    if paired:
        Z = np.vstack([Z, ~Z])
    return Z


def _log_comb(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def causal_log_weights(d: int, dc: int, proposal: str) -> np.ndarray:
    """log importance weight as a function of the causal coalition size s_c = 0..dc
    (entries for s_c in {0, dc} are -inf: those coalitions are handled by the constraint)."""
    p = _size_proposal(d, proposal)                       # p[s-1]
    sc = np.arange(0, dc + 1)
    logw = np.full(dc + 1, -np.inf)
    if dc < 2:
        return logw
    s_all = np.arange(1, d)
    # q_c(s_c) = sum_s p(s) C(d-dc, s-sc) / C(d, s)
    q = np.zeros(dc + 1)
    for a in range(dc + 1):
        r = s_all - a
        ok = (r >= 0) & (r <= d - dc)
        if not ok.any():
            continue
        lt = _log_comb(d - dc, r[ok]) - _log_comb(d, s_all[ok]) + np.log(p[s_all[ok] - 1])
        q[a] = np.exp(lt).sum()
    inner = np.arange(1, dc)
    logpi = np.log(dc - 1) - _log_comb(dc, inner) - np.log(inner) - np.log(dc - inner)
    with np.errstate(divide="ignore"):
        lq = np.log(q[inner])
    logw[inner] = np.where(np.isfinite(lq), logpi - lq, -np.inf)
    return logw


def exact_log_weights(dc: int) -> np.ndarray:
    """log Shapley-kernel weight pi_c(s_c) (used when ALL coalitions are enumerated)."""
    logw = np.full(dc + 1, -np.inf)
    if dc < 2:
        return logw
    inner = np.arange(1, dc)
    logw[inner] = np.log(dc - 1) - _log_comb(dc, inner) - np.log(inner) - np.log(dc - inner)
    return logw


# ----------------------------------------------------------------------------------------------
# Constrained weighted least squares, one row per output step
# ----------------------------------------------------------------------------------------------

def solve_rows(Z: np.ndarray, Y: np.ndarray, y0: np.ndarray, y1: np.ndarray, F: int,
               causal: bool, proposal: str = "uniform", weights: str = "importance") -> np.ndarray:
    """Z (K,d) bool; Y (K,T_o) = model outputs on the masked inputs; y0,y1 (T_o,) = outputs on the
    baseline and on X.  Returns signed Phi (T_o, d), with sum_j Phi[t,j] = y1[t]-y0[t] exactly.
    weights: 'importance' (sampled Z) or 'exact' (Z = all 2^d coalitions, Shapley-kernel weights)."""
    K, d = Z.shape
    T_o = Y.shape[1]
    Zf = Z.astype(np.float64)
    Phi = np.zeros((T_o, d))
    cache = {}
    for t in range(T_o):
        dc = min((t + 1) * F, d) if causal else d
        delta = y1[t] - y0[t]
        if dc == 1:
            Phi[t, 0] = delta
            continue
        if dc not in cache:
            lw = exact_log_weights(dc) if weights == "exact" else causal_log_weights(d, dc, proposal)
            sc = Z[:, :dc].sum(1)
            lwk = lw[sc]
            keep = np.isfinite(lwk)
            w = np.exp(lwk[keep] - lwk[keep].max()) if keep.any() else np.zeros(0)
            Zc = Zf[keep, :dc]
            A = Zc[:, :-1] - Zc[:, -1:]
            cache[dc] = (keep, w, Zc, A)
        keep, w, Zc, A = cache[dc]
        if w.size == 0:
            Phi[t, :dc] = delta / dc
            continue
        u = Y[keep, t] - y0[t]
        b = u - Zc[:, -1] * delta
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
        Phi[t, :dc - 1] = sol
        Phi[t, dc - 1] = delta - sol.sum()
    return Phi


# ----------------------------------------------------------------------------------------------
# Model-evaluation helpers
# ----------------------------------------------------------------------------------------------

def predict_masked(model, x: np.ndarray, mu_cell: np.ndarray, Z: np.ndarray, batch: int = 1024) -> np.ndarray:
    """Z (K,d) bool t-major -> outputs (K, T_o) on h_X(z) = z*X + (1-z)*B."""
    T, F = x.shape
    V = np.where(Z.reshape(-1, T, F), x[None], mu_cell[None]).astype(np.float32)
    out = np.asarray(model.predict(V, batch_size=batch, verbose=0))
    return out.reshape(Z.shape[0], -1).astype(np.float64)


def shared_kshap(model, x, mu_cell, budget: int, rng, causal: bool, proposal: str = "uniform",
                 paired: bool = True, Y_cache=None):
    """Full pipeline for one instance.  budget = TOTAL number of model evaluations (K sampled
    coalitions + 2 endpoints y(B), y(X)).  Returns (Phi (T_o,T_i*F) signed, n_evals_used)."""
    T, F = x.shape
    d = T * F
    n = budget - 2
    Z = sample_coalitions(d, n, rng, proposal, paired)
    ends = np.stack([np.zeros(d, bool), np.ones(d, bool)])
    Yall = predict_masked(model, x, mu_cell, np.vstack([ends, Z]))
    y0, y1, Y = Yall[0], Yall[1], Yall[2:]
    Phi = solve_rows(Z, Y, y0, y1, F, causal, proposal)
    return Phi, Z.shape[0] + 2


# ----------------------------------------------------------------------------------------------
# Permutation sampling (shared permutations, optional antithetic reversal)
# ----------------------------------------------------------------------------------------------

def permutation_shapley(model, x, mu_cell, budget: int, rng, antithetic: bool = True):
    """Monte-Carlo permutation Shapley.  Each permutation costs d-1 evaluations (prefix coalitions
    of size 1..d-1; endpoints shared).  n_perm = (budget-2)//(d-1); every other permutation is the
    reverse of the previous one when antithetic.  Efficiency holds exactly per permutation."""
    T, F = x.shape
    d = T * F
    n_perm = max(1, (budget - 2) // (d - 1))
    perms = []
    for i in range(n_perm):
        if antithetic and i % 2 == 1:
            perms.append(perms[-1][::-1])
        else:
            perms.append(rng.permutation(d))
    # prefix coalitions
    Zs = np.zeros((n_perm, d - 1, d), dtype=bool)
    for k, p in enumerate(perms):
        for s in range(1, d):
            Zs[k, s - 1, p[:s]] = True
    ends = np.stack([np.zeros(d, bool), np.ones(d, bool)])
    Yall = predict_masked(model, x, mu_cell, np.vstack([ends, Zs.reshape(-1, d)]))
    y0, y1 = Yall[0], Yall[1]
    T_o = y0.shape[0]
    Yp = Yall[2:].reshape(n_perm, d - 1, T_o)
    Phi = np.zeros((T_o, d))
    for k, p in enumerate(perms):
        vals = np.concatenate([y0[None], Yp[k], y1[None]], 0)      # (d+1, T_o) value after s players
        contrib = np.diff(vals, axis=0)                             # (d, T_o) marginal of p[s]
        Phi[:, p] += contrib.T
    return Phi / n_perm, n_perm * (d - 1) + 2


# ----------------------------------------------------------------------------------------------
# Exact Shapley by enumeration (d small)
# ----------------------------------------------------------------------------------------------

def all_coalitions(d: int) -> np.ndarray:
    idx = np.arange(2 ** d)
    return ((idx[:, None] >> np.arange(d)[None]) & 1).astype(bool)


def exact_shapley_from_table(v: np.ndarray) -> np.ndarray:
    """v (2^d, T_o), bit i of the row index <-> player i.  Returns Phi (T_o, d)."""
    n = v.shape[0]
    d = int(np.log2(n))
    idx = np.arange(n)
    size = np.array([bin(i).count("1") for i in range(n)])
    logw = gammaln(np.arange(d) + 1) + gammaln(d - np.arange(d)) - gammaln(d + 1)   # |S|!(d-|S|-1)!/d!
    w = np.exp(logw)
    Phi = np.zeros((v.shape[1], d))
    for i in range(d):
        no = idx[((idx >> i) & 1) == 0]
        Phi[:, i] = (w[size[no]][:, None] * (v[no | (1 << i)] - v[no])).sum(0)
    return Phi
