"""Unit tests for the corrected TITO-SHAP-SMO (App3) solver (2026-12-17).

  1. Sylvester min-norm eigen solve == brute-force lstsq on the vectorised system (random,
     rank-deficient Z, multi-switch class sequences, several lambda).
  2. gradient of the SMO objective vanishes at the closed-form solution (consistent with GD code).
  3. lambda = 0 gives the min-norm App1-style solution  Yhat pinv(Z).
  4. a constant-in-time Phi is NOT penalised; the closed-form solution is then lambda-invariant.
  5. penalty = sum over unchanged output-step pairs only (ALL switches), jumps at switches are free.
  6. L is the Laplacian D^T diag(w) D, row sums 0, PSD, one null vector per same-class segment.
  7. _attr_app3 depends only on the model (ground-truth label_vec is ignored).
Run CPU-only:  CUDA_VISIBLE_DEVICES="" python3 test_smo.py
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import torch
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'titoshap'))
import TITOSHAP as TS

ok = True
def check(name, err, tol=1e-8):
    global ok
    good = err < tol
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] {name:62s} err = {err:.2e}")

rng = np.random.RandomState(0)
To, n, k = 7, 18, 4                      # Z is n x (k+...) with rank 4 < min(n, cols)
Zfull = (rng.rand(n, 3) @ rng.rand(3, k + 2) > 0.8).astype(float)   # rank-deficient 0/1-ish
Z = np.concatenate([Zfull, np.ones((n, 1))], axis=1)
Y = rng.randn(To, Z.shape[1])
for lab in ([0]*To, [0, 0, 1, 1, 0, 1, 1], [0, 1, 0, 1, 0, 1, 0], [1, 1, 1, 0, 0, 0, 0]):
    L, w = TS.smo_chain_laplacian(lab)
    for lam in (1e-3, 0.1, 5.0):
        Phi = TS.smo_solve(Y, Z, L, lam)
        # brute force: (lam L (x) I + I (x) Z Z^T) vec(Phi) = vec(Y Z^T), row-major vec
        M = lam * np.kron(L, np.eye(n)) + np.kron(np.eye(To), Z @ Z.T)
        c = (Y @ Z.T).reshape(-1)
        ref = np.linalg.lstsq(M, c, rcond=1e-12)[0].reshape(To, n)
        check(f"[1] eig solve == lstsq  lab={''.join(map(str,lab))} lam={lam}", np.abs(Phi - ref).max())
        g = TS.compute_gradient_app3(torch.tensor(Y), torch.tensor(Phi), torch.tensor(Z),
                                     torch.tensor(L), lam).numpy()
        check(f"[2] gradient at solution ~ 0  lab={''.join(map(str,lab))} lam={lam}", np.abs(g).max())

L, w = TS.smo_chain_laplacian([0, 0, 1, 1, 0, 1, 1])
check("[3] lambda=0 == Y pinv(Z)", np.abs(TS.smo_solve(Y, Z, L, 0.0) - Y @ np.linalg.pinv(Z)).max(), 1e-9)

# [4] constant-in-time attribution is not penalised
r = rng.randn(1, Z.shape[1]); Yc = np.ones((To, 1)) @ r             # identical rows
for lab in ([0]*To, [0, 0, 1, 1, 0, 1, 1]):
    L, w = TS.smo_chain_laplacian(lab)
    Phi0 = TS.smo_solve(Yc, Z, L, 0.0)
    check("[4] penalty of constant-in-time Phi = 0", abs(np.sum(Phi0 * (L @ Phi0))))
    for lam in (1e-3, 10.0, 1e4):
        check(f"[4] constant target: solution invariant to lam={lam}", np.abs(TS.smo_solve(Yc, Z, L, lam) - Phi0).max())
# and it *does* penalise non-constant Phi inside a segment, and shrinks it as lam grows
L, w = TS.smo_chain_laplacian([0]*To)
sp = lambda lam: np.linalg.norm(np.diff(TS.smo_solve(Y, Z, L, lam), axis=0))
good = sp(1e-3) > sp(1.0) > sp(1e3); ok &= good
print(f"[{'OK  ' if good else 'FAIL'}] [4] roughness decreases with lambda: {sp(1e-3):.3f} > {sp(1.0):.3f} > {sp(1e3):.3f}")

# [5] penalty equals sum over unchanged pairs only
lab = [0, 0, 1, 1, 0, 1, 1]; L, w = TS.smo_chain_laplacian(lab)
assert w.tolist() == [1, 0, 1, 0, 0, 1]
P = rng.randn(To, 5); D = np.diff(np.eye(To), axis=0) * -1.0        # row t: +1 at t, -1 at t+1
D = np.eye(To)[:-1] - np.eye(To)[1:]
check("[5] tr(P^T L P) == ||diag(w) D P||_F^2", abs(np.sum(P * (L @ P)) - np.sum((w[:, None] * (D @ P)) ** 2)))
Pj = np.repeat(np.array([[1.0], [1.0], [3.0], [3.0], [0.0], [2.0], [2.0]]), 5, axis=1)  # constant within segments
check("[5] piecewise-constant on same-class segments: penalty 0", abs(np.sum(Pj * (L @ Pj))))

# [6] Laplacian structure
ev = np.linalg.eigvalsh(L)
check("[6] L symmetric", np.abs(L - L.T).max()); check("[6] L 1 = 0", np.abs(L @ np.ones(To)).max())
check("[6] L PSD", max(0.0, -ev.min()))
segs = 1 + int((np.array(lab[1:]) != np.array(lab[:-1])).sum())
check(f"[6] null space dim == #segments ({segs})", abs(int((ev < 1e-10).sum()) - segs), 0.5)

# [7] model-only: _attr_app3 ignores ground-truth labels (needs the synthetic model)
import tensorflow as tf, metrics_tito as mt
D_ = os.path.join(os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "DATA_SYNTH")
model = tf.keras.models.load_model(os.path.join(D_, "model_synth_gru.keras"), compile=False)
X_te = np.load(os.path.join(D_, "X_te_norm.npy")).astype(np.float32); T, F = X_te.shape[1:]
mu_f = X_te.reshape(-1, F).mean(0)
f1, _ = mt._attr_app3(X_te[0], model, T, F, label_vec=np.zeros(T), mu_f=mu_f)
f2, _ = mt._attr_app3(X_te[0], model, T, F, label_vec=np.arange(T) % 2, mu_f=mu_f)
check("[7] _attr_app3 independent of ground-truth label_vec", np.abs(f1 - f2).max(), 1e-12)
# local accuracy of the lam->0 limit is kept (Z contains the full coalition + bias)
Yh, Zm = TS.get_YX(torch.tensor(X_te[0]), model, T, F, mask_value=mu_f)
Ph, _, _ = TS.sylvester_funct(Yh, Zm, (mt._predict_seq(model, X_te[0])[:T] > .5).astype(int), T, F, 1e-9)
check("[7] SMO lam->0 local accuracy (sum Phi + bias == y_full)", np.abs(Ph.numpy().sum(1) - Yh[:, -1].numpy()).max(), 1e-3)

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
