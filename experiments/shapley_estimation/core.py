"""
Sampled KernelSHAP for TITO models: shared coalitions across outputs + causal player restriction.
Compared at equal model-evaluation budget against per-output loops and shared permutation sampling.
Reference = high-budget shared permutation Shapley (unbiased, exact completeness).
"""
import os, sys, time, json, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import tensorflow as tf
from scipy.special import gammaln

RIDGE = float(os.environ.get("RIDGE", 0))
D = sys.argv[1] if len(sys.argv)>1 else os.path.join(os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data", "DATA_SYNTH") + "/"
model = tf.keras.models.load_model(D+"model_synth_gru.keras")
@tf.function(reduce_retracing=True)
def _g(a): return model(a, training=False)[..., 0]
def f(A):
    A = A.astype(np.float32); out=[]
    for i in range(0, len(A), 8192): out.append(_g(A[i:i+8192]).numpy())
    return np.concatenate(out)

X = np.load(D+"X_te_norm.npy"); G = np.load(D+"gt_mask_per_tout.npy")
T, F = 20, 10; m = T*F
Mt = np.array([(t+1)*F for t in range(T)])          # causal players per output

def lcomb(n,k): return gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
def size_probs(M):
    k=np.arange(1,M); p=(M-1)/(k*(M-k)); return k, p/p.sum()

def sample_paired(M, n, rng):
    k, p = size_probs(M); h = max(1, n//2)
    Z = np.zeros((h, M), bool)
    ks = rng.choice(k, size=h, p=p)
    for i, kk in enumerate(ks): Z[i, rng.choice(M, kk, replace=False)] = True
    return np.vstack([Z, ~Z])

def values(x, Zcells):                          # Zcells (n, m) bool, True = keep
    return f(x[None] * Zcells.reshape(-1, T, F))

def kshap_solve(Z, V, w, vfull):
    """Constrained WLS (efficiency): Z (n,M) bool, V (n,C) = v(z)-v(empty), w (n,), vfull (C,). Returns (C,M)."""
    Z = Z.astype(float); M = Z.shape[1]
    A = Z[:, :-1] - Z[:, [-1]]; B = V - Z[:, [-1]] * vfull[None]
    sw = np.sqrt(w / w.mean())[:, None]
    if RIDGE > 0:
        Aw, Bw = A*sw, B*sw
        sol = np.linalg.solve(Aw.T@Aw + RIDGE*len(Aw)*np.eye(Aw.shape[1]), Aw.T@Bw)
    else:
        sol = np.linalg.lstsq(A*sw, B*sw, rcond=None)[0]   # (M-1, C), min-norm if underdetermined
    last = vfull[None] - sol.sum(0, keepdims=True)
    return np.vstack([sol, last]).T

def causal_weights(M, j):
    """importance weight pi_M(j)/q(j) for subsets of the first M players projected from m-player kernel sampling."""
    k, p = size_probs(m)
    lq = np.array([np.log(np.sum(p * np.exp(lcomb(m-M, k-jj) - lcomb(m, k)) * ((k-jj>=0)&(k-jj<=m-M)))) for jj in j])
    lpi = np.log(M-1) - lcomb(M, j) - np.log(j) - np.log(M-j)
    return np.exp(lpi - lq)

def to_tensor_causal(phis):                      # list over t of (Mt,) -> (T,T,F)
    A = np.zeros((T, T, F))
    for t, ph in enumerate(phis): A[t, :t+1] = ph.reshape(t+1, F)
    return A

# ------------------------------------------------------------------ estimators
def ks_shared(x, B, rng, y0, yE):
    Z = sample_paired(m, B, rng); Y = values(x, Z)
    Phi = kshap_solve(Z, Y - yE, np.ones(len(Z)), y0 - yE)
    return Phi.reshape(T, T, F)

def ks_shared_causal(x, B, rng, y0, yE):
    Z = sample_paired(m, B, rng); Y = values(x, Z)
    phis = []
    for t in range(T):
        M = Mt[t]; Zt = Z[:, :M]; j = Zt.sum(1); keep = (j > 0) & (j < M)
        if keep.sum() < 2: phis.append(np.full(M, (y0[t]-yE[t])/M)); continue
        w = causal_weights(M, j[keep])
        phis.append(kshap_solve(Zt[keep], (Y[keep, t] - yE[t])[:, None], w, np.array([y0[t]-yE[t]]))[0])
    return to_tensor_causal(phis)

def ks_loop(x, B, rng, y0, yE, causal):
    b = max(2, B // T); A = np.zeros((T, T, F)); phis=[]
    for t in range(T):
        M = Mt[t] if causal else m
        Z = sample_paired(M, b, rng)
        Zc = np.ones((len(Z), m), bool); Zc[:, :M] = Z
        y = values(x, Zc)[:, t]
        ph = kshap_solve(Z, (y - yE[t])[:, None], np.ones(len(Z)), np.array([y0[t]-yE[t]]))[0]
        if causal: phis.append(ph)
        else: A[t] = ph.reshape(T, F)
    return to_tensor_causal(phis) if causal else A

def perm_shared(x, B, rng, y0, yE):
    npairs = max(1, B // (2*(m+1))); acc = np.zeros((T, m)); cnt = 0
    for _ in range(npairs):
        p = rng.permutation(m)
        for order in (p, p[::-1]):
            Z = np.zeros((m+1, m), bool)
            for i, c in enumerate(order): Z[i+1:, c] = True
            Y = values(x, Z)                                   # (m+1, T)
            acc[:, order] += (Y[1:] - Y[:-1]).T; cnt += 1
    return (acc / cnt).reshape(T, T, F)

def occlusion(x, y0):
    Z = np.ones((m, m), bool); np.fill_diagonal(Z, False)
    return (y0[None] - values(x, Z)).T.reshape(T, T, F)

# ------------------------------------------------------------------ metrics
def leak(A):
    a = np.abs(A); return sum(a[t, t+1:].sum() for t in range(T)) / max(a.sum(), 1e-12)
def ap_step(A):
    from sklearn.metrics import average_precision_score
    return np.mean([average_precision_score(G[t].ravel(), np.abs(A[t]).ravel()) for t in range(T)])
def patk(A):
    r=[]
    for t in range(T):
        g=G[t].ravel(); k=int(g.sum()); r.append(g[np.argsort(-np.abs(A[t]).ravel())[:k]].mean())
    return np.mean(r)
def relerr(A, R): return np.linalg.norm(A - R) / np.linalg.norm(R)
def complete_gap(A, y0, yE): return np.abs(A.sum((1, 2)) - (y0 - yE)).mean()

if __name__ == "__main__":
    NI = int(os.environ.get("NI", 8)); REPS = int(os.environ.get("REPS", 5)); REFP = int(os.environ.get("REFP", 600))
    budgets = [402*k for k in (1, 2, 5, 10, 20)]
    methods = {
        "KS-loop":            lambda x,B,r,a,b: ks_loop(x,B,r,a,b,False),
        "KS-loop-causal":     lambda x,B,r,a,b: ks_loop(x,B,r,a,b,True),
        "KS-shared":          ks_shared,
        "KS-shared-causal":   ks_shared_causal,
        **({} if RIDGE>0 else {"Perm-shared": perm_shared}),
    }
    rows = []; t0 = time.time()
    I0=int(os.environ.get("I0",0))
    for n in range(I0, I0+NI):
        x = X[n]; y0 = f(x[None])[0]; yE = f(np.zeros((1, T, F)))[0]
        R = perm_shared(x, REFP*2*(m+1), np.random.default_rng(10_000+n), y0, yE)   # reference Shapley
        R2 = perm_shared(x, REFP*2*(m+1), np.random.default_rng(20_000+n), y0, yE)
        rows.append(dict(inst=n, method="Ref-noise", B=0, rel=relerr(R2,R), leak=0, ap=0, patk=0, gap=0))
        Oc = occlusion(x, y0)
        rows.append(dict(inst=n, method="Occlusion", B=m, rel=relerr(Oc,R), leak=leak(Oc), ap=ap_step(Oc), patk=patk(Oc), gap=complete_gap(Oc,y0,yE)))
        rows.append(dict(inst=n, method="Reference", B=REFP*2*(m+1), rel=0.0, leak=leak(R), ap=ap_step(R), patk=patk(R), gap=complete_gap(R,y0,yE)))
        for B in budgets:
            for name, fn in methods.items():
                for rep in range(REPS):
                    A = fn(x, B, np.random.default_rng(1000*n+rep+7*B), y0, yE)
                    rows.append(dict(inst=n, method=name, B=B, rep=rep, rel=relerr(A,R), leak=leak(A), ap=ap_step(A), patk=patk(A), gap=complete_gap(A,y0,yE)))
        print(f"inst {n} done, {time.time()-t0:.0f}s", flush=True)
    json.dump([{k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in r.items()} for r in rows], open(f"kshap_results_{I0}{'_ridge' if RIDGE>0 else ''}.json", "w"))
