"""
exp_kshap_shared_causal.py -- test of the claim "shared, sampled, causal KernelSHAP gives true Shapley
values, Leak 0, exact completeness, and beats Occlusion / IG on ground-truth recovery".

Stages (python exp_kshap_shared_causal.py <stage>):
  validate : tiny-game exact validation + efficiency / leak checks on the real synthetic model
  synth    : (1) existing synthetic benchmark (data/DATA_SYNTH), N instances, same instance/seed convention
  int      : (2) SYNTH-INT-local interaction synthetic (data/DATA_SYNTH_INT)
  exact    : (3) exact-Shapley error on a d=14 problem (data/DATA_SYNTH_INT_SMALL)
Outputs: outputs/kshap_shared_causal/<stage-id>/results.{pkl,json}.  Tables/tests are produced by
analysis/report_kshap_shared.py from those artifacts only.
Hard rules: CPU only, <= KSH_THREADS (default 8) threads.
"""
import os, sys, json, pickle, time, datetime, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
NTHR = int(os.environ.get("KSH_THREADS", 8))
assert NTHR <= 8
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = str(NTHR)
warnings.filterwarnings("ignore")
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE + "/titoshap"); sys.path.insert(0, BASE + "/experiments")
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(NTHR)
tf.config.threading.set_inter_op_parallelism_threads(1)
from tensorflow.keras.models import load_model
import metrics_tito as mt
import shared_kshap as sk

SEED = 42
OUT_ROOT = BASE + "/outputs/kshap_shared_causal"
STEP_PCT = 0.05
OPS = ("mean", "ffill", "road")


def save(out_id, results):
    d = os.path.join(OUT_ROOT, out_id)
    os.makedirs(d, exist_ok=True)
    pickle.dump(results, open(d + "/results.pkl", "wb"))
    json.dump(results, open(d + "/results.json", "w"), indent=1, default=lambda o: o.tolist()
              if hasattr(o, "tolist") else str(o))
    print("saved ->", d)


def meta(extra):
    m = dict(timestamp=datetime.datetime.now().isoformat(), seed=SEED, commit_hash=None,
             threads=NTHR, device="cpu", conventions=(
                 "masking baseline mu_f=per-feature mean of X_te_norm; h_X(z)=z*X+(1-z)*B; players = T_i*F cells "
                 "t-major (j=t*F+f); budgets are TOTAL model evaluations incl. the 2 endpoints y(B),y(X); "
                 "recovery/deletion metrics use |Phi| exactly as metrics_tito does"))
    m.update(extra)
    return m


# ==============================================================================================
# stage: validate
# ==============================================================================================

def make_game(T=4, F=2, seed=0):
    """Random causal nonlinear game with interactions; v_t depends only on cells t' <= t."""
    r = np.random.RandomState(seed)
    d = T * F
    w1 = r.randn(T, d); Wq = r.randn(T, d, d) * 0.5
    for t in range(T):
        w1[t, (t + 1) * F:] = 0; Wq[t, (t + 1) * F:, :] = 0; Wq[t, :, (t + 1) * F:] = 0

    def v(Z):
        Zf = Z.astype(float)
        lin = Zf @ w1.T
        quad = np.einsum("ki,tij,kj->kt", Zf, Wq, Zf)
        return np.tanh(lin + quad) + 0.3 * np.sin(2 * lin)
    return v, d


def brute_force_shapley_perm(v, d):
    import itertools
    tab = v(sk.all_coalitions(d))                         # (2^d, T_o), bit i <-> player i
    Phi = np.zeros((tab.shape[1], d)); n = 0
    for perm in itertools.permutations(range(d)):
        mask = 0; prev = tab[0]
        for p in perm:
            mask |= 1 << p
            Phi[:, p] += tab[mask] - prev; prev = tab[mask]
        n += 1
    return Phi / n


def stage_validate():
    out = {"metadata": meta({"stage": "validate"})}
    T, F = 4, 2
    v, d = make_game(T, F, seed=1)
    tab = v(sk.all_coalitions(d))
    t0 = time.time()
    bf = brute_force_shapley_perm(v, d)
    out["tiny_game"] = {"d": d, "T_o": T, "brute_force_seconds": time.time() - t0}
    ex = sk.exact_shapley_from_table(tab)
    out["tiny_game"]["table_formula_vs_permutation_bruteforce_maxabs"] = float(np.abs(ex - bf).max())
    Zall = sk.all_coalitions(d); y0, y1 = tab[0], tab[-1]
    for causal in (False, True):
        P = sk.solve_rows(Zall, tab, y0, y1, F, causal=causal, weights="exact")
        out["tiny_game"][f"enumerated_2^d_{'causal' if causal else 'noncausal'}_vs_bruteforce_maxabs"] = float(np.abs(P - bf).max())
        out["tiny_game"][f"enumerated_2^d_{'causal' if causal else 'noncausal'}_efficiency_maxabs"] = float(np.abs(P.sum(1) - (y1 - y0)).max())
    Pc = sk.solve_rows(Zall, tab, y0, y1, F, causal=True, weights="exact")
    out["tiny_game"]["causal_future_cells_exactly_zero"] = bool(all(
        np.all(Pc[t, (t + 1) * F:] == 0) for t in range(T)))
    out["tiny_game"]["brute_force_future_cells_abs_max"] = float(max(
        np.abs(bf[t, (t + 1) * F:]).max() for t in range(T - 1)))
    # sampled estimator: error vs K (with replacement, importance weights), several seeds
    conv = {}
    for prop in ("kernel", "uniform"):
        for causal in (False, True):
            for K in (16, 64, 256, 1024, 4096, 16384):
                errs, effs = [], []
                for s in range(20):
                    rng = np.random.RandomState([SEED, s, K])
                    Z = sk.sample_coalitions(d, K, rng, prop, paired=True)
                    Y = v(Z)
                    P = sk.solve_rows(Z, Y, y0, y1, F, causal=causal, proposal=prop)
                    errs.append(np.linalg.norm(P - bf) / np.linalg.norm(bf))
                    effs.append(np.abs(P.sum(1) - (y1 - y0)).max())
                conv[f"{prop}|{'causal' if causal else 'noncausal'}|K={K}"] = dict(
                    rel_err_mean=float(np.mean(errs)), rel_err_std=float(np.std(errs)), eff_maxabs=float(np.max(effs)))
    out["tiny_game"]["sampled_convergence"] = conv
    print(json.dumps(out["tiny_game"], indent=1)[:3000])

    # ---- real model: efficiency, leak, timing ----
    DD = BASE + "/data/DATA_SYNTH"
    X = np.load(DD + "/X_te_norm.npy").astype(np.float32); model = load_model(DD + "/model_synth_gru.keras", compile=False)
    Tn, Fn = 20, 10; mu = np.tile(X.mean((0, 1)), (Tn, 1)).astype(np.float32); x = X[0]
    d2 = Tn * Fn
    f_x = mt._predict_seq(model, x); f_b = mt._predict_seq(model, mu)
    real = {}
    for causal in (False, True):
        for prop in ("kernel", "uniform"):
            for mult in (1, 5, 20):
                E = mult * (d2 + 1)
                t0 = time.time()
                Phi, nev = sk.shared_kshap(model, x, mu, E, np.random.RandomState(0), causal, prop)
                dt = time.time() - t0
                full = np.abs(Phi).reshape(Tn, Tn, Fn)
                real[f"{'causal' if causal else 'noncausal'}|{prop}|{mult}x"] = dict(
                    n_evals=nev, seconds=dt,
                    eff_vs_independent_forward_maxabs=float(np.abs(Phi.sum(1) - (f_x - f_b)).max()),
                    leak=float(mt.acausal_leakage(full)))
    out["real_model_instance0"] = real
    print(json.dumps(real, indent=1))
    save("validation", out)


# ==============================================================================================
# stages synth / int : ground-truth recovery + deletion
# ==============================================================================================

def attr_metrics(x, model, T, F, mu_cell, full, gt_pt, gt_agg, metric_seed, ops=OPS):
    r = {}
    rp = mt.recovery_per_output_step(full, gt_pt)
    r["pstep_prec_k"], r["pstep_ap"], r["pstep_spearman"] = rp["prec_k"], rp["ap"], rp["spearman"]
    ra = mt.recovery_aggregated(full.mean(0), gt_agg)
    r["agg_prec_k"], r["agg_ap"] = ra["prec_k"], ra["ap"]
    r["leak"] = mt.acausal_leakage(full)
    for op in ops:
        a, _ = mt.audc_auic_per_output_step_op(x, model, T, F, mu_cell, full, step_pct=STEP_PCT, op=op, seed=metric_seed)
        r[f"audc_{op}"] = a
    return r


def stage_recovery(data_dir, out_id, model_file, N, S, mults, extra_meta, T=20, F=10):
    X = np.load(data_dir + "/X_te_norm.npy").astype(np.float32)
    gt_pt = np.load(data_dir + "/gt_mask_per_tout.npy").astype(np.float32)
    gt_agg = np.load(data_dir + "/gt_mask_agg.npy").astype(np.float32)
    model = load_model(data_dir + "/" + model_file, compile=False)
    bm = json.load(open(data_dir + "/build_meta.json"))
    mu_f = X.mean(axis=(0, 1)).astype(np.float32); mu_cell = np.tile(mu_f[None], (T, 1))
    explain_idx = np.sort(np.random.RandomState(SEED).choice(len(X), size=min(N, len(X)), replace=False))
    d = T * F
    budgets = {m: m * (d + 1) for m in mults}
    variants = [("SKc-unif", True, "uniform"), ("SKc-kern", True, "kernel"), ("KSnc-kern", False, "kernel")]
    base_methods = {"Occlusion": {}, "IntGrad": {"steps": 50}, "GradxInput": {}, "WinTSR": {},
                    "App1": {}, "App2": {}}      # App1 = TITO-SHAP-KS, App2 = TITO-SHAP-CAU
    names = list(base_methods) + [f"{v[0]}@{m}x" for v in variants for m in mults]
    raw = {n: {} for n in names}
    secs = {n: [] for n in names}; evals = {}
    eff = {n: [] for n in names if n.split("@")[0] in [v[0] for v in variants]}
    t_start = time.time()
    part = os.path.join(OUT_ROOT, out_id, "partial.pkl")
    n_done = 0
    if os.path.exists(part):                       # resume after a kill (jobs share the machine)
        st = pickle.load(open(part, "rb"))
        if st["key"] == (N, S, tuple(mults)):
            raw, secs, eff, evals, n_done = st["raw"], st["secs"], st["eff"], st["evals"], st["n_done"]
            print(f"[{out_id}] resuming after {n_done} instances", flush=True)
    for i, idx in enumerate(explain_idx):
        if i < n_done:
            continue
        idx = int(idx); x = X[idx]; mseed = SEED * 10_000 + idx
        rng_b = np.random.RandomState(mseed)
        fx = mt._predict_seq(model, x); fb = mt._predict_seq(model, mu_cell)

        def push(n, rec):
            for k, vv in rec.items():
                raw[n].setdefault(k, []).append(vv)
        for m, kw in base_methods.items():
            t0 = time.time()
            full, _ = mt.method_cell_attr(m, x, model, T, F, mu_f=mu_f, label_vec=None, rng=rng_b, **kw)
            secs[m].append(time.time() - t0)
            push(m, attr_metrics(x, model, T, F, mu_cell, full, gt_pt, gt_agg, mseed))
        for vi, (vn, causal, prop) in enumerate(variants):
            for mi, m in enumerate(mults):
                n = f"{vn}@{m}x"; recs = []; ts = []; es = []
                for r in range(S):
                    rng = np.random.RandomState([SEED, idx, vi, mi, r])
                    t0 = time.time()
                    Phi, nev = sk.shared_kshap(model, x, mu_cell, budgets[m], rng, causal, prop)
                    ts.append(time.time() - t0); evals[n] = nev
                    es.append(float(np.abs(Phi.sum(1) - (fx - fb)).max()))
                    recs.append(attr_metrics(x, model, T, F, mu_cell, np.abs(Phi).reshape(T, T, F), gt_pt, gt_agg, mseed))
                # store per-instance (S,) arrays per metric
                for k in recs[0]:
                    raw[n].setdefault(k, []).append([rr[k] for rr in recs])
                secs[n].append(float(np.mean(ts))); eff[n].append(max(es))
        os.makedirs(os.path.dirname(part), exist_ok=True)
        pickle.dump(dict(key=(N, S, tuple(mults)), raw=raw, secs=secs, eff=eff, evals=evals, n_done=i + 1), open(part + ".tmp", "wb"))
        os.replace(part + ".tmp", part)
        if True:
            print(f"[{out_id}] instance {i+1}/{len(explain_idx)} idx={idx} elapsed={time.time()-t_start:.0f}s", flush=True)
    evals.update({"Occlusion": d + 1, "WinTSR": d + 1 + T, "App1": 1 + F, "App2": 1 + F,
                  "IntGrad": 50 * T + 0, "GradxInput": 0})
    res = dict(metadata=meta(dict(
        stage=out_id, dataset_dir=data_dir, dataset_build_meta=bm, N=len(explain_idx), S_sampling_seeds=S,
        budget_multipliers=list(mults), budgets_total_evals=budgets, d=d, deletion_ops=list(OPS),
        step_pct=STEP_PCT, variants={v[0]: dict(causal=v[1], proposal=v[2], paired=True) for v in variants},
        seed_convention="instances: RandomState(42).choice sorted (as exp_synth_tito.py); metric seed 42*10000+idx; "
                           "sampling RandomState([42, idx, variant, budget_index, r])",
        evals_notes="evals = model forward passes (IG: 50 steps x T_o backward passes, counted as 50*T_o gradient evals)",
        **extra_meta)),
        explain_idx=[int(i) for i in explain_idx], raw=raw, seconds_per_instance=secs, n_evals=evals,
        efficiency_maxabs_vs_independent_forward=eff)
    save(out_id, res)


# ==============================================================================================
# stage exact
# ==============================================================================================

def stage_exact(N=20, R=10, budgets=(15, 75, 300, 1000)):
    data_dir = BASE + "/data/DATA_SYNTH_INT_SMALL"
    X = np.load(data_dir + "/X_te_norm.npy").astype(np.float32)
    model = load_model(data_dir + "/model_synthint_gru.keras", compile=False)
    bm = json.load(open(data_dir + "/build_meta.json")); T, F = bm["T"], bm["F"]; d = T * F
    mu_f = X.mean(axis=(0, 1)).astype(np.float32); mu_cell = np.tile(mu_f[None], (T, 1))
    idxs = np.sort(np.random.RandomState(SEED).choice(len(X), size=N, replace=False))
    Zall = sk.all_coalitions(d)
    cfgs = [("SKc-unif", True, "uniform"), ("SKc-kern", True, "kernel"),
            ("KSnc-unif", False, "uniform"), ("KSnc-kern", False, "kernel")]
    names = [c[0] for c in cfgs] + ["Perm"]
    err = {f"{n}@{b}": np.zeros((N, R)) for n in names for b in budgets}
    errmax = {k: np.zeros((N, R)) for k in err}
    leak = {k: np.zeros((N, R)) for k in err}
    sec = {f"{n}@{b}": np.zeros((N, R)) for n in names for b in budgets}
    occ_err = np.zeros(N); exact_all = []
    for i, idx in enumerate(idxs):
        x = X[int(idx)]
        t0 = time.time()
        tab = sk.predict_masked(model, x, mu_cell, Zall, batch=4096)
        ex = sk.exact_shapley_from_table(tab); exact_all.append(ex)
        norm = np.linalg.norm(ex)
        # Occlusion (signed LOO) for reference, cost d+1
        y1 = tab[-1]; loo = np.stack([y1 - tab[(2 ** d - 1) ^ (1 << j)] for j in range(d)], 1)
        occ_err[i] = np.linalg.norm(loo - ex) / norm
        causal_mask = (np.arange(T)[None, :] <= np.arange(T)[:, None]).repeat(F, 1)   # (T_o, d) True where causal
        for bi, b in enumerate(budgets):
            for r in range(R):
                for ci, (n, causal, prop) in enumerate(cfgs):
                    rng = np.random.RandomState([SEED, int(idx), ci, bi, r])
                    ts = time.time(); Phi, _ = sk.shared_kshap(model, x, mu_cell, b, rng, causal, prop); dt = time.time() - ts
                    k = f"{n}@{b}"
                    err[k][i, r] = np.linalg.norm(Phi - ex) / norm; errmax[k][i, r] = np.abs(Phi - ex).max()
                    leak[k][i, r] = np.abs(Phi[~causal_mask]).sum() / max(np.abs(Phi).sum(), 1e-12); sec[k][i, r] = dt
                rng = np.random.RandomState([SEED, int(idx), 9, bi, r])
                ts = time.time(); Phi, _ = sk.permutation_shapley(model, x, mu_cell, b, rng); dt = time.time() - ts
                k = f"Perm@{b}"
                err[k][i, r] = np.linalg.norm(Phi - ex) / norm; errmax[k][i, r] = np.abs(Phi - ex).max()
                leak[k][i, r] = np.abs(Phi[~causal_mask]).sum() / max(np.abs(Phi).sum(), 1e-12); sec[k][i, r] = dt
        print(f"[exact] instance {i+1}/{N} idx={int(idx)} ({time.time()-t0:.1f}s)", flush=True)
    res = dict(metadata=meta(dict(
        stage="exact", dataset_dir=data_dir, dataset_build_meta=bm, N=N, R_sampling_seeds=R, budgets_total_evals=list(budgets),
        d=d, T=T, F=F, exact_cost_evals=2 ** d, error_metric="||Phi_hat - Phi_exact||_F / ||Phi_exact||_F over (T_o, d)",
        configs={c[0]: dict(causal=c[1], proposal=c[2]) for c in cfgs},
        permutation="antithetic (reverse) permutations; n_perm=(budget-2)//(d-1) so budget may be slightly under-used; at budget 15 with d=14 this is a single permutation",
        occlusion_cost_evals=d + 1)),
        explain_idx=[int(i) for i in idxs], rel_err=err, maxabs_err=errmax, leak_share=leak, seconds=sec,
        occlusion_rel_err=occ_err, exact_phi=np.stack(exact_all))
    save("exact", res)


if __name__ == "__main__":
    st = sys.argv[1]
    N = int(os.environ.get("KSH_N", 50)); S = int(os.environ.get("KSH_S", 5))
    mults = tuple(int(m) for m in os.environ.get("KSH_MULTS", "1,5,20").split(","))
    if st == "validate":
        stage_validate()
    elif st == "synth":
        stage_recovery(BASE + "/data/DATA_SYNTH", "synth", "model_synth_gru.keras", N, S, mults, {})
    elif st == "int":
        stage_recovery(BASE + "/data/DATA_SYNTH_INT", "synth_int_local", "model_synthint_gru.keras",
                       N, S, mults, {"generator": "data_prep/build_synth_int.py"})
    elif st == "exact":
        stage_exact(N=int(os.environ.get("KSH_N", 20)), R=int(os.environ.get("KSH_R", 10)))
    else:
        raise SystemExit("unknown stage")
