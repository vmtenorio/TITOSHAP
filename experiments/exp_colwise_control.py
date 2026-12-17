"""
exp_colwise_control.py — control for the "whole-column confound" (2026-10-01 scorecard).

QUESTION. TITO-KS (App1) ranks whole feature columns: its attribution is equal for every
input step t'. Under ffill/road a fully deleted column cannot be imputed, so KS scores about
the same under every operator, while cell-level methods get WORSE under imputation. Is KS's
win on HAPT/sepsis attribution quality, or is it operator x ranking-structure?

FACT (verified here, see check_app1_equals_col_loo): with the full coalition included, App1's
min-norm solution splits S_f = y_full - y_{-f} equally over the T steps, so App1 = column
Occlusion / T (same ranking), i.e. it IS feature-column Occlusion. So the literal control
"column-wise Occlusion" equals KS. The informative controls keep KS's ranking STRUCTURE
(equal score over t') but change the information behind it:

  KS             App1 as in the main runs (re-scored, must reproduce the stored AUDC).
  Occ_cell       cell-level Occlusion (reference, as in the main runs).
  Occ_colagg     mean_t' |cell occlusion| per feature, broadcast over t'. Cell-level
                 information, column structure.
  Occ_colfirst   features ordered by Occ_colagg, but cells WITHIN a column ordered by their
                 own cell occlusion (hierarchical). Same column order as Occ_colagg, but it
                 removes the arbitrary "earliest t' first" tie-break inside a column.
  Random_col     random score per feature, broadcast over t' (structure, no information).
  IntGrad_colagg (optional, IG=1) mean_t' of per-output IntGrad, broadcast over t'.

READING. If Occ_colagg / Random_col match KS, KS's AUDC is a structure artifact. If KS beats
Random_col and Occ_colagg is not better than KS, the column ranking carries real signal.

Plots/analysis consume saved artifacts only (analyze_colwise_control.py).
Usage:  DS=hapt python exp_colwise_control.py     (DS in hapt|sepsis|mimic_os)
Env:    N_EXPLAIN (default: all instances of the main run), IG=1 to add IntGrad_colagg.
"""
import os, sys, json, pickle, datetime, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only (GPU gradient bug)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import numpy as np
from tensorflow.keras.models import load_model
import metrics_tito as mt
from exp_real_tito import CONFIGS, SEED, STEP_PCT

OPS = ("mean", "ffill", "road")
STRIDE = {"hapt": 8}
RUN_IG = os.environ.get("IG", "0") == "1"


def _bcast(feat_score, T, T_o):
    """(F,) -> (T_o, T, F), equal over t' and t_o."""
    return np.tile(feat_score[None, None, :], (T_o, T, 1))


def _hier_full(col_score, cell_score, T_o):
    """Order by column score first, then by cell score inside a column. Rank-transform so
    that the lexical order is exact: key = col_rank * (T*F+1) + within-col cell rank."""
    T, F = cell_score.shape
    col_rank = np.argsort(np.argsort(col_score, kind="stable"), kind="stable")      # (F,)
    key = np.zeros((T, F))
    for f in range(F):
        within = np.argsort(np.argsort(cell_score[:, f], kind="stable"), kind="stable")
        key[:, f] = col_rank[f] * (T + 1) + within
    return np.tile(key[None], (T_o, 1, 1)).astype(np.float64)


def check_app1_equals_col_loo(x, model, T, F, mu_f):
    """App1 (pinv solve) == |y_full - y_{-f}| / T broadcast over t'. Returns max abs diff."""
    full, _ = mt.method_cell_attr("App1", x, model, T, F, mu_f=mu_f)
    p0 = mt._predict_seq(model, x)
    var = np.repeat(x[None], F, axis=0)
    for f in range(F):
        var[f, :, f] = mu_f[f]
    pf = mt._batch_predict_seqs(model, var)                       # (F, T_o)
    col = np.abs(p0[None, :] - pf).T                              # (T_o, F)
    ref = np.tile(col[:, None, :], (1, T, 1)) / T   # min-norm splits S_f equally over T cells
    return float(np.abs(full - ref).max())


def main():
    ds = os.environ["DS"]
    cfg = CONFIGS[ds]
    T, F = cfg["T"], cfg["F"]
    data_dir = os.path.join(BASE, "data", cfg["dir"])
    main_json = os.path.join(BASE, "outputs", f"{ds}_tito", "results.json")
    with open(main_json) as fh:
        main_res = json.load(fh)
    idxs = main_res["metadata"]["sample_indices"]
    n_ex = int(os.environ.get("N_EXPLAIN", len(idxs)))
    idxs = idxs[:n_ex]
    stride = int(main_res["metadata"].get("t_o_stride", STRIDE.get(ds, 1)))

    X_te = np.load(os.path.join(data_dir, "X_te_norm.npy")).astype(np.float32)
    model = load_model(os.path.join(data_dir, cfg["model"]), compile=False)
    mu_f = X_te.mean(axis=(0, 1)).astype(np.float32)
    mu_cell = np.tile(mu_f[None, :], (T, 1))

    names = ["KS", "Occ_cell", "Occ_colagg", "Occ_colfirst", "Random_col"] + \
            (["IntGrad_colagg"] if RUN_IG else [])
    scores = {m: {f"audc_{op}": [] for op in OPS} for m in names}
    ks_repro = {op: [] for op in OPS}
    chk = []

    print(f"[{ds}] colwise control on {len(idxs)} instances, stride={stride}, IG={RUN_IG}", flush=True)
    for i, idx in enumerate(idxs):
        x = X_te[idx]
        if i == 0:
            chk.append(check_app1_equals_col_loo(x, model, T, F, mu_f))
            print(f"[{ds}] max|App1 - column Occlusion| = {chk[0]:.2e}", flush=True)
        # same RNG construction as exp_real_tito.py so Random-type draws are comparable
        rng = np.random.RandomState(SEED * 10_000 + idx + 1)
        full_ks, _ = mt.method_cell_attr("App1", x, model, T, F, mu_f=mu_f)
        full_oc, agg_oc = mt.method_cell_attr("Occlusion", x, model, T, F, mu_f=mu_f)
        T_o = full_oc.shape[0]
        col_oc = agg_oc.mean(axis=0)                                  # (F,)
        fulls = {
            "KS": full_ks,
            "Occ_cell": full_oc,
            "Occ_colagg": _bcast(col_oc, T, T_o),
            "Occ_colfirst": _hier_full(col_oc, agg_oc, T_o),
            "Random_col": _bcast(rng.uniform(0, 1, size=F), T, T_o),
        }
        if RUN_IG:
            full_ig, _ = mt.method_cell_attr("IntGrad", x, model, T, F, mu_f=mu_f, steps=50)
            fulls["IntGrad_colagg"] = _bcast(full_ig.mean(axis=(0, 1)), T, T_o)
        seed = SEED * 10_000 + int(idx)       # identical to the main run's metric_seed
        for m in names:
            for op in OPS:
                a, _ = mt.audc_auic_per_output_step_op(
                    x, model, T, F, mu_cell, fulls[m], step_pct=STEP_PCT, op=op,
                    seed=seed, t_o_stride=stride)
                scores[m][f"audc_{op}"].append(a)
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  [{ds}] {i+1}/{len(idxs)}", flush=True)

    # Reproduction check: KS re-scored here vs KS stored by the main run (App1), same seeds.
    repro = {}
    for op in OPS:
        stored = np.asarray(main_res["raw"]["App1"][f"audc_{op}"][:len(idxs)])
        mine = np.asarray(scores["KS"][f"audc_{op}"])
        repro[op] = float(np.abs(stored - mine).max())
    print(f"[{ds}] KS reproduction max|diff| vs stored App1: {repro}", flush=True)

    out_dir = os.path.join(BASE, "outputs", "colwise_control", ds)
    os.makedirs(out_dir, exist_ok=True)
    meta = {
        "experiment_id": f"colwise_control_{ds}", "timestamp": datetime.datetime.now().isoformat(),
        "seed": SEED, "dataset": ds, "source_run": main_json, "sample_indices": idxs,
        "t_o_stride": stride, "deletion_ops": list(OPS), "step_pct": STEP_PCT,
        "app1_equals_column_occlusion_maxdiff": chk[0], "ks_reproduction_maxdiff": repro,
        "ig_included": RUN_IG, "methods": names,
        "note": "Control for the whole-column confound; see exp_colwise_control.py docstring.",
    }
    res = {"metadata": meta, "raw": scores}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    with open(os.path.join(out_dir, "results.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    print(f"[{ds}] saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
