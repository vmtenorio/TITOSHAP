"""exp_attribution_maps.py — persist FULL (T_o, T_i, F) attribution tensors for a handful of
instances, so attribution maps can be inspected visually and judged by a domain expert.

Motivation: our scalar faithfulness metrics (AUDC/AUIC, even in the per-output-step AOPCR
form) are structurally won by per-cell Occlusion, because the metric's perturbation operator
is exactly what Occlusion measures. Qualitative inspection of the attribution tensor is a
different and complementary kind of evidence, and on the ICU/AMR dataset it is how earlier
work with this cohort was assessed (a clinician judges whether the highlighted variables are
the plausible ones).

This script only COMPUTES and SAVES. All figures are produced by plot_attribution_maps.py,
which consumes these artifacts and never touches a model — per the project's experiment
conventions.

Run on CPU: the GPU path silently returned wrong per-output gradients (see
outputs/synth_tito/README_BUGGY_RUN.md).

Usage:  DS=synth python3 exp_attribution_maps.py
        DS=amr   N_INSTANCES=2 python3 exp_attribution_maps.py
"""
import os
import sys
import json
import pickle
import datetime
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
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

# 73 ICU/AMR feature names, copied verbatim from experiment.py so the saved artifact is
# self-describing and the plotting script needs no second source.
AMR_FEATURES = [
    'AMG', 'CAR', 'CF1', 'CF3', 'CF4',
    'Falta', 'GLI', 'LIN', 'LIP', 'MAC', 'NTI', 'OXA', 'PAP', 'PEN', 'POL',
    'QUI', 'SUL', 'hoursVM', 'acinet_pc', 'enterob_pc', 'enteroc_pc',
    'pseud_pc', 'staph_pc', 'stenot_pc', 'no_germ_pc',
    'n_pat_atb', 'n_pat_MR',
    'CAR_n', 'PAP_n', 'Falta_n', 'QUI_n',
    'OXA_n', 'PEN_n', 'CF3_n', 'GLI_n',
    'CF4_n', 'SUL_n', 'NTI_n', 'LIN_n',
    'AMG_n', 'MAC_n', 'CF1_n', 'POL_n',
    'LIP_n', 'IBL_n',
    # PROVISIONAL (2026-09-30): this list had 72 names for 73 columns. Column statistics
    # show cols 0-26 match and cols 46+ sit one to the right (col 46 is a 9-valued count =
    # n_pat_ttl; col 72 is a count = n_catheters). The missing name is in the *_n block;
    # the always-zero col 45 is the best guess. Replace once the true order is confirmed.
    'UNK_col45',
    'n_pat_ttl', 'posture_change',
    'insulin', 'nutr_art', 'sedation', 'relax', 'hep_fail',
    'renal_fail', 'coag_fail', 'hemo_fail',
    'resp_fail', 'multi_fail', 'n_transf',
    'vasoactive_drug', 'dosis_nems', 'hoursTracheo', 'hoursUlcer',
    'hoursHemo', 'C01_PIVC1', 'C01_PIVC2', 'C02_CVC_YD',
    'C02_CVC_SD', 'C02_CVC_SI', 'C02_CVC_FD',
    'C02_CVC_YI', 'C02_CVC_FI', 'n_catheters'
]

METHOD_KWARGS = {
    "App3": dict(lam_grid=(1e-3, 1e-2, 1e-1)),
    "App4": dict(rank=4, lr=5e-3, num_iter=1500),
    "IntGrad": dict(steps=50),
}


def load_synth():
    d = os.path.join(BASE, "data", "DATA_SYNTH")
    X = np.load(os.path.join(d, "X_te_norm.npy")).astype(np.float32)
    Y = np.load(os.path.join(d, "Y_te_seq.npy"))[:, :, 0]
    model = load_model(os.path.join(d, "model_synth_gru.keras"), compile=False)
    names = [f"f{i}" for i in range(X.shape[2])]
    # Ground truth is exact: y[n,t] = 1{ mean(X[n, t-w+1:t+1, important]) > 0 }
    gt = {"important_features": [0, 1], "causal_window_w": 3,
          "definition": "y[n,t] = 1{ mean(X[n, max(0,t-2):t+1, [0,1]]) > 0 }"}
    return X, Y, model, names, gt


def load_amr():
    import pandas as pd
    d = os.path.join(BASE, "data", "DATA_AMR")
    X = np.load(os.path.join(d, "X_te.npy")).astype(np.float32)
    y = pd.read_csv(os.path.join(d, "y_te.csv"))["label"].values.reshape(-1, 14)
    full = ~((X == 666).any(axis=2)).any(axis=1)
    model = load_model(os.path.join(BASE, "data", "DATA_AMR", "model_gru.keras"), compile=False)
    return X[full], y[full].astype(np.float32), model, AMR_FEATURES, None


def main():
    ds = os.environ.get("DS", "synth")
    n_inst = int(os.environ.get("N_INSTANCES", 2))
    # TUNED_HPARAMS: a tuned.json from sweep_hparams.py, overriding METHOD_KWARGS per method
    # (same convention as exp_real_tito.py). OUT_SUFFIX keeps tuned maps apart from defaults.
    tuned_path = os.environ.get("TUNED_HPARAMS", "")
    if tuned_path:
        with open(tuned_path) as fh:
            for m, kw in json.load(fh).items():
                METHOD_KWARGS[m] = {k: (tuple(v) if isinstance(v, list) else v)
                                    for k, v in kw.items()}
        print(f"[{ds}] applied tuned hyperparameters from {tuned_path}: {METHOD_KWARGS}")
    X, Y, model, names, gt = (load_synth() if ds == "synth" else load_amr())
    T, F = X.shape[1], X.shape[2]
    mu_f = X.mean(axis=(0, 1)).astype(np.float32)

    # Pick instances whose OUTPUT actually varies over time — a flat-output instance cannot
    # show anything about temporal attribution. Prefer the most time-varying ones.
    p = np.squeeze(model.predict(X, verbose=0))
    rng_span = p.max(axis=1) - p.min(axis=1)
    order = np.argsort(rng_span)[::-1]
    chosen = [int(i) for i in order[:n_inst]]
    print(f"[{ds}] chosen instances {chosen} with prediction ranges "
          f"{[round(float(rng_span[i]), 3) for i in chosen]}")

    out_dir = os.path.join(BASE, "outputs", f"attrmaps_{ds}" + os.environ.get("OUT_SUFFIX", ""))
    os.makedirs(out_dir, exist_ok=True)

    store = {}
    for idx in chosen:
        x_np = X[idx].astype(np.float32)
        per_method = {}
        for m in mt.METHOD_NAMES:
            kw = METHOD_KWARGS.get(m, {})
            full, agg = mt.method_cell_attr(m, x_np, model, T, F, mu_f=mu_f,
                                            label_vec=Y[idx], rng=np.random.RandomState(idx),
                                            **kw)
            per_method[m] = np.asarray(full, dtype=np.float32)
            print(f"  [{ds}] idx={idx} {m} done", flush=True)
        mt.assert_methods_distinct(per_method)
        store[idx] = {
            "x": x_np,
            "label": np.asarray(Y[idx], dtype=np.float32),
            "pred": np.asarray(mt._predict_seq(model, x_np), dtype=np.float32),
            "attr": per_method,
        }

    meta = {
        "experiment_id": f"attrmaps_{ds}" + os.environ.get("OUT_SUFFIX", ""),
        "tuned_hparams_path": tuned_path or None,
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": SEED, "dataset": ds, "T": T, "F": F,
        "instances": chosen,
        "prediction_range": {int(i): float(rng_span[i]) for i in chosen},
        "feature_names": names,
        "ground_truth": gt,
        "methods": list(mt.METHOD_NAMES),
        "method_kwargs": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv)
                              for kk, vv in v.items()} for k, v in METHOD_KWARGS.items()},
        "masking_baseline": "per-feature mean mu_f of the test split",
        "note": ("Full (T_o, T_i, F) attribution tensors for qualitative inspection. "
                 "Computed on CPU. attr[m] is |attribution|, not signed."),
    }
    with open(os.path.join(out_dir, "results.pkl"), "wb") as fh:
        pickle.dump({"metadata": meta, "instances": store}, fh)
    # JSON mirror without the bulky tensors, so the artifact stays interoperable.
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump({"metadata": meta,
                   "shapes": {str(i): {m: list(v.shape) for m, v in d["attr"].items()}
                              for i, d in store.items()}}, fh, indent=2)
    print(f"[{ds}] saved -> {out_dir}/results.pkl (+ results.json)")


if __name__ == "__main__":
    main()
