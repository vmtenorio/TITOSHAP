"""Regression test for the full-coalition fix (2026-10-01).

Every TITO-SHAP solver used to omit the unmasked input from its coalition set, so pinv
returned a minimum-norm solution with an arbitrary per-output-step offset. This checks:
  1. local accuracy: sum of cell attributions + bias == y_full, per output step
     (App1/KS, App1_cell/KSc, App2/CAU, the get_YX least-squares used by App3/App4);
  2. KSc and CAUc equal Occlusion (|y_full - y_{-j}|) on every causal cell;
  3. the deletion metric scores KSc and Occlusion identically (deterministic ties).

Run CPU-only:  CUDA_VISIBLE_DEVICES="" python3 test_solvers.py
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import torch
import tensorflow as tf

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'titoshap'))
import TITOSHAP
import metrics_tito as mt

D = os.path.join(os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "DATA_SYNTH")
model = tf.keras.models.load_model(os.path.join(D, "model_synth_gru.keras"))
X_te = np.load(os.path.join(D, "X_te_norm.npy")).astype(np.float32)
T, F = X_te.shape[1:]
mu_f = X_te.reshape(-1, F).mean(0)
TOL = 1e-4


def check(name, err):
    status = "OK  " if err < TOL else "FAIL"
    print(f"[{status}] {name:45s} max err = {err:.2e}")
    return err < TOL


ok = True
for n in range(2):
    x = X_te[n]
    Xt = torch.tensor(x)
    y_full = mt._predict_seq(model, x)[:T]

    phi = TITOSHAP.TITOSHAP_App1(Xt, model, T, F, mask_value=mu_f).numpy()
    ok &= check(f"[{n}] KS   local accuracy", np.abs(phi.sum(1) - y_full).max())

    phi = TITOSHAP.TITOSHAP_App1_cell_by_cell(Xt, model, T, F, mask_value=mu_f).numpy()
    ok &= check(f"[{n}] KSc  local accuracy", np.abs(phi.sum(1) - y_full).max())

    phis = TITOSHAP.TITOSHAP_App2(Xt, model, T, F, mask_value=mu_f)
    err = max(abs(float(p.sum()) - y_full[t]) for t, p in enumerate(phis))
    ok &= check(f"[{n}] CAU  local accuracy", err)

    Y, Xm = TITOSHAP.get_YX(Xt, model, T, F, mask_value=mu_f)
    phi = (Y @ torch.linalg.pinv(Xm)).numpy()
    ok &= check(f"[{n}] get_YX (App3/App4 system) local accuracy", np.abs(phi.sum(1) - y_full).max())

    occ, _ = mt._attr_kernelshap_cell(x, model, T, F, mu_f=mu_f)
    ksc, _ = mt._attr_app1_cell(x, model, T, F, mu_f=mu_f)
    cauc, _ = mt._attr_app2_cell(x, model, T, F, mu_f=mu_f)
    causal = np.tril(np.ones((occ.shape[0], T)))[:, :, None].astype(bool)
    ok &= check(f"[{n}] KSc  == Occlusion", np.abs(ksc - occ).max())
    # The pinv solve the paper writes down must agree with the closed form used above.
    phi = TITOSHAP.TITOSHAP_App1_cell_by_cell(Xt, model, T, F, mask_value=mu_f).numpy()
    ok &= check(f"[{n}] KSc pinv solve == closed form", np.abs(np.abs(phi[:, :T*F]).reshape(-1, T, F) - occ[:phi.shape[0]]).max())
    ok &= check(f"[{n}] CAUc == Occlusion (causal cells)", np.abs((cauc - occ) * causal).max())

    # Deletion metric must not depend on sub-tolerance differences (tie-breaking fix).
    mu_cell = np.tile(mu_f, (T, 1))
    for op in ["mean", "ffill", "road"]:
        a = mt.audc_auic_per_output_step_op(x, model, T, F, mu_cell, ksc, op=op)
        b = mt.audc_auic_per_output_step_op(x, model, T, F, mu_cell, occ, op=op)
        ok &= check(f"[{n}] AUDC/AUIC {op:5s} KSc == Occlusion", max(abs(a[0]-b[0]), abs(a[1]-b[1])))

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
