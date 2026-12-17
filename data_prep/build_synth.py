"""
build_synth.py — Genuine TITO synthetic dataset builder.

Design (per the dataset contract in README.md): the per-timestep OUTPUT label must vary across
output steps within an instance, as an EXACT, known causal function of a
sliding window of specific input (feature, timestep) cells. This gives a
time-resolved ground-truth attribution mask that a later SHAP-recovery metric
script can score against (Precision@K / AP / Spearman), separately for each
output timestep.

Label definition (causal, uses only past+current inputs at each output step):
    IMP_F = {0, 1}          important features
    w     = 3               causal window length
    y[n, t] = 1{ mean( X[n, max(0, t-w+1) : t+1, IMP_F] ) > 0 }

Because the window slides with t, the label switches on/off across the T
output steps for (almost) every instance -> label_varies_frac ~= 1.0. This is
the key structural difference from an earlier single-output design,
which computed one scalar label from a fixed window and broadcast
(`np.tile`) it to every output step (label_varies_frac = 0, INVALID per
an earlier single-output design).

Ground truth for output step t: input cells (s, f) with f in IMP_F and
s in [max(0, t-w+1), t]. Saved both:
  - gt_mask_per_tout.npy, shape (T_out, T_in, F): mask[t_out, s, f] = 1 iff
    (s, f) causally drives y[:, t_out].
  - gt_mask_agg.npy, shape (T_in, F): union (max) over t_out of the per-t_out
    masks — i.e. which input cells matter for ANY output step.

Artifacts saved to data/DATA_SYNTH/ per the dataset contract in README.md.
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import json
import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Config ───────────────────────────────────────────────────────────────────
N, T, F = 1000, 20, 10
IMP_F = [0, 1]          # important features (ground-truth causal drivers)
W = 3                   # causal window length

OUT_DIR = os.path.join(BASE, "data", "DATA_SYNTH")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_DEFINITION = (
    f"y[n,t] = 1{{ mean(X[n, max(0,t-{W}+1):t+1, {IMP_F}]) > 0 }} — causal sliding-window "
    f"threshold on features {IMP_F} over the trailing w={W} timesteps (truncated at the "
    f"start of the sequence); uses only inputs up to and including t."
)
SOURCE = "synthetic, generated in-repo by data_prep/build_synth.py (no external data)."

# ── 1. Generate temporal input ───────────────────────────────────────────────
print("[build_synth] Generating temporal input X ~ N(0,1) ...")
rng = np.random.RandomState(SEED)
X_raw = rng.randn(N, T, F).astype(np.float32)

# Sanity: confirm input genuinely varies over T (not repeated rows).
row_diffs = np.abs(np.diff(X_raw, axis=1)).mean()
print(f"[build_synth] mean |X[:,t+1]-X[:,t]| = {row_diffs:.4f} (should be >> 0)")
assert row_diffs > 0.1, "Input X does not vary over time — aborting."

# ── 2. Per-timestep causal label ─────────────────────────────────────────────
print("[build_synth] Computing per-timestep causal labels ...")
Y_lab = np.zeros((N, T), dtype=np.float32)
for t in range(T):
    lo = max(0, t - W + 1)
    window = X_raw[:, lo:t + 1, :][:, :, IMP_F]      # (N, len<=W, |IMP_F|)
    m = window.mean(axis=(1, 2))                      # (N,)
    Y_lab[:, t] = (m > 0).astype(np.float32)

Y_seq = Y_lab[..., np.newaxis].astype(np.float32)     # (N, T, 1)

# ── 3. TITO gate check (must pass before doing anything else) ───────────────
varies = (Y_lab[:, 1:] != Y_lab[:, :-1]).any(1)
label_varies_frac_full = float(varies.mean())
print(f"[build_synth] label_varies_frac (full dataset) = {label_varies_frac_full:.4f}")
if label_varies_frac_full < 0.20:
    print("[build_synth] TITO GATE FAILED on full dataset (label_varies_frac < 0.20). STOPPING.")
    sys.exit(1)

# ── 4. Split 800/100/100 ─────────────────────────────────────────────────────
idx = np.arange(N)
i_tr, i_va, i_te = idx[:800], idx[800:900], idx[900:]
X_tr_raw, X_va_raw, X_te_raw = X_raw[i_tr], X_raw[i_va], X_raw[i_te]
Y_tr, Y_va, Y_te = Y_seq[i_tr], Y_seq[i_va], Y_seq[i_te]

# ── 5. Normalize with TRAIN stats ────────────────────────────────────────────
mu = X_tr_raw.mean(axis=(0, 1), keepdims=True)   # (1,1,F)
sd = X_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-8
X_tr_norm = (X_tr_raw - mu) / sd
X_va_norm = (X_va_raw - mu) / sd
X_te_norm = (X_te_raw - mu) / sd

feature_names = np.array([f"f{i}" for i in range(F)])

# ── 6. TITO gate check on TEST split specifically (per contract) ────────────
lab_te = Y_te[..., 0]                                  # (N_te, T)
varies_te = (lab_te[:, 1:] != lab_te[:, :-1]).any(1)
label_varies_frac = float(varies_te.mean())
print(f"[build_synth] label_varies_frac (test split) = {label_varies_frac:.4f}")
if label_varies_frac < 0.20:
    print("[build_synth] TITO GATE FAILED on test split (label_varies_frac < 0.20). STOPPING.")
    sys.exit(1)

# ── 7. Ground-truth attribution masks ────────────────────────────────────────
# gt_mask_per_tout[t_out, s, f] = 1 iff (s,f) causally drives y[:, t_out]
gt_mask_per_tout = np.zeros((T, T, F), dtype=np.float32)
for t_out in range(T):
    lo = max(0, t_out - W + 1)
    for s in range(lo, t_out + 1):
        for f in IMP_F:
            gt_mask_per_tout[t_out, s, f] = 1.0

# gt_mask_agg[s, f] = union over t_out of per-t_out masks
gt_mask_agg = gt_mask_per_tout.max(axis=0)             # (T, F)

# ── 8. Model: 2-layer GRU, return_sequences=True (contract-compliant) ───────
print("[build_synth] Building and training GRU model ...")
inp = tf.keras.Input(shape=(T, F))
h = tf.keras.layers.GRU(64, return_sequences=True)(inp)
h = tf.keras.layers.GRU(32, return_sequences=True)(h)
out = tf.keras.layers.Dense(1, activation="sigmoid")(h)   # (N, T, 1)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss"),
    tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, monitor="val_loss", verbose=1),
]

history = model.fit(
    X_tr_norm, Y_tr,
    validation_data=(X_va_norm, Y_va),
    epochs=100,
    batch_size=64,
    callbacks=callbacks,
    verbose=2,
)

model_path = os.path.join(OUT_DIR, "model_synth_gru.keras")
model.save(model_path)
print(f"[build_synth] Model saved to {model_path}")

# ── 9. Evaluate: per-step AUC + mean-over-time + last-step, on TEST ─────────
y_pred_te = model.predict(X_te_norm, verbose=0)[..., 0]   # (N_te, T)
y_true_te = Y_te[..., 0]                                  # (N_te, T)

auc_per_step = []
for t in range(T):
    yt = y_true_te[:, t]
    if len(np.unique(yt)) < 2:
        auc_per_step.append(float("nan"))
        continue
    auc_per_step.append(float(roc_auc_score(yt, y_pred_te[:, t])))

test_auc_meanovertime = float(np.nanmean(auc_per_step))
test_auc_laststep = float(auc_per_step[-1])

print(f"[build_synth] Per-step test AUC: {['%.3f' % a for a in auc_per_step]}")
print(f"[build_synth] Test AUC (mean over time)  = {test_auc_meanovertime:.4f}")
print(f"[build_synth] Test AUC (last step)       = {test_auc_laststep:.4f}")

# Class balance (overall, and per split)
def class_balance(y):
    y = y.reshape(-1)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    return {"n0": n0, "n1": n1, "frac1": float(y.mean())}

balance = {
    "train": class_balance(Y_tr),
    "val": class_balance(Y_va),
    "test": class_balance(Y_te),
    "full": class_balance(Y_seq),
}
print(f"[build_synth] Class balance: {balance}")

# ── 10. Save artifacts per contract ──────────────────────────────────────────
np.save(os.path.join(OUT_DIR, "X_tr_norm.npy"), X_tr_norm.astype(np.float32))
np.save(os.path.join(OUT_DIR, "X_va_norm.npy"), X_va_norm.astype(np.float32))
np.save(os.path.join(OUT_DIR, "X_te_norm.npy"), X_te_norm.astype(np.float32))
np.save(os.path.join(OUT_DIR, "Y_tr_seq.npy"), Y_tr.astype(np.float32))
np.save(os.path.join(OUT_DIR, "Y_va_seq.npy"), Y_va.astype(np.float32))
np.save(os.path.join(OUT_DIR, "Y_te_seq.npy"), Y_te.astype(np.float32))
np.save(os.path.join(OUT_DIR, "mu.npy"), mu.astype(np.float32))
np.save(os.path.join(OUT_DIR, "sd.npy"), sd.astype(np.float32))
np.save(os.path.join(OUT_DIR, "feature_names.npy"), feature_names)
np.save(os.path.join(OUT_DIR, "gt_mask_per_tout.npy"), gt_mask_per_tout)
np.save(os.path.join(OUT_DIR, "gt_mask_agg.npy"), gt_mask_agg)

build_meta = {
    "timestamp": datetime.datetime.now().isoformat(),
    "seed": SEED,
    "T": T,
    "F": F,
    "n_train": int(len(i_tr)),
    "n_val": int(len(i_va)),
    "n_test": int(len(i_te)),
    "important_features": IMP_F,
    "causal_window_w": W,
    "test_auc_laststep": test_auc_laststep,
    "test_auc_meanovertime": test_auc_meanovertime,
    "test_auc_per_step": auc_per_step,
    "target_definition": TARGET_DEFINITION,
    "source": SOURCE,
    "real_data": False,
    "label_varies_frac": label_varies_frac,
    "label_varies_frac_full_dataset": label_varies_frac_full,
    "class_balance": balance,
    "gt_mask_per_tout_shape": list(gt_mask_per_tout.shape),
    "gt_mask_agg_shape": list(gt_mask_agg.shape),
    "gt_mask_description": (
        "gt_mask_per_tout.npy, shape (T_out, T_in, F): mask[t_out, s, f]=1 iff input "
        "cell (s,f) causally drives output label y[:, t_out], i.e. f in "
        f"important_features and s in [max(0,t_out-w+1), t_out]. "
        "gt_mask_agg.npy, shape (T_in, F): max over t_out of gt_mask_per_tout — the "
        "set of input cells relevant to at least one output step."
    ),
    "model_path": model_path,
    "n_epochs_trained": len(history.history["loss"]),
}

meta_path = os.path.join(OUT_DIR, "build_meta.json")
with open(meta_path, "w") as fh:
    json.dump(build_meta, fh, indent=2)
print(f"[build_synth] Saved build_meta.json to {meta_path}")

print("[build_synth] Done.")
