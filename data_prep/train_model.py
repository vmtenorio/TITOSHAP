"""
Train a simple GRU model on the ICU multi-drug-resistance (AMR) dataset.
Input:  (patients, T=14, F=73) – padded with 666 for shorter sequences.
Output: (patients, T=14, 1)   – binary AMR label per timestep (0/1/666).

Saves model to 'data/DATA_AMR/model_gru.keras'.
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # run on CPU for reproducibility
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Load data ─────────────────────────────────────────────────────────────────
X_tr  = np.load(os.path.join(BASE, "data", "DATA_AMR", "X_tr.npy")).astype(np.float32)   # (2241, 14, 73)
X_val = np.load(os.path.join(BASE, "data", "DATA_AMR", "X_val.npy")).astype(np.float32)   # ( 561, 14, 73)

y_tr  = pd.read_csv(os.path.join(BASE, "data", "DATA_AMR", "y_tr.csv"))["label"].values.reshape(-1, 14)
y_val = pd.read_csv(os.path.join(BASE, "data", "DATA_AMR", "y_val.csv"))["label"].values.reshape(-1, 14)

# Replace 666 labels with 0 (masked by sample_weight)
y_tr_clean  = np.where(y_tr  == 666, 0, y_tr ).astype(np.float32)[..., np.newaxis]
y_val_clean = np.where(y_val == 666, 0, y_val).astype(np.float32)[..., np.newaxis]

# Sample weights: 0 for padded timesteps, 1 elsewhere
sw_tr  = (y_tr  != 666).astype(np.float32)   # (2241, 14)
sw_val = (y_val != 666).astype(np.float32)

print(f"X_tr: {X_tr.shape}  y_tr: {y_tr_clean.shape}  sw: {sw_tr.shape}")
print(f"Class balance (train, excl. padding):  "
      f"0→{int(np.sum(y_tr_clean[sw_tr[...,np.newaxis].astype(bool)]==0))}, "
      f"1→{int(np.sum(y_tr_clean[sw_tr[...,np.newaxis].astype(bool)]==1))}")

# ── Model ─────────────────────────────────────────────────────────────────────
inputs  = tf.keras.Input(shape=(14, 73))
masked  = tf.keras.layers.Masking(mask_value=666.0)(inputs)
x       = tf.keras.layers.GRU(64, return_sequences=True)(masked)
x       = tf.keras.layers.GRU(32, return_sequences=True)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model   = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    weighted_metrics=["accuracy"],
)
model.summary()

# ── Train ─────────────────────────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                     monitor="val_loss"),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
]

model.fit(
    X_tr, y_tr_clean,
    sample_weight=sw_tr,
    validation_data=(X_val, y_val_clean, sw_val),
    epochs=40,
    batch_size=64,
    callbacks=callbacks,
    verbose=1,
)

# ── Evaluate on validation set ────────────────────────────────────────────────
y_pred_val = model.predict(X_val, verbose=0).squeeze(-1)   # (N, 14)
valid_mask = y_val != 666
from sklearn.metrics import roc_auc_score, classification_report
auc = roc_auc_score(y_val[valid_mask], y_pred_val[valid_mask])
preds_bin = (y_pred_val[valid_mask] > 0.5).astype(int)
print(f"\nValidation AUC: {auc:.4f}")
print(classification_report(y_val[valid_mask], preds_bin, target_names=["no-AMR","AMR"]))

# ── Save ──────────────────────────────────────────────────────────────────────
model.save(os.path.join(BASE, "data", "DATA_AMR", "model_gru.keras"))
print("Model saved → model_gru.keras")
