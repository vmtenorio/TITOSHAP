"""
build_synth_int.py -- SYNTH-INT-local: interaction variant of the TITO synthetic (DATA_SYNTH).

Same shape/protocol as data_prep/build_synth.py (X ~ N(0,1), z-scored with train stats, 2-layer GRU
return_sequences, per-step label varies over time), but the label at output step t is an
INTERACTION (sign-product, i.e. XOR of signs) of two features inside the causal window:

    m_a(t) = mean_{s in W_t} X[n, s, f_a],   m_b(t) = mean_{s in W_t} X[n, s, f_b],   W_t = [max(0,t-w+1), t]
    y[n, t] = 1{ m_a(t) * m_b(t) > 0 }

Each feature alone is exactly uninformative (P(y=1 | m_a) = 1/2), so no first-order (main) effect
exists; the label is a pure pairwise interaction between the two window-mean aggregates.
Ground truth for output step t: cells (s, f) with f in {f_a, f_b}, s in W_t (same GT layout as DATA_SYNTH).

usage: python build_synth_int.py <out_dir> <T> <F> <N_train> <h1> <h2>
CPU only (CUDA_VISIBLE_DEVICES=""), <=8 threads.
"""
import os, sys, json, datetime
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["OMP_NUM_THREADS"] = "8"
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(2)

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)

_root = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# usage: build_synth_int.py [out_dir T F N_TR H1 H2]; defaults build DATA_SYNTH_INT (T=20, F=10, GRU 64-32)
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_root, "data", "DATA_SYNTH_INT")
T, F = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (20, 10)
N_TR, H1, H2 = (int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (20000, 64, 32)
N_VA, N_TE = 1000, 1000
IMP_F = [0, 1]
W = 3
os.makedirs(out_dir, exist_ok=True)

rng = np.random.RandomState(SEED)
N = N_TR + N_VA + N_TE
X_raw = rng.randn(N, T, F).astype(np.float32)
Y = np.zeros((N, T), np.float32)
for t in range(T):
    lo = max(0, t - W + 1)
    ma = X_raw[:, lo:t + 1, IMP_F[0]].mean(1)
    mb = X_raw[:, lo:t + 1, IMP_F[1]].mean(1)
    Y[:, t] = (ma * mb > 0)
Y = Y[..., None]

sl_tr, sl_va, sl_te = slice(0, N_TR), slice(N_TR, N_TR + N_VA), slice(N_TR + N_VA, N)
mu = X_raw[sl_tr].mean((0, 1), keepdims=True)
sd = X_raw[sl_tr].std((0, 1), keepdims=True) + 1e-8
Xn = (X_raw - mu) / sd
X_tr, X_va, X_te = Xn[sl_tr], Xn[sl_va], Xn[sl_te]
Y_tr, Y_va, Y_te = Y[sl_tr], Y[sl_va], Y[sl_te]

lab = Y_te[..., 0]
lvf = float((lab[:, 1:] != lab[:, :-1]).any(1).mean())
print("label_varies_frac(test) =", lvf, " class balance =", float(lab.mean()))
assert lvf >= 0.2

gt = np.zeros((T, T, F), np.float32)
for t in range(T):
    for s in range(max(0, t - W + 1), t + 1):
        for f in IMP_F:
            gt[t, s, f] = 1
gt_agg = gt.max(0)

inp = tf.keras.Input(shape=(T, F))
h = tf.keras.layers.GRU(H1, return_sequences=True)(inp)
h = tf.keras.layers.GRU(H2, return_sequences=True)(h)
out = tf.keras.layers.Dense(1, activation="sigmoid")(h)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="binary_crossentropy")
cb = [tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor="val_loss"),
      tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, monitor="val_loss")]
model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va), epochs=200, batch_size=128, callbacks=cb, verbose=2)

p = model.predict(X_te, verbose=0)[..., 0]
auc_last = float(roc_auc_score(lab[:, -1], p[:, -1]))
auc_mean = float(np.mean([roc_auc_score(lab[:, t], p[:, t]) for t in range(T) if 0 < lab[:, t].mean() < 1]))
acc = float(((p > .5) == (lab > .5)).mean())
print(f"test AUC last={auc_last:.4f} mean-over-time={auc_mean:.4f} acc={acc:.4f}")

np.save(f"{out_dir}/X_tr_norm.npy", X_tr); np.save(f"{out_dir}/X_va_norm.npy", X_va)
np.save(f"{out_dir}/X_te_norm.npy", X_te)
np.save(f"{out_dir}/Y_tr_seq.npy", Y_tr); np.save(f"{out_dir}/Y_va_seq.npy", Y_va)
np.save(f"{out_dir}/Y_te_seq.npy", Y_te)
np.save(f"{out_dir}/mu.npy", mu); np.save(f"{out_dir}/sd.npy", sd)
np.save(f"{out_dir}/gt_mask_per_tout.npy", gt); np.save(f"{out_dir}/gt_mask_agg.npy", gt_agg)
np.save(f"{out_dir}/feature_names.npy", np.array([f"f{i}" for i in range(F)]))
model.save(f"{out_dir}/model_synthint_gru.keras")
json.dump(dict(
    timestamp=datetime.datetime.now().isoformat(), seed=SEED, T=T, F=F, n_train=N_TR, n_val=N_VA,
    n_test=N_TE, gru_sizes=[H1, H2], test_auc_laststep=auc_last, test_auc_meanovertime=auc_mean,
    test_acc=acc, label_varies_frac=lvf, class_balance=float(lab.mean()), window=W, imp_features=IMP_F,
    target_definition=("y[n,t]=1{mean_{s in W_t} X[n,s,0] * mean_{s in W_t} X[n,s,1] > 0}, "
                       f"W_t=[max(0,t-{W}+1),t]: sign-product (XOR) interaction of two features in the causal window"),
    source="synthetic, generated in-repo by data_prep/build_synth_int.py",
), open(f"{out_dir}/build_meta.json", "w"), indent=2)
