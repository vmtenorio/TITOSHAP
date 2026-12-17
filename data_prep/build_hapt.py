"""
Build the HAPT (Smartphone-Based Recognition of Human Activities and Postural
Transitions, UCI) real-world TITO dataset.

Per the TITO contract (the dataset contract in README.md), the per-timestep OUTPUT label must
genuinely vary within a window. An earlier single-output design HAR build tiled a
single per-window activity label across all T steps (constant output, INVALID).

This build instead uses the HAPT "RawData" continuous inertial recordings, which
carry PER-SAMPLE activity labels (`RawData/labels.txt`: experiment_id, user_id,
activity_id, start_sample, end_sample; sampled at 50 Hz). Activities 1-6 are basic
postures/locomotion (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING,
STANDING, LAYING); activities 7-12 are short postural TRANSITIONS
(STAND_TO_SIT, SIT_TO_STAND, SIT_TO_LIE, LIE_TO_SIT, STAND_TO_LIE, LIE_TO_STAND),
each sandwiched between two static segments.

Target definition (binary, per-timestep): MOVING (1) vs STATIC (0), where
MOVING = {WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS} U {all 6 postural
transitions}, STATIC = {SITTING, STANDING, LAYING}. Every transition segment is
bordered by a static segment on each side, so a MOVING<->STATIC flip occurs at
every transition boundary — this is the mechanism used to make
`label_varies_frac` high: windows are sampled centered on transition segments
(with random jitter) so the boundary falls inside the window.

Features (F=6): body acceleration x/y/z (`acc_expXX_userYY.txt`, in g) and
angular velocity x/y/z (`gyro_expXX_userYY.txt`, in rad/s), the two raw 3-axis
inertial sensor streams recorded at 50 Hz.

Windows: T=128 samples (2.56 s, the same window length used in the original HAPT
feature-engineering pipeline), sampled two ways:
  (a) "transition" windows: centered (+/- random jitter) on each of the 358
      postural-transition segments, so the boundary sample falls inside the window.
  (b) "steady-state" windows: sampled from the interior of long basic-activity
      segments only, to also cover the (rarer, but still valid) all-static /
      all-moving majority class and avoid a builder that ONLY contains flips.
Split: by USER (60/20/20) to avoid leaking the same subject's gait/posture
signature across splits.

Outputs -> data/DATA_HAPT/ (see the dataset contract in README.md for the full artifact list).
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import json
import glob
import datetime
import subprocess
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
rng = np.random.RandomState(SEED)

RAW_DIR  = os.path.join(BASE, "data", "DATA_HAPT", "extracted/RawData")
DATA_DIR = os.path.join(BASE, "data", "DATA_HAPT")
os.makedirs(DATA_DIR, exist_ok=True)

T = 128
FEATURE_NAMES = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
F = len(FEATURE_NAMES)

MOVING_IDS = {1, 2, 3, 7, 8, 9, 10, 11, 12}   # walking variants + all transitions
STATIC_IDS = {4, 5, 6}                        # sitting, standing, laying


def is_moving(activity_id: int) -> int:
    return 1 if activity_id in MOVING_IDS else 0


# ── Sanity: raw data present ────────────────────────────────────────────────────
labels_path = os.path.join(RAW_DIR, "labels.txt")
if not os.path.exists(labels_path):
    print(f"[build_hapt] BLOCKER: {labels_path} not found. Download/unzip failed.")
    sys.exit(1)

labels = np.loadtxt(labels_path, dtype=int)   # (n_segments, 5)
print(f"[build_hapt] Loaded labels.txt: {labels.shape[0]} labeled segments")

n_transition_segs = int((labels[:, 2] >= 7).sum())
print(f"[build_hapt] Postural-transition segments available: {n_transition_segs}")
if n_transition_segs < 20:
    print("[build_hapt] BLOCKER: too few transition segments to build a "
          "time-varying label. Stopping.")
    sys.exit(1)

# ── Load per-experiment raw signals ─────────────────────────────────────────────
acc_files = sorted(glob.glob(os.path.join(RAW_DIR, "acc_exp*_user*.txt")))
recordings = {}   # (exp_id, user_id) -> (T_full, 6) array
for acc_path in acc_files:
    base = os.path.basename(acc_path)
    # acc_expXX_userYY.txt
    exp_id  = int(base.split("_")[1].replace("exp", ""))
    user_id = int(base.split("_")[2].replace("user", "").replace(".txt", ""))
    gyro_path = os.path.join(RAW_DIR, f"gyro_exp{exp_id:02d}_user{user_id:02d}.txt")
    if not os.path.exists(gyro_path):
        continue
    acc  = np.loadtxt(acc_path,  dtype=np.float32)   # (T_full, 3)
    gyro = np.loadtxt(gyro_path, dtype=np.float32)   # (T_full, 3)
    n = min(len(acc), len(gyro))
    sig = np.concatenate([acc[:n], gyro[:n]], axis=1)   # (n, 6)
    recordings[(exp_id, user_id)] = sig

print(f"[build_hapt] Loaded {len(recordings)} experiment recordings "
      f"(acc+gyro paired, F={F})")

# ── Build a dense per-sample label array per recording (unlabeled = -1) ─────────
per_sample_label = {}
for (exp_id, user_id), sig in recordings.items():
    n = len(sig)
    lab_arr = np.full(n, -1, dtype=int)
    seg_rows = labels[(labels[:, 0] == exp_id) & (labels[:, 1] == user_id)]
    for _, _, activity_id, start, end in seg_rows:
        # labels.txt uses 1-indexed inclusive sample bounds
        s = max(0, start - 1)
        e = min(n, end)   # end is inclusive 1-indexed -> exclusive 0-indexed slice
        lab_arr[s:e] = activity_id
    per_sample_label[(exp_id, user_id)] = lab_arr

# ── Window sampling ──────────────────────────────────────────────────────────────
# (a) transition-centered windows: for every transition segment, place a window so
#     the transition boundary (segment midpoint) falls inside it, with jitter.
# (b) steady-state windows: sampled from the interior of long basic-activity
#     segments (kept away from any boundary by >= T/2 samples on both sides).
windows_X, windows_Y, windows_user, windows_kind = [], [], [], []

# Steady-state windows are kept deliberately SPARSE relative to transition-centered
# windows: the TITO contract requires label_varies_frac >= 0.20 (ideally >= 0.5) on
# the TEST set, and diluting with many constant-label steady windows drives that
# fraction down. A handful of steady windows are still included so the dataset is
# not degenerate (i.e. also contains genuine all-static / all-moving examples).
N_STEADY_PER_USER_ACTIVITY = 1   # cap steady-state windows per basic-activity segment
N_JITTER_DRAWS_PER_TRANSITION = 2   # jittered windows per transition BOUNDARY (x2 boundaries/segment)

for (exp_id, user_id), sig in recordings.items():
    n = len(sig)
    lab_arr = per_sample_label[(exp_id, user_id)]
    seg_rows = labels[(labels[:, 0] == exp_id) & (labels[:, 1] == user_id)]
    seg_rows = seg_rows[np.argsort(seg_rows[:, 3])]

    for row in seg_rows:
        _, _, activity_id, start, end = row
        start0, end0 = start - 1, end   # 0-indexed [start0, end0)
        seg_len = end0 - start0

        if activity_id >= 7:
            # Transition segment: place windows centered on each of the two
            # STATIC<->MOVING boundary points (segment start and segment end),
            # with jitter, rather than the segment midpoint. Transition segments
            # are often longer than T/2 (median ~178 samples), so a
            # midpoint-centered window can land entirely inside the transition
            # itself (constant MOVING label) and never see the boundary.
            for boundary in (start0, end0):
                for _ in range(N_JITTER_DRAWS_PER_TRANSITION):
                    jitter = rng.randint(-T // 4, T // 4 + 1)
                    center = boundary + jitter
                    w_start = center - T // 2
                    w_end = w_start + T
                    if w_start < 0 or w_end > n:
                        continue
                    seg = lab_arr[w_start:w_end]
                    if (seg == -1).any():
                        continue   # skip windows overlapping unlabeled gaps
                    windows_X.append(sig[w_start:w_end])
                    windows_Y.append(np.array([is_moving(a) for a in seg], dtype=np.float32))
                    windows_user.append(user_id)
                    windows_kind.append("transition")
        else:
            # basic activity segment: sample steady-state windows from the interior
            if seg_len < T + 20:
                continue
            n_draws = min(N_STEADY_PER_USER_ACTIVITY,
                          max(1, seg_len // (T * 2)))
            margin = 10
            lo = start0 + margin
            hi = end0 - margin - T
            if hi <= lo:
                continue
            for _ in range(n_draws):
                w_start = rng.randint(lo, hi + 1)
                w_end = w_start + T
                seg = lab_arr[w_start:w_end]
                if (seg == -1).any():
                    continue
                windows_X.append(sig[w_start:w_end])
                windows_Y.append(np.array([is_moving(a) for a in seg], dtype=np.float32))
                windows_user.append(user_id)
                windows_kind.append("steady")

X_all = np.stack(windows_X, axis=0).astype(np.float32)          # (N, T, F)
Y_all = np.stack(windows_Y, axis=0)[..., np.newaxis].astype(np.float32)  # (N, T, 1)
user_all = np.array(windows_user, dtype=int)
kind_all = np.array(windows_kind)

print(f"[build_hapt] Built {len(X_all)} windows total "
      f"({(kind_all == 'transition').sum()} transition-centered, "
      f"{(kind_all == 'steady').sum()} steady-state)")

lab_all = Y_all[..., 0]
varies_all = (lab_all[:, 1:] != lab_all[:, :-1]).any(1)
print(f"[build_hapt] label_varies_frac over ALL windows: {varies_all.mean():.4f}")

# ── Split by USER (60/20/20) ─────────────────────────────────────────────────────
users = np.unique(user_all)
rng.shuffle(users)
n_users = len(users)
n_tr_u = int(round(0.6 * n_users))
n_va_u = int(round(0.2 * n_users))
users_tr = set(users[:n_tr_u].tolist())
users_va = set(users[n_tr_u:n_tr_u + n_va_u].tolist())
users_te = set(users[n_tr_u + n_va_u:].tolist())
print(f"[build_hapt] Users: total={n_users} train={len(users_tr)} "
      f"val={len(users_va)} test={len(users_te)}")

mask_tr = np.array([u in users_tr for u in user_all])
mask_va = np.array([u in users_va for u in user_all])
mask_te = np.array([u in users_te for u in user_all])

X_tr, Y_tr = X_all[mask_tr], Y_all[mask_tr]
X_va, Y_va = X_all[mask_va], Y_all[mask_va]
X_te, Y_te = X_all[mask_te], Y_all[mask_te]

print(f"[build_hapt] Split sizes: train={len(X_tr)} val={len(X_va)} test={len(X_te)}")

for name, Xs in [("train", X_tr), ("val", X_va), ("test", X_te)]:
    if len(Xs) == 0:
        print(f"[build_hapt] BLOCKER: empty {name} split.")
        sys.exit(1)

# ── HARD verification gate: test-set label_varies_frac ──────────────────────────
lab_te = Y_te[..., 0]
varies_te = (lab_te[:, 1:] != lab_te[:, :-1]).any(1)
label_varies_frac = float(varies_te.mean())
print(f"[build_hapt] TEST label_varies_frac = {label_varies_frac:.4f}")

if label_varies_frac < 0.20:
    print("[build_hapt] BLOCKER: TITO gate failed (label_varies_frac < 0.20). "
          "Stopping without training/saving.")
    sys.exit(1)

# Confirm temporal input genuinely varies (not repeated rows)
x_const_frac = float(np.mean(np.all(X_te[:, 1:, :] == X_te[:, :-1, :], axis=(1, 2))))
print(f"[build_hapt] Fraction of TEST windows with fully-constant X over T: "
      f"{x_const_frac:.4f} (should be ~0)")

# ── Normalize with TRAIN stats ───────────────────────────────────────────────────
mu = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)   # (1,1,F)
sd = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-8).astype(np.float32)
X_tr_norm = (X_tr - mu) / sd
X_va_norm = (X_va - mu) / sd
X_te_norm = (X_te - mu) / sd

# ── Class balance ────────────────────────────────────────────────────────────────
def class_balance(Y):
    y = Y[..., 0]
    return float(y.mean())

bal_tr, bal_va, bal_te = class_balance(Y_tr), class_balance(Y_va), class_balance(Y_te)
print(f"[build_hapt] MOVING-class fraction (per-timestep): "
      f"train={bal_tr:.4f} val={bal_va:.4f} test={bal_te:.4f}")

# ── Model: 2-layer GRU per contract ──────────────────────────────────────────────
inp = tf.keras.Input(shape=(T, F))
h = tf.keras.layers.GRU(64, return_sequences=True)(inp)
h = tf.keras.layers.GRU(32, return_sequences=True)(h)
out = tf.keras.layers.Dense(1, activation="sigmoid")(h)   # (N, T, 1)
model = tf.keras.Model(inp, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss"),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1, monitor="val_loss"),
]

history = model.fit(
    X_tr_norm, Y_tr,
    validation_data=(X_va_norm, Y_va),
    epochs=60, batch_size=64,
    callbacks=callbacks, verbose=2,
)

# ── Evaluate on TEST ──────────────────────────────────────────────────────────────
y_pred_te = model.predict(X_te_norm, verbose=0)[..., 0]   # (N, T)

test_auc_laststep = float(roc_auc_score(Y_te[:, -1, 0], y_pred_te[:, -1]))
test_auc_meanovertime = float(roc_auc_score(
    Y_te[..., 0].reshape(-1), y_pred_te.reshape(-1)
))
print(f"[build_hapt] Test AUC (last step):        {test_auc_laststep:.4f}")
print(f"[build_hapt] Test AUC (mean-over-time/pooled): {test_auc_meanovertime:.4f}")

# ── Git commit hash (best-effort; repo may not be a git repo) ───────────────────
try:
    commit_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(DATA_DIR),
        stderr=subprocess.DEVNULL
    ).decode().strip()
except Exception:
    commit_hash = None

# ── Save artifacts per contract ──────────────────────────────────────────────────
model_path = os.path.join(DATA_DIR, "model_hapt_gru.keras")
model.save(model_path)

np.save(os.path.join(DATA_DIR, "X_tr_norm.npy"), X_tr_norm)
np.save(os.path.join(DATA_DIR, "X_va_norm.npy"), X_va_norm)
np.save(os.path.join(DATA_DIR, "X_te_norm.npy"), X_te_norm)
np.save(os.path.join(DATA_DIR, "Y_tr_seq.npy"), Y_tr)
np.save(os.path.join(DATA_DIR, "Y_va_seq.npy"), Y_va)
np.save(os.path.join(DATA_DIR, "Y_te_seq.npy"), Y_te)
np.save(os.path.join(DATA_DIR, "mu.npy"), mu)
np.save(os.path.join(DATA_DIR, "sd.npy"), sd)
np.save(os.path.join(DATA_DIR, "feature_names.npy"), np.array(FEATURE_NAMES, dtype=str))

meta = {
    "timestamp": datetime.datetime.now().isoformat(),
    "seed": SEED,
    "T": int(T),
    "F": int(F),
    "n_train": int(len(X_tr)),
    "n_val": int(len(X_va)),
    "n_test": int(len(X_te)),
    "n_windows_total": int(len(X_all)),
    "n_transition_windows": int((kind_all == "transition").sum()),
    "n_steady_windows": int((kind_all == "steady").sum()),
    "test_auc_laststep": test_auc_laststep,
    "test_auc_meanovertime": test_auc_meanovertime,
    "label_varies_frac": label_varies_frac,
    "label_varies_frac_all_windows": float(varies_all.mean()),
    "class_balance_moving_frac": {"train": bal_tr, "val": bal_va, "test": bal_te},
    "split_strategy": "by_user_60_20_20",
    "n_users_total": int(n_users),
    "n_users_train": len(users_tr),
    "n_users_val": len(users_va),
    "n_users_test": len(users_te),
    "target_definition": (
        "Per-timestep binary label: 1 = MOVING (WALKING, WALKING_UPSTAIRS, "
        "WALKING_DOWNSTAIRS, or any of the 6 postural transitions "
        "STAND_TO_SIT/SIT_TO_STAND/SIT_TO_LIE/LIE_TO_SIT/STAND_TO_LIE/LIE_TO_STAND), "
        "0 = STATIC (SITTING, STANDING, LAYING); derived from UCI HAPT RawData "
        "per-sample activity annotations (labels.txt), sampled at 50 Hz."
    ),
    "source": (
        "https://archive.ics.uci.edu/static/public/341/"
        "smartphone+based+recognition+of+human+activities+and+postural+transitions.zip"
        " (UCI HAPT dataset, Reyes-Ortiz et al., v2.1)"
    ),
    "feature_definition": "raw body acceleration (g) x/y/z + angular velocity (rad/s) x/y/z, 50 Hz",
    "commit_hash": commit_hash,
}
with open(os.path.join(DATA_DIR, "build_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)

print(f"[build_hapt] All artifacts saved to {DATA_DIR}")
print(json.dumps(meta, indent=2))
print("[build_hapt] Done.")
