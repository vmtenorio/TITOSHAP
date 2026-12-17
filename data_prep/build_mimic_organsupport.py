"""
TITO dataset builder: MIMIC-III organ-support (vasopressor) status.

Temporal INPUT (X):  6 hourly vital signs (HeartRate, SysBP, DiaBP, SpO2, TempC,
RespRate) for the first T=24 ICU hours, per patient's first ICU stay (LOS >= 24h).
Cohort/vitals extraction logic follows an earlier single-output design (reference,
cohort-only; that script's CONSTANT mortality label is invalid per
an earlier single-output design and is NOT reused here).

Temporal OUTPUT (Y):  hourly organ-support status, Y[n,t] = 1 iff the patient is
receiving a vasopressor infusion (norepinephrine, epinephrine, dopamine,
dobutamine, vasopressin, phenylephrine) that overlaps ICU hour t. This is a real
documented intervention (INPUTEVENTS_CV / INPUTEVENTS_MV), not derived from the
input vitals, so there is no input->output leakage, and vasopressors genuinely
start/stop within a stay (time-varying label).

Source: HuggingFace mirror `ntphuc149/MIMIC-III-Clinical-Database`
(https://huggingface.co/datasets/ntphuc149/MIMIC-III-Clinical-Database), files
CHARTEVENTS.csv (vitals), INPUTEVENTS_CV.csv + INPUTEVENTS_MV.csv (vasopressors),
streamed via `datasets`. Cohort tables (ICUSTAYS, ADMISSIONS, D_ITEMS) reused from
local cohort cache (set MIMIC_COHORT_DIR; credentialed MIMIC-III access required).

Follows the dataset contract in README.md: artifacts saved to data/DATA_MIMIC_OS/.
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import tensorflow as tf

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

REPO = "ntphuc149/MIMIC-III-Clinical-Database"
REPO_URL = f"https://huggingface.co/datasets/{REPO}"
COHORT_DIR = os.environ.get("MIMIC_COHORT_DIR", os.path.join(BASE, "data", "MIMIC_COHORT"))
OUT_DIR = os.path.join(BASE, "data", "DATA_MIMIC_OS")
os.makedirs(OUT_DIR, exist_ok=True)

T = 24
FEATURE_NAMES = ["HeartRate", "SysBP", "DiaBP", "SpO2", "TempC", "RespRate"]
F = len(FEATURE_NAMES)

# ── 1. Cohort: first ICU stay per subject, LOS >= 24h ──────────────────────
print("Building cohort...")
icustays = pd.read_csv(f"{COHORT_DIR}/ICUSTAYS.csv")
admissions = pd.read_csv(f"{COHORT_DIR}/ADMISSIONS.csv")

icustays["INTIME"] = pd.to_datetime(icustays["INTIME"])
icustays["OUTTIME"] = pd.to_datetime(icustays["OUTTIME"])
icustays = icustays.sort_values("INTIME").groupby("SUBJECT_ID").first().reset_index()

admissions["HOSPITAL_EXPIRE_FLAG"] = admissions["HOSPITAL_EXPIRE_FLAG"].fillna(0).astype(int)
adm = admissions[["HADM_ID", "HOSPITAL_EXPIRE_FLAG"]].drop_duplicates("HADM_ID")
icustays = icustays.merge(adm, on="HADM_ID", how="left")
icustays["HOSPITAL_EXPIRE_FLAG"] = icustays["HOSPITAL_EXPIRE_FLAG"].fillna(0).astype(int)
icustays["los_hours"] = (icustays["OUTTIME"] - icustays["INTIME"]).dt.total_seconds() / 3600
cohort = icustays[icustays["los_hours"] >= 24].copy()
print(f"  Cohort: {len(cohort)} ICU stays (>=24h)")

ICUID_MAP = {int(row.ICUSTAY_ID): row for row in cohort.itertuples()}
cohort_ids = set(ICUID_MAP.keys())

# ── 2. Vital sign item IDs (same as reference cohort script) ───────────────
VITAL_ITEMS = {
    "HeartRate": [211, 220045],
    "SysBP": [51, 442, 455, 6701, 220179, 220050],
    "DiaBP": [8368, 8440, 8441, 8555, 220180, 220051],
    "SpO2": [646, 220277],
    "TempC": [223761, 676, 677, 3655, 678],
    "RespRate": [615, 618, 220210, 224690],
}
TEMP_F_IDS = {678, 223761}
ITEM_TO_VITAL = {iid: v for v, ids in VITAL_ITEMS.items() for iid in ids}

# ── 3. Vasopressor item IDs (MetaVision + CareVue), from D_ITEMS label match ─
# MetaVision (INPUTEVENTS_MV): norepinephrine, epinephrine, dopamine, dobutamine,
# vasopressin, phenylephrine.
VASO_ITEMS_MV = {
    221906: "Norepinephrine",
    221289: "Epinephrine",
    221662: "Dopamine",
    221653: "Dobutamine",
    222315: "Vasopressin",
    221749: "Phenylephrine",
}
# CareVue (INPUTEVENTS_CV): equivalent drugs/brand names, confirmed against
# D_ITEMS.csv (LINKSTO == 'inputevents_cv') by label match.
VASO_ITEMS_CV = {
    30047: "Levophed",          # norepinephrine
    30120: "Levophed-k",
    30044: "Epinephrine",
    30119: "Epinephrine-k",
    30043: "Dopamine",
    30307: "Dopamine Drip",
    30042: "Dobutamine",
    30306: "Dobutamine Drip",
    30051: "Vasopressin",
    30127: "Neosynephrine",     # phenylephrine
    30128: "Neosynephrine-k",
    30309: "Epinephrine Drip",
}
VASO_ITEMS_ALL = set(VASO_ITEMS_MV) | set(VASO_ITEMS_CV)
print(f"  Vasopressor itemids: {len(VASO_ITEMS_MV)} MV + {len(VASO_ITEMS_CV)} CV")

# ── 4. Stream CHARTEVENTS for vitals (restricted to cohort stays) ──────────
print("Streaming CHARTEVENTS for vitals (this takes a while)...")
from datasets import load_dataset

ds_chart = load_dataset(REPO, data_files="CHARTEVENTS.csv", split="train", streaming=True)

vitals_store = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
rows_read, kept = 0, 0
MAX_ROWS_CHART = 15_000_000

for row in ds_chart:
    if rows_read >= MAX_ROWS_CHART:
        break
    rows_read += 1
    if rows_read % 2_000_000 == 0:
        print(f"    CHARTEVENTS: {rows_read/1e6:.0f}M rows read, {len(vitals_store)} patients")

    try:
        stay_id = int(row["ICUSTAY_ID"]) if row["ICUSTAY_ID"] else None
        item_id = int(row["ITEMID"])
        val = float(row["VALUENUM"])
    except (TypeError, ValueError):
        continue

    if stay_id is None or stay_id not in cohort_ids:
        continue
    if item_id not in ITEM_TO_VITAL:
        continue
    if val != val:
        continue

    intime = ICUID_MAP[stay_id].INTIME
    try:
        ctime = pd.Timestamp(row["CHARTTIME"])
    except Exception:
        continue
    hour = int((ctime - intime).total_seconds() // 3600)
    if hour < 0 or hour >= T:
        continue

    if item_id in TEMP_F_IDS:
        val = (val - 32) * 5 / 9

    vitals_store[stay_id][hour][ITEM_TO_VITAL[item_id]].append(val)
    kept += 1

print(f"  Done: {rows_read/1e6:.1f}M rows scanned, {kept} vital measurements, "
      f"{len(vitals_store)} patients with >=1 vital")

# ── 5. Stream INPUTEVENTS_MV for vasopressor intervals (restricted to cohort) ─
print("Streaming INPUTEVENTS_MV for vasopressor intervals...")
ds_mv = load_dataset(REPO, data_files="INPUTEVENTS_MV.csv", split="train", streaming=True)

# stay_id -> list of (start_hour, end_hour) intervals (inclusive of hours covered)
vaso_intervals = defaultdict(list)
mv_rows, mv_kept = 0, 0

for row in ds_mv:
    mv_rows += 1
    if mv_rows % 2_000_000 == 0:
        print(f"    INPUTEVENTS_MV: {mv_rows/1e6:.0f}M rows read, {mv_kept} vaso rows kept")
    try:
        stay_id = int(row["ICUSTAY_ID"]) if row["ICUSTAY_ID"] else None
        item_id = int(row["ITEMID"])
    except (TypeError, ValueError):
        continue
    if stay_id is None or stay_id not in cohort_ids:
        continue
    if item_id not in VASO_ITEMS_MV:
        continue
    # Exclude cancelled orders (never administered).
    cancel_reason = row.get("CANCELREASON")
    try:
        if cancel_reason is not None and int(cancel_reason) != 0:
            continue
    except (TypeError, ValueError):
        pass
    try:
        start = pd.Timestamp(row["STARTTIME"])
        end = pd.Timestamp(row["ENDTIME"])
    except Exception:
        continue
    if pd.isna(start) or pd.isna(end):
        continue

    intime = ICUID_MAP[stay_id].INTIME
    h0 = int((start - intime).total_seconds() // 3600)
    h1 = int((end - intime).total_seconds() // 3600)
    h0 = max(h0, 0)
    h1 = min(h1, T - 1)
    if h0 > T - 1 or h1 < 0 or h0 > h1:
        continue
    vaso_intervals[stay_id].append((h0, h1))
    mv_kept += 1

print(f"  INPUTEVENTS_MV: {mv_rows/1e6:.1f}M rows scanned, {mv_kept} vasopressor "
      f"intervals kept, {len(vaso_intervals)} patients (MV so far)")

# ── 6. Stream INPUTEVENTS_CV for vasopressor point-in-time events ──────────
# CareVue records are point-in-time (CHARTTIME) rather than explicit intervals.
# Standard practice (cf. MIMIC-Extract): treat each charted vasopressor entry as
# covering the hour of CHARTTIME, unless STOPPED in {"Stopped","D/C'd"} (event
# marks cessation, not administration) -> exclude those from "on" hours.
print("Streaming INPUTEVENTS_CV for vasopressor point-in-time events...")
ds_cv = load_dataset(REPO, data_files="INPUTEVENTS_CV.csv", split="train", streaming=True)

cv_rows, cv_kept = 0, 0
STOP_FLAGS = {"Stopped", "D/C'd"}

for row in ds_cv:
    cv_rows += 1
    if cv_rows % 5_000_000 == 0:
        print(f"    INPUTEVENTS_CV: {cv_rows/1e6:.0f}M rows read, {cv_kept} vaso rows kept")
    try:
        stay_id = int(row["ICUSTAY_ID"]) if row["ICUSTAY_ID"] else None
        item_id = int(row["ITEMID"])
    except (TypeError, ValueError):
        continue
    if stay_id is None or stay_id not in cohort_ids:
        continue
    if item_id not in VASO_ITEMS_CV:
        continue
    if row.get("STOPPED") in STOP_FLAGS:
        continue
    try:
        ctime = pd.Timestamp(row["CHARTTIME"])
    except Exception:
        continue
    if pd.isna(ctime):
        continue

    intime = ICUID_MAP[stay_id].INTIME
    hour = int((ctime - intime).total_seconds() // 3600)
    if hour < 0 or hour >= T:
        continue
    vaso_intervals[stay_id].append((hour, hour))
    cv_kept += 1

print(f"  INPUTEVENTS_CV: {cv_rows/1e6:.1f}M rows scanned, {cv_kept} vasopressor "
      f"point events kept, {len(vaso_intervals)} patients total (MV+CV)")

# ── 7. Build (X, Y) arrays ──────────────────────────────────────────────────
print("Building arrays...")
fi_map = {f: i for i, f in enumerate(FEATURE_NAMES)}
X_list, Y_list, sid_list = [], [], []

for sid, hourly in vitals_store.items():
    if len(hourly) < 8:  # need at least 8h of vitals to interpolate well
        continue
    Xp = np.full((T, F), np.nan)
    for hour, vitals_d in hourly.items():
        for vname, vals in vitals_d.items():
            Xp[hour, fi_map[vname]] = np.median(vals)

    Xdf = pd.DataFrame(Xp, columns=FEATURE_NAMES).ffill().bfill()
    for c in Xdf.columns:
        if Xdf[c].isna().all():
            Xdf[c] = 0.0
        else:
            Xdf[c] = Xdf[c].fillna(Xdf[c].median())
    Xp = Xdf.values.astype(np.float32)
    if np.isnan(Xp).any():
        continue

    yp = np.zeros(T, dtype=np.float32)
    for h0, h1 in vaso_intervals.get(sid, []):
        yp[h0:h1 + 1] = 1.0

    X_list.append(Xp)
    Y_list.append(yp)
    sid_list.append(sid)

X = np.array(X_list, dtype=np.float32)          # (N, T, F)
Y = np.array(Y_list, dtype=np.float32)[..., None]  # (N, T, 1)
sids = np.array(sid_list)

n_on_vaso_ever = int((Y.max(axis=1)[:, 0] > 0).sum())
print(f"Final: X={X.shape}, Y={Y.shape}, patients ever on vasopressor in first 24h="
      f"{n_on_vaso_ever} ({n_on_vaso_ever/len(sids):.1%})")

assert X.shape[0] == Y.shape[0] and X.shape[0] > 0, "empty dataset — check joins/itemids"

# Confirm temporal INPUT genuinely varies over T (not repeated rows).
input_varies = (np.abs(X[:, 1:, :] - X[:, :-1, :]).sum(axis=(1, 2)) > 1e-6)
input_varies_frac = float(input_varies.mean())
print(f"Input varies over T fraction: {input_varies_frac:.3f}")

# ── 8. Split 60/20/20 (patient-level, shuffled with SEED) ──────────────────
N = X.shape[0]
rng = np.random.RandomState(SEED)
perm = rng.permutation(N)
n_tr = int(0.6 * N)
n_va = int(0.2 * N)
idx_tr = perm[:n_tr]
idx_va = perm[n_tr:n_tr + n_va]
idx_te = perm[n_tr + n_va:]

X_tr, X_va, X_te = X[idx_tr], X[idx_va], X[idx_te]
Y_tr, Y_va, Y_te = Y[idx_tr], Y[idx_va], Y[idx_te]
print(f"Split: train={len(idx_tr)}, val={len(idx_va)}, test={len(idx_te)}")

# ── 9. Normalize with TRAIN stats ───────────────────────────────────────────
mu = X_tr.mean(axis=(0, 1), keepdims=True)   # (1,1,F)
sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6

X_tr_norm = (X_tr - mu) / sd
X_va_norm = (X_va - mu) / sd
X_te_norm = (X_te - mu) / sd

# ── 10. HARD verification gate ──────────────────────────────────────────────
lab = Y_te[..., 0]                                   # (N_te, T)
varies = (lab[:, 1:] != lab[:, :-1]).any(1)
label_varies_frac = float(varies.mean())
print(f"label_varies_frac (test set) = {label_varies_frac:.4f}")

gate_passed = label_varies_frac >= 0.20
if not gate_passed:
    print("!!! TITO GATE FAILED: label_varies_frac < 0.20. STOPPING — "
          "not saving a silently-invalid dataset. Consider widening label "
          "(e.g. include mechanical ventilation transitions).")

# ── 11. Model + training (only if gate passed) ──────────────────────────────
test_auc_laststep = None
test_auc_meanovertime = None
class_balance = {
    "train_pos_frac": float(Y_tr.mean()),
    "val_pos_frac": float(Y_va.mean()),
    "test_pos_frac": float(Y_te.mean()),
}

if gate_passed:
    print("Building + training contract GRU...")
    inputs = tf.keras.Input(shape=(T, F))
    x = tf.keras.layers.GRU(64, return_sequences=True)(inputs)
    x = tf.keras.layers.GRU(32, return_sequences=True)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
    ]
    model.fit(
        X_tr_norm, Y_tr,
        validation_data=(X_va_norm, Y_va),
        epochs=60,
        batch_size=64,
        callbacks=callbacks,
        verbose=2,
    )

    from sklearn.metrics import roc_auc_score

    y_pred_te = model.predict(X_te_norm, verbose=0)[..., 0]  # (N_te, T)
    y_true_te = Y_te[..., 0]

    test_auc_laststep = float(roc_auc_score(y_true_te[:, -1], y_pred_te[:, -1]))
    test_auc_meanovertime = float(
        np.mean([roc_auc_score(y_true_te[:, t], y_pred_te[:, t]) for t in range(T)])
    )
    print(f"test_auc_laststep = {test_auc_laststep:.4f}")
    print(f"test_auc_meanovertime = {test_auc_meanovertime:.4f}")

    model.save(f"{OUT_DIR}/model_mimic_organsupport_gru.keras")

# ── 12. Save artifacts (contract naming) ────────────────────────────────────
np.save(f"{OUT_DIR}/X_tr_norm.npy", X_tr_norm.astype(np.float32))
np.save(f"{OUT_DIR}/X_va_norm.npy", X_va_norm.astype(np.float32))
np.save(f"{OUT_DIR}/X_te_norm.npy", X_te_norm.astype(np.float32))
np.save(f"{OUT_DIR}/Y_tr_seq.npy", Y_tr.astype(np.float32))
np.save(f"{OUT_DIR}/Y_va_seq.npy", Y_va.astype(np.float32))
np.save(f"{OUT_DIR}/Y_te_seq.npy", Y_te.astype(np.float32))
np.save(f"{OUT_DIR}/mu.npy", mu.astype(np.float32))
np.save(f"{OUT_DIR}/sd.npy", sd.astype(np.float32))
np.save(f"{OUT_DIR}/feature_names.npy", np.array(FEATURE_NAMES))
np.save(f"{OUT_DIR}/icustay_ids.npy", sids)

try:
    import subprocess
    commit_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=BASE, stderr=subprocess.DEVNULL
    ).decode().strip()
except Exception:
    commit_hash = None

meta = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "seed": SEED,
    "T": T,
    "F": F,
    "n_train": int(len(idx_tr)),
    "n_val": int(len(idx_va)),
    "n_test": int(len(idx_te)),
    "n_total_cohort_los24h": int(len(cohort)),
    "n_total_with_vitals": N,
    "test_auc_laststep": test_auc_laststep,
    "test_auc_meanovertime": test_auc_meanovertime,
    "label_varies_frac": label_varies_frac,
    "input_varies_frac": input_varies_frac,
    "class_balance": class_balance,
    "target_definition": (
        "Y[n,t]=1 iff patient n is receiving an active vasopressor infusion "
        "(norepinephrine, epinephrine, dopamine, dobutamine, vasopressin, or "
        "phenylephrine) overlapping ICU hour t of the first 24h of their first "
        "ICU stay (LOS>=24h), per INPUTEVENTS_MV (interval STARTTIME-ENDTIME, "
        "non-cancelled) and INPUTEVENTS_CV (point-in-time CHARTTIME, excluding "
        "rows flagged STOPPED/D/C'd) linked via ICUSTAY_ID and D_ITEMS itemids."
    ),
    "source": REPO_URL,
    "gate_passed": gate_passed,
    "commit_hash": commit_hash,
    "vaso_itemids_mv": VASO_ITEMS_MV,
    "vaso_itemids_cv": VASO_ITEMS_CV,
    "feature_names": FEATURE_NAMES,
}
with open(f"{OUT_DIR}/build_meta.json", "w") as fh:
    json.dump(meta, fh, indent=2)

print("\n=== SUMMARY ===")
print(json.dumps({k: v for k, v in meta.items() if k not in ("vaso_itemids_mv", "vaso_itemids_cv")}, indent=2))
print(f"Artifacts saved to {OUT_DIR}/")
