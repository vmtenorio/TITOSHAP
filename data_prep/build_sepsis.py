"""
Build the PhysioNet/CinC Challenge 2019 Sepsis dataset as a genuine
Temporal-Input -> Temporal-Output (TITO) benchmark.

Source
------
PhysioNet/Computing in Cardiology Challenge 2019, training_setA
https://physionet.org/files/challenge-2019/1.0.0/
Per-patient hourly PSV files with columns HR, O2Sat, Temp, SBP, MAP, DBP,
Resp, EtCO2, <labs>, Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS,
SepsisLabel. SepsisLabel is 1 starting 6h before clinical sepsis onset for
septic patients and 0 throughout for non-septic patients -> a genuinely
time-varying (0->1 transition) per-timestep label for the septic subgroup.

Target definition
------------------
Y[i, t, 0] = SepsisLabel at hour t of the first T=24 hours of patient i's
ICU stay (the raw hourly PhysioNet label, not derived/relabelled).

Input features (F=6, densely recorded vitals)
----------------------------------------------
HR, O2Sat, Temp, SBP, MAP, Resp
Per patient: forward-fill then back-fill across time; any feature still
entirely missing for a patient is imputed with the TRAIN split's per-feature
median (computed after per-patient fill, from the raw pre-normalization
values).

Sampling for TITO balance
--------------------------
Patients who never develop sepsis produce an all-zero (constant) Y-window,
which does not exercise the temporal-output claim. To guarantee the TITO
gate (label_varies_frac >= 0.20, target >= 0.30) we keep ALL patients whose
first-T-hour window contains a 0->1 transition, and only fill the remainder
of the cohort (up to a fixed total) with a matched sample of non-transitioning
patients (constant-0 or constant-1 windows), so the transitioning group is a
guaranteed >=30% share of the built cohort by construction. This is an
explicit selection on the label used only to reach a usable class mix; the
per-timestep label itself is untouched (real PhysioNet SepsisLabel values).

Usage
-----
conda activate my_env
CUDA_VISIBLE_DEVICES=1 python build_sepsis.py
"""
import os
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import json
import glob
import time
import subprocess
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import tensorflow as tf

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = os.path.join(BASE, "data", "DATA_SEPSIS")
RAW_DIR = os.path.join(DATA_DIR, "raw", "training_setA")
SOURCE_URL = "https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/"

FEATURES = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
F = len(FEATURES)
T = 24
MIN_HOURS = 8

# Target size of the built cohort and minimum transitioning share.
MAX_PATIENTS = 8000
MIN_VARIES_FRAC = 0.30

TARGET_DEFINITION = (
    "Y[i,t,0] is the raw hourly PhysioNet/CinC-2019 SepsisLabel (0/1) for "
    "the first T=24 ICU hours of patient i; SepsisLabel flips 0->1 six hours "
    "before clinical sepsis onset for septic patients, giving a genuine "
    "within-window temporal transition (not a broadcast/constant label)."
)


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=CODE_DIR, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def manual_auc(y_true, y_score):
    """Tie-aware Mann-Whitney-U based ROC-AUC, no sklearn/scipy dependency."""
    y_true = np.asarray(y_true).astype(np.float64)
    y_score = np.asarray(y_score).astype(np.float64)
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    sorted_scores = y_score[order]
    # average ranks for ties
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j < n - 1 and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1  # 1-indexed
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_ranks_pos = ranks[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def load_patient(path):
    df = pd.read_csv(path, sep="|")
    return df


def build_patient_window(df):
    """Return (X (T,F) raw, y (T,) , n_hours_available) or None if too short."""
    n_hours = len(df)
    if n_hours < MIN_HOURS:
        return None

    feats = df[FEATURES].copy()
    # per-patient forward-fill then back-fill across time
    feats = feats.ffill().bfill()

    label = df["SepsisLabel"].values.astype(np.float32)

    # take first T hours; pad by repeating last row / last label if shorter
    if n_hours >= T:
        X = feats.iloc[:T].values.astype(np.float32)
        y = label[:T]
    else:
        pad_n = T - n_hours
        X = feats.values.astype(np.float32)
        X = np.vstack([X, np.repeat(X[-1:], pad_n, axis=0)])
        y = np.concatenate([label, np.repeat(label[-1], pad_n)])

    return X, y, n_hours


def main():
    t0 = time.time()
    timestamp = datetime.now(timezone.utc).isoformat()

    psv_files = sorted(glob.glob(os.path.join(RAW_DIR, "p*.psv")))
    print(f"Found {len(psv_files)} raw PSV files in {RAW_DIR}")
    if len(psv_files) < 1000:
        print("BLOCKER: fewer than 1000 raw PSV files found — download incomplete.")
        sys.exit(1)

    # ── Pass 1: parse every patient, build fixed-T windows ──────────────────
    all_X, all_y, all_ids, all_nhours = [], [], [], []
    n_short = 0
    for k, path in enumerate(psv_files):
        try:
            df = load_patient(path)
        except Exception as e:
            print(f"  skip {path}: {e}")
            continue
        res = build_patient_window(df)
        if res is None:
            n_short += 1
            continue
        X, y, n_hours = res
        all_X.append(X)
        all_y.append(y)
        all_ids.append(os.path.basename(path).replace(".psv", ""))
        all_nhours.append(n_hours)
        if (k + 1) % 5000 == 0:
            print(f"  parsed {k + 1}/{len(psv_files)} files...")

    all_X = np.stack(all_X)          # (N_all, T, F) raw
    all_y = np.stack(all_y)          # (N_all, T)
    all_ids = np.array(all_ids)
    print(f"Parsed {len(all_X)} patients with >= {MIN_HOURS}h "
          f"({n_short} dropped for insufficient length).")

    # ── Selection for TITO balance ──────────────────────────────────────────
    varies = (all_y[:, 1:] != all_y[:, :-1]).any(axis=1)
    idx_varies = np.where(varies)[0]
    idx_const = np.where(~varies)[0]
    print(f"Transitioning patients (0->1 within window): {len(idx_varies)} "
          f"({len(idx_varies) / len(all_y):.3f} of parsed cohort)")
    print(f"Constant-label patients: {len(idx_const)}")

    rng = np.random.default_rng(SEED)

    n_varies = len(idx_varies)
    # Cap total cohort size; keep all transitioning patients (up to cap),
    # fill remainder with constant patients such that varies frac stays >= target.
    n_varies_keep = min(n_varies, MAX_PATIENTS)  # keep as many as possible
    max_total_for_frac = int(n_varies_keep / MIN_VARIES_FRAC)
    n_total = min(MAX_PATIENTS, max_total_for_frac)
    n_const_keep = max(n_total - n_varies_keep, 0)
    n_const_keep = min(n_const_keep, len(idx_const))

    idx_varies_sel = rng.choice(idx_varies, size=n_varies_keep, replace=False) \
        if n_varies_keep < n_varies else idx_varies
    idx_const_sel = rng.choice(idx_const, size=n_const_keep, replace=False)

    sel_idx = np.concatenate([idx_varies_sel, idx_const_sel])
    rng.shuffle(sel_idx)

    X_sel = all_X[sel_idx]
    y_sel = all_y[sel_idx]
    ids_sel = all_ids[sel_idx]

    achieved_frac = float(varies[sel_idx].mean())
    print(f"Built cohort: N={len(sel_idx)}  "
          f"(varies={n_varies_keep}, constant={n_const_keep})  "
          f"label_varies_frac(pre-split)={achieved_frac:.3f}")

    # ── Split 60/20/20 (patient-level, stratified by transition flag) ───────
    varies_sel = varies[sel_idx]
    idx_all = np.arange(len(sel_idx))

    def stratified_split(idx, strata, fracs, seed):
        r = np.random.default_rng(seed)
        train_idx, val_idx, test_idx = [], [], []
        for s in np.unique(strata):
            group = idx[strata == s]
            r.shuffle(group)
            n = len(group)
            n_tr = int(round(fracs[0] * n))
            n_va = int(round(fracs[1] * n))
            train_idx.append(group[:n_tr])
            val_idx.append(group[n_tr:n_tr + n_va])
            test_idx.append(group[n_tr + n_va:])
        return (np.concatenate(train_idx), np.concatenate(val_idx),
                np.concatenate(test_idx))

    tr_idx, va_idx, te_idx = stratified_split(
        idx_all, varies_sel, (0.6, 0.2, 0.2), SEED
    )
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    rng.shuffle(te_idx)

    X_tr_raw, y_tr = X_sel[tr_idx], y_sel[tr_idx]
    X_va_raw, y_va = X_sel[va_idx], y_sel[va_idx]
    X_te_raw, y_te = X_sel[te_idx], y_sel[te_idx]

    print(f"Split sizes: train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)}")

    # ── Impute residual NaNs (features entirely missing for a patient) ─────
    # with TRAIN split per-feature median, then z-normalize with TRAIN stats.
    train_median = np.nanmedian(X_tr_raw.reshape(-1, F), axis=0)  # (F,)
    print(f"Train per-feature medians ({FEATURES}): {train_median}")

    def impute(X):
        X = X.copy()
        for f in range(F):
            nanmask = np.isnan(X[:, :, f])
            if nanmask.any():
                X[:, :, f][nanmask] = train_median[f]
        return X

    X_tr_imp = impute(X_tr_raw)
    X_va_imp = impute(X_va_raw)
    X_te_imp = impute(X_te_raw)

    mu = X_tr_imp.reshape(-1, F).mean(axis=0).reshape(1, 1, F).astype(np.float32)
    sd = X_tr_imp.reshape(-1, F).std(axis=0).reshape(1, 1, F).astype(np.float32)
    sd[sd == 0] = 1.0

    X_tr_norm = ((X_tr_imp - mu) / sd).astype(np.float32)
    X_va_norm = ((X_va_imp - mu) / sd).astype(np.float32)
    X_te_norm = ((X_te_imp - mu) / sd).astype(np.float32)

    Y_tr_seq = y_tr[..., np.newaxis].astype(np.float32)
    Y_va_seq = y_va[..., np.newaxis].astype(np.float32)
    Y_te_seq = y_te[..., np.newaxis].astype(np.float32)

    # sanity: confirm temporal input genuinely varies over T (not repeated rows)
    def frac_rows_identical_to_first(X):
        same_as_first = np.all(np.isclose(X, X[:, :1, :], atol=1e-6), axis=(1, 2))
        return float(same_as_first.mean())

    frac_const_input = frac_rows_identical_to_first(X_te_norm)
    print(f"Fraction of TEST patients whose input is constant over all T steps: "
          f"{frac_const_input:.4f} (should be near 0)")

    # ── HARD verification gate (contract) ───────────────────────────────────
    lab = Y_te_seq[..., 0]
    varies_test = (lab[:, 1:] != lab[:, :-1]).any(1)
    label_varies_frac = float(varies_test.mean())
    print(f"TEST label_varies_frac = {label_varies_frac:.4f}")

    if label_varies_frac < 0.20:
        print("BLOCKER: label_varies_frac < 0.20 on TEST split. "
              "TITO gate FAILED. Stopping without training/saving further.")
        meta_fail = {
            "timestamp": timestamp,
            "seed": SEED,
            "T": T,
            "F": F,
            "n_train": len(tr_idx),
            "n_val": len(va_idx),
            "n_test": len(te_idx),
            "label_varies_frac": label_varies_frac,
            "target_definition": TARGET_DEFINITION,
            "source": SOURCE_URL,
            "gate_passed": False,
            "blocker": "label_varies_frac < 0.20 on TEST split",
        }
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(os.path.join(DATA_DIR, "build_meta.json"), "w") as fh:
            json.dump(meta_fail, fh, indent=2)
        sys.exit(1)

    # ── Save input/label artifacts (contract) ───────────────────────────────
    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(os.path.join(DATA_DIR, "X_tr_norm.npy"), X_tr_norm)
    np.save(os.path.join(DATA_DIR, "X_va_norm.npy"), X_va_norm)
    np.save(os.path.join(DATA_DIR, "X_te_norm.npy"), X_te_norm)
    np.save(os.path.join(DATA_DIR, "Y_tr_seq.npy"), Y_tr_seq)
    np.save(os.path.join(DATA_DIR, "Y_va_seq.npy"), Y_va_seq)
    np.save(os.path.join(DATA_DIR, "Y_te_seq.npy"), Y_te_seq)
    np.save(os.path.join(DATA_DIR, "mu.npy"), mu)
    np.save(os.path.join(DATA_DIR, "sd.npy"), sd)
    np.save(os.path.join(DATA_DIR, "feature_names.npy"), np.array(FEATURES))
    np.save(os.path.join(DATA_DIR, "patient_ids_tr.npy"), ids_sel[tr_idx])
    np.save(os.path.join(DATA_DIR, "patient_ids_va.npy"), ids_sel[va_idx])
    np.save(os.path.join(DATA_DIR, "patient_ids_te.npy"), ids_sel[te_idx])

    print(f"Saved arrays to {DATA_DIR}")
    print(f"X_tr_norm {X_tr_norm.shape}  X_va_norm {X_va_norm.shape}  "
          f"X_te_norm {X_te_norm.shape}")
    print(f"Y_tr_seq {Y_tr_seq.shape}  Y_va_seq {Y_va_seq.shape}  "
          f"Y_te_seq {Y_te_seq.shape}")

    # ── Model (contract): 2-layer GRU, return_sequences=True, Dense(1, sigmoid) ─
    inputs = tf.keras.Input(shape=(T, F))
    x = tf.keras.layers.GRU(64, return_sequences=True)(inputs)
    x = tf.keras.layers.GRU(32, return_sequences=True)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=8, restore_best_weights=True, monitor="val_loss"
        ),
        tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, verbose=1),
    ]

    class_1_frac = float(Y_tr_seq.mean())
    print(f"Train per-timestep positive fraction: {class_1_frac:.4f}")
    # mild class weighting since sepsis-positive timesteps are the minority
    pos_weight = (1 - class_1_frac) / max(class_1_frac, 1e-6)
    sample_weight_tr = np.where(Y_tr_seq[..., 0] == 1, pos_weight, 1.0).astype(np.float32)

    history = model.fit(
        X_tr_norm, Y_tr_seq,
        sample_weight=sample_weight_tr,
        validation_data=(X_va_norm, Y_va_seq),
        epochs=60,
        batch_size=64,
        callbacks=callbacks,
        verbose=2,
    )

    model_path = os.path.join(DATA_DIR, "model_sepsis_gru.keras")
    model.save(model_path)
    print(f"Model saved -> {model_path}")

    # ── Evaluate: last-step and mean-over-time AUC on TEST ──────────────────
    y_pred_te = model.predict(X_te_norm, verbose=0).squeeze(-1)  # (N, T)

    # last-step AUC
    y_true_last = Y_te_seq[:, -1, 0]
    y_pred_last = y_pred_te[:, -1]
    test_auc_laststep = manual_auc(y_true_last, y_pred_last)

    # mean-over-time AUC: flatten all (patient, timestep) pairs
    y_true_flat = Y_te_seq[..., 0].reshape(-1)
    y_pred_flat = y_pred_te.reshape(-1)
    test_auc_meanovertime = manual_auc(y_true_flat, y_pred_flat)

    print(f"TEST AUC (last-step): {test_auc_laststep:.4f}")
    print(f"TEST AUC (mean-over-time, all steps pooled): {test_auc_meanovertime:.4f}")

    class_balance = {
        "train_pos_frac_per_timestep": float(Y_tr_seq.mean()),
        "val_pos_frac_per_timestep": float(Y_va_seq.mean()),
        "test_pos_frac_per_timestep": float(Y_te_seq.mean()),
        "train_patient_frac_ever_positive": float((Y_tr_seq.max(axis=1)[..., 0] == 1).mean()),
        "val_patient_frac_ever_positive": float((Y_va_seq.max(axis=1)[..., 0] == 1).mean()),
        "test_patient_frac_ever_positive": float((Y_te_seq.max(axis=1)[..., 0] == 1).mean()),
    }

    build_meta = {
        "timestamp": timestamp,
        "seed": SEED,
        "T": T,
        "F": F,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "n_parsed_total": int(len(all_X)),
        "n_dropped_too_short": int(n_short),
        "n_transitioning_available": int(n_varies),
        "n_transitioning_kept": int(n_varies_keep),
        "n_constant_kept": int(n_const_keep),
        "test_auc_laststep": test_auc_laststep,
        "test_auc_meanovertime": test_auc_meanovertime,
        "target_definition": TARGET_DEFINITION,
        "source": SOURCE_URL,
        "features": FEATURES,
        "min_hours_required": MIN_HOURS,
        "class_balance": class_balance,
        "label_varies_frac": label_varies_frac,
        "gate_passed": True,
        "gate_threshold": 0.20,
        "gate_target": 0.30,
        "frac_input_constant_over_time_test": frac_const_input,
        "sampling_procedure": (
            "Kept all patients with a within-first-24h SepsisLabel 0->1 "
            "transition (up to cap), then filled remainder of an "
            f"{MAX_PATIENTS}-patient cohort cap with a random sample of "
            "non-transitioning (constant-label) patients such that the "
            "transitioning share is >= 30% of the built cohort; split "
            "60/20/20 stratified by the transition flag."
        ),
        "git_commit": get_git_commit(),
        "build_seconds": time.time() - t0,
    }

    with open(os.path.join(DATA_DIR, "build_meta.json"), "w") as fh:
        json.dump(build_meta, fh, indent=2)
    print(f"Saved build_meta.json -> {os.path.join(DATA_DIR, 'build_meta.json')}")

    print("\n=== SUMMARY ===")
    print(json.dumps(build_meta, indent=2))


if __name__ == "__main__":
    main()
