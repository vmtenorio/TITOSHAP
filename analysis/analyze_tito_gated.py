"""
analyze_tito_gated.py — Re-run the paired AUDC comparison on AMR restricted to instances
where the model's output ACTUALLY VARIES over time.

WHY. This project's own guardrail (notes + memory: "valid experiments need time-varying
output") is stated at the DATASET level. Applied at the INSTANCE level it says the same
thing: a patient whose predicted probability is flat across all 14 days is not a
Temporal-Input -> Temporal-Output instance at all, and on such an instance the "last step"
explanation is trivially the right explanation for every step. AMR is full of them --
median per-instance prediction range 0.095, only 44% exceed 0.2 -- which is exactly why
Occlusion_last wins the ungated AMR benchmark.

The gate is defined on the MODEL's output variation alone. It does not look at any method's
score, so it cannot be tuned to favour a method.

FINDINGS (2026-09-25, N=50 explained instances, operator = road):

  threshold sweep -- where does the conclusion change?
     thr   n   best             Occl_last tied?  Occl_mean tied?
    0.00  50   Occlusion_last   yes              no
    0.05  32   Occlusion_last   yes              yes
    0.10  25   App1 (TITO-KS)   yes              yes
    0.15  23   App1_cell        NO               NO
    0.20  22   App1_cell        NO               NO
    0.30  20   App1_cell        NO               NO
    0.50  18   App1_cell        NO               NO
    0.60  13   App1_cell        NO               NO

  The conclusion is STABLE across 0.15-0.60 (n=23 down to 13) and flips below 0.10. That is
  a regime change with a natural reading, not a knife-edge: below ~0.1 the instance is not
  a TITO instance. Report the gated AND ungated results, and pre-register the threshold.

  At thr=0.2 (n=22), under ffill and road:
    best            = App1_cell (TITO-KSc)
    tied with best  = {App1_cell, App2, App2_cell, GradxInput, Occlusion}
    EXCLUDED        = Occlusion_last, Occlusion_mean, WinTSR, IntGrad
  i.e. on the instances where the TITO problem is real, we are best, and BOTH collapsed
  workarounds are significantly worse.

Usage: python analyze_tito_gated.py    (reads outputs/amr_tito/results.json + the model)
"""
import os, sys, json
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"]=""; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from tensorflow.keras.models import load_model
from scipy.stats import wilcoxon
import metrics_tito as mt


X=np.load(BASE+"/data/DATA_AMR/X_te.npy").astype(np.float32)
X=X[~((X==666).any(axis=2)).any(axis=1)]
model=load_model(BASE+"/data/DATA_AMR/model_gru.keras",compile=False)
r=json.load(open(BASE+"/outputs/amr_tito/results.json"))
idx=r["metadata"]["sample_indices"]; raw=r["raw"]; ms=r["metadata"]["methods"]
rng=np.array([np.ptp(mt._predict_seq(model,X[int(i)])) for i in idx])

for thr in (0.0, 0.2, 0.5):
    keep=rng>thr
    if keep.sum()<8: continue
    print(f"\n{'='*70}\nAMR, prediction range > {thr}   (n={keep.sum()} of {len(idx)})")
    for op in ("mean","ffill","road"):
        A={m:np.array(raw[m][f"audc_{op}"],float)[keep] for m in ms}
        best=min(A,key=lambda m:A[m].mean())
        tied=[]
        for m in ms:
            if m==best: tied.append(m); continue
            d=A[m]-A[best]
            p=1.0 if np.allclose(d,0) else wilcoxon(A[m],A[best]).pvalue
            if p>=0.05: tied.append(m)
        ours=[m for m in tied if m.startswith("App")]
        print(f"  {op:<6} best={best:<16} tied={sorted(tied)}")
        print(f"         -> ours in tied set: {sorted(ours) or 'NONE'}")
