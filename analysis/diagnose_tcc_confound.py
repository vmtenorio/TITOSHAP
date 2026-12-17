"""
diagnose_tcc_confound.py — Is tcc measuring "the explanation tracks the model", or just
"the explanation barely changes"?

tcc = corr_t( 1 - cos(Phi[t], Phi[t+1]), |p[t+1] - p[t]| ) is scale-invariant, so a method
whose explanation is nearly constant but wobbles in proportion to the prediction scores
high. This script measures the confound directly: Spearman correlation between a method's
raw coherence (how constant it is) and its tcc, across methods.

Finding (2026-09-25):
  synthetic  rho = -0.673 (p=0.03)  -> the confound runs the OTHER way; ranking is sound.
  AMR        rho = +0.915 (p=0.00)  -> on all 50 instances tcc ranks methods almost exactly
                                       by how constant they are. NOT trustworthy as-is.

AMR's output barely moves (median per-instance prediction range 0.095; only 44% of the
explained instances exceed 0.2), and tcc is undefined in spirit when there is no output
movement to track. Gating on prediction range drops the confound to rho = +0.44 (n=22,
p=0.20) and +0.53 (n=18, p=0.12), and TITO-SMO (App3) stays top. So the AMR tcc ranking is
suggestive rather than decisive, and any claim from it must state the gate.

Usage: python diagnose_tcc_confound.py     (reads outputs/amr_tito/results.json only)
"""
import os, sys, json
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"]=""; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from tensorflow.keras.models import load_model
import metrics_tito as mt
from scipy.stats import spearmanr


X=np.load(BASE+"/data/DATA_AMR/X_te.npy").astype(np.float32)
full=~((X==666).any(axis=2)).any(axis=1); X=X[full]
model=load_model(BASE+"/data/DATA_AMR/model_gru.keras",compile=False)
r=json.load(open(BASE+"/outputs/amr_tito/results.json"))
idx=r["metadata"]["sample_indices"]; raw=r["raw"]; ms=r["metadata"]["methods"]

rng_pred=np.array([np.ptp(mt._predict_seq(model,X[int(i)])) for i in idx])
print(f"AMR prediction range over the 50 explained instances:")
print(f"  median={np.median(rng_pred):.3f}  mean={rng_pred.mean():.3f}  "
      f"frac>0.2: {(rng_pred>0.2).mean():.2f}  frac>0.5: {(rng_pred>0.5).mean():.2f}")

for thr in (0.0, 0.2, 0.5):
    keep=rng_pred>thr
    if keep.sum()<5: continue
    live=[m for m in ms if np.array(raw[m]["tcc"],float).mean()!=0.0]
    tcc={m:np.array(raw[m]["tcc"],float)[keep].mean() for m in live}
    coh={m:np.array(raw[m]["coherence"],float)[keep].mean() for m in live}
    rho,p=spearmanr([coh[m] for m in live],[tcc[m] for m in live])
    top=sorted(live,key=lambda m:-tcc[m])[:4]
    print(f"\n  range>{thr}  (n={keep.sum()})  spearman(coh,tcc)={rho:+.3f} p={p:.3f}")
    print("    top4 by tcc:", ", ".join(f"{m}={tcc[m]:.3f}(coh {coh[m]:.2f})" for m in top))
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"]=""; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from tensorflow.keras.models import load_model
import metrics_tito as mt
from scipy.stats import spearmanr

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
X=np.load(BASE+"/data/DATA_AMR/X_te.npy").astype(np.float32)
full=~((X==666).any(axis=2)).any(axis=1); X=X[full]
model=load_model(BASE+"/data/DATA_AMR/model_gru.keras",compile=False)
r=json.load(open(BASE+"/outputs/amr_tito/results.json"))
idx=r["metadata"]["sample_indices"]; raw=r["raw"]; ms=r["metadata"]["methods"]

rng_pred=np.array([np.ptp(mt._predict_seq(model,X[int(i)])) for i in idx])
print(f"AMR prediction range over the 50 explained instances:")
print(f"  median={np.median(rng_pred):.3f}  mean={rng_pred.mean():.3f}  "
      f"frac>0.2: {(rng_pred>0.2).mean():.2f}  frac>0.5: {(rng_pred>0.5).mean():.2f}")

for thr in (0.0, 0.2, 0.5):
    keep=rng_pred>thr
    if keep.sum()<5: continue
    live=[m for m in ms if np.array(raw[m]["tcc"],float).mean()!=0.0]
    tcc={m:np.array(raw[m]["tcc"],float)[keep].mean() for m in live}
    coh={m:np.array(raw[m]["coherence"],float)[keep].mean() for m in live}
    rho,p=spearmanr([coh[m] for m in live],[tcc[m] for m in live])
    top=sorted(live,key=lambda m:-tcc[m])[:4]
    print(f"\n  range>{thr}  (n={keep.sum()})  spearman(coh,tcc)={rho:+.3f} p={p:.3f}")
    print("    top4 by tcc:", ", ".join(f"{m}={tcc[m]:.3f}(coh {coh[m]:.2f})" for m in top))
