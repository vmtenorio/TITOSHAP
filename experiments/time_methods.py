import os, sys, time, json
BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"]=""; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from tensorflow.keras.models import load_model
import metrics_tito as mt
ds, mdl = sys.argv[1], sys.argv[2]
D=fos.path.join(BASE, "data", ds)
X=np.load(D+"/X_te_norm.npy").astype(np.float32); model=load_model(f"{D}/{mdl}",compile=False)
T,F=X.shape[1:]; mu=X.mean(axis=(0,1)).astype(np.float32)
class Counter:
    """Counts input rows passed to predict / __call__ (forward evaluations)."""
    def __init__(s,m): s.m=m; s.n=0
    def predict(s,x,*a,**k): s.n+=len(x); return s.m.predict(x,*a,**k)
    def __call__(s,x,*a,**k): s.n+=int(x.shape[0]); return s.m(x,*a,**k)
    def __getattr__(s,a): return getattr(s.m,a)
res={}
for m in mt._DISPATCH:
    if m=="Random": continue
    cm = model if m in ("IntGrad","GradxInput") else Counter(model)
    mt.method_cell_attr(m,X[0],cm,T,F,mu_f=mu,rng=np.random.RandomState(0))  # warm-up/trace
    if hasattr(cm,"n"): cm.n=0
    t0=time.time()
    for i in (1,2): mt.method_cell_attr(m,X[i],cm,T,F,mu_f=mu,rng=np.random.RandomState(i))
    sec=(time.time()-t0)/2
    fwd = cm.n/2 if hasattr(cm,"n") else None
    res[m]=(sec,fwd)
    print(f"{ds} {m:15s} {sec:8.3f} s/inst  forward_evals/inst={fwd}", flush=True)
