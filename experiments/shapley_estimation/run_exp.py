"""Run all explainers on one dataset dir; instances [I0, I0+NI). Appends to results_<tag>_<I0>.json"""
import os, sys, json, time, numpy as np
os.environ["RIDGE"]=os.environ.get("RIDGE","1e-3")
D=sys.argv[1]; TAG=sys.argv[2]
sys.argv=[sys.argv[0], D]
import core as C
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import tensorflow as tf
T,F,m=C.T,C.F,C.m
C.X=np.load(D+"/X_te_norm.npy"); C.G=np.load(D+"/gt_mask_per_tout.npy"); G=C.G

def ig_per_output(x, steps=50):
    al=np.linspace(0,1,steps+1)[1:]
    path=tf.constant((al[:,None,None]*x[None]).astype(np.float32))
    with tf.GradientTape(persistent=True) as tp:
        tp.watch(path); o=C.model(path,training=False)[...,0]; outs=[o[:,t] for t in range(T)]
    A=np.stack([tp.gradient(outs[t],path).numpy().mean(0)*x for t in range(T)]); return A
def gxi_per_output(x):
    xx=tf.constant(x[None].astype(np.float32))
    with tf.GradientTape(persistent=True) as tp:
        tp.watch(xx); o=C.model(xx,training=False)[0,:,0]; outs=[o[t] for t in range(T)]
    return np.stack([tp.gradient(outs[t],xx).numpy()[0]*x for t in range(T)])

def comp_ap(A, feats):
    """AP of GT cells of the given features vs all non-GT cells, averaged over t where that component exists."""
    r=[]
    for t in range(T):
        g=G[t]; pos=np.zeros_like(g,bool); pos[:,feats]=g[:,feats]>0
        if pos.sum()==0: continue
        sel=pos|(g==0); r.append(average_precision_score(pos[sel],np.abs(A[t])[sel]))
    return float(np.mean(r)) if r else np.nan
def mass_feat(A,f): a=np.abs(A); return float(a[:,:,f].sum()/a.sum())
def spear(A,R):
    v=[]
    for t in range(T):
        a=np.abs(A[t,:t+1]).ravel(); r=np.abs(R[t,:t+1]).ravel(); v.append(spearmanr(a,r)[0])
    return float(np.nanmean(v))

def metrics(A,R,y0,yE):
    d=dict(rel=C.relerr(A,R),spear=spear(A,R),ap=C.ap_step(A),patk=C.patk(A),leak=C.leak(A),gap=C.complete_gap(A,y0,yE),
           mass_f2=mass_feat(A,2))
    if "INT" in TAG: d.update(ap_add=comp_ap(A,[0]),ap_int=comp_ap(A,[3,4]))
    return d

I0=int(os.environ.get("I0",0)); NI=int(os.environ.get("NI",1)); REPS=int(os.environ.get("REPS",2)); REFP=int(os.environ.get("REFP",300))
budgets=[402,2010,8040]; rows=[]; t0=time.time()
for n in range(I0,I0+NI):
    x=C.X[n]; y0=C.f(x[None])[0]; yE=C.f(np.zeros((1,T,F)))[0]
    R=C.perm_shared(x,REFP*2*(m+1),np.random.default_rng(10_000+n),y0,yE)
    R2=C.perm_shared(x,REFP*2*(m+1),np.random.default_rng(20_000+n),y0,yE)
    rows.append(dict(inst=n,method="Ref-noise",B=0,**metrics(R2,R,y0,yE)))
    rows.append(dict(inst=n,method="Shapley-ref",B=2*REFP*2*(m+1),**metrics(R,R,y0,yE)))
    rows.append(dict(inst=n,method="Occlusion",B=m+1,**metrics(C.occlusion(x,y0),R,y0,yE)))
    rows.append(dict(inst=n,method="IG",B=50*T,**metrics(ig_per_output(x),R,y0,yE)))
    rows.append(dict(inst=n,method="GradxInput",B=T,**metrics(gxi_per_output(x),R,y0,yE)))
    for B in budgets:
        for name,fn in [("TITO-SHAP-S",C.ks_shared),("TITO-SHAP-SC",C.ks_shared_causal),("Perm-shared",C.perm_shared),
                        ("KS-loop",lambda x,B,r,a,b: C.ks_loop(x,B,r,a,b,False)),("KS-loop-causal",lambda x,B,r,a,b: C.ks_loop(x,B,r,a,b,True))]:
            for rep in range(REPS):
                A=fn(x,B,np.random.default_rng(1000*n+rep+7*B),y0,yE)
                rows.append(dict(inst=n,method=name,B=B,rep=rep,**metrics(A,R,y0,yE)))
    with open(f"res_{TAG}.jsonl","a") as fh:
        for r in rows: fh.write(json.dumps({k:(float(v) if isinstance(v,(np.floating,float)) else v) for k,v in r.items()})+"\n")
    rows=[]
    print(f"[{TAG}] inst {n} done {time.time()-t0:.0f}s",flush=True)

