"""SYNTH-INT: TITO synthetic with additive window, lagged multiplicative interaction and a correlated distractor.
score[n,t] = mean(X[n,t-2:t+1,0]) + mean(X[n,t-6:t-3,3]*X[n,t-6:t-3,4])   (lag term = 0 if window empty)
y[n,t] = 1{score>0};  X[:,:,2] = 0.8*X[:,:,0] + 0.6*eps  (correlated, non-causal distractor)"""
import os, sys, json, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import tensorflow as tf
from sklearn.metrics import roc_auc_score
SEED=42; np.random.seed(SEED); tf.random.set_seed(SEED)
N,T,F=4000,20,10; OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
rng=np.random.RandomState(SEED); X=rng.randn(N,T,F).astype(np.float32)
X[:,:,2]=0.8*X[:,:,0]+0.6*rng.randn(N,T)
A_WIN=lambda t:(max(0,t-2),t)          # inclusive
P_WIN=lambda t:(max(0,t-6),t-4)        # inclusive, empty if t<4
Y=np.zeros((N,T),np.float32); G=np.zeros((T,T,F),np.float32)
for t in range(T):
    a0,a1=A_WIN(t); sc=X[:,a0:a1+1,0].mean(1); G[t,a0:a1+1,0]=1
    p0,p1=P_WIN(t)
    if p1>=0 and p1>=p0:
        sc=sc+(X[:,p0:p1+1,3]*X[:,p0:p1+1,4]).mean(1); G[t,p0:p1+1,3]=1; G[t,p0:p1+1,4]=1
    Y[:,t]=sc>0
vf=float(((Y[:,1:]!=Y[:,:-1]).any(1)).mean()); assert vf>0.2
ntr,nva=3200,400
mu=X[:ntr].mean((0,1),keepdims=True); sd=X[:ntr].std((0,1),keepdims=True)+1e-8
Xn=(X-mu)/sd; Ys=Y[...,None]
inp=tf.keras.Input((T,F)); h=tf.keras.layers.GRU(64,return_sequences=True)(inp)
h=tf.keras.layers.GRU(32,return_sequences=True)(h); out=tf.keras.layers.Dense(1,activation="sigmoid")(h)
m=tf.keras.Model(inp,out); m.compile(tf.keras.optimizers.Adam(1e-3),"binary_crossentropy")
hist=m.fit(Xn[:ntr],Ys[:ntr],validation_data=(Xn[ntr:ntr+nva],Ys[ntr:ntr+nva]),epochs=150,batch_size=64,verbose=0,
  callbacks=[tf.keras.callbacks.EarlyStopping(patience=10,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(patience=4,factor=0.5)])
P=m.predict(Xn[ntr+nva:],verbose=0)[...,0]; Yt=Y[ntr+nva:]
auc=[float(roc_auc_score(Yt[:,t],P[:,t])) for t in range(T)]
m.save(OUT+"/model_synth_gru.keras")
np.save(OUT+"/X_te_norm.npy",Xn[ntr+nva:]); np.save(OUT+"/Y_te_seq.npy",Ys[ntr+nva:]); np.save(OUT+"/gt_mask_per_tout.npy",G)
np.save(OUT+"/mu.npy",mu); np.save(OUT+"/sd.npy",sd)
meta=dict(N=N,T=T,F=F,seed=SEED,label_varies_frac=vf,frac1=float(Y.mean()),auc_per_step=auc,auc_mean=float(np.mean(auc)),
          epochs=len(hist.history["loss"]),corr_f0_f2=float(np.corrcoef(X[:,:,0].ravel(),X[:,:,2].ravel())[0,1]))
json.dump(meta,open(OUT+"/build_meta.json","w"),indent=1); print(json.dumps({k:v for k,v in meta.items() if k!="auc_per_step"}),"\nAUC per step",np.round(auc,3))
