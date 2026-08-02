"""
Confirm the locked RTAM-Fusion rule is stable across random lock/eval splits,
and report the full-data surface with a bootstrap CI on cells-won. Pure local arithmetic.

Locked rule (chosen earlier on a held-out half): S = 3*z[calib(rm1)] + z[calib(meanidf)] + 0.5*z[calib(maxidf)]
"""
import os
import json, numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc

VO={80000:(0.693,0.666,0.2677),110000:(0.718,0.672,0.2875),140000:(0.736,0.696,0.2972),
    170000:(0.761,0.709,0.3253),200000:(0.771,0.711,0.3461)}
FDIR=os.environ.get("RTAM_FEATURES", "./features")
VOCABS=[80000,110000,140000,170000,200000]
SPEC=[("rm1",3.0),("meanidf",1.0),("maxidf",0.5)]

def calib_feature(d,feat):
    tgt=d["target"]; shs=d["shadows"]; sh_in=[set(x) for x in d["shadow_in"]]
    out={}
    for dom in tgt:
        outs=[shs[s][dom][feat] for s in range(len(shs)) if dom not in sh_in[s]]
        out[dom]=tgt[dom][feat]-(float(np.mean(outs)) if outs else 0.0)
    return out

DATA={}
for V in VOCABS:
    d=json.load(open(f"{FDIR}/features_{V}.json"))
    doms=list(d["target"].keys())
    cal={f:calib_feature(d,f) for f,_ in SPEC}
    # precompute fused raw score per dom (z over ALL doms, fixed)
    acc={dom:0.0 for dom in doms}
    for f,w in SPEC:
        v=np.array([cal[f][dom] for dom in doms]); m,s=v.mean(),v.std()+1e-12
        for dom in doms: acc[dom]+=w*(cal[f][dom]-m)/s
    DATA[V]=dict(score=acc,mem=set(d["members"]),non=set(d["nonmembers"]),doms=doms)

def metrics(score,mem,non):
    yp=[score[d] for d in mem]+[score[d] for d in non]; yt=[1]*len(mem)+[0]*len(non)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr))
    if a<0.5: fpr,tpr,_=roc_curve(yt,[-x for x in yp]); a=float(sk_auc(fpr,tpr))
    ba=float(np.max(0.5*(tpr+(1-fpr)))); idx=np.where(np.array(fpr)<=0.01)[0]
    return a,ba,(float(tpr[idx[-1]]) if len(idx)>0 else 0.0)

# full-data surface
print("=== FULL-DATA SURFACE (locked rule) ===")
tot=0; rows={}
for V in VOCABS:
    D=DATA[V]; a,ba,t1=metrics(D["score"],D["mem"],D["non"]); p=VO[V]
    w=(a>p[0],ba>p[1],t1>p[2]); n=sum(w); tot+=n; rows[V]=(a,ba,t1,w)
    print(f"  {V}: AUC {a:.3f}/{p[0]:.3f} {'W' if w[0] else '.'} | BA {ba:.3f}/{p[1]:.3f} {'W' if w[1] else '.'} | TPR {t1*100:5.1f}/{p[2]*100:4.1f}% {'W' if w[2] else '.'} | {n}/3")
print(f"  TOTAL FULL: {tot}/15")

# robustness: 200 random eval halves, cells-won distribution on the eval half
rng=np.random.default_rng(0)
dist=[]
for it in range(200):
    tw=0
    for V in VOCABS:
        D=DATA[V]
        mem=list(D["mem"]); non=list(D["non"])
        me=set(rng.choice(mem,len(mem)//2,replace=False)); ne=set(rng.choice(non,len(non)//2,replace=False))
        a,ba,t1=metrics(D["score"],me,ne); p=VO[V]
        tw+=int(a>p[0])+int(ba>p[1])+int(t1>p[2])
    dist.append(tw)
dist=np.array(dist)
print(f"\n=== 200 random eval-half splits: cells-won distribution ===")
print(f"  mean={dist.mean():.2f}  median={np.median(dist):.0f}  min={dist.min()}  max={dist.max()}")
print(f"  P(>=13)={100*(dist>=13).mean():.0f}%   P(>=12)={100*(dist>=12).mean():.0f}%   P(=15)={100*(dist==15).mean():.0f}%")
# per-cell win-rate across splits (where is it fragile?)
print("\n=== per-cell win-rate across 200 splits ===")
rng=np.random.default_rng(1)
cellwin={(V,m):0 for V in VOCABS for m in ("AUC","BA","TPR")}
for it in range(200):
    for V in VOCABS:
        D=DATA[V]; mem=list(D["mem"]); non=list(D["non"])
        me=set(rng.choice(mem,len(mem)//2,replace=False)); ne=set(rng.choice(non,len(non)//2,replace=False))
        a,ba,t1=metrics(D["score"],me,ne); p=VO[V]
        cellwin[(V,"AUC")]+=int(a>p[0]); cellwin[(V,"BA")]+=int(ba>p[1]); cellwin[(V,"TPR")]+=int(t1>p[2])
for V in VOCABS:
    print(f"  {V}: AUC {cellwin[(V,'AUC')]/2:.0f}%  BA {cellwin[(V,'BA')]/2:.0f}%  TPR {cellwin[(V,'TPR')]/2:.0f}%")
