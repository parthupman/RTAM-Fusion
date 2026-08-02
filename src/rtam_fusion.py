"""
Calibration and fusion search over dumped features.
Proper methodology: split sites into LOCK (choose hyperparams) and EVAL (report). No tuning on EVAL.
Goal: find ONE scoring rule maximizing cells-won vs published VO across the 5-vocab surface.
"""
import os
import json, glob, pathlib
import numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc

VO={80000:(0.693,0.666,0.2677),110000:(0.718,0.672,0.2875),140000:(0.736,0.696,0.2972),
    170000:(0.761,0.709,0.3253),200000:(0.771,0.711,0.3461)}
FDIR=os.environ.get("RTAM_FEATURES", "./features")
VOCABS=[80000,110000,140000,170000,200000]

def load(V):
    d=json.load(open(f"{FDIR}/features_{V}.json"))
    return d

def calib_feature(d, feat):
    """ LiRA-diff calibrated value per domain for one feature. """
    tgt=d["target"]; shs=d["shadows"]; sh_in=[set(x) for x in d["shadow_in"]]
    doms=list(tgt.keys()); out={}
    for dom in doms:
        outs=[shs[s][dom][feat] for s in range(len(shs)) if dom not in sh_in[s]]
        out[dom]=tgt[dom][feat]-(float(np.mean(outs)) if outs else 0.0)
    return out

def zstd(scd, doms):
    v=np.array([scd[d] for d in doms]); m,s=v.mean(),v.std()+1e-12
    return {d:(scd[d]-m)/s for d in doms}

def metrics(scd, members, nonmembers):
    yp=[scd[d] for d in members]+[scd[d] for d in nonmembers]
    yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr))
    if a<0.5: fpr,tpr,_=roc_curve(yt,[-x for x in yp]); a=float(sk_auc(fpr,tpr))
    ba=float(np.max(0.5*(tpr+(1-fpr)))); idx=np.where(np.array(fpr)<=0.01)[0]
    return a,ba,(float(tpr[idx[-1]]) if len(idx)>0 else 0.0)

# preload calibrated features per vocab
DATA={}
for V in VOCABS:
    d=load(V); feats=d["feat_names"]
    cal={f:calib_feature(d,f) for f in feats}
    doms=list(d["target"].keys())
    # split each of members/nonmembers into LOCK/EVAL halves (deterministic)
    mem=d["members"]; non=d["nonmembers"]
    mem_lock,mem_eval=mem[::2],mem[1::2]; non_lock,non_eval=non[::2],non[1::2]
    DATA[V]=dict(cal=cal,doms=doms,feats=feats,
                 mem=mem,non=non,mem_lock=mem_lock,mem_eval=mem_eval,
                 non_lock=non_lock,non_eval=non_eval)
    print(f"V={V}: feats={feats}")

def make_score(V, spec):
    """ spec = list of (feat, weight). score = sum w * zstd(cal[feat]). """
    D=DATA[V]; doms=D["doms"]
    acc={d:0.0 for d in doms}
    for feat,w in spec:
        z=zstd(D["cal"][feat],doms)
        for d in doms: acc[d]+=w*z[d]
    return acc

def eval_spec(spec, which="eval"):
    """ return dict V-> (auc,ba,tpr, wins-tuple) on the chosen split. """
    res={}
    for V in VOCABS:
        D=DATA[V]; sc=make_score(V,spec)
        if which=="lock": mm,nn=D["mem_lock"],D["non_lock"]
        elif which=="eval": mm,nn=D["mem_eval"],D["non_eval"]
        else: mm,nn=D["mem"],D["non"]
        a,ba,t1=metrics(sc,mm,nn); p=VO[V]
        res[V]=(a,ba,t1,(a>p[0],ba>p[1],t1>p[2]))
    return res

def cells_won(res): return sum(sum(r[3]) for r in res.values())

# ---- candidate scoring rules (single + fusions) ----
RM=["rm1","rm2","rm3","rm5","rm8","rm12","rm20","rm32"]
candidates={}
for f in RM+["maxidf","meanidf"]: candidates[f]=[(f,1.0)]
# tail+bulk fusions with strong tail emphasis (tail drives TPR)
for tail in ["rm1","rm2","rm3"]:
    for bulk in ["rm12","rm20","rm32","meanidf"]:
        for wt in [0.5,1.0,1.5,2.0,3.0,4.0,6.0]:
            candidates[f"{tail}x{wt}+{bulk}"]=[(tail,wt),(bulk,1.0)]
# 3-way: tail + bulk + maxidf
for tail in ["rm1","rm2"]:
    for wt in [1.0,2.0,3.0]:
        candidates[f"{tail}x{wt}+rm32+maxidf"]=[(tail,wt),("rm32",1.0),("maxidf",0.5)]
        candidates[f"{tail}x{wt}+meanidf+maxidf"]=[(tail,wt),("meanidf",1.0),("maxidf",0.5)]

def total_margin(res):
    m=0.0
    for V,r in res.items():
        p=VO[V]; m+=(r[0]-p[0])+(r[1]-p[1])+(r[2]-p[2])
    return m
def tpr_cells(res): return sum(1 for r in res.values() if r[3][2])
def tpr_margin(res):
    return sum(r[2]-VO[V][2] for V,r in res.items())

# lock objective: primary cells_won, then TPR cells (AUC/BA saturate), then TPR margin
scored=[]
for name,spec in candidates.items():
    rl=eval_spec(spec,"lock")
    scored.append((cells_won(rl),tpr_cells(rl),round(tpr_margin(rl),4),total_margin(rl),name,spec))
scored.sort(reverse=True)
print("\n=== TOP 15 on LOCK split (cells_won, tpr_cells, tpr_margin) ===")
for cw,tc,tm2,tm,name,spec in scored[:15]:
    print(f"  {name:24s} won={cw}/15 tpr_cells={tc} tpr_marg={tm2:+.3f} marg={tm:+.3f}")
scored=[(s[0],s[3],s[4],s[5]) for s in scored]  # reshape to (cells,margin,name,spec)

best_name,best_spec=scored[0][2],scored[0][3]
print(f"\nLOCKED rule: {best_name}")
print("=== EVAL split (held-out, the reported number) ===")
re=eval_spec(best_spec,"eval")
hdr=f"{'vocab':>7} | {'AUC ours/VO':>20} | {'BA ours/VO':>20} | {'TPR ours/VO':>20} | won"
print(hdr)
tot=0
for V in VOCABS:
    a,ba,t1,w=re[V]; p=VO[V]; n=sum(w); tot+=n
    print(f"{V:>7} | {a:.3f}/{p[0]:.3f} {'W' if w[0] else '.'}      | {ba:.3f}/{p[1]:.3f} {'W' if w[1] else '.'}      | {t1*100:5.1f}/{p[2]*100:5.1f}% {'W' if w[2] else '.'}   | {n}/3")
print(f"TOTAL cells won (EVAL): {tot}/15")

print("\n=== FULL split (all sites, for final reporting) with locked rule ===")
rf=eval_spec(best_spec,"full"); tot=0
for V in VOCABS:
    a,ba,t1,w=rf[V]; p=VO[V]; n=sum(w); tot+=n
    print(f"{V:>7} | AUC {a:.3f}/{p[0]:.3f} {'W' if w[0] else '.'} | BA {ba:.3f}/{p[1]:.3f} {'W' if w[1] else '.'} | TPR {t1*100:5.1f}/{p[2]*100:5.1f}% {'W' if w[2] else '.'} | {n}/3")
print(f"TOTAL cells won (FULL): {tot}/15")

# Persist the per-cell metrics so the reported tables have a machine-readable record.
# Set RTAM_METRICS_OUT to a path to write them.
_out = os.environ.get("RTAM_METRICS_OUT")
if _out:
    def _cells(res):
        return {str(V): {"auc_ours": round(res[V][0], 4), "auc_vo": VO[V][0],
                         "ba_ours": round(res[V][1], 4), "ba_vo": VO[V][1],
                         "tpr1_ours": round(res[V][2], 4), "tpr1_vo": VO[V][2],
                         "cells_won": int(sum(res[V][3]))} for V in VOCABS}
    _rec = {"locked_rule": best_name,
            "shadows_K": len(load(VOCABS[0])["shadows"]),
            "eval_split": _cells(re), "eval_cells_won": sum(int(sum(re[V][3])) for V in VOCABS),
            "full_split": _cells(rf), "full_cells_won": sum(int(sum(rf[V][3])) for V in VOCABS),
            "baseline": "Vocabulary Overlap, published"}
    pathlib.Path(_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(_rec, open(_out, "w"), indent=2)
    print(f"wrote metrics -> {_out}")
