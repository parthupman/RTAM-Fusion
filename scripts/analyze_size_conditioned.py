import json, numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc
d=json.load(open("sized_feats/sized_feats_200000_full.json"))
sizes=d["sizes"]; members=d["members"]; nonmembers=d["nonmembers"]; sh_in=[set(x) for x in d["shadow_in"]]
RM=["rm1","rm2","rm3","rm5","rm8","rm12","rm20","rm32"]; FEATS=RM+["maxidf","meanidf"]
# paper Table 9 (DEFENDED n_min=64) VO @200k, by |D| bin: (AUC,BA,TPR)
PAP_DEF={"[200,400)":(0.694,0.655,24.06),"[400,800)":(0.772,0.717,37.95),"[800,1200]":(0.797,0.761,38.75)}
BINS=[("[200,400)",200,400),("[400,800)",400,800),("[800,1200]",800,10**9)]

def calib(block,feat,doms):
    tgt=block["target"]; shs=block["shadows"]; out={}
    for dm in doms:
        o=[shs[s][dm][feat] for s in range(len(shs)) if dm not in sh_in[s]]
        out[dm]=tgt[dm][feat]-(float(np.mean(o)) if o else 0.0)
    return out
def zst(scd,doms):
    v=np.array([scd[dm] for dm in doms]); m,s=v.mean(),v.std()+1e-12
    return {dm:(scd[dm]-m)/s for dm in doms}
def metrics(scd,mem,non):
    yp=[scd[x] for x in mem]+[scd[x] for x in non]; yt=[1]*len(mem)+[0]*len(non)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr))
    if a<0.5: fpr,tpr,_=roc_curve(yt,[-x for x in yp]); a=float(sk_auc(fpr,tpr))
    ba=float(np.max(0.5*(tpr+(1-fpr)))); idx=np.where(np.array(fpr)<=0.01)[0]
    return a,ba,(float(tpr[idx[-1]]) if len(idx)>0 else 0.0)
CANDS={}
for t in ["rm1","rm2","rm3","rm5","rm8"]:
    for w in [1.,2.,3.]: CANDS[f"{t}x{w}+meanidf+maxidf"]=[(t,w),("meanidf",1.),("maxidf",.5)]
for f in FEATS: CANDS[f]=[(f,1.)]

doms=list(sizes.keys())
for regime,block in [("UNDEFENDED",d["undef"]),("DEFENDED n_min=64",d["defended"])]:
    cal={f:calib(block,f,doms) for f in FEATS}; Z={f:zst(cal[f],doms) for f in FEATS}
    print(f"\n=== {regime} — size ablation @200k ===")
    print(f"  {'bin':>12} {'n_mem':>6} | {'AUC':>6} {'BA':>6} {'TPR':>6} | {'VO(T9)':>7} {'win':>4} | rule")
    for name,lo,hi in BINS:
        mem=[x for x in members if lo<=sizes[x]<hi]; non=[x for x in nonmembers if lo<=sizes[x]<hi]
        if len(mem)<20 or len(non)<20: print(f"  {name:>12} too few"); continue
        ml,nl=mem[::2],non[::2]
        best=None
        for nm,spec in CANDS.items():
            sc={dm:sum(w*Z[f][dm] for f,w in spec) for dm in doms}
            a,_,_=metrics(sc,ml,nl)
            if best is None or a>best[0]: best=(a,nm,spec)
        sc={dm:sum(w*Z[f][dm] for f,w in best[2]) for dm in doms}
        a,ba,t1=metrics(sc,mem,non)
        vo=PAP_DEF[name] if regime.startswith("DEF") else None
        win="" if vo is None else ("W" if a>vo[0] else ".")
        vs="" if vo is None else f"| {vo[0]:.3f}  {win:>3} "
        print(f"  {name:>12} {len(mem):>6} | {a:.3f} {ba:.3f} {t1*100:5.1f} {vs}| {best[1]}")
