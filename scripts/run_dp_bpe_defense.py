"""
tokenmia_dpbpe.py — DP-BPE (exponential-mechanism merge) adaptive-secure defense, proof-of-concept frontier.
Data-symmetric AT TRAINING TIME: merge pair sampled ~ exp(count/T) instead of argmax => no member footprint by
construction. Sweep T => adaptive privacy(max(A1 re-lock, A2 compression-footprint))-utility(bytes/token).
T=0 == greedy BPE (sanity). Reduced scale for feasible pure-Python BPE. Compare vs min-count frontier offline.
"""
import os
import json, glob, math, random, time
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc
from pathlib import Path
SEED=42; NMEM=900; NNON=900; CAP=150; VOCAB=12000; NSHADOW=6; KRARES=[1,3,5,8,12,20,32]
TEMPS=[0.0, 5.0, 15.0, 40.0]
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()
sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites_sized.jsonl",recursive=True); assert sj
allsites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); allsites[o["domain"]]=o["texts"][:CAP]
doms=list(allsites); random.shuffle(doms)
members=doms[:NMEM]; nonmembers=doms[NMEM:NMEM+NNON]
shadow_pool=doms[NMEM+NNON:]
sites={d:allsites[d] for d in members+nonmembers}
N=len(sites); site_bytes={d:sum(len(t.encode("utf-8")) for t in sites[d]) for d in sites}
print(f"members={len(members)} nonmembers={len(nonmembers)} shadowpool={len(shadow_pool)}",flush=True)

def word_counts(td):
    wc=Counter()
    for d in td:
        for t in allsites[d]:
            for w in t.split(): wc[w]+=1
    return wc
def train_bpe(wc, T):
    # words as tuples of chars; incremental pair counts
    words=[(tuple(w),c) for w,c in wc.items() if len(w)>=1]
    wl=[list(w) for w,_ in words]; cnt=[c for _,c in words]
    pair=Counter(); where=defaultdict(set)
    for i,sym in enumerate(wl):
        for j in range(len(sym)-1):
            p=(sym[j],sym[j+1]); pair[p]+=cnt[i]; where[p].add(i)
    merges=[]
    rng=random.Random(SEED)
    for step in range(VOCAB):
        if not pair: break
        if T<=0:
            best=max(pair.items(), key=lambda x:x[1])[0]
        else:
            items=list(pair.items()); cs=np.array([c for _,c in items],dtype=float)
            m=cs.max(); pr=np.exp((cs-m)/T); pr=pr/pr.sum()
            best=items[np.searchsorted(np.cumsum(pr), rng.random())][0]
        merges.append(best); a,b=best; ab=a+b
        for i in list(where[best]):
            sym=wl[i]; c=cnt[i]; j=0; new=[]
            changed=False
            while j<len(sym):
                if j<len(sym)-1 and sym[j]==a and sym[j+1]==b:
                    new.append(ab); j+=2; changed=True
                else: new.append(sym[j]); j+=1
            if not changed: continue
            # decrement old pairs
            for k in range(len(sym)-1):
                p=(sym[k],sym[k+1]); pair[p]-=c
                if pair[p]<=0: pair.pop(p,None); where.pop(p,None) if False else where[p].discard(i)
            # set new and increment new pairs
            wl[i]=new
            for k in range(len(new)-1):
                p=(new[k],new[k+1]); pair[p]+=c; where[p].add(i)
        pair.pop(best,None); where.pop(best,None)
    return merges
def apply_bpe(text, ranks):
    out=[]
    for w in text.split():
        sym=list(w)
        while True:
            best=None; bi=-1
            for j in range(len(sym)-1):
                r=ranks.get((sym[j],sym[j+1]))
                if r is not None and (best is None or r<best): best=r; bi=j
            if bi<0: break
            sym[bi:bi+2]=[sym[bi]+sym[bi+1]]
        out.extend(sym)
    return out
def tokenize_sites(merges):
    ranks={p:i for i,p in enumerate(merges)}
    cnt={}
    for d in sites:
        c=Counter()
        for t in sites[d]: c.update(apply_bpe(t,ranks))
        cnt[d]=c
    return cnt

# shadows (normal greedy BPE on shadow pool subsets) — attacker's reference
print("train shadows...",flush=True); ts=time.time()
sh_cnt=[]; sh_in=[]
for s in range(NSHADOW):
    td=random.Random(1000+s).sample(shadow_pool, min(NMEM,len(shadow_pool)))
    sh_cnt.append(tokenize_sites(train_bpe(word_counts(td),0.0))); sh_in.append(set(td))
    print(f"  shadow {s} {(time.time()-ts)/60:.1f}m",flush=True)
def rmfeat(cnt):
    sf=Counter()
    for d in sites:
        for t in cnt[d]: sf[t]+=1
    out={}
    for d in sites:
        c=cnt[d]; tot=sum(c.values()); o={}
        if tot==0:
            for K in KRARES: o[f"rm{K}"]=0.
            o["meanidf"]=0.; o["maxidf"]=0.
        else:
            for K in KRARES: o[f"rm{K}"]=sum(v for t,v in c.items() if sf[t]<=K)/tot
            o["meanidf"]=sum(v*math.log(N/sf[t]) for t,v in c.items())/tot; o["maxidf"]=max(math.log(N/sf[t]) for t in c)
        out[d]=o
    return out
def bptf(cnt): return {d:(site_bytes[d]/sum(cnt[d].values()) if sum(cnt[d].values())>0 else 0.) for d in sites}
sh_rm=[rmfeat(c) for c in sh_cnt]; sh_bpt=[bptf(c) for c in sh_cnt]
FEATS=[f"rm{K}" for K in KRARES]+["meanidf","maxidf"]
def z(scd):
    v=np.array([scd[d] for d in sites]); m,s=v.mean(),v.std()+1e-12; return {d:(scd[d]-m)/s for d in sites}
def calib(tv,getf):
    out={}
    for d in sites:
        o=[getf(s,d) for s in range(NSHADOW) if d not in sh_in[s]]; out[d]=tv[d]-(float(np.mean(o)) if o else 0.)
    return out
def met(scd):
    yp=[scd[d] for d in members]+[scd[d] for d in nonmembers]; yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr)); return max(a,1-a)

res=[]
for T in TEMPS:
    tt=time.time(); merges=train_bpe(word_counts(members),T); tc=tokenize_sites(merges)
    rmt=rmfeat(tc); bptt=bptf(tc)
    Zc={f:z(calib({d:rmt[d][f] for d in sites},lambda s,d,f=f:sh_rm[s][d][f])) for f in FEATS}
    A1=max(met(Zc[f]) for f in FEATS)
    A2=met(calib(bptt,lambda s,d:sh_bpt[s][d]))
    util=sum(site_bytes.values())/sum(sum(tc[d].values()) for d in sites)
    res.append({"T":T,"A1_relock":A1,"A2_footprint":A2,"adaptive_AUC":max(A1,A2),"util":util})
    print(f"  T={T}: A1={A1:.3f} A2={A2:.3f} adaptiveAUC={max(A1,A2):.3f} util={util:.3f} ({(time.time()-tt)/60:.1f}m)",flush=True)
json.dump(res,open(OUT/"dpbpe_frontier.json","w"),indent=2)
print(f"done {(time.time()-t0)/60:.1f}m")
