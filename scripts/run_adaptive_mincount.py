"""
tokenmia_adaptive_mc.py — adaptive attacks vs the DATA-SYMMETRIC min-count defense (is it footprint-free?).
Defense removes ALL tokens with global count < n_min (no member targeting). Same adaptive attacks as the
targeted case: A1 re-lock (best rarity feat), A2 compression-LiRA footprint. If A2~0.5, min-count has NO
footprint (data-symmetry pays off) and is the adaptive-secure baseline to beat.
"""
import os
import json, glob, math, random, time
from collections import Counter
import numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path
VOCAB=200000; SEED=42; NSHADOW=8; CAP=400; KRARES=[1,3,5,8,12,20,32]; NMINS=[64,128,256]
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()
sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites_sized.jsonl",recursive=True); assert sj
sites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"][:CAP]
doms=list(sites); N=len(sites); random.shuffle(doms); half=N//2
members=set(doms[:half]); nonmembers=set(doms[half:]); print(f"loaded {N}",flush=True)
site_bytes={d:sum(len(t.encode("utf-8")) for t in sites[d]) for d in sites}
def train_tok(td):
    txt=[t for d in td for t in sites[d]]
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=VOCAB,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(txt,trainer=tr); return tok
def toks(tok):
    out={}
    for d in sites:
        c=Counter()
        for e in tok.encode_batch(sites[d]):
            for t in e.tokens: c[t]+=1
        out[d]=c
    return out
def rm_feats(cnt):
    sf=Counter()
    for d in sites:
        for t in cnt[d]: sf[t]+=1
    out={}
    for d in sites:
        c=cnt[d]; tot=sum(c.values()); o={}
        if tot==0:
            for K in KRARES: o[f"rm{K}"]=0.
            o["maxidf"]=0.; o["meanidf"]=0.
        else:
            for K in KRARES: o[f"rm{K}"]=sum(v for t,v in c.items() if sf[t]<=K)/tot
            o["maxidf"]=max(math.log(N/sf[t]) for t in c); o["meanidf"]=sum(v*math.log(N/sf[t]) for t,v in c.items())/tot
        out[d]=o
    return out
def bpt(cnt): return {d:(site_bytes[d]/sum(cnt[d].values()) if sum(cnt[d].values())>0 else 0.) for d in sites}
print("train target+shadows...",flush=True); ts=time.time()
tgt=train_tok(members); tgt_cnt=toks(tgt)
tgt.save(str(OUT/"t.json")); tk=json.load(open(OUT/"t.json")); child={}
for m in tk["model"]["merges"]:
    a,b=(m.split(" ") if isinstance(m,str) else m); child[a+b]=(a,b)
sh_rm=[]; sh_bpt=[]; sh_in=[]
for s in range(NSHADOW):
    td=set(random.Random(1000+s).sample(doms,N//2)); sh_in.append(td); sc=toks(train_tok(td))
    sh_rm.append(rm_feats(sc)); sh_bpt.append(bpt(sc)); print(f"  shadow {s} {(time.time()-ts)/60:.1f}m",flush=True)
gcount=Counter()
for d in sites: gcount.update(tgt_cnt[d])
def z(scd):
    v=np.array([scd[d] for d in sites]); m,s=v.mean(),v.std()+1e-12
    return {d:(scd[d]-m)/s for d in sites}
def calib(tval,getf):
    out={}
    for d in sites:
        o=[getf(s,d) for s in range(NSHADOW) if d not in sh_in[s]]
        out[d]=tval[d]-(float(np.mean(o)) if o else 0.)
    return out
def met(scd):
    yp=[scd[d] for d in members]+[scd[d] for d in nonmembers]; yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr)); return max(a,1-a)
FEATS=[f"rm{K}" for K in KRARES]+["maxidf","meanidf"]
res={}
for nmin in NMINS:
    U=set(t for t in gcount if gcount[t]<nmin and t in child); memo={}
    def sp(t):
        if t not in U: return [t]
        if t in memo: return memo[t]
        if t not in child: memo[t]=[t]; return [t]
        a,b=child[t]; r=sp(a)+sp(b); memo[t]=r; return r
    unl={}
    for d in sites:
        c=Counter()
        for t,v in tgt_cnt[d].items():
            for nt in sp(t): c[nt]+=v
        unl[d]=c
    unl_rm=rm_feats(unl); unl_bpt=bpt(unl)
    Zc={f:z(calib({d:unl_rm[d][f] for d in sites},lambda s,d,f=f:sh_rm[s][d][f])) for f in FEATS}
    a1=max(met(Zc[f]) for f in FEATS)
    a2=met(calib(unl_bpt,lambda s,d:sh_bpt[s][d]))
    res[f"nmin{nmin}"]={"removed":len(U),"A1_relock":a1,"A2_footprint":a2}
    print(f"  MINCOUNT n={nmin}: removed={len(U)} A1_relock={a1:.3f} A2_footprint={a2:.3f}",flush=True)
json.dump(res,open(OUT/"adaptive_mc_200k.json","w"),indent=2)
print(f"done {(time.time()-t0)/60:.1f}m")
