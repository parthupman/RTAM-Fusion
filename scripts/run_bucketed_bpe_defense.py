"""
tokenmia_bcbpe_full.py — validate Bounded-Contribution BPE at FULL 200k vocab (via HF, fast).
Trick: feed HF a CLIPPED corpus (each site's words repeated min(count,C) times) -> Rust BPE trains on bounded
per-site contributions. C=inf=normal, C=1=doc-frequency. Adaptive eval (A1 re-lock + A2 footprint) + utility.
Confirms the mechanism scales to production vocabulary.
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
VOCAB=200000; SEED=42; NSHADOW=6; CAP=400; KRARES=[1,3,5,8,12,20,32]; CLIPS=[10**9,5,1]
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()
sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites_sized.jsonl",recursive=True); assert sj
sites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"][:CAP]
doms=list(sites); N=len(sites); random.shuffle(doms); half=N//2
members=doms[:half]; nonmembers=doms[half:]
site_bytes={d:sum(len(t.encode("utf-8")) for t in sites[d]) for d in sites}
print(f"N={N}",flush=True)
def clipped_corpus(td,C):
    out=[]
    for d in td:
        wc=Counter()
        for t in sites[d]:
            for w in t.split(): wc[w]+=1
        # emit each word min(count,C) times as one big string (word order irrelevant for Whitespace BPE)
        toks=[]
        for w,c in wc.items(): toks.extend([w]*min(c,C))
        out.append(" ".join(toks))
    return out
def train_bpe(texts):
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=VOCAB,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(texts,trainer=tr); return tok
def toks(tok):
    out={}
    for d in sites:
        c=Counter()
        for e in tok.encode_batch(sites[d]): c.update(e.ids)
        out[d]=c
    return out
def rmf(cnt):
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
print("shadows (normal)...",flush=True); ts=time.time()
sh_rm=[]; sh_bpt=[]; sh_in=[]
for s in range(NSHADOW):
    td=set(random.Random(1000+s).sample(doms,N//2)); c=toks(train_bpe([t for d in td for t in sites[d]]))
    sh_rm.append(rmf(c)); sh_bpt.append(bptf(c)); sh_in.append(td); print(f"  shadow {s} {(time.time()-ts)/60:.1f}m",flush=True)
FEATS=[f"rm{K}" for K in KRARES]+["meanidf","maxidf"]
def z(s):
    v=np.array([s[d] for d in sites]); m,sd=v.mean(),v.std()+1e-12; return {d:(s[d]-m)/sd for d in sites}
def calib(tv,getf):
    o={}
    for d in sites:
        x=[getf(s,d) for s in range(NSHADOW) if d not in sh_in[s]]; o[d]=tv[d]-(float(np.mean(x)) if x else 0.)
    return o
def met(s):
    yp=[s[d] for d in members]+[s[d] for d in nonmembers]; yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr)); return max(a,1-a)
res=[]
for C in CLIPS:
    tt=time.time(); tc=toks(train_bpe(clipped_corpus(members,C))); rmt=rmf(tc); bptt=bptf(tc)
    Zc={f:z(calib({d:rmt[d][f] for d in sites},lambda s,d,f=f:sh_rm[s][d][f])) for f in FEATS}
    A1=max(met(Zc[f]) for f in FEATS); A2=met(calib(bptt,lambda s,d:sh_bpt[s][d]))
    util=sum(site_bytes.values())/sum(sum(tc[d].values()) for d in sites)
    res.append({"C":(C if C<10**8 else "inf"),"A1":A1,"A2":A2,"adaptiveAUC":max(A1,A2),"util":util})
    print(f"  C={C if C<10**8 else 'inf'}: A1={A1:.3f} A2={A2:.3f} adaptiveAUC={max(A1,A2):.3f} util={util:.3f} ({(time.time()-tt)/60:.1f}m)",flush=True)
json.dump(res,open(OUT/"bcbpe_full_200k.json","w"),indent=2); print(f"done {(time.time()-t0)/60:.1f}m")
