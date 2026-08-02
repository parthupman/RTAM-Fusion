"""
Adaptive-attack evaluation of the targeted-unlearning defense.
Defender unlearns members' fingerprint tokens (sf<=32, top-K=32000) from V_target -> V_unlearned (released).
Question: can an attacker who KNOWS the defense was applied still detect membership? Tests on V_unlearned:
  A0  non-adaptive RTAM-Fusion (fixed undefended rule)  -> expect ~0.5 (defense worked vs naive attacker)
  A1  RE-LOCKED rare-mass fusion (best surviving rarity signal, calibrated) -> adaptive rarity attacker
  A2  COMPRESSION-LiRA footprint: bytes/token under V_unlearned, calibrated vs shadows -> members fragment
      MORE (their tokens were split away) => the unlearning itself leaks membership. THE key adaptive attack.
  A2raw uncalibrated bytes/token under V_unlearned.
If A1 or A2 >> 0.5, the defense is broken adaptively.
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

VOCAB=200000; SEED=42; NSHADOW=8; CAP=400; KUN=32000; KRARES=[1,3,5,8,12,20,32]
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
def bpt(cnt):  # bytes per token per site
    return {d:(site_bytes[d]/sum(cnt[d].values()) if sum(cnt[d].values())>0 else 0.) for d in sites}

print("train target+shadows...",flush=True); ts=time.time()
tgt=train_tok(members); tgt_cnt=toks(tgt)
tgt.save(str(OUT/"t.json")); tk=json.load(open(OUT/"t.json")); child={}
for m in tk["model"]["merges"]:
    a,b=(m.split(" ") if isinstance(m,str) else m); child[a+b]=(a,b)
sh_rm=[]; sh_bpt=[]; sh_in=[]
for s in range(NSHADOW):
    td=set(random.Random(1000+s).sample(doms,N//2)); sh_in.append(td); sc=toks(train_tok(td))
    sh_rm.append(rm_feats(sc)); sh_bpt.append(bpt(sc)); print(f"  shadow {s} {(time.time()-ts)/60:.1f}m",flush=True)

# defender unlearns members' fingerprints (sf<=32, top-K by member-distinctiveness)
sf=Counter()
for d in sites:
    for t in tgt_cnt[d]: sf[t]+=1
ma=Counter(); na=Counter()
for d in members:
    for t in tgt_cnt[d]: ma[t]+=1
for d in nonmembers:
    for t in tgt_cnt[d]: na[t]+=1
ranked=[t for t,_ in sorted(((t,ma[t]-na[t]) for t in sf if sf[t]<=32),key=lambda x:-x[1]) if ma[t]-na[t]>0]
U=set(ranked[:KUN]); print(f"unlearn |U|={len(U)}",flush=True)
memo={}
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
Zc={f:z(calib({d:unl_rm[d][f] for d in sites},lambda s,d,f=f:sh_rm[s][d][f])) for f in FEATS}
res={}
# A0 non-adaptive (rm1-heavy undefended rule)
res["A0_nonadaptive"]=met({d:3*Zc["rm1"][d]+Zc["meanidf"][d]+0.5*Zc["maxidf"][d] for d in sites})
# A1 re-locked best single + best small fusion
best=max(FEATS,key=lambda f:met(Zc[f])); res["A1_relock_best_feat"]=(best,met(Zc[best]))
res["A1_relock_fusion"]=met({d:sum(Zc[f][d] for f in ["rm5","rm32","meanidf","maxidf"]) for d in sites})
# A2 compression-LiRA footprint (bytes/token under V_unlearned, calibrated vs shadow bytes/token)
res["A2_compression_LiRA"]=met(calib(unl_bpt,lambda s,d:sh_bpt[s][d]))
res["A2raw_compression"]=met(unl_bpt)
# also: fragmentation delta vs the (defender-side) original target compression — attacker proxy via shadows already in A2
print("\n=== ADAPTIVE-ATTACK EVAL (defense = unlearn members' fingerprints, K=%d) ==="%KUN)
for k,v in res.items(): print(f"  {k}: {v}")
json.dump(res,open(OUT/"adaptive_200k.json","w"),indent=2)
print(f"done {(time.time()-t0)/60:.1f}m")
