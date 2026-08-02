"""
Tokenizer-unlearning defense vs min-count: the privacy-utility frontier at 200k vocabulary.
Idea: to protect members, REMOVE only their fingerprint tokens (member-distinctive rare tokens) by splitting
them back into merge-children — NOT all rare tokens (min-count). Fewer tokens touched => utility preserved.

Evaluates the privacy(attack AUC)-utility(bytes/token) frontier for:
  (a) TARGETED UNLEARNING: remove top-K fingerprint tokens (member-activation minus nonmember-activation)
  (b) MIN-COUNT (baseline defense): remove all tokens with global count < n_min, n_min in {32,48,64,96,128}
Lower AUC = more privacy; lower bytes/token = worse utility. Claim: (a) Pareto-dominates (b).
"""
import os
import json, glob, math, random, time
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path

VOCAB=200000; SEED=42; CAP=400
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()
sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites_sized.jsonl",recursive=True); assert sj
sites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"][:CAP]
doms=list(sites); N=len(sites); random.shuffle(doms); half=N//2
members=set(doms[:half]); nonmembers=set(doms[half:])
print(f"loaded {N} sites",flush=True)

def train_tok(td):
    txt=[t for d in td for t in sites[d]]
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=VOCAB,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(txt,trainer=tr); return tok

print("train target...",flush=True); tok=train_tok(members)
tj=OUT/"t.json"; tok.save(str(tj)); tk=json.load(open(tj))
# child map from merges: "A B" -> token "AB"
child={}
for m in tk["model"]["merges"]:
    a,b=m.split(" ") if isinstance(m,str) else m
    child[a+b]=(a,b)
# per-site token-string counts under target
print("tokenize sites...",flush=True)
site_toks={}; gcount=Counter()
for d in sites:
    c=Counter()
    for e in tok.encode_batch(sites[d]):
        for t in e.tokens: c[t]+=1
    site_toks[d]=c; gcount.update(c)
# site-frequency
sf=Counter()
for d in sites:
    for t in site_toks[d]: sf[t]+=1
# bytes per site
site_bytes={d:sum(len(t.encode("utf-8")) for t in sites[d]) for d in sites}

def split_token(t,U,memo):
    if t not in U: return [t]
    if t in memo: return memo[t]
    if t not in child: memo[t]=[t]; return [t]   # atomic, can't split
    a,b=child[t]; r=split_token(a,U,memo)+split_token(b,U,memo); memo[t]=r; return r

def attack_auc_and_utility(U):
    """ recompute RTAM AUC (rm5-style) + global bytes/token after removing token-set U (split into children). """
    memo={}
    # recompute per-site counts after splitting U; and new sf
    newcnt={}; newsf=Counter(); tot_tok=0; tot_byte=0
    for d in sites:
        c=Counter()
        for t,v in site_toks[d].items():
            for nt in split_token(t,U,memo): c[nt]+=v
        newcnt[d]=c; tot_tok+=sum(c.values()); tot_byte+=site_bytes[d]
        for t in c: newsf[t]+=1
    # RTAM rm<=5 raremass score (uncalibrated; enough for AUC trend)
    def score(d):
        c=newcnt[d]; tt=sum(c.values())
        return sum(v for t,v in c.items() if newsf[t]<=5)/tt if tt>0 else 0.0
    yp=[score(d) for d in members]+[score(d) for d in nonmembers]; yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr)); a=max(a,1-a)
    bpt=tot_byte/tot_tok if tot_tok>0 else 0.0
    return a, bpt

# baseline (no defense)
base_auc,base_bpt=attack_auc_and_utility(set())
print(f"NO DEFENSE: attack AUC={base_auc:.3f} bytes/token={base_bpt:.3f}",flush=True)
res={"base":{"auc":base_auc,"bpt":base_bpt},"targeted":[],"mincount":[]}

# fingerprint score per token: member-activation minus nonmember-activation (rare tokens)
memact=Counter(); nonact=Counter()
for d in members:
    for t in site_toks[d]: memact[t]+=1
for d in nonmembers:
    for t in site_toks[d]: nonact[t]+=1
fp={t:(memact[t]-nonact[t]) for t in gcount if sf[t]<=5}   # member-distinctive rare tokens
ranked=[t for t,_ in sorted(fp.items(),key=lambda x:-x[1]) if fp[t]>0]
print(f"candidate fingerprint tokens: {len(ranked)}",flush=True)

# TARGETED unlearning: remove top-K fingerprint tokens
for K in [200,500,1000,2000,4000,8000]:
    U=set(ranked[:K]); a,b=attack_auc_and_utility(U)
    res["targeted"].append({"K":K,"removed":len(U),"auc":a,"bpt":b}); print(f"  TARGETED K={K}: AUC={a:.3f} bpt={b:.3f}",flush=True)

# MIN-COUNT baseline: remove tokens with global count < n_min
for nmin in [32,48,64,96,128]:
    U=set(t for t in gcount if gcount[t]<nmin and t in child)  # only removable (non-atomic)
    a,b=attack_auc_and_utility(U)
    res["mincount"].append({"nmin":nmin,"removed":len(U),"auc":a,"bpt":b}); print(f"  MINCOUNT n={nmin}: removed={len(U)} AUC={a:.3f} bpt={b:.3f}",flush=True)

json.dump(res,open(OUT/"privacy_utility_frontier_200k.json","w"),indent=2)
print(f"dumped. wall {(time.time()-t0)/60:.1f}m")
