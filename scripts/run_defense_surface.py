"""
Min-count defense surface. VOCAB is substituted per run.
The paper's adaptive defense removes tokens whose aggregate TRAINING count < n_min — deleting exactly the
rare/unique tokens RTAM-Fusion's rm1 feature lives on. We test n_min in {32,48,64}.

Per vocab: train target (members) + K shadows ONCE. Compute each token's training count (tokenize the
training set). For each n_min: defended vocab = {tokens with train-count >= n_min}. Recompute rare-mass
features over SURVIVING tokens only (pruned-token occurrences are dropped — they would fragment into common
tokens carrying no rare-mass). Dump defended features for target+shadows so weights can be re-locked locally.
"""
import os
import json, glob, math, random, time
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path

VOCAB=__VOCAB__; SEED=42; NSHADOW=10; NMINS=[32,48,64]; KRARES=[1,2,3,5,8,12,20,32]
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()

sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites.jsonl",recursive=True); assert sj
sites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"]
doms_all=list(sites); print(f"loaded {len(sites)} sites VOCAB={VOCAB}")
doms=list(sites); random.shuffle(doms); half=len(doms)//2
members=doms[:half]; nonmembers=doms[half:]

def train_tok(td):
    texts=[t for d in td for t in sites[d]]
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=VOCAB,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(texts,trainer=tr); return tok

def train_counts(tok, train_doms):
    """ aggregate token count over the tokenizer's TRAINING set (proxy for BPE training count). """
    c=Counter()
    for d in train_doms:
        for e in tok.encode_batch(sites[d]): c.update(e.ids)
    return c

def site_counts(tok):
    cnt={}
    for d in sites:
        c=Counter()
        for e in tok.encode_batch(sites[d]): c.update(e.ids)
        cnt[d]=c
    return cnt

def defended_feats(cnt, surviving):
    """ rare-mass features computed over SURVIVING token ids only (pruned tokens dropped). """
    sf=Counter()
    for d in sites:
        for tid in cnt[d]:
            if tid in surviving: sf[tid]+=1
    N=len(sites); out={}
    for d in sites:
        c={tid:v for tid,v in cnt[d].items() if tid in surviving}
        tot=sum(c.values()); o={}
        if tot==0:
            for K in KRARES: o[f"rm{K}"]=0.0
            o["maxidf"]=0.0; o["meanidf"]=0.0
        else:
            for K in KRARES: o[f"rm{K}"]=sum(v for tid,v in c.items() if sf[tid]<=K)/tot
            o["maxidf"]=max(math.log(N/sf[tid]) for tid in c)
            o["meanidf"]=sum(v*math.log(N/sf[tid]) for tid,v in c.items())/tot
        out[d]=o
    return out

# train target + shadows ONCE
print("train target+shadows..."); ts=time.time()
target=train_tok(set(members)); tgt_tc=train_counts(target,members); tgt_sc=site_counts(target)
shadows=[]; sh_tc=[]; sh_sc=[]; sh_in=[]
for s in range(NSHADOW):
    td=list(random.Random(1000+s).sample(doms_all,len(doms_all)//2))
    tok=train_tok(set(td)); shadows.append(tok); sh_in.append(td)
    sh_tc.append(train_counts(tok,td)); sh_sc.append(site_counts(tok))
    print(f"  shadow {s} {(time.time()-ts)/60:.1f}m",flush=True)

# for each n_min: defended features for target + shadows
dump={"vocab":VOCAB,"members":members,"nonmembers":nonmembers,"shadow_in":sh_in,
      "feat_names":[f"rm{K}" for K in KRARES]+["maxidf","meanidf"],"nmins":NMINS,"by_nmin":{}}
for nmin in NMINS:
    surv_t=set(tid for tid,c in tgt_tc.items() if c>=nmin)
    ft=defended_feats(tgt_sc, surv_t)
    shf=[]
    for s in range(NSHADOW):
        surv_s=set(tid for tid,c in sh_tc[s].items() if c>=nmin)
        shf.append(defended_feats(sh_sc[s], surv_s))
    dump["by_nmin"][str(nmin)]={"target":ft,"shadows":shf,
        "vocab_kept_target":len(surv_t),"vocab_full":len(tgt_tc)}
    print(f"  n_min={nmin}: target vocab {len(surv_t)}/{len(tgt_tc)} kept ({(time.time()-t0)/60:.1f}m)",flush=True)

p=OUT/f"defense_{VOCAB}.json"; json.dump(dump,open(p,"w"))
print(f"dumped {p} ({p.stat().st_size/1e6:.1f} MB)  wall {(time.time()-t0)/60:.1f}m")
