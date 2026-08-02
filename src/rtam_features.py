"""
Dump per-site raw features for target + K shadows at one vocab.
Enables ALL downstream calibration/fusion/threshold-locking to be done locally & instantly,
on a held-out split (no tuning on the eval set).

VOCAB sed-replaced. K=10 shadows. Features per (tokenizer, site): raremass at KRARE in {1,2,3,5,8,12,20,32},
maxidf, mean_log_idf. Dumps features_<VOCAB>.json.
"""
import os
import json, time, glob, random, math
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path

VOCAB=__VOCAB__; SEED=42; NSHADOW=20; KRARES=[1,2,3,5,8,12,20,32]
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

def feats(tok):
    cnt={}; sf=Counter()
    for d in sites:
        c=Counter()
        for e in tok.encode_batch(sites[d]): c.update(e.ids)
        cnt[d]=c
        for tid in c: sf[tid]+=1
    N=len(sites); out={}
    for d in sites:
        c=cnt[d]; tot=sum(c.values()); o={}
        if tot==0:
            for K in KRARES: o[f"rm{K}"]=0.0
            o["maxidf"]=0.0; o["meanidf"]=0.0
        else:
            for K in KRARES: o[f"rm{K}"]=sum(v for tid,v in c.items() if sf[tid]<=K)/tot
            o["maxidf"]=max(math.log(N/sf[tid]) for tid in c)
            o["meanidf"]=sum(v*math.log(N/sf[tid]) for tid,v in c.items())/tot
        out[d]=o
    return out

tj=glob.glob(os.environ.get("RTAM_DATA","./data")+f"/**/target-{VOCAB}.json",recursive=True)
target=Tokenizer.from_file(tj[0]) if tj else train_tok(members)
if not tj: target.save(str(OUT/f"target-{VOCAB}.json"))
ts=time.time(); ft=feats(target); print(f"target feats {(time.time()-ts)/60:.1f}m")
shadows=[]; sh_in=[]
for s in range(NSHADOW):
    rng=random.Random(1000+s); td=list(rng.sample(doms_all,len(doms_all)//2))
    ts=time.time(); shadows.append(feats(train_tok(set(td)))); sh_in.append(td)
    print(f"  shadow {s} {(time.time()-ts)/60:.1f}m")

dump={"vocab":VOCAB,"members":members,"nonmembers":nonmembers,"shadow_in":sh_in,
      "feat_names":[f"rm{K}" for K in KRARES]+["maxidf","meanidf"],
      "target":ft,"shadows":shadows}
p=OUT/f"features_{VOCAB}.json"; json.dump(dump,open(p,"w"))
print(f"dumped {p} ({p.stat().st_size/1e6:.1f} MB)  wall {(time.time()-t0)/60:.1f}m")
