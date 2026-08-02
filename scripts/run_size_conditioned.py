"""
tokenmia_dump_sized.py — size-aware feature dump (Tables 4/9-13). VOCAB sed-replaced.
MEMORY FIX: compute features per tokenizer INLINE and free raw counts immediately (prior version held all 11
tokenizers' counts -> OOM). CAP texts/site for memory; |D| binning uses TRUE n. Undefended + defended(n_min=64).
"""
import os
import gc, json, glob, math, random, time
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path

VOCAB=__VOCAB__; SEED=42; NSHADOW=10; KRARES=[1,2,3,5,8,12,20,32]; NMIN=64; CAP=1200
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()

sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites_sized.jsonl",recursive=True); assert sj
sites={}; sizes={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"][:CAP]; sizes[o["domain"]]=o["n"]
doms_all=list(sites); N=len(sites)
ns=np.array(list(sizes.values()))
print(f"loaded {N} sites VOCAB={VOCAB} | [200,400):{((ns>=200)&(ns<400)).sum()} [400,800):{((ns>=400)&(ns<800)).sum()} [800+]:{(ns>=800).sum()} max={ns.max()}",flush=True)
doms=list(sites); random.shuffle(doms); half=len(doms)//2
members=doms[:half]; nonmembers=doms[half:]

def train_tok(td):
    txt=[t for d in td for t in sites[d]]
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=VOCAB,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(txt,trainer=tr); return tok

def counts_and_feats(tok, train_doms):
    """ tokenize all sites; return (undef_feats, defended_feats) then free counts. """
    cnt={}; sf=Counter()
    for d in sites:
        c=Counter()
        for e in tok.encode_batch(sites[d]): c.update(e.ids)
        cnt[d]=c
        for t in c: sf[t]+=1
    # train-count for defense
    tc=Counter()
    for d in train_doms:
        for e in tok.encode_batch(sites[d]): tc.update(e.ids)
    surv=set(t for t,c in tc.items() if c>=NMIN)
    sfd=Counter()
    for d in sites:
        for t in cnt[d]:
            if t in surv: sfd[t]+=1
    def mk(use_surv, SF):
        out={}
        for d in sites:
            c=cnt[d] if not use_surv else {t:v for t,v in cnt[d].items() if t in surv}
            tot=sum(c.values()); o={}
            if tot==0:
                for K in KRARES: o[f"rm{K}"]=0.0
                o["maxidf"]=0.0; o["meanidf"]=0.0
            else:
                for K in KRARES: o[f"rm{K}"]=sum(v for t,v in c.items() if SF[t]<=K)/tot
                o["maxidf"]=max(math.log(N/SF[t]) for t in c); o["meanidf"]=sum(v*math.log(N/SF[t]) for t,v in c.items())/tot
            out[d]=o
        return out
    undef=mk(False,sf); deff=mk(True,sfd)
    del cnt,tc; gc.collect()
    return undef,deff

print("target...",flush=True); ts=time.time()
tgt_u,tgt_d=counts_and_feats(train_tok(set(members)),members)
print(f"  target {(time.time()-ts)/60:.1f}m",flush=True)
sh_u=[]; sh_d=[]; sh_in=[]
for s in range(NSHADOW):
    td=list(random.Random(1000+s).sample(doms_all,len(doms_all)//2))
    u,d=counts_and_feats(train_tok(set(td)),td); sh_u.append(u); sh_d.append(d); sh_in.append(td); gc.collect()
    print(f"  shadow {s} {(time.time()-ts)/60:.1f}m",flush=True)

dump={"vocab":VOCAB,"members":members,"nonmembers":nonmembers,"sizes":sizes,"shadow_in":sh_in,
      "feat_names":[f"rm{K}" for K in KRARES]+["maxidf","meanidf"],"nmin":NMIN,
      "undef":{"target":tgt_u,"shadows":sh_u},"defended":{"target":tgt_d,"shadows":sh_d}}
p=OUT/f"sized_feats_{VOCAB}.json"; json.dump(dump,open(p,"w"))
print(f"dumped {p} ({p.stat().st_size/1e6:.1f}MB) wall {(time.time()-t0)/60:.1f}m")
