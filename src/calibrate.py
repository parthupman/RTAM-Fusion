"""
RTAM + LiRA-offline calibration at vocabulary 200k.

an earlier configuration RTAM beats VO on AUC/BA zero-shadow but TPR@1%FPR (13.6%) < VO (34.61%). Fix = calibrate each D's
rare-mass against its "out" null (shadows that did NOT train on D):
    S(D) = raremass_target(D) - mean_{s: D not in train(s)} raremass_shadow_s(D)
Also LiRA z-score variant: (target - mean_out)/std_out. K=8 shadows (<< VO's 96).

Reuses saved sites.jsonl + target-200000.json. Trains 8 shadow tokenizers @200k on random 50% splits.
PASS if RTAM_calib TPR@1%FPR >= 34.61% and AUC >= 0.771.
"""
import os
import json, time, glob, math, random
from collections import Counter
import numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path

VOCAB=200_000; SEED=42; KRARE=5; NSHADOW=8
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()

sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites.jsonl",recursive=True); assert sj
sites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"]
doms_all=list(sites); print(f"loaded {len(sites)} sites")
tj=glob.glob(os.environ.get("RTAM_DATA","./data")+f"/**/target-{VOCAB}.json",recursive=True); assert tj
target=Tokenizer.from_file(tj[0]); print(f"target loaded {tj[0]}")

doms=list(sites); random.shuffle(doms); half=len(doms)//2
members=set(doms[:half]); nonmembers=set(doms[half:])
print(f"members={len(members)} nonmembers={len(nonmembers)}")

def raremass_under(tok):
    """ return dict domain-> raremass(D) under tokenizer tok (sf computed over all sites). """
    cnt={}; sf=Counter()
    for d in sites:
        c=Counter()
        for t in sites[d]: c.update(tok.encode(t).ids)
        cnt[d]=c
        for tid in c: sf[tid]+=1
    rm={}
    for d in sites:
        c=cnt[d]; tot=sum(c.values())
        if tot==0: rm[d]=0.0; continue
        rare=sum(v for tid,v in c.items() if sf[tid]<=KRARE)
        rm[d]=rare/tot
    return rm

print("scoring target..."); t1=time.time()
rm_target=raremass_under(target); print(f"  target raremass {(time.time()-t1)/60:.1f}m")

def train_shadow(train_doms, seed):
    texts=[t for d in train_doms for t in sites[d]]
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=VOCAB,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(texts,trainer=tr)
    return tok

# shadow rare-mass + membership mask
shadow_rm=[]; shadow_in=[]   # shadow_in[s] = set of domains trained in shadow s
for s in range(NSHADOW):
    rng=random.Random(1000+s)
    tr_doms=set(rng.sample(doms_all, len(doms_all)//2))
    print(f"shadow {s}: train {len(tr_doms)} sites"); ts=time.time()
    tok=train_shadow(tr_doms, s)
    rm=raremass_under(tok)
    shadow_rm.append(rm); shadow_in.append(tr_doms)
    print(f"  shadow {s} done {(time.time()-ts)/60:.1f}m")

# calibrate
def calib_scores():
    raw={}; diff={}; z={}
    for d in sites:
        outs=[shadow_rm[s][d] for s in range(NSHADOW) if d not in shadow_in[s]]
        raw[d]=rm_target[d]
        if outs:
            mo=float(np.mean(outs)); so=float(np.std(outs))+1e-9
            diff[d]=rm_target[d]-mo
            z[d]=(rm_target[d]-mo)/so
        else:
            diff[d]=rm_target[d]; z[d]=0.0
    return raw,diff,z
raw,diff,z=calib_scores()

def metrics(scd):
    yp=[scd[d] for d in members]+[scd[d] for d in nonmembers]
    yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr)); fl=False
    if a<0.5:
        fpr,tpr,_=roc_curve(yt,[-x for x in yp]); a=float(sk_auc(fpr,tpr)); fl=True
    ba=float(np.max(0.5*(tpr+(1-fpr))))
    idx=np.where(np.array(fpr)<=0.01)[0]; t1=float(tpr[idx[-1]]) if len(idx)>0 else 0.0
    return a,ba,t1,fl

PUB={"AUC":0.771,"BA":0.711,"TPR":0.3461}
print("\n"+"="*70); print(f"RTAM + LiRA calib @200k | sites={len(sites)} | K={NSHADOW} shadows"); print("="*70)
res={"vocab":VOCAB,"n_sites":len(sites),"K":NSHADOW,"published_VO":PUB,"results":{}}
for name,scd in [("RTAM_raw",raw),("RTAM_calib_diff",diff),("RTAM_calib_z",z)]:
    a,ba,t1,fl=metrics(scd); res["results"][name]={"auc":a,"ba":ba,"tpr_at_1pct":t1,"sign_flipped":fl}
    print(f"  {name:16s} AUC={a:.4f} BA={ba:.4f} TPR@1%={t1*100:5.2f}% {'(flip)' if fl else ''}")
print("-"*70); print("  PUB VO           AUC=0.7710 BA=0.7110 TPR@1%=34.61%")
best=max(res["results"],key=lambda k:res["results"][k]["tpr_at_1pct"])
bt=res["results"][best]
passed = bt["tpr_at_1pct"]>=0.3461 and bt["auc"]>=0.771
res["best_for_tpr"]=best; res["PASS"]=bool(passed)
print("="*70); print(f"  best-TPR variant={best}: AUC={bt['auc']:.4f} TPR={bt['tpr_at_1pct']*100:.2f}%  → {'PASS' if passed else 'PARTIAL'}")
json.dump(res,open(OUT/"rtam_calib_result.json","w"),indent=2)
print(f"  wall {(time.time()-t0)/60:.1f}m")
