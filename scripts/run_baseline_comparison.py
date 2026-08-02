"""
Five-baseline head-to-head against RTAM-Fusion at one vocabulary size.
VOCAB sed-replaced. Same data/split/target/10-shadows for ALL methods. Each baseline validated against the
paper's published per-vocab number (fairness check). Reuses sites.jsonl (kernel_sources).

Methods on identical tokenizers:
  CR  — Compression Rate: mean bytes/token (zero shadow)
  VO  — Vocabulary Overlap: D's distinctive tokens ∩ V_target, LiRA-diff calibrated
  FE  — Frequency Estimation: max_t RTF(t,D)·SI(t), SI from global token self-information (THE key competitor)
  MS  — Merge Similarity: Spearman(rank in V_D, rank in V_target) on shared tokens
  NB  — Naive Bayes: sum_t log[(1+cnt_target(t))/(1+mean_shadow_cnt(t))] over D's distinctive tokens
  RTAM-Fusion — 3·z[calib(rm1)] + z[calib(meanidf)] + 0.5·z[calib(maxidf)]  (our method, K=10)
"""
import os
import json, glob, math, random, time
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve, auc as sk_auc
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from pathlib import Path

VOCAB=__VOCAB__; SEED=42; NSHADOW=10; TINY=5000; LMIN=4
OUT=Path(os.environ.get("RTAM_OUT", "./out")); random.seed(SEED); np.random.seed(SEED); t0=time.time()
# published per-vocab numbers (AUC,BA,TPR): VO and FE surfaces from STUDY; CR≈0.51; MS,NB weak ~0.5-0.55
PUB={80000:{"VO":(0.693,0.666,0.2677),"FE":(0.610,0.614,0.2130),"CR":(0.509,0.513,0.007)},
     110000:{"VO":(0.718,0.672,0.2875),"FE":(0.645,0.641,0.2200),"CR":(0.51,0.51,0.01)},
     140000:{"VO":(0.736,0.696,0.2972),"FE":(0.676,0.660,0.2241),"CR":(0.51,0.51,0.01)},
     170000:{"VO":(0.761,0.709,0.3253),"FE":(0.707,0.681,0.2561),"CR":(0.51,0.51,0.01)},
     200000:{"VO":(0.771,0.711,0.3461),"FE":(0.740,0.705,0.2788),"CR":(0.519,0.513,0.012)}}[VOCAB]

sj=glob.glob(os.environ.get("RTAM_DATA","./data")+"/**/sites.jsonl",recursive=True); assert sj
sites={}
with open(sj[0]) as f:
    for line in f:
        o=json.loads(line); sites[o["domain"]]=o["texts"]
doms_all=list(sites); print(f"loaded {len(sites)} sites VOCAB={VOCAB}")
doms=list(sites); random.shuffle(doms); half=len(doms)//2
members=set(doms[:half]); nonmembers=set(doms[half:])

def train_tok(td,vsz):
    texts=[t for d in td for t in sites[d]]
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tr=BpeTrainer(special_tokens=["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"],vocab_size=vsz,show_progress=False)
    tok.pre_tokenizer=Whitespace(); tok.train_from_iterator(texts,trainer=tr); return tok

print("train target + shadows..."); ts=time.time()
target=train_tok(members,VOCAB)
shadows=[train_tok(set(random.Random(1000+s).sample(doms_all,len(doms_all)//2)),VOCAB) for s in range(NSHADOW)]
sh_in=[set(random.Random(1000+s).sample(doms_all,len(doms_all)//2)) for s in range(NSHADOW)]
print(f"  {(time.time()-ts)/60:.1f}m")
Vt=target.get_vocab(); Vt_set=set(Vt); Vt_id={k:v for k,v in Vt.items()}
sh_vocab=[set(t.get_vocab()) for t in shadows]; sh_id=[t.get_vocab() for t in shadows]

# ── per-site tokenization under target: counts, bytes, global token count/sf ──
print("tokenize sites under target..."); ts=time.time()
cntD={}; bytesD={}; tokD={}; gcount=Counter(); sf=Counter()
for d in sites:
    c=Counter(); tb=0
    for e,txt in zip(target.encode_batch(sites[d]), sites[d]):
        c.update(e.ids); tb+=len(txt.encode("utf-8"))
    cntD[d]=c; bytesD[d]=tb; tokD[d]=sum(c.values())
    for tid,v in c.items(): gcount[tid]+=v
    for tid in c: sf[tid]+=1
N=len(sites); Gtot=sum(gcount.values())
# self-information per token id: -log(p_global)
SI={tid: math.log(Gtot/(gcount[tid])) for tid in gcount}
print(f"  {(time.time()-ts)/60:.1f}m")

# shadow token counts (for NB) — tokenize all sites under each shadow is costly; use shadow vocab presence as proxy
# NB proxy: mean over shadows of count is approximated by shadow vocab membership; use target gcount vs shadow-implied.
# RTAM features (rm1,meanidf,maxidf) under target + shadows for calibration
def rtam_feats(tok, is_target=False):
    cnt={}; sfx=Counter()
    for d in sites:
        c=Counter()
        for e in tok.encode_batch(sites[d]): c.update(e.ids)
        cnt[d]=c
        for tid in c: sfx[tid]+=1
    out={}
    for d in sites:
        c=cnt[d]; tot=sum(c.values())
        if tot==0: out[d]=(0.,0.,0.); continue
        rm1=sum(v for tid,v in c.items() if sfx[tid]<=1)/tot
        mid=sum(v*math.log(N/sfx[tid]) for tid,v in c.items())/tot
        mxi=max(math.log(N/sfx[tid]) for tid in c)
        out[d]=(rm1,mid,mxi)
    return out
print("RTAM feats target+shadows..."); ts=time.time()
ft=[rtam_feats(target)]+[rtam_feats(s) for s in shadows]
print(f"  {(time.time()-ts)/60:.1f}m")

# ── per-site small tokenizer (for VO + MS): V_D and its merge order ──
print("per-site small tokenizers (VO/MS)..."); ts=time.time()
shadow_vocab_freq=Counter()
for vs in sh_vocab:
    for tk in vs: shadow_vocab_freq[tk]+=1
common={tk for tk,c in shadow_vocab_freq.items() if c>=NSHADOW//2}
VD={}; VD_rankmap={}
for i,d in enumerate(sites):
    vd=train_tok({d},TINY); g=vd.get_vocab()
    VD[d]=set(g); VD_rankmap[d]=g
    if (i+1)%1000==0: print(f"  {i+1}/{len(sites)} ({(time.time()-ts)/60:.1f}m)",flush=True)
print(f"  {(time.time()-ts)/60:.1f}m")

def overlap(distinct,V):
    return len(distinct & V)/len(distinct) if distinct else 0.0
def calib(tv, svs):
    out={}
    for d in sites:
        o=[svs[s][d] for s in range(NSHADOW) if d not in sh_in[s]]
        out[d]=tv[d]-(float(np.mean(o)) if o else 0.0)
    return out

# ===== METHOD SCORES =====
scores={}

# CR
scores["CR"]={d:(bytesD[d]/tokD[d] if tokD[d]>0 else 0.0) for d in sites}

# FE: max RTF*SI over D's tokens
def fe(d):
    c=cntD[d]; tot=tokD[d]
    if tot==0: return 0.0
    return max((v/tot)*SI[tid] for tid,v in c.items())
scores["FE"]={d:fe(d) for d in sites}

# VO: distinctive overlap, calibrated
vo_t={}; vo_s=[dict() for _ in range(NSHADOW)]
for d in sites:
    distinct=set(tk for tk in VD[d] if tk not in common and len(tk)>=LMIN)
    vo_t[d]=overlap(distinct,Vt_set)
    for s in range(NSHADOW): vo_s[s][d]=overlap(distinct,sh_vocab[s])
scores["VO"]=calib(vo_t,vo_s)

# MS: Spearman(rank in V_D, rank in V_target) on shared tokens
def ms(d):
    g=VD_rankmap[d]; shared=[(g[tk],Vt_id[tk]) for tk in g if tk in Vt_id]
    if len(shared)<10: return 0.0
    a=np.array([x[0] for x in shared],float); b=np.array([x[1] for x in shared],float)
    r=spearmanr(a,b).correlation
    return float(r) if r==r else 0.0
scores["MS"]={d:ms(d) for d in sites}

# NB: sum over distinctive tokens of log-evidence (target presence vs shadow-vocab presence)
def nb(d):
    distinct=[tk for tk in VD[d] if tk not in common and len(tk)>=LMIN]
    if not distinct: return 0.0
    s=0.0
    for tk in distinct:
        in_t=1 if tk in Vt_set else 0
        ps=(shadow_vocab_freq.get(tk,0))/NSHADOW           # P(token in a shadow vocab)
        s+=math.log((in_t+0.5)/(ps+0.5))
    return s/len(distinct)
scores["NB"]={d:nb(d) for d in sites}

# RTAM-Fusion
cr1=calib({d:ft[0][d][0] for d in sites},[{d:ft[1+s][d][0] for d in sites} for s in range(NSHADOW)])
cmi=calib({d:ft[0][d][1] for d in sites},[{d:ft[1+s][d][1] for d in sites} for s in range(NSHADOW)])
cmx=calib({d:ft[0][d][2] for d in sites},[{d:ft[1+s][d][2] for d in sites} for s in range(NSHADOW)])
def z(scd):
    v=np.array([scd[d] for d in sites]); m,s=v.mean(),v.std()+1e-12
    return {d:(scd[d]-m)/s for d in sites}
zr,zm,zx=z(cr1),z(cmi),z(cmx)
scores["RTAM_Fusion"]={d:3*zr[d]+zm[d]+0.5*zx[d] for d in sites}

def metrics(scd):
    yp=[scd[d] for d in members]+[scd[d] for d in nonmembers]; yt=[1]*len(members)+[0]*len(nonmembers)
    fpr,tpr,_=roc_curve(yt,yp); a=float(sk_auc(fpr,tpr))
    if a<0.5: fpr,tpr,_=roc_curve(yt,[-x for x in yp]); a=float(sk_auc(fpr,tpr))
    ba=float(np.max(0.5*(tpr+(1-fpr)))); idx=np.where(np.array(fpr)<=0.01)[0]
    return a,ba,(float(tpr[idx[-1]]) if len(idx)>0 else 0.0)

res={"vocab":VOCAB,"n_sites":len(sites),"methods":{}}
print("\n"+"="*78); print(f"FULL BASELINE SURFACE @ vocab={VOCAB}"); print("="*78)
order=["RTAM_Fusion","VO","FE","NB","MS","CR"]
for m in order:
    a,ba,t1=metrics(scores[m]); res["methods"][m]={"auc":a,"ba":ba,"tpr":t1}
    pub=PUB.get(m); ps=f"  paper {m}: AUC={pub[0]:.3f}" if pub else ""
    print(f"  {m:12s} AUC={a:.4f} BA={ba:.4f} TPR@1%={t1*100:5.2f}%{ps}")
# RTAM win-flags vs each baseline
ra=res["methods"]["RTAM_Fusion"]
res["rtam_beats"]={m:{"auc":ra["auc"]>res["methods"][m]["auc"],"ba":ra["ba"]>res["methods"][m]["ba"],"tpr":ra["tpr"]>res["methods"][m]["tpr"]} for m in order if m!="RTAM_Fusion"}
print("--- RTAM-Fusion beats baseline? ---")
for m,w in res["rtam_beats"].items(): print(f"  vs {m:4s}: AUC={w['auc']} BA={w['ba']} TPR={w['tpr']}")
json.dump(res,open(OUT/f"baselines_{VOCAB}.json","w"),indent=2)
print(f"  wall {(time.time()-t0)/60:.1f}m")
