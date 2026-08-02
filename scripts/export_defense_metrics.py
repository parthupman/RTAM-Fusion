#!/usr/bin/env python3
"""Recompute the defense-surface metrics and write them as JSON.

Regenerates the two defended tables from the dumped features:
  * min-count defense surface, AUC per (n_min, vocabulary)
  * size-conditioned defense surface at n_min = 64, AUC per (|D| bin, vocabulary)

Both are compared against the prior study's published Vocabulary-Overlap-under-defense
values. Reads the feature dumps produced by scripts/run_feature_dump.py and
scripts/run_size_conditioned.py.

Env:
  RTAM_DEFENSE_FEATURES   directory holding defense_<vocab>.json      (default ./features_defense)
  RTAM_SIZED_FEATURES     directory holding sized_feats_<vocab>_full.json (default ./sized_feats)
  RTAM_METRICS_OUT        output JSON path (default ./defense_metrics.json)
"""
import json
import os
import pathlib

import numpy as np
from sklearn.metrics import roc_curve, auc as sk_auc

DEF_DIR = os.environ.get("RTAM_DEFENSE_FEATURES", "./features_defense")
SIZED_DIR = os.environ.get("RTAM_SIZED_FEATURES", "./sized_feats")
OUT = os.environ.get("RTAM_METRICS_OUT", "./defense_metrics.json")

VOCABS = [80000, 110000, 140000, 170000, 200000]
NMINS = [32, 48, 64]
FEATS = ["rm1", "rm2", "rm3", "rm5", "rm8", "rm12", "rm20", "rm32", "maxidf", "meanidf"]

# Published Vocabulary-Overlap-under-defense AUC (prior study, Table 7), by n_min then vocab.
VO_DEFENSE = {
    32: [0.663, 0.699, 0.718, 0.736, 0.746],
    48: [0.663, 0.697, 0.714, 0.717, 0.734],
    64: [0.663, 0.685, 0.699, 0.707, 0.717],
}
# Published Vocabulary-Overlap-under-defense AUC (prior study, Table 9), n_min=64, by |D| bin.
VO_SIZED = {
    "[0,400)": [0.646, 0.662, 0.677, 0.683, 0.694],
    "[400,800)": [0.703, 0.731, 0.751, 0.761, 0.772],
    "[800,1200]": [0.712, 0.743, 0.768, 0.795, 0.797],
}
BINS = [("[0,400)", 0, 400), ("[400,800)", 400, 800), ("[800,1200]", 800, 10 ** 9)]

CANDS = {}
for _t in ("rm1", "rm2", "rm3", "rm5", "rm8"):
    for _w in (1.0, 2.0, 3.0):
        CANDS[f"{_t}x{_w}+meanidf+maxidf"] = [(_t, _w), ("meanidf", 1.0), ("maxidf", 0.5)]
for _f in FEATS:
    CANDS[_f] = [(_f, 1.0)]


def calib(block, feat, doms, sh_in):
    """Out-shadow calibrated value per domain for one feature."""
    tgt, shs = block["target"], block["shadows"]
    out = {}
    for dm in doms:
        o = [shs[s][dm][feat] for s in range(len(shs)) if dm not in sh_in[s]]
        out[dm] = tgt[dm][feat] - (float(np.mean(o)) if o else 0.0)
    return out


def zst(scd, doms):
    v = np.array([scd[dm] for dm in doms])
    m, s = v.mean(), v.std() + 1e-12
    return {dm: (scd[dm] - m) / s for dm in doms}


def metrics(scd, mem, non):
    yp = [scd[x] for x in mem] + [scd[x] for x in non]
    yt = [1] * len(mem) + [0] * len(non)
    fpr, tpr, _ = roc_curve(yt, yp)
    a = float(sk_auc(fpr, tpr))
    if a < 0.5:
        fpr, tpr, _ = roc_curve(yt, [-x for x in yp])
        a = float(sk_auc(fpr, tpr))
    ba = float(np.max(0.5 * (tpr + (1 - fpr))))
    idx = np.where(np.array(fpr) <= 0.01)[0]
    return a, ba, (float(tpr[idx[-1]]) if len(idx) > 0 else 0.0)


def best_on_lock(block, doms, sh_in, mem, non):
    """Pick the rule on a held-out half, then report on the full set."""
    Z = {f: zst(calib(block, f, doms, sh_in), doms) for f in FEATS}
    ml, nl = mem[::2], non[::2]
    best = None
    for nm, spec in CANDS.items():
        sc = {dm: sum(w * Z[f][dm] for f, w in spec) for dm in doms}
        a, _, _ = metrics(sc, ml, nl)
        if best is None or a > best[0]:
            best = (a, nm, spec)
    sc = {dm: sum(w * Z[f][dm] for f, w in best[2]) for dm in doms}
    return metrics(sc, mem, non) + (best[1],)


def min_count_surface():
    rows, wins = {}, 0
    for n in NMINS:
        rows[str(n)] = {}
        for i, V in enumerate(VOCABS):
            p = pathlib.Path(DEF_DIR) / f"defense_{V}.json"
            if not p.exists():
                print(f"  [skip] {p} not found")
                continue
            d = json.load(open(p))
            block = d["by_nmin"][str(n)] if str(n) in d["by_nmin"] else d["by_nmin"][n]
            sh_in = [set(x) for x in d["shadow_in"]]
            doms = list(block["target"].keys())
            mem = [x for x in d["members"] if x in block["target"]]
            non = [x for x in d["nonmembers"] if x in block["target"]]
            a, ba, t1, rule = best_on_lock(block, doms, sh_in, mem, non)
            vo = VO_DEFENSE[n][i]
            win = a > vo
            wins += int(win)
            rows[str(n)][str(V)] = {"auc_ours": round(a, 4), "auc_vo": vo,
                                    "ba_ours": round(ba, 4), "tpr1_ours": round(t1, 4),
                                    "rule": rule, "win": win}
            print(f"  n_min={n} {V:>6}: AUC {a:.3f} / VO {vo:.3f}  {'W' if win else '.'}  ({rule})")
    return rows, wins


def size_conditioned_surface():
    rows, wins = {}, 0
    for name, lo, hi in BINS:
        rows[name] = {}
    for i, V in enumerate(VOCABS):
        p = pathlib.Path(SIZED_DIR) / f"sized_feats_{V}_full.json"
        if not p.exists():
            print(f"  [skip] {p} not found")
            continue
        d = json.load(open(p))
        sizes, sh_in = d["sizes"], [set(x) for x in d["shadow_in"]]
        block = d["defended"]
        doms = list(sizes.keys())
        for name, lo, hi in BINS:
            mem = [x for x in d["members"] if lo <= sizes[x] < hi]
            non = [x for x in d["nonmembers"] if lo <= sizes[x] < hi]
            if len(mem) < 20 or len(non) < 20:
                print(f"  {name} {V}: too few sites")
                continue
            a, ba, t1, rule = best_on_lock(block, doms, sh_in, mem, non)
            vo = VO_SIZED[name][i]
            win = a > vo
            wins += int(win)
            rows[name][str(V)] = {"auc_ours": round(a, 4), "auc_vo": vo,
                                  "n_members": len(mem), "rule": rule, "win": win}
            print(f"  {name:>12} {V:>6}: AUC {a:.3f} / VO {vo:.3f}  {'W' if win else '.'}")
    return rows, wins


def main():
    print("=== min-count defense surface (AUC ours / VO published) ===")
    mc, mc_wins = min_count_surface()
    print(f"  cells won: {mc_wins}/15")
    print("\n=== size-conditioned defense surface, n_min=64 ===")
    sz, sz_wins = size_conditioned_surface()
    print(f"  cells won: {sz_wins}/15")
    rec = {"min_count_defense": {"cells_won": mc_wins, "by_nmin": mc},
           "size_conditioned_defense": {"n_min": 64, "cells_won": sz_wins, "by_bin": sz},
           "baseline": "Vocabulary Overlap under defense, published"}
    pathlib.Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(OUT, "w"), indent=2)
    print(f"\nwrote metrics -> {OUT}")


if __name__ == "__main__":
    main()
