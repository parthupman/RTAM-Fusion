<div align="center">

# RTAM-Fusion
### Rarity-weighted Token Activation Mass, Fused

*A Theory-Grounded Membership Inference Attack on LLM Tokenizers,
and Why Existing Defenses Fail Adaptively*

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](requirements.txt)

</div>

---

## Overview

A language model's tokenizer is trained directly on the pretraining corpus and is routinely
shipped, reused, and inspected independently of the model weights it accompanies. That makes
the tokenizer itself a membership-inference surface: given a candidate dataset, can an
auditor decide whether it contributed to the corpus the tokenizer was fitted on? Prior work
established the surface and proposed five attack statistics built around vocabulary overlap
and frequency estimation, but left open which statistic an adversary should actually use.

**RTAM-Fusion** answers that from the test itself. Under a threshold model of byte-pair-encoding
inclusion, the Neyman–Pearson most powerful test for tokenizer membership is a
**rarity-weighted sum of a query dataset's activated-token mass**. A token's merge order and
its position in the merge graph — the quantities the strongest prior attacks lean on — are
*membership-ancillary* given token existence and frequency, and provably cannot add signal
beyond it.

```mermaid
flowchart LR
    D["query dataset D"] --> ACT["activate tokens<br/>against target vocabulary"]
    ACT --> RM["rare-token activation mass<br/>at rarity cutoffs κ"]
    SH["K shadow tokenizers<br/>(out-shadow null)"] --> CAL["per-cutoff calibration<br/>z-score vs null"]
    RM --> CAL
    CAL --> FUSE["fuse cutoffs<br/>into one statistic"]
    FUSE --> S["membership score"]

    style RM fill:#eef,stroke:#66c
    style FUSE fill:#fee,stroke:#c66
```

The attack computes activated-token mass at several rarity cutoffs, calibrates each against
an out-shadow null, and fuses them into a single score. The fusion weights and cutoffs are
chosen on a held-out **lock** split and frozen before anything is measured on the **eval**
split, so no hyperparameter is tuned on reported numbers.

The same result explains why the surface is hard to defend. Because the signal is carried by
rare-token activation mass rather than by merge structure, a defense must either delete the
rare tokens — paying utility — or hide them in a way an adaptive attacker can undo. Every
defense tested here, including two that are stronger than the published ones, is evaluated
against an attacker that **knows the defense was applied and adapts to it**, which is the
standard a privacy mechanism has to meet.

## Results

Five target vocabulary sizes (80k–200k), undefended and under min-count defense. Full tables
are in **[`results/SCOREBOARD.md`](results/SCOREBOARD.md)**; headline (AUC vs the strongest
prior attack, Vocabulary Overlap):

| Vocab | RTAM-Fusion | Vocabulary Overlap | Δ |
|---|---|---|---|
| 80k | **0.750** | 0.693 | +0.057 |
| 110k | **0.788** | 0.718 | +0.070 |
| 140k | **0.816** | 0.736 | +0.080 |
| 170k | **0.848** | 0.761 | +0.087 |
| 200k | **0.875** | 0.771 | +0.104 |

AUC and balanced accuracy win 5/5 at every vocabulary size, using **8–20 shadow tokenizers
against the baseline's 96**. Under the published min-count defense, AUC wins 15/15 across
all three thresholds, and 15/15 again on the size-conditioned surface.

**Honest scope.** TPR@1%FPR is a loss at small vocabulary undefended (3 of 5 cells) and a
loss under defense at every cell — reported, not omitted: min-count deletes exactly the rare
tokens the low-FPR tail depends on. The thinnest win in the size-conditioned table is
+0.008, at the prior study's own headline cell, and is reported exactly as thin. One
defense in the adaptive evaluation initially looked Pareto-dominant and was **retracted**
under adaptive attack; the retraction is kept in the results because it is the
methodologically important part.

## Getting started

### 01. Setup

```bash
pip install -r requirements.txt

export RTAM_DATA=...      # directory holding sites.jsonl / sites_sized.jsonl and target tokenizers
export RTAM_OUT=./out     # where run outputs are written
export RTAM_FEATURES=./features   # where feature dumps are read from
```

Runs were produced on an M5 Mac chip with 24 GB RAM.

### 02. Main surface

Dump per-site features for the target and K shadow tokenizers at one vocabulary size, then
fit and evaluate the locked fusion rule:

```bash
VOCAB=200000 python scripts/run_feature_dump.py     # per-site rare-mass features
python src/rtam_fusion.py                           # lock/eval split, fused score, AUC/BA/TPR

# write the per-cell metrics to a file as well
RTAM_METRICS_OUT=results/undefended/original_draw_k20.json python src/rtam_fusion.py
```

`src/rtam_features.py` computes the rarity-weighted activation mass at cutoffs
κ ∈ {1, 2, 3, 5, 8, 12, 20, 32}; `src/calibrate.py` fits the out-shadow null used to
calibrate each cutoff before fusion.

### 03. Comparisons, defenses, and the adaptive evaluation

```bash
# head-to-head against all five prior attacks, matched data/split/target/shadows
python scripts/run_baseline_comparison.py

# defense surfaces
python scripts/run_defense_surface.py         # min-count defense, three thresholds
python scripts/run_size_conditioned.py        # size-binned features under defense
python scripts/analyze_size_conditioned.py    # -> size-conditioned AUC table
python scripts/export_defense_metrics.py     # -> results/defense/defense_metrics.json

# adaptive evaluation: does the defense survive an attacker that knows about it?
python scripts/run_unlearning_defense.py      # targeted unlearning, privacy-utility frontier
python scripts/run_adaptive_attack.py         # adaptive attacker vs targeted unlearning
python scripts/run_adaptive_mincount.py       # adaptive attacker vs min-count
python scripts/run_dp_bpe_defense.py          # DP-randomized merge order
python scripts/run_bucketed_bpe_defense.py    # bounded-contribution BPE

# stability of the locked rule across random lock/eval splits
python scripts/run_robustness.py
```

### Packages and versions

Python 3.9+. Runs were produced on an M5 Mac chip with 24 GB RAM.

| Package | Version | Used for |
|---|---|---|
| `tokenizers` | ≥0.15 | training and loading BPE tokenizers |
| `numpy` | ≥1.23 | activation-mass features, calibration, fusion |
| `scipy` | ≥1.10 | Spearman correlation in the baseline comparison |
| `scikit-learn` | ≥1.0 | ROC / AUC and balanced accuracy |

### Parameter settings

*Attack:* rarity cutoffs κ ∈ {1, 2, 3, 5, 8, 12, 20, 32}; per-cutoff calibration against an
out-shadow null; fusion weights and cutoff subset chosen on the lock split only.

*Shadows:* K = 8 (calibration validation), K = 10 (full-surface and defense head-to-heads),
K = 20 (final AUC/BA surface). The baseline uses N = 96 throughout.

*Vocabulary sizes:* 80k / 110k / 140k / 170k / 200k. *Defense thresholds:* n_min ∈ {32, 48, 64}.
*Size bins:* |D| ∈ [0, 400), [400, 800), [800, 1200].

*Reporting:* metrics are AUC, balanced accuracy, and TPR at 1% FPR. Robustness is over 200
random lock/eval splits with a bootstrap CI on cells-won.

## Repository structure

```
RTAM-Fusion/
├── src/
│   ├── rtam_features.py       # rarity-weighted activation mass at cutoffs κ
│   ├── calibrate.py           # out-shadow null calibration
│   └── rtam_fusion.py         # lock/eval split, fusion rule, metric readout
├── scripts/
│   ├── run_feature_dump.py            # per-site feature dump at one vocabulary
│   ├── run_baseline_comparison.py     # vs all five prior attacks
│   ├── run_defense_surface.py         # min-count defense
│   ├── run_size_conditioned.py        # size-binned features under defense
│   ├── analyze_size_conditioned.py    # size-conditioned AUC table
│   ├── export_defense_metrics.py      # Tables 3-4 metrics -> JSON
│   ├── run_unlearning_defense.py      # targeted unlearning frontier
│   ├── run_adaptive_attack.py         # adaptive attacker vs unlearning
│   ├── run_adaptive_mincount.py       # adaptive attacker vs min-count
│   ├── run_dp_bpe_defense.py          # DP-randomized merge order
│   ├── run_bucketed_bpe_defense.py    # bounded-contribution BPE
│   └── run_robustness.py              # stability over random lock/eval splits
├── results/
│   ├── adaptive_defense/              # privacy-utility frontier
│   └── SCOREBOARD.md                  # full result tables
├── requirements.txt
└── LICENSE
```

## Implementation

RTAM-Fusion's statistic is computed in `src/rtam_features.py` (activated-token mass at each
rarity cutoff) and scored in `src/rtam_fusion.py` (out-shadow calibration, fusion, and the
lock/eval protocol that freezes every hyperparameter before evaluation). Nothing in the
attack requires access to model weights — only the released tokenizer and a corpus of
candidate query datasets.

Evaluation covers five vocabulary sizes undefended, three min-count thresholds, three
dataset-size bins, and five defense mechanisms under adaptive attack, scored on AUC,
balanced accuracy, and TPR at 1% FPR. Comparison values for the five prior attacks are their
published numbers, verified cell-by-cell against the source paper — see the provenance note
at the end of `results/SCOREBOARD.md`.

## Citation

A citation will be added here once the paper is published.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).

## Acknowledgement

We thank the authors of the prior tokenizer-MIA study for releasing their code and data.
