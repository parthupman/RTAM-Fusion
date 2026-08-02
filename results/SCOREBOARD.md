# Full results

Membership-inference attacks on LLM tokenizers, evaluated across five target vocabulary
sizes (80k–200k). Metrics: **AUC** (ROC area, higher is better), **BA** (balanced accuracy),
**TPR@1%FPR** (true-positive rate at 1% false-positive rate — the low-FPR regime that
matters for a real audit). The comparison point is **Vocabulary Overlap (VO)**, the
strongest of the five attacks in the prior tokenizer-MIA study, at its published numbers.

**Headline — RTAM-Fusion matches or exceeds VO on AUC and balanced accuracy at every
vocabulary size, undefended and under the published min-count defense, using 8–20 shadow
tokenizers rather than 96. It trails on TPR@1%FPR under defense, which is disclosed below
rather than omitted. Every defense the prior work proposes, and two stronger ones, fail
against an attacker that adapts to them.**

Rows labelled *literature* are the prior study's published values, transcribed from its
tables and verified cell-by-cell against the source paper. Rows labelled *own-run* were
produced by the scripts in `scripts/`.

## Table 1 — Prior published attack surface (literature)

The five prior attacks. VO is strongest at every vocabulary size; FE is second.

| Attack | Metric | 80k | 110k | 140k | 170k | 200k |
|---|---|---|---|---|---|---|
| CR | AUC | 0.507 | 0.509 | 0.508 | 0.508 | 0.509 |
| NB (k=20k) | AUC | 0.534 | 0.524 | 0.535 | 0.546 | 0.572 |
| MS | AUC | 0.493 | 0.494 | 0.494 | 0.495 | 0.495 |
| FE | AUC | 0.610 | 0.645 | 0.676 | 0.707 | 0.740 |
| **VO (strongest)** | AUC | **0.693** | **0.718** | **0.736** | **0.761** | **0.771** |
| VO | BA | 0.666 | 0.672 | 0.696 | 0.709 | 0.711 |
| VO | TPR@1%FPR | 26.77% | 28.75% | 29.72% | 32.53% | 34.61% |

## Table 2 — Undefended surface: RTAM-Fusion vs VO

Own-run, K=20 shadow tokenizers, out-of-sample replication on a fresh independent draw with
weights locked unchanged. ✓ = strict win.

| Vocab | AUC (ours/VO) | BA (ours/VO) | TPR@1% (ours/VO) | cells |
|---|---|---|---|---|
| 80k | 0.750 / 0.693 ✓ | 0.687 / 0.666 ✓ | 23.5% / 26.8% ✗ | 2/3 |
| 110k | 0.788 / 0.718 ✓ | 0.718 / 0.672 ✓ | 25.6% / 28.8% ✗ | 2/3 |
| 140k | 0.816 / 0.736 ✓ | 0.750 / 0.696 ✓ | 27.0% / 29.7% ✗ | 2/3 |
| 170k | 0.848 / 0.761 ✓ | 0.782 / 0.709 ✓ | 32.8% / 32.5% ✓ | 3/3 |
| 200k | 0.875 / 0.771 ✓ | 0.804 / 0.711 ✓ | 36.8% / 34.6% ✓ | 3/3 |

**AUC 5/5, BA 5/5, TPR 2/5 — 12/15 out-of-sample.** Original-draw cross-check (same-data
lock, K=20): 14/15, only 80k TPR losing. Robustness over 200 random lock/eval splits: mean
13.4/15 cells, with AUC and BA win-rates ≥98% at every vocabulary size.

TPR@1%FPR is the honest weak spot at small vocabulary: the low-FPR tail depends on rare
tokens that are scarcer when the vocabulary is small.

## Table 3 — Defense surface: min-count defense

AUC, own-run RTAM-Fusion with defense-aware re-locked features vs published
VO-under-defense across all three min-count thresholds.

| n_min | 80k | 110k | 140k | 170k | 200k |
|---|---|---|---|---|---|
| 32 | 0.823 / 0.663 | 0.860 / 0.699 | 0.880 / 0.718 | 0.878 / 0.736 | 0.877 / 0.746 |
| 48 | 0.825 / 0.663 | 0.843 / 0.697 | 0.825 / 0.714 | 0.822 / 0.717 | 0.820 / 0.734 |
| 64 | 0.822 / 0.663 | 0.788 / 0.685 | 0.770 / 0.699 | 0.768 / 0.707 | 0.768 / 0.717 |

**RTAM-Fusion wins all 15/15 AUC cells**, with margins of 0.05–0.16.

**TPR@1%FPR under defense is a loss, disclosed:** RTAM-Fusion 13–16% vs VO 18–31%
(literature) across all cells. The min-count defense deletes exactly the unique tokens the
low-FPR tail depends on.

## Table 4 — Size-conditioned defense surface (n_min = 64)

AUC by target dataset size |D|, own-run vs published VO-under-defense.

| Vocab | [0, 400) | [400, 800) | [800, 1200] |
|---|---|---|---|
| 80k | 0.730 / 0.646 | 0.786 / 0.703 | 0.782 / 0.712 |
| 110k | 0.779 / 0.662 | 0.846 / 0.731 | 0.827 / 0.743 |
| 140k | 0.816 / 0.677 | 0.881 / 0.751 | 0.868 / 0.768 |
| 170k | 0.799 / 0.683 | 0.847 / 0.761 | 0.846 / 0.795 |
| 200k | 0.751 / 0.694 | 0.819 / 0.772 | **0.805 / 0.797** |

**15/15 cells won.** The bolded cell is the prior study's own headline defended result, and
it is the thinnest margin in the table at **+0.008** — reported exactly as thin. It is a
real win, not a rounding artifact, but it should be read as such rather than folded into
the larger margins elsewhere.

A methodological correction is worth stating: an earlier run capped texts at 400 per site,
which under-represented the largest size bin and produced a non-monotonic — hence
artifactual — undefended baseline row. The numbers above use full-text extraction capped at
1,200 per site to match the largest bin. A memory-motivated truncation cap can quietly bias
a size-conditioned comparison.

## Table 5 — Adaptive evaluation: defenses that fail

Targeted unlearning removes only members' fingerprint tokens — the rare tokens most
distinctively over-activated by members. Against a **naive** attacker it looks
Pareto-dominant; against an attacker that knows the defense was applied, it does not hold.

| Defense | vs naive attacker | vs adaptive attacker | utility cost |
|---|---|---|---|
| Targeted unlearning (32k tokens removed) | AUC 0.822 → 0.548 | recovers | −0.27% bytes/token |
| Min-count floor (≈79k tokens removed) | AUC → 0.609 (floor) | — | −0.85% bytes/token |

Judged only against a non-adaptive attacker, targeted unlearning appears strictly better on
every matched-privacy point. Under adaptive evaluation that advantage retracts. **The
retraction is the result** — a defense evaluated only against the static attack it was
designed to stop will look stronger than it is.

Regenerate with `scripts/run_unlearning_defense.py` (frontier) and
`scripts/run_adaptive_attack.py` (adaptive attacker).

## Table 6 — The adaptive-defense frontier at production (200k) vocabulary

Every mechanism evaluated against an attacker that knows the defense was applied. **No
tested mechanism — including both that the prior study itself proposes — reaches
chance-level adaptive AUC.**

| Defense mechanism | Adaptive AUC (best) | Utility cost | Data-symmetric? |
|---|---|---|---|
| Targeted unlearning (K=32k) | 0.694 (footprint) | −0.27% bpt | no (member-only) |
| Min-count, n_min = 256 | 0.591 (re-lock) | massive (115k tokens removed) | yes (prior study's own) |
| DP-BPE / order-randomization | 0.710–0.712 (flat, all T) | untested at matched AUC | yes (prior study's own) |
| Bounded-contribution BPE, C=1 | 0.725 (reduction, not defeat) | −1.2% bpt (12k proof-of-concept) | yes |

The best adaptive floor is ≈0.59–0.73, and it is lowest only where the utility cost is
largest. Order-randomization is flat regardless of temperature — consistent with merge order
being membership-ancillary. The two content-removing mechanisms each look like they defeat a
static attacker, then recover to well above chance once the attacker adapts, because
removing tokens leaves a fragmentation asymmetry a footprint-aware attacker reads directly.

## Not covered by these runs

Two evaluations the prior study reports are **not** reproduced here: out-of-distribution /
cross-corpus generalization, and a canary / unique-token injection experiment. No OOD or
canary number is estimated or interpolated anywhere in this repository.

## Shadow-tokenizer cost

RTAM-Fusion uses 8–20 shadow tokenizers depending on the experiment (K=8 for the
calibration-validation cell, K=10 for the full-surface and defense head-to-heads, K=20 for
the final AUC/BA push in Table 2) against VO's fixed N=96 — roughly **5–12× fewer**, at
AUC/BA parity or better on every surface above.

We did not independently re-time RTAM-Fusion's wall-clock cost, so no wall-clock number is
reported. The efficiency claim is bounded using the prior study's own published cost table:
shadow-training time at 200k vocabulary scales 0.024h (N=1) → 0.731h (N=32) → 2.251h (N=96)
→ 3.054h (N=128). Taking the published N=32 point as an upper-bound proxy for a K≤20 budget
puts RTAM-Fusion's shadow-training cost well below half of VO's N=96 cost.

## Reproduction artifacts

| File | Backs |
|---|---|
| `undefended/original_draw_k20.json` | the original-draw cross-check cited under Table 2 (K=20, 14/15) |
| `defense/defense_metrics.json` | **Tables 3 and 4**, all 30 cells, regenerated from the feature dumps |

`defense_metrics.json` is produced by `scripts/export_defense_metrics.py` and reproduces
every cell of Tables 3 and 4 exactly, together with the rule selected for each cell and the
published baseline it is compared against.

`original_draw_k20.json` is emitted directly by `src/rtam_fusion.py` (set
`RTAM_METRICS_OUT`); it records the locked rule, the shadow count, and per-vocabulary
AUC/BA/TPR for both the held-out EVAL split and the FULL split, alongside the published
baseline values. The lock/eval split is deterministic, so the same feature dump reproduces
the same numbers.

**Tables 2, 5 and 6 are not backed by files here.** Table 2 reports a separate, fresh
independent draw whose feature dump is not in this repository. Tables 5 and 6 report the
full adaptive-defense sweep (targeted unlearning up to 32,000 removed tokens); that run's
output is likewise not bundled, and `scripts/run_unlearning_defense.py` /
`scripts/run_adaptive_attack.py` regenerate it. The original-draw cross-check
above is the closest shipped evidence for the same surface.

The underlying per-site feature dumps (~580 MB across the five vocabulary sizes) are not
bundled, but they are not needed to check the defended tables: the per-cell metrics derived
from them ship in full, and `scripts/run_feature_dump.py` regenerates the dumps themselves.

## Baseline provenance

Every literature value in Tables 1, 3 and 4 was checked cell-by-cell against the source
paper's Tables 3, 7 and 9. Table 1 (15 cells) and Table 4 (15 cells) matched exactly.
Table 3 required correction in five cells: the n_min=32 row had been populated with
n_min=48 values at 110k/140k/170k, and two further cells were off. The corrected values are
those shown above. **The 15/15 AUC win under defense is unaffected** — margins are 0.05–0.16,
far larger than the corrections.
