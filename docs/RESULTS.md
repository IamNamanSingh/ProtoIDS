# RESULTS — What we actually measured

> **Read this before quoting any number from this project.** Most figures that
> have ever been reported for ProtoIDS come from single runs. We measured the
> run-to-run noise directly: **AUROC varies by sd ≈ 0.05–0.07 and AUPR by
> sd ≈ 0.09–0.13 across seeds for an identical configuration.** Any single-run
> gap below ~0.10 AUROC is indistinguishable from noise. This document only
> reports multi-seed, paired comparisons.

## TL;DR

- **K=5, dim 64** is the only config significantly better than the K=3/dim32
  incumbent — on **AUPR only** (+0.056 ± 0.029). AUROC and unknown-F1 are
  indistinguishable for every K/dim combination tested.
- **K=1 is significantly worse** than K=3 on AUPR (−0.056…−0.075) and unknown-F1.
- **L2 normalization is the load-bearing component** (−0.202 AUROC when removed).
  Dropout, BatchNorm, the second hidden layer, and KMeans init are removable
  for free — removing fc2 actually *helps*.
- **25 epochs is optimal.** 50 epochs slightly overfits.
- Known accuracy is ~0.98 in every configuration and ablation. Architecture
  choices move open-set separation, not closed-set accuracy.

## K sweep (X-IIoTID, 3 protocols × 6 seeds, paired vs k3_e32)

Local K=1/K=3 (`experiments/results/multiseed`), Colab K=5
(`colab/results/multiseed_protoids-xiiotid`). 18 cells per config.

| config | n | AUROC mean±sd | AUPR | UnkF1 | paired ΔAUROC | paired ΔAUPR |
|---|---|---|---|---|---|---|
| k1_e32 | 18 | 0.809 ± 0.066 | 0.350 | 0.326 | −0.018 (worse) | −0.075 (worse) |
| k1_e64 | 18 | 0.828 ± 0.054 | 0.368 | 0.349 | +0.001 (n.s.) | −0.056 (worse) |
| k3_e32 | 18 | 0.828 ± 0.049 | 0.425 | 0.401 | — incumbent | — |
| k3_e64 | 18 | 0.835 ± 0.064 | 0.441 | 0.399 | +0.008 (n.s.) | +0.016 (n.s.) |
| k5_e32 | 18 | 0.841 ± 0.049 | 0.453 | 0.394 | +0.013 (n.s.) | +0.028 (n.s.) |
| k5_e64 | 18 | 0.839 ± 0.061 | 0.481 | 0.404 | +0.011 (n.s.) | **+0.056 (better)** |

Paired = same protocol + same seed, so shared variance cancels. "n.s." =
95% CI of the mean difference includes zero.

## Component ablation (cumulative removal, P0→P8)

Each phase removes one more component and keeps it removed. K=5, dim 32,
25 epochs (P0 also at 10/50), seeds {42, 7, 1234}, 3 protocols.

| rank | removal | ΔAUROC | ΔAUPR | ΔUnkF1 | verdict |
|---|---|---|---|---|---|
| 1 | L2 normalization | **−0.202** | −0.146 | −0.112 | load-bearing |
| 2 | fc1 (→ linear map) | −0.071 | −0.244 | −0.153 | load-bearing |
| 3 | learnable prototypes (frozen) | −0.065 | −0.033 | −0.087 | load-bearing |
| 4 | compactness loss | −0.056 | +0.030 | −0.023 | load-bearing |
| 5 | BatchNorm | +0.004 | −0.020 | +0.008 | removable |
| 6 | fc2 (second hidden layer) | +0.005 | +0.056 | +0.023 | removable — removal helps |
| 7 | dropout | +0.018 | +0.076 | +0.016 | removal helps |
| 8 | KMeans init | +0.047 | −0.041 | −0.004 | mixed, ~neutral |

Best phase overall is **P3** (no dropout, no BatchNorm, no fc2):
AUROC 0.877 / AUPR 0.528 vs full model P0 0.850 / 0.416.

Worst is P8 (only a linear map + frozen random prototypes):
AUROC 0.530, unknown detection 0.088 — near chance.

## Epochs (P0, pooled protocols)

| epochs | AUROC | AUPR | UnkF1 | Known acc |
|---|---|---|---|---|
| 10 | 0.811 | 0.401 | 0.367 | 0.979 |
| **25** | **0.850** | 0.416 | 0.403 | 0.982 |
| 50 | 0.837 | 0.417 | 0.395 | 0.984 |

## P3 validation (simplified encoder, paired, K=5/dim64)

P3 (dropout + BatchNorm + fc2 removed) vs P0, paired by protocol×seed:

| epochs | pairs | ΔAUROC | ΔAUPR | ΔUnkF1 | verdict |
|---|---|---|---|---|---|
| 25 | 18 | **+0.0376 ± 0.0194** | **+0.1072 ± 0.0352** | **+0.0635 ± 0.0312** | better on all three |
| 50 | 9 | **+0.0438 ± 0.0282** | **+0.1412 ± 0.0694** | **+0.0515 ± 0.0223** | better on all three |

Positive on every protocol (s1 +0.056, s2 +0.030, fam +0.026 AUROC at 25ep;
15/18 seeds improved). **Adopted:** `encoder.py` is now the P3 form
(one hidden layer, 15,040 params vs 25,760). K re-validation on the simplified
model is in progress (`experiments/results/p3_kval_*`).

### Threshold percentile sensitivity (test, pooled cells, P3)

AUROC/AUPR are threshold-free and therefore constant across percentiles;
what moves is the detection/rejection tradeoff:

| pct | UnkF1 | UnkDetect | KnownAcc | TrueFAR |
|---|---|---|---|---|
| 80 | 0.377 | 0.806 | 0.983 | 0.194 |
| 85 | 0.416 | 0.754 | 0.983 | 0.246 |
| 90 | 0.463 | 0.679 | 0.983 | 0.321 |
| **95** | **0.516** | 0.571 | 0.983 | 0.429 |
| 97 | 0.522 | 0.495 | 0.983 | 0.505 |
| 99 | 0.453 | 0.343 | 0.983 | 0.657 |

95th percentile maximises unknown-F1 (0.516 vs 0.463 at the current 90th).
Selection must use validation only in deployment; this table is descriptive.

## What this means for the architecture

Keep: fc1, L2 normalization, compactness loss, learnable prototypes,
KMeans init is optional. Drop or simplify: dropout, BatchNorm, fc2.
A single-hidden-layer encoder at 25 epochs is as good as or better than the
current two-layer design, and cheaper. **Done:** `encoder.py` simplified to P3;
headline config is now K=5/dim64 pending the kval re-validation.

## Retracted claims (do not cite)

- "+6pp AUROC improvement from sweeping" (Sept 30) — protocol-specific and
  largely seed noise. Retracted in `4c5d1b3`.
- "K=1 beats K=3" — false under paired multi-seed testing; K=1 is worse.
- Any single-run AUROC/AUPR figure from the earlier 18-config sweep.

## UNSW-NB15 (first run, designed protocol not yet followed)

Downloaded from Kaggle (`mrwellsdavid/unsw-nb15`); all four part files
md5-identical to Zenodo's published values. Note the partition filenames in
that archive are swapped vs row counts — loader uses files by content.

| metric | value |
|---|---|
| Known accuracy (test) | 0.8548 |
| Known macro-recall | 0.4683 |
| AUROC (withheld DoS) | **0.5195** |
| AUPR | 0.0607 |
| Unknown recall | 0.1912 |
| True FAR | 0.8088 |
| KRR | 0.1495 |

Near chance: DoS flows sit inside the known distribution in this feature
space. Fails Naman's gate (KRR < 0.10, FAR ≤ 0.01399) by a wide margin.
Designed-protocol loader (34 features, dedupe) is built
(`src/protoids/unsw_designed.py`) but not yet run — see `docs/STATUS.md`.

## Where the evidence lives

- `experiments/results/ablation_phase_report/` — `REPORT.md`, `phase_table.json`, `cells_merged.json`
- `experiments/results/p3_verdict/` — paired P3 verdict + threshold sweep
- `colab/REPORT.md` — same report, mirrored copy
- `experiments/results/multiseed/` — K=1/K=3 cells + summary
- `colab/results/multiseed_protoids-xiiotid/` — K=5 cells + summary (Colab T4)
- `experiments/results/noise_probe/` — the seed-noise measurement that drives the methodology
- `experiments/results/unsw_k5_e32_ep25/` — UNSW first run
