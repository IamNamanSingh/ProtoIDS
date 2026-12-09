# P3 Validation Verdict — Simplified Encoder (X-IIoTID)

Question: does removing dropout + BatchNorm + fc2 (P3) reliably beat the full model (P0), paired by protocol and seed, at K=5 / dim 64 / 25 epochs? Epochs 50 run as a secondary check. Threshold = 90th percentile of known-val minimum distance unless a sweep percentile is stated.

Cells aggregated: **54**

## 1. Paired P3 − P0 (validation, 25 epochs, n=18 protocol×seed pairs)

| metric | P0 mean | P3 mean | paired Δ | 95% CI | verdict |
|---|---|---|---|---|---|
| auroc | 0.8422 | 0.8798 | +0.0376 | ±0.0194 | better |
| aupr | 0.4151 | 0.5223 | +0.1072 | ±0.0352 | better |
| unknown_f1 | 0.3930 | 0.4565 | +0.0635 | ±0.0312 | better |
| unknown_detection_rate | 0.5595 | 0.6684 | +0.1089 | ±0.0484 | better |
| known_accuracy | 0.9812 | 0.9825 | +0.0013 | ±0.0007 | better |
| true_far_unknown_accepted | 0.4405 | 0.3316 | -0.1089 | ±0.0484 | worse |
| open_set_far_known_rejected | 0.1000 | 0.1000 | +0.0000 | ±0.0000 | indistinguishable |

## 2. Per-protocol paired ΔAUROC (validation)

| protocol | n | ΔAUROC mean | sd | all seeds positive? |
|---|---|---|---|---|
| fam | 6 | +0.0263 | 0.0312 | no |
| s1 | 6 | +0.0564 | 0.0300 | yes |
| s2 | 6 | +0.0302 | 0.0587 | no |

## 3. Epochs (P0 and P3, validation AUROC)

| epochs | phase | n | AUROC mean±sd | AUPR | UnkF1 | Known acc |
|---|---|---|---|---|---|---|
| 25 | P0_full | 18 | 0.842±0.050 | 0.415±0.115 | 0.393±0.083 | 0.981±0.003 |
| 25 | P3_no_fc2 | 18 | 0.880±0.059 | 0.522±0.131 | 0.456±0.052 | 0.983±0.002 |
| 50 | P0_full | 9 | 0.855±0.032 | 0.417±0.095 | 0.422±0.044 | 0.983±0.003 |
| 50 | P3_no_fc2 | 9 | 0.899±0.036 | 0.558±0.097 | 0.473±0.038 | 0.984±0.002 |

## 4. Threshold sweep (test split, from stored cells)

Percentiles were recorded per cell at test time. Threshold selection must use validation only in a real deployment; this table is descriptive.

| pct | phase | AUROC | AUPR | UnkF1 | UnkDetect | KnownAcc | TrueFAR |
|---|---|---|---|---|---|---|---|
| 80 | P0_full | 0.847 | 0.418 | 0.339 | 0.712 | 0.982 | 0.288 |
| 85 | P0_full | 0.847 | 0.418 | 0.369 | 0.653 | 0.982 | 0.347 |
| 90 | P0_full | 0.847 | 0.418 | 0.403 | 0.576 | 0.982 | 0.424 |
| 95 | P0_full | 0.847 | 0.418 | 0.416 | 0.439 | 0.982 | 0.561 |
| 97 | P0_full | 0.847 | 0.418 | 0.389 | 0.344 | 0.982 | 0.656 |
| 99 | P0_full | 0.847 | 0.418 | 0.308 | 0.212 | 0.982 | 0.788 |
| 80 | P3_no_fc2 | 0.887 | 0.537 | 0.377 | 0.806 | 0.983 | 0.194 |
| 85 | P3_no_fc2 | 0.887 | 0.537 | 0.416 | 0.754 | 0.983 | 0.246 |
| 90 | P3_no_fc2 | 0.887 | 0.537 | 0.463 | 0.679 | 0.983 | 0.321 |
| 95 | P3_no_fc2 | 0.887 | 0.537 | 0.516 | 0.571 | 0.983 | 0.429 |
| 97 | P3_no_fc2 | 0.887 | 0.537 | 0.522 | 0.495 | 0.983 | 0.505 |
| 99 | P3_no_fc2 | 0.887 | 0.537 | 0.453 | 0.343 | 0.983 | 0.657 |

## 5. Recommendation

**Adopt P3.** Both primary metrics improve significantly in the paired test. Simplify `encoder.py` to one hidden layer without BatchNorm/dropout, then re-validate the K/dim choice on the simplified model before freezing.

Artifacts: `experiments/results/p3_verdict/` (this report, `paired.json`, `cells_merged.json`), mirrored to `colab/REPORT.md` sections by the main report generator.
