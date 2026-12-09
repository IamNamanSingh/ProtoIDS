# ProtoIDS Component Ablation — Cumulative Phase Removal (X-IIoTID)

**Very important report.** Each phase removes one more component from the full model and keeps it removed, so the delta between consecutive phases is the marginal contribution of that component. All experiments are on X-IIoTID, K=5 prototypes/class, embedding dim 32, batch 256, seed set {42, 7, 1234}, three open-set protocols (s1: Scanning_vulnerability/Dictionary/Reverse_shell withheld; s2: Exfiltration/BruteForce/Modbus_register_reading; fam: C&C/Exfiltration/MQTT/Modbus_register_reading/TCP Relay). Threshold = 90th percentile of known-validation minimum distance, frozen for test. Validation metrics are the selection basis; test metrics are reported alongside.

Total unique cells aggregated: **99** across protocols ['fam', 's1', 's2']. A and D lanes overlapped on P0 by design (parallelism); keys deduped.

## 1. Per-phase results (validation, mean ± sd over 3 seeds, pooled protocols)

| phase | removed (cumulative) | epochs | n | AUROC | AUPR | Unk F1 | Unk detect | Known acc | TrueFAR |
|---|---|---|---|---|---|---|---|---|---|
| P0_full | nothing removed (reference) | 25 | 9 | 0.850 ± 0.040 | 0.416 ± 0.128 | 0.403 ± 0.066 | 0.570 ± 0.139 | 0.982 ± 0.002 | 0.430 ± 0.139 |
| P1_no_dropout | + dropout removed | 25 | 9 | 0.868 ± 0.051 | 0.492 ± 0.106 | 0.419 ± 0.064 | 0.603 ± 0.153 | 0.984 ± 0.002 | 0.397 ± 0.153 |
| P2_no_bn | + BatchNorm removed | 25 | 9 | 0.872 ± 0.047 | 0.472 ± 0.118 | 0.427 ± 0.069 | 0.617 ± 0.156 | 0.985 ± 0.003 | 0.383 ± 0.156 |
| P3_no_fc2 | + second hidden layer (fc2 128->64) removed | 25 | 9 | 0.877 ± 0.050 | 0.528 ± 0.142 | 0.450 ± 0.060 | 0.656 ± 0.146 | 0.983 ± 0.002 | 0.344 ± 0.146 |
| P4_no_fc1 | + first hidden layer (fc1) removed -> linear map | 25 | 9 | 0.806 ± 0.044 | 0.284 ± 0.073 | 0.296 ± 0.059 | 0.391 ± 0.097 | 0.976 ± 0.003 | 0.609 ± 0.097 |
| P5_no_l2norm | + L2 normalization removed | 25 | 9 | 0.603 ± 0.135 | 0.137 ± 0.052 | 0.184 ± 0.108 | 0.240 ± 0.166 | 0.937 ± 0.017 | 0.760 ± 0.166 |
| P6_no_compactness | + compactness loss removed (lambda=0) | 25 | 9 | 0.548 ± 0.140 | 0.168 ± 0.096 | 0.161 ± 0.133 | 0.218 ± 0.186 | 0.977 ± 0.003 | 0.782 ± 0.186 |
| P7_no_kmeans | + KMeans prototype init removed (random init) | 25 | 9 | 0.595 ± 0.110 | 0.127 ± 0.050 | 0.156 ± 0.102 | 0.204 ± 0.140 | 0.976 ± 0.003 | 0.796 ± 0.140 |
| P8_frozen_prototypes | + prototypes frozen (not learnable) | 25 | 9 | 0.530 ± 0.115 | 0.094 ± 0.037 | 0.070 ± 0.071 | 0.088 ± 0.092 | 0.974 ± 0.004 | 0.912 ± 0.092 |

## 2. Marginal attribution (delta vs previous phase, validation AUROC/AUPR)

| step | component removed | ΔAUROC | ΔAUPR | ΔUnkF1 | ΔKnown | verdict |
|---|---|---|---|---|---|---|
| P1 | + dropout removed | +0.018 | +0.076 | +0.016 | +0.002 | removal HELPED |
| P2 | + BatchNorm removed | +0.004 | -0.020 | +0.008 | +0.002 | negligible / removable |
| P3 | + second hidden layer (fc2 128->64) removed | +0.005 | +0.056 | +0.023 | -0.002 | negligible / removable |
| P4 | + first hidden layer (fc1) removed -> linear map | -0.071 | -0.244 | -0.153 | -0.007 | LOAD-BEARING |
| P5 | + L2 normalization removed | -0.202 | -0.146 | -0.112 | -0.038 | LOAD-BEARING |
| P6 | + compactness loss removed (lambda=0) | -0.056 | +0.030 | -0.023 | +0.040 | LOAD-BEARING |
| P7 | + KMeans prototype init removed (random init) | +0.047 | -0.041 | -0.004 | -0.000 | removal HELPED |
| P8 | + prototypes frozen (not learnable) | -0.065 | -0.033 | -0.087 | -0.003 | LOAD-BEARING |

**Attribution ranking (largest AUROC loss first):**

1. **P5_no_l2norm** (+ L2 normalization removed) — ΔAUROC -0.202, ΔAUPR -0.146, ΔUnkF1 -0.112
2. **P4_no_fc1** (+ first hidden layer (fc1) removed -> linear map) — ΔAUROC -0.071, ΔAUPR -0.244, ΔUnkF1 -0.153
3. **P8_frozen_prototypes** (+ prototypes frozen (not learnable)) — ΔAUROC -0.065, ΔAUPR -0.033, ΔUnkF1 -0.087
4. **P6_no_compactness** (+ compactness loss removed (lambda=0)) — ΔAUROC -0.056, ΔAUPR +0.030, ΔUnkF1 -0.023
5. **P2_no_bn** (+ BatchNorm removed) — ΔAUROC +0.004, ΔAUPR -0.020, ΔUnkF1 +0.008
6. **P3_no_fc2** (+ second hidden layer (fc2 128->64) removed) — ΔAUROC +0.005, ΔAUPR +0.056, ΔUnkF1 +0.023
7. **P1_no_dropout** (+ dropout removed) — ΔAUROC +0.018, ΔAUPR +0.076, ΔUnkF1 +0.016
8. **P7_no_kmeans** (+ KMeans prototype init removed (random init)) — ΔAUROC +0.047, ΔAUPR -0.041, ΔUnkF1 -0.004

## 3. Per-protocol breakdown (validation AUROC mean ± sd over seeds)

| phase | fam | s1 | s2 |
|---|---|---|---|
| P0_full | 0.886 ± 0.042 (n=3) | 0.819 ± 0.029 (n=3) | 0.844 ± 0.016 (n=3) |
| P1_no_dropout | 0.894 ± 0.030 (n=3) | 0.899 ± 0.010 (n=3) | 0.811 ± 0.046 (n=3) |
| P2_no_bn | 0.907 ± 0.032 (n=3) | 0.886 ± 0.033 (n=3) | 0.824 ± 0.032 (n=3) |
| P3_no_fc2 | 0.922 ± 0.012 (n=3) | 0.885 ± 0.017 (n=3) | 0.824 ± 0.047 (n=3) |
| P4_no_fc1 | 0.848 ± 0.022 (n=3) | 0.791 ± 0.016 (n=3) | 0.779 ± 0.056 (n=3) |
| P5_no_l2norm | 0.477 ± 0.038 (n=3) | 0.768 ± 0.063 (n=3) | 0.565 ± 0.013 (n=3) |
| P6_no_compactness | 0.520 ± 0.010 (n=3) | 0.719 ± 0.040 (n=3) | 0.404 ± 0.030 (n=3) |
| P7_no_kmeans | 0.600 ± 0.032 (n=3) | 0.684 ± 0.098 (n=3) | 0.500 ± 0.110 (n=3) |
| P8_frozen_prototypes | 0.549 ± 0.107 (n=3) | 0.632 ± 0.051 (n=3) | 0.409 ± 0.016 (n=3) |

## 4. Epoch curve — full model P0 (10 vs 25 vs 50 epochs)

| epochs | n | AUROC | AUPR | Unk F1 | Unk detect | Known acc |
|---|---|---|---|---|---|---|
| 10 | 9 | 0.811 | 0.401 | 0.367 | 0.510 | 0.979 |
| 25 | 9 | 0.850 | 0.416 | 0.403 | 0.570 | 0.982 |
| 50 | 9 | 0.837 | 0.417 | 0.395 | 0.552 | 0.984 |

AUROC 10→25 epochs: +0.039; 25→50 epochs: -0.013. Best epoch count by validation AUROC: **25 epochs**.

## 5. Test-split confirmation (frozen threshold, scored once)

| phase | AUROC (mean±sd) | AUPR | Unk F1 |
|---|---|---|---|
| P0_full | 0.851 ± 0.038 | 0.421 | 0.404 |
| P1_no_dropout | 0.868 ± 0.049 | 0.495 | 0.420 |
| P2_no_bn | 0.872 ± 0.046 | 0.473 | 0.427 |
| P3_no_fc2 | 0.877 ± 0.048 | 0.528 | 0.449 |
| P4_no_fc1 | 0.807 ± 0.043 | 0.283 | 0.298 |
| P5_no_l2norm | 0.606 ± 0.130 | 0.137 | 0.184 |
| P6_no_compactness | 0.550 ± 0.138 | 0.165 | 0.161 |
| P7_no_kmeans | 0.595 ± 0.108 | 0.126 | 0.156 |
| P8_frozen_prototypes | 0.532 ± 0.113 | 0.096 | 0.071 |

## 6. K sweep context (separate multiseed runs, same protocols/seeds)

K=1/K=3 from local `experiments/results/multiseed`, K=5 from Colab `colab/results/multiseed_protoids-xiiotid`. Paired (same protocol+seed) vs k3_e32:

| config | n | AUROC mean±sd | AUPR | UnkF1 | paired ΔAUROC vs k3_e32 | paired ΔAUPR |
|---|---|---|---|---|---|---|
| k1_e32 | 18 | 0.809 ± 0.066 | 0.350 | 0.326 | -0.018 (n=18) | -0.075 (n=18) |
| k1_e64 | 18 | 0.828 ± 0.054 | 0.368 | 0.348 | +0.001 (n=18) | -0.056 (n=18) |
| k3_e32 | 18 | 0.828 ± 0.049 | 0.425 | 0.401 | — (incumbent) | — |
| k3_e64 | 18 | 0.835 ± 0.064 | 0.441 | 0.398 | +0.008 (n=18) | +0.016 (n=18) |
| k5_e32 | 18 | 0.841 ± 0.049 | 0.453 | 0.394 | +0.013 (n=18) | +0.028 (n=18) |
| k5_e64 | 18 | 0.839 ± 0.061 | 0.481 | 0.404 | +0.011 (n=18) | +0.056 (n=18) |

## 7. Interpretation

- Read the delta table (§2) as the answer to "which part carries the result": a large negative delta at a step means that component was load-bearing; a near-zero delta means it can be removed for free; a positive delta means it hurt.
- Known accuracy is near-constant (~0.98) across almost all phases in every protocol — the architecture choices move **open-set separation (AUROC/AUPR)**, not closed-set accuracy. Any component whose removal costs AUROC but not known accuracy is specifically serving unknown detection.
- Seed noise is large (AUROC sd ≈ 0.05–0.07 within a config). Deltas smaller than ~0.03 AUROC should be treated as indistinguishable.

Artifacts: `experiments/results/ablation_phase_report/` (this report, `phase_table.json`, `cells_merged.json`), raw cells in `experiments/results/ablation_phase_{a,b,c,d}/cells.json`, multiseed cells in `experiments/results/multiseed/cells.json` and `colab/results/multiseed_protoids-xiiotid/cells.json`.


---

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
