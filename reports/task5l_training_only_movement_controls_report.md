# Task 5L Report — Training-Only Prototype-Selective Movement Controls

**Task:** 5L — Implement training-only prototype-selective movement controls
**Status:** COMPLETE — implementation-only; no validation inference, no test-set access, no training
**Date:** 2026-12-06T13:44:51.802414
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`
**Experiment directory:** `experiments/reproducibility_2026_12_05/task5l_training_only_movement_controls/`
**Report:** `reports/task5l_training_only_movement_controls_report.md`

---

## 1. Executive summary

This task implements the combined conservative prototype movement strategy recommended by Task 5K. Starting from the frozen epoch-79 baseline prototypes (93 rows × 32 dims), we applied four training-only controls: (1) cross-class competition-based freezing, (2) class-specific movement budgets, (3) per-prototype angular movement constraints, and (4) training-only movement screening safeguards. No validation data was loaded, no test data was accessed, no optimizer or gradient updates were performed, and no validation inference was run.

- **Baseline checkpoint:** `task5d3_fresh_31class_seed42/model/best_model.pth` (epoch 79, SHA-256 verified)
- **Prototypes frozen:** 33 / 93
- **Prototypes moved:** 20 / 93
- **Movements rejected by safeguards:** 22
- **Prototypes unchanged (non-frozen, no move):** 18
- **Candidate shape:** (93, 32)
- **All verification checks passed:** 7 / 7

**Stopping rule:** After generating the candidate and report, no validation inference, test-set access, threshold change, or further tuning is performed. Explicit user approval is required before validation evaluation.

## 2. Baseline integrity verification

- Checkpoint SHA-256: 29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd (matches recorded value)
- Checkpoint epoch: 79
- Checkpoint val_loss: 0.02876770
- Prototype tensor shape: (93, 32) — verified
- Encoder architecture: 41→128→64→32, dropout 0.2 — verified
- All encoder parameters frozen (requires_grad=False)

## 3. Data provenance and leakage controls

| Data type | Used? | Purpose |
|---|---|---|
| Training features | Yes | Embedding generation, prototype assignment, movement screening |
| Training-known labels | Yes | Per-class grouping, own-class metrics, class budgets |
| Training embeddings | Yes | Computed from frozen encoder; used for all control construction |
| Validation features | No | Not loaded |
| Validation labels | No | Not loaded |
| Validation unknown labels | No | Not loaded |
| Test features | No | Not loaded |
| Test labels | No | Not loaded |
| Task 5H/5I/5J flip data | No | Not used for control construction; historical reference only |

All hyperparameters were fixed a priori before candidate generation. No validation or test results were used to tune caps, budgets, or screening thresholds.

## 4. Training embedding generation

- Training samples: 5,449,718
- Embedding dimension: 32
- Encoder: frozen epoch-79, eval mode, no_grad
- Output: `training_embeddings.dat` (memmap, float32)

## 5. Prototype risk analysis

Per-prototype statistics saved to `prototype_training_competition.json`. Summary:

| Metric | Value |
|---|---|
| Total own-class assignments | 5,449,718 |
| Total cross-class captures | 49,262 |
| Prototypes with zero own assignments | 18 |
| Prototypes with cross-class captures | 69 |

## 6. Freeze policy

A prototype is frozen if all of the following hold (training-only evidence):
- Own-class assignments ≥ 10
- Cross-class captures ≥ 5
- Cross-capture ratio (cross_captures / own_assignments) > 0.1

Prototypes frozen: 33 / 93

| Prototype | Class | Slot | Own assignments | Cross captures | Cross ratio | Frozen | Reason |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 1 | 0 | 1 | 207 | 0 | 0.0000 | No | below freeze threshold |
| 2 | 0 | 2 | 185 | 0 | 0.0000 | No | below freeze threshold |
| 3 | 1 | 0 | 60531 | 8184 | 0.1352 | Yes | cross_ratio=0.1352 > 0.1 |
| 4 | 1 | 1 | 64550 | 12058 | 0.1868 | Yes | cross_ratio=0.1868 > 0.1 |
| 5 | 1 | 2 | 4457 | 4034 | 0.9051 | Yes | cross_ratio=0.9051 > 0.1 |
| 6 | 2 | 0 | 318 | 3 | 0.0094 | No | below freeze threshold |
| 7 | 2 | 1 | 347 | 4 | 0.0115 | No | below freeze threshold |
| 8 | 2 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 9 | 3 | 0 | 501 | 19 | 0.0379 | No | below freeze threshold |
| 10 | 3 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 11 | 3 | 2 | 119 | 6 | 0.0504 | No | below freeze threshold |
| 12 | 4 | 0 | 33088 | 41 | 0.0012 | No | below freeze threshold |
| 13 | 4 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 14 | 4 | 2 | 493 | 108 | 0.2191 | Yes | cross_ratio=0.2191 > 0.1 |
| 15 | 5 | 0 | 92 | 7 | 0.0761 | No | below freeze threshold |
| 16 | 5 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 17 | 5 | 2 | 3279 | 104 | 0.0317 | No | below freeze threshold |
| 18 | 6 | 0 | 984 | 672 | 0.6829 | Yes | cross_ratio=0.6829 > 0.1 |
| 19 | 6 | 1 | 847104 | 2 | 0.0000 | No | below freeze threshold |
| 20 | 6 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 21 | 7 | 0 | 328 | 29 | 0.0884 | No | below freeze threshold |
| 22 | 7 | 1 | 51710 | 8 | 0.0002 | No | below freeze threshold |
| 23 | 7 | 2 | 1008 | 957 | 0.9494 | Yes | cross_ratio=0.9494 > 0.1 |
| 24 | 8 | 0 | 480939 | 46 | 0.0001 | No | below freeze threshold |
| 25 | 8 | 1 | 315 | 100 | 0.3175 | Yes | cross_ratio=0.3175 > 0.1 |
| 26 | 8 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 27 | 9 | 0 | 483 | 52 | 0.1077 | Yes | cross_ratio=0.1077 > 0.1 |
| 28 | 9 | 1 | 474958 | 3 | 0.0000 | No | below freeze threshold |
| 29 | 9 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 30 | 10 | 0 | 16363 | 39 | 0.0024 | No | below freeze threshold |
| 31 | 10 | 1 | 461175 | 101 | 0.0002 | No | below freeze threshold |
| 32 | 10 | 2 | 1115 | 812 | 0.7283 | Yes | cross_ratio=0.7283 > 0.1 |
| 33 | 11 | 0 | 188 | 23 | 0.1223 | Yes | cross_ratio=0.1223 > 0.1 |
| 34 | 11 | 1 | 1636 | 131 | 0.0801 | No | below freeze threshold |
| 35 | 11 | 2 | 933 | 461 | 0.4941 | Yes | cross_ratio=0.4941 > 0.1 |
| 36 | 12 | 0 | 421102 | 155 | 0.0004 | No | below freeze threshold |
| 37 | 12 | 1 | 219 | 65 | 0.2968 | Yes | cross_ratio=0.2968 > 0.1 |
| 38 | 12 | 2 | 762 | 230 | 0.3018 | Yes | cross_ratio=0.3018 > 0.1 |
| 39 | 13 | 0 | 527055 | 22 | 0.0000 | No | below freeze threshold |
| 40 | 13 | 1 | 759 | 372 | 0.4901 | Yes | cross_ratio=0.4901 > 0.1 |
| 41 | 13 | 2 | 685 | 262 | 0.3825 | Yes | cross_ratio=0.3825 > 0.1 |
| 42 | 14 | 0 | 1201 | 793 | 0.6603 | Yes | cross_ratio=0.6603 > 0.1 |
| 43 | 14 | 1 | 636357 | 375 | 0.0006 | No | below freeze threshold |
| 44 | 14 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 45 | 15 | 0 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 46 | 15 | 1 | 33619 | 51 | 0.0015 | No | below freeze threshold |
| 47 | 15 | 2 | 550 | 159 | 0.2891 | Yes | cross_ratio=0.2891 > 0.1 |
| 48 | 16 | 0 | 2715 | 83 | 0.0306 | No | below freeze threshold |
| 49 | 16 | 1 | 10614 | 2017 | 0.1900 | Yes | cross_ratio=0.1900 > 0.1 |
| 50 | 16 | 2 | 7885 | 1896 | 0.2405 | Yes | cross_ratio=0.2405 > 0.1 |
| 51 | 17 | 0 | 201 | 37 | 0.1841 | Yes | cross_ratio=0.1841 > 0.1 |
| 52 | 17 | 1 | 3018 | 137 | 0.0454 | No | below freeze threshold |
| 53 | 17 | 2 | 5268 | 137 | 0.0260 | No | below freeze threshold |
| 54 | 18 | 0 | 235751 | 99 | 0.0004 | No | below freeze threshold |
| 55 | 18 | 1 | 1481 | 515 | 0.3477 | Yes | cross_ratio=0.3477 > 0.1 |
| 56 | 18 | 2 | 341 | 36 | 0.1056 | Yes | cross_ratio=0.1056 > 0.1 |
| 57 | 19 | 0 | 311947 | 21 | 0.0001 | No | below freeze threshold |
| 58 | 19 | 1 | 1040 | 5 | 0.0048 | No | below freeze threshold |
| 59 | 19 | 2 | 1187 | 94 | 0.0792 | No | below freeze threshold |
| 60 | 20 | 0 | 1151 | 527 | 0.4579 | Yes | cross_ratio=0.4579 > 0.1 |
| 61 | 20 | 1 | 302338 | 256 | 0.0008 | No | below freeze threshold |
| 62 | 20 | 2 | 86933 | 15 | 0.0002 | No | below freeze threshold |
| 63 | 21 | 0 | 115528 | 2089 | 0.0181 | No | below freeze threshold |
| 64 | 21 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 65 | 21 | 2 | 605 | 180 | 0.2975 | Yes | cross_ratio=0.2975 > 0.1 |
| 66 | 22 | 0 | 756 | 376 | 0.4974 | Yes | cross_ratio=0.4974 > 0.1 |
| 67 | 22 | 1 | 87787 | 938 | 0.0107 | No | below freeze threshold |
| 68 | 22 | 2 | 278 | 38 | 0.1367 | Yes | cross_ratio=0.1367 > 0.1 |
| 69 | 23 | 0 | 103368 | 20 | 0.0002 | No | below freeze threshold |
| 70 | 23 | 1 | 567 | 317 | 0.5591 | Yes | cross_ratio=0.5591 > 0.1 |
| 71 | 23 | 2 | 879 | 5 | 0.0057 | No | below freeze threshold |
| 72 | 24 | 0 | 7896 | 2308 | 0.2923 | Yes | cross_ratio=0.2923 > 0.1 |
| 73 | 24 | 1 | 4051 | 511 | 0.1261 | Yes | cross_ratio=0.1261 > 0.1 |
| 74 | 24 | 2 | 3790 | 1983 | 0.5232 | Yes | cross_ratio=0.5232 > 0.1 |
| 75 | 25 | 0 | 5386 | 376 | 0.0698 | No | below freeze threshold |
| 76 | 25 | 1 | 5820 | 472 | 0.0811 | No | below freeze threshold |
| 77 | 25 | 2 | 381 | 196 | 0.5144 | Yes | cross_ratio=0.5144 > 0.1 |
| 78 | 26 | 0 | 144 | 1 | 0.0069 | No | below freeze threshold |
| 79 | 26 | 1 | 105 | 0 | 0.0000 | No | below freeze threshold |
| 80 | 26 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 81 | 27 | 0 | 4825 | 1669 | 0.3459 | Yes | cross_ratio=0.3459 > 0.1 |
| 82 | 27 | 1 | 4823 | 1419 | 0.2942 | Yes | cross_ratio=0.2942 > 0.1 |
| 83 | 27 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 84 | 28 | 0 | 283 | 0 | 0.0000 | No | below freeze threshold |
| 85 | 28 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 86 | 28 | 2 | 307 | 1 | 0.0033 | No | below freeze threshold |
| 87 | 29 | 0 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 88 | 29 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 89 | 29 | 2 | 140 | 0 | 0.0000 | No | below freeze threshold |
| 90 | 30 | 0 | 414 | 0 | 0.0000 | No | below freeze threshold |
| 91 | 30 | 1 | 0 | 0 | 0.0000 | No | below freeze threshold |
| 92 | 30 | 2 | 0 | 0 | 0.0000 | No | below freeze threshold |

Underutilized prototypes (low own-assignment count) are NOT automatically frozen, as low utilization may reflect legitimate multimodality or insufficient training coverage. Freezing requires positive evidence of cross-class risk.

## 7. Class movement budget derivation

Budget formula (training-only inputs):
```
normalized_size = (n_train_c / max_n_train) ^ SIZE_EXPONENT
normalized_dispersion = (dispersion_c / max_dispersion) ^ DISPERSION_EXPONENT
budget_c = clip(BASE_CLASS_BUDGET_RAD * normalized_dispersion * normalized_size,
                MIN_CLASS_BUDGET_RAD, MAX_CLASS_BUDGET_RAD)
```

Hyperparameters (fixed a priori):
- BASE_CLASS_BUDGET_RAD = 0.3 rad
- MIN_CLASS_BUDGET_RAD = 0.1 rad
- MAX_CLASS_BUDGET_RAD = 0.6 rad
- SIZE_EXPONENT = 0.5
- DISPERSION_EXPONENT = 1.0

| Class | n_train | Dispersion | Budget (rad) | Budget (deg) |
|---|---|---|---|---|
| 0 | 392 | 0.0548 | 0.1000 | 5.73° |
| 1 | 129,538 | 0.0387 | 0.1000 | 5.73° |
| 2 | 665 | 0.0445 | 0.1000 | 5.73° |
| 3 | 620 | 0.0385 | 0.1000 | 5.73° |
| 4 | 33,581 | 0.0477 | 0.1000 | 5.73° |
| 5 | 3,371 | 0.0822 | 0.1000 | 5.73° |
| 6 | 848,088 | 0.0363 | 0.1143 | 6.55° |
| 7 | 53,046 | 0.0562 | 0.1000 | 5.73° |
| 8 | 481,254 | 0.0329 | 0.1000 | 5.73° |
| 9 | 475,441 | 0.0386 | 0.1000 | 5.73° |
| 10 | 478,653 | 0.0331 | 0.1000 | 5.73° |
| 11 | 2,757 | 0.0631 | 0.1000 | 5.73° |
| 12 | 422,083 | 0.0405 | 0.1000 | 5.73° |
| 13 | 528,499 | 0.0521 | 0.1294 | 7.41° |
| 14 | 637,558 | 0.0444 | 0.1211 | 6.94° |
| 15 | 34,169 | 0.0482 | 0.1000 | 5.73° |
| 16 | 21,214 | 0.0478 | 0.1000 | 5.73° |
| 17 | 8,487 | 0.0578 | 0.1000 | 5.73° |
| 18 | 237,573 | 0.0515 | 0.1000 | 5.73° |
| 19 | 314,174 | 0.0462 | 0.1000 | 5.73° |
| 20 | 390,422 | 0.0345 | 0.1000 | 5.73° |
| 21 | 116,133 | 0.0515 | 0.1000 | 5.73° |
| 22 | 88,821 | 0.0650 | 0.1000 | 5.73° |
| 23 | 104,814 | 0.0474 | 0.1000 | 5.73° |
| 24 | 15,737 | 0.0428 | 0.1000 | 5.73° |
| 25 | 11,587 | 0.0583 | 0.1000 | 5.73° |
| 26 | 249 | 0.0954 | 0.1000 | 5.73° |
| 27 | 9,648 | 0.0515 | 0.1000 | 5.73° |
| 28 | 590 | 0.0675 | 0.1000 | 5.73° |
| 29 | 140 | 0.0344 | 0.1000 | 5.73° |
| 30 | 414 | 0.0428 | 0.1000 | 5.73° |

Full table saved to `class_movement_budgets.csv`.

## 8. Angular movement constraints

For each prototype i, the angular displacement is:
```
theta_i = arccos(clamp(p_i · q_i / (||p_i|| ||q_i||), -1, 1))
Theta_max,i = clip(BASE + DISPERSION_SCALE * angular_dispersion_i, MIN, MAX)
```

Hyperparameters (fixed a priori):
- BASE_ANGULAR_CAP_RAD = 0.15 rad (8.6°)
- MIN_ANGULAR_CAP_RAD = 0.05 rad (2.9°)
- MAX_ANGULAR_CAP_RAD = 0.5 rad (28.6°)
- DISPERSION_SCALE = 3.0

Full per-prototype angular caps saved to `prototype_angular_caps.json`.

## 9. Training-only movement screening safeguards

Each proposed movement is screened independently against baseline using training-known samples only:
- **Own-class coverage degradation:** mean own-distance may increase by at most 1.2× baseline
- **Cross-class attraction:** cross-class captures must not increase above baseline (max increase = 0)
- **Nearest-class competition:** at most 0.05 of training samples may change nearest class

Movements accepted: 20
Movements rejected: 22

| Prototype | Class | Slot | Rejection reasons |
|---|---|---|---|
| 7 | 2 | 1 | cross_class_captures_new=5 > base=4 (max_increase=0) |
| 9 | 3 | 0 | cross_class_captures_new=23 > base=19 (max_increase=0) |
| 11 | 3 | 2 | cross_class_captures_new=11 > base=6 (max_increase=0) |
| 12 | 4 | 0 | cross_class_captures_new=45 > base=41 (max_increase=0) |
| 15 | 5 | 0 | cross_class_captures_new=19 > base=7 (max_increase=0) |
| 17 | 5 | 2 | cross_class_captures_new=111 > base=104 (max_increase=0) |
| 21 | 7 | 0 | cross_class_captures_new=44 > base=29 (max_increase=0) |
| 34 | 11 | 1 | cross_class_captures_new=225 > base=131 (max_increase=0) |
| 43 | 14 | 1 | cross_class_captures_new=392 > base=375 (max_increase=0) |
| 46 | 15 | 1 | cross_class_captures_new=54 > base=51 (max_increase=0) |
| 48 | 16 | 0 | cross_class_captures_new=84 > base=83 (max_increase=0) |
| 52 | 17 | 1 | cross_class_captures_new=188 > base=137 (max_increase=0) |
| 53 | 17 | 2 | cross_class_captures_new=157 > base=137 (max_increase=0) |
| 58 | 19 | 1 | cross_class_captures_new=6 > base=5 (max_increase=0) |
| 59 | 19 | 2 | cross_class_captures_new=226 > base=94 (max_increase=0) |
| 67 | 22 | 1 | cross_class_captures_new=1571 > base=938 (max_increase=0) |
| 71 | 23 | 2 | cross_class_captures_new=16 > base=5 (max_increase=0) |
| 75 | 25 | 0 | cross_class_captures_new=651 > base=376 (max_increase=0) |
| 76 | 25 | 1 | cross_class_captures_new=811 > base=472 (max_increase=0) |
| 78 | 26 | 0 | cross_class_captures_new=4 > base=1 (max_increase=0) |
| 86 | 28 | 2 | cross_class_captures_new=5 > base=1 (max_increase=0) |
| 90 | 30 | 0 | cross_class_captures_new=13 > base=0 (max_increase=0) |

**Limitation:** Training-only safeguards cannot guarantee unknown exclusion because unknown traffic is absent from the known training set. These safeguards reduce but cannot eliminate open-set risk.

## 10. Candidate generation

The candidate prototype matrix was generated by:
1. Starting from the frozen epoch-79 baseline prototypes (93 × 32)
2. Using training-known embeddings only (5,449,718 samples)
3. Generating tentative movements toward own-class centroids (normalized mean of assigned embeddings)
4. Applying freeze decisions (frozen prototypes kept bitwise identical)
5. Applying per-prototype angular caps
6. Applying class-specific movement budgets (proportional scaling if class sum exceeds budget)
7. Applying training-only screening safeguards (each movement screened independently vs baseline)
8. Saving the resulting candidate prototype matrix

Unrestricted Candidate A prototypes were NOT used as the starting point. No KMeans reinitialization was performed; the movement is conservative and measured relative to the frozen baseline.

Candidate saved to: `candidate_prototypes.npy` (shape (93, 32))
Movement log saved to: `prototype_movement_summary.csv`

## 11. Training-only comparison

| Check | Result |
|---|---|
| Candidate shape is (93, 32) | PASS |
| All candidate values finite | PASS |
| Frozen rows bitwise identical to baseline | PASS |
| All moved rows respect angular cap | PASS |
| Every class respects movement budget | PASS |
| 93 prototype slots preserved | PASS |
| No NaN or Inf values | PASS |

Frozen prototypes: 33
Moved prototypes: 20
Rejected movements: 22

**Note:** Training-only improvements do not constitute proof of better open-set detection. Validation evaluation is required under a separately authorized future task.

## 12. Limitations

- Training-only safeguards cannot guarantee unknown exclusion (unknowns absent from training set).
- The frozen encoder limits the magnitude of achievable improvement; classes whose embedding clouds sit far from their prototypes may require encoder-side intervention.
- Hyperparameters are fixed a priori and may not be optimal for this dataset.
- Conservative movement may produce small KRR changes; this is expected given the constraint design.

## 13. Validation evaluation plan (for separately authorized future task)

The following must be performed only under explicit user approval:
1. Load the candidate prototype matrix from `candidate_prototypes.npy`
2. Run a single frozen validation inference pass (same protocol as Task 5J)
3. Compute val KRR and val FAR at threshold t = 0.01360210180282595
4. Check acceptance criteria: val KRR < 0.100000 AND val FAR ≤ 0.0139884
5. Check guardrail: per-class KRR increase ≤ 0.05 for classes with val n ≥ 100
6. Compare against baseline (KRR 0.1000004281, FAR 0.0139883617) and Candidate A (KRR 0.0971765925, FAR 0.0943375112)

**STOP:** No validation inference, test-set access, threshold change, or further tuning is performed in this task. Await explicit user approval before validation evaluation.

---

*All artifacts are confined to `experiments/reproducibility_2026_12_05/task5l_training_only_movement_controls/`; no baseline checkpoint, model file, prototype array, or historical report was modified.*