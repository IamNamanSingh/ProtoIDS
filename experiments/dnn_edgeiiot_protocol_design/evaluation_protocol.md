# Task 6B Phase 7 — Evaluation Plan (DNN-EdgeIIoT ProtoIDS)

**Status:** Design only — read-only. No evaluation run.
**Source of truth:** `src/protoids/test_open_set_metrics.py` (corrected FAR/KRR definitions); CICIoT2023 Task 5M/5N metric conventions.

## 1. Positive class and confusion-matrix convention

For open-set intrusion detection the **positive class is UNKNOWN**. A sample is "positive" iff its true label is the withheld/unknown class; a sample is "negative" iff it belongs to a known class.

Following the corrected definitions verified in `test_open_set_metrics.py` (and reproduced against all archived CICIoT2023 open-set JSONs):

| Symbol | Meaning | Population |
|---|---|---|
| TN | True Negative | Known sample accepted as known (min distance < τ) |
| FP | False Positive | Known sample rejected as UNKNOWN (min distance ≥ τ) |
| FN | False Negative | Unknown sample accepted as known (min distance < τ) |
| TP | True Positive | Unknown sample rejected as UNKNOWN (min distance ≥ τ) |

**Always denominated over the actual population:**
- KRR denominator = all actual known samples (FP + TN).
- FAR denominator = all actual unknown samples (FN + TP).
- Unknown precision/recall denominators follow standard definitions over predicted vs actual UNKNOWN.

## 2. Metric definitions (to be reported)

| Metric | Formula | Notes |
|---|---|---|
| Overall accuracy | (TN + TP) / (TN + FP + FN + TP) | All samples |
| Known-class accuracy | TN / (TN + FP) | Known samples only — the closed-set analog |
| Macro precision | mean over classes of TP_c / (TP_c + FP_c) | Per-class, unweighted |
| Macro recall | mean over classes of TP_c / (TP_c + FN_c) | Per-class, unweighted |
| Macro F1 | mean over classes of F1_c | Per-class, unweighted |
| Weighted F1 | mean over classes weighted by support | Accounts for class imbalance |
| Known Rejection Rate (KRR) | FP / (FP + TN) | Known samples rejected as unknown — lower is better |
| False Acceptance Rate (FAR) | FN / (FN + TP) | Unknown samples accepted as known — lower is better |
| Unknown precision | TP / (TP + FP) | Of samples predicted unknown, fraction truly unknown |
| Unknown recall | TP / (TP + FN) | Of truly unknown samples, fraction correctly rejected |
| Unknown F1 | 2·P·R / (P + R) | Harmonic mean of unknown precision/recall |
| Confusion matrix | 4×4 known/unknown × accepted/rejected | Plus per-class known confusion (N_known × N_known) |
| Per-class metrics | KRR_c, acceptance rate per known class | Surface per-family weakness (e.g. BenignTraffic analog) |
| AUROC | Area under ROC (score = min distance, vary τ) | Threshold-independent ranking quality |
| AUPRC | Area under precision-recall curve | Informative under severe class imbalance |

## 3. Why accuracy alone is insufficient

- Normal is 72.8% of rows; a classifier that accepts everything as "known" achieves ~72.8% accuracy while FAR = 100% (every unknown accepted). Accuracy hides total open-set failure.
- KRR and FAR measure the two distinct failure modes of an open-set IDS: false alarms on benign traffic (KRR) and missed attacks (FAR). A model can trade one for the other via τ; accuracy cannot express that tradeoff.
- Per-class KRR exposes whether specific families (or benign traffic) drive rejections, as seen in the CICIoT2023 Task 5E analysis (BenignTraffic dominated KRR).

## 4. Primary acceptance criteria (pre-registered, example)

| Criterion | Threshold | Rationale |
|---|---|---|
| Validation gate: val KRR | < 0.100000 | Mirrors CICIoT2023 acceptance bar |
| Validation gate: val FAR | ≤ frozen validation FAR | FAR must not increase relative to the frozen baseline for the chosen protocol |
| Guardrail: per-class KRR increase | ≤ 0.05 for classes with val n ≥ 100 | No known class degraded substantially |
| Guardrail: unknown FAs bitwise stable | Optionally require pre-existing unknown FAs unchanged (CICIoT2023 convention) | Prevents silent regression on already-measured unknowns |

These values are **illustrative** and must be re-registered for the DNN-EdgeIIoT experiment (they carried meaning on CICIoT2023 where the dataset distribution differed).

## 5. Comparison with CICIoT2023 — validity rules

Cross-dataset comparison is **descriptive only**. The following must hold:

1. **Never claim "better than CICIoT2023" or "worse than CICIoT2023"** based on raw KRR/FAR differences: DNN-EdgeIIoT has different features (≤12 vs 41), different classes (15 vs 31 known), different imbalance (Normal 72.8% vs CICIoT2023's distribution), and a different threshold (recalibrated, not shared).
2. **Report both numbers side by side with the protocol differences explicit** (feature count, class count, τ derivation, known/unknown composition).
3. **Compare methodology, not magnitudes:** e.g. "ProtoIDS prototype-distance with calibration on DNN-EdgeIIoT" vs "ProtoIDS prototype-distance with calibration on CICIoT2023" — a process comparison, not a horse race.
4. **AUROC/AUPRC may be compared more fairly** than KRR/FAR because they are threshold-independent, but even these are not directly comparable across datasets with different class priors and feature spaces.

## 6. Evaluation procedure (future implementation)

1. Train on known-train only (scaler + encoder fitted on known-train).
2. Calibrate τ on known-validation min distances (90th percentile).
3. Run inference on validation: compute KRR/FAR/confusion on known + unknown validation samples → check acceptance gate.
4. Run inference on test **once** (locked): compute the full metric suite; report confusion matrix, per-class metrics, AUROC/AUPRC.
5. Report per-class KRR and acceptance counts to surface family-specific behavior.
6. Archive all metrics, counts, and τ in JSON with full count keys (tn/fp/fn/tp) so values are exactly reproducible (as in the archived CICIoT2023 open-set JSONs verified by `test_open_set_metrics.py`).

## 7. Records to archive

- τ value + derivation percentile + calibration population
- Confusion counts (tn, fp, fn, tp) for validation and test
- Full metric suite (validation + test)
- Per-class metrics CSV
- AUROC/AUPRC with operating points
- Feature set used + input dimension
- Model config (N_known, prototypes/class, embedding dim, λ, lr)
- Seed and split specification

No evaluation occurs in this task — this is a specification for a future, user-approved implementation phase.
