# Task 6C Phase 6 — Evaluation Specification (DNN-EdgeIIoT ProtoIDS)

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C — Frozen open-set experimental protocol for DNN-EdgeIIoT (DESIGN AND VERIFICATION ONLY)
**Phase:** 6 of 8 — Evaluation specification
**Status:** FROZEN — design-only specification. No evaluation run, no metrics computed.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` (SHA-256 `1d3ef6c7…46cb5`)
**Source of truth:** `src/protoids/test_open_set_metrics.py` (corrected FAR/KRR definitions); CICIoT2023 Task 5M/5N metric conventions

---

## 1. Positive class and confusion-matrix convention (FROZEN)

For open-set intrusion detection the **positive class is UNKNOWN** (the withheld class).
A sample is "positive" iff its true label is the withheld/unknown class; "negative" iff it belongs to a known class.

| Symbol | Meaning | Population |
|---|---|---|
| TN | True Negative | Known sample accepted as known (min distance < τ) |
| FP | False Positive | Known sample rejected as UNKNOWN (min distance ≥ τ) |
| FN | False Negative | Unknown sample accepted as known (min distance < τ) |
| TP | True Positive | Unknown sample rejected as UNKNOWN (min distance ≥ τ) |

**Always denominated over the actual population:**
- **KRR** denominator = all actual known samples (FP + TN).
- **FAR** denominator = all actual unknown samples (FN + TP).
- Unknown precision/recall denominators follow standard definitions over predicted vs actual UNKNOWN.

Decision rule (strict inequality): accepted as known iff `global_min_distance < τ`, where `global_min_distance` is the minimum cosine distance to any of the (known-only) prototypes.

---

## 2. Metric definitions (FROZEN)

| Symbol | Formula | Notes |
|---|---|---|
| Overall accuracy | (TN + TP) / (TN + FP + FN + TP) | All samples |
| Known-class accuracy | TN / (TN + FP) | Known samples only — the closed-set analog |
| Macro precision | mean over classes of TP_c / (TP_c + FP_c) | Per-class, unweighted |
| Macro recall | mean over classes of TP_c / (TP_c + FN_c) | Per-class, unweighted |
| Macro F1 | mean over classes of F1_c | Per-class, unweighted |
| Weighted F1 | mean over classes weighted by support | Accounts for class imbalance |
| **KRR** | FP / (FP + TN) | Known samples rejected as unknown — lower is better |
| **FAR** | FN / (FN + TP) | Unknown samples accepted as known — lower is better |
| Unknown precision | TP / (TP + FP) | Of samples predicted unknown, fraction truly unknown |
| Unknown recall | TP / (TP + FN) | Of truly unknown samples, fraction correctly rejected |
| Unknown F1 | 2·P·R / (P + R) | Harmonic mean of unknown precision/recall |
| Confusion matrix | 2×2 known/unknown × accepted/rejected | Plus per-class known confusion (N_known × N_known) |
| Per-class metrics | KRR_c, acceptance rate per known class | Surfaces per-family weakness |
| AUROC | Area under ROC (score = min distance, vary τ) | Threshold-independent ranking quality |
| AUPRC | Area under precision-recall curve | Informative under severe class imbalance |

These are the corrected definitions verified against every archived CICIoT2023 open-set JSON in `test_open_set_metrics.py`.

---

## 3. Why accuracy alone is insufficient (FROZEN argument, pre-registered)

Normal is 72.8% of rows; a classifier that accepts everything as "known" achieves ~72.8% accuracy while FAR = 100% (every unknown accepted). Accuracy hides total open-set failure.

KRR and FAR measure the two distinct failure modes of an open-set IDS:
- **KRR** = false alarms on benign/known traffic (known rejected) — operational noise cost.
- **FAR** = missed attacks (unknown accepted as known) — security risk.

A model can trade one for the other via τ; accuracy cannot express that tradeoff. Per-class KRR exposes whether specific families (or Normal-like traffic) drive rejections, as observed in CICIoT2023 Task 5E (BenignTraffic dominated KRR).

Therefore **accuracy is reported but never used as the primary acceptance criterion**; KRR and FAR are the primary open-set metrics.

---

## 4. Primary acceptance criteria (pre-registered, example — MUST be re-registered for DNN-EdgeIIoT)

| Criterion | Threshold (illustrative) | Rationale |
|---|---|---|
| Validation gate: val KRR | < 0.100000 | Mirrors CICIoT2023 acceptance bar |
| Validation gate: val FAR | ≤ frozen validation FAR | FAR must not increase relative to frozen baseline |
| Guardrail: per-class KRR increase | ≤ 0.05 for classes with val n ≥ 100 | No known class degraded substantially |
| Guardrail: threshold fixed post-calibration | τ frozen after known-val calibration | No test-set or post-hoc τ tuning |

These values are **illustrative** and carried meaning on CICIoT2023 where the distribution differed. They **must be re-registered** for the DNN-EdgeIIoT experiment before implementation; they are not acceptance criteria of this protocol until re-registered.

---

## 5. Cross-dataset comparison rules (FROZEN)

Cross-dataset comparison (DNN-EdgeIIoT vs CICIoT2023) is **descriptive only**. The following must hold:

1. **Never claim "better than CICIoT2023" or "worse than CICIoT2023"** based on raw KRR/FAR: DNN-EdgeIIoT has different features (3 vs 41), different classes (13 known vs 31 known), different imbalance (Normal 72.8%), and a different threshold (recalibrated, not shared).
2. **Report both numbers side by side with protocol differences explicit** (feature count, class count, τ derivation, known/unknown composition).
3. **Compare methodology, not magnitudes:** e.g. "ProtoIDS prototype-distance with calibration on DNN-EdgeIIoT" vs "ProtoIDS prototype-distance with calibration on CICIoT2023" — a process comparison, not a horse race.
4. **AUROC/AUPRC may be compared more fairly** than KRR/FAR because they are threshold-independent, but even these are not directly comparable across datasets with different class priors and feature spaces.

---

## 6. Evaluation procedure (future implementation — not executed here)

1. Train on known-train only (scaler + encoder fitted on known-train).
2. Calibrate τ on known-validation min distances (90th percentile); unknown-validation distances never used.
3. Run inference on validation: compute KRR/FAR/confusion on known + unknown validation samples → check acceptance gate.
4. Run inference on test **once** (locked): compute the full metric suite; report confusion matrix, per-class metrics, AUROC/AUPRC.
5. Report per-class KRR and acceptance counts to surface family-specific behavior.
6. Archive all metrics, counts, and τ in JSON with full count keys (tn/fp/fn/tp) so values are exactly reproducible.

---

## 7. Records to archive (FROZEN list)

- τ value + derivation percentile + calibration population
- Confusion counts tn/fp/fn/tp (validation + test)
- Full metric suite (validation + test)
- Per-class metrics CSV
- AUROC/AUPRC with operating points
- Feature set used + input dimension
- Model config (N_known, prototypes/class, embedding dim, λ_scale, λ_compact, lr)
- Seed and split specification
- Threshold calibration population and percentile

---

## 8. Verification checklist (design-only)

| Check | Status |
|---|---|
| Positive class = UNKNOWN (withheld class) | FROZEN |
| KRR = FP/(FP+TN) over all known; FAR = FN/(FN+TP) over all unknown | FROZEN |
| Decision rule strict (`min_dist < τ` accepted) | FROZEN |
| Accuracy never primary acceptance criterion | FROZEN |
| Acceptance criteria marked illustrative / to be re-registered | FROZEN |
| Cross-dataset comparison = descriptive only | FROZEN |
| Full records-to-archive list specified | FROZEN |
| No evaluation run, no metrics computed in this phase | FROZEN |

**Stopping rule:** Design-only. No evaluation is performed and no metric is computed. Proceed to Phase 7 (manifest + main report).
