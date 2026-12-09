# Task 6E Phase 7 — Open-Set Evaluation Design (ProtoIDS, DNN-EdgeIIoT)

**Status:** design only. No metrics computed. No test-set access.
**Goal:** a complete evaluation procedure specification for a future, separately authorized evaluation task.

## Positive class convention (UNKNOWN = positive)

| Symbol | Meaning (test) |
|---|---|
| TN | known predicted known (min distance < τ) |
| FP | known predicted UNKNOWN (min distance ≥ τ) |
| FN | unknown predicted known (min distance < τ) |
| TP | unknown predicted UNKNOWN (min distance ≥ τ) |

## Metric definitions

- **KRR** = FP / (FP + TN) — Known Rejection Rate: fraction of known samples wrongly rejected as unknown. Over ALL known classes (aggregate); also report per-class KRR.
- **FAR** = FN / (FN + TP) — False Acceptance Rate: fraction of unknown samples wrongly accepted as known.
- **Known accuracy** = TN / (TN + FP)
- **Unknown accuracy** = TP / (FN + TP)
- **Unknown precision** = TP / (TP + FP) [treating unknown as positive]
- **Unknown recall** = TP / (TP + FN) [= unknown accuracy]
- **Unknown F1** = harmonic mean of unknown precision and recall
- **Macro F1** / **Weighted F1** over all 13 model classes (12 known + unknown) for completeness
- **Confusion matrix** (13 × 13): rows=true class, cols=predicted class (predicted = argmin class distance if < τ else "unknown")
- **Per-class known-class rejection rate** = per-class FP / per-class known count
- **Per-class acceptance counts** = number accepted per class
- **AUROC / AUPRC** only if score-based evaluation is explicitly defined and permitted (uses global min distance as the unknown score); otherwise report descriptive only.

**KRR and FAR are the two distinct open-set failure modes and are reported side by side. Accuracy is NOT the primary acceptance criterion** (Normal is ~72.8%; accepting everything yields ~72.8% accuracy with FAR=100%).

## Threshold calibration

- τ = 90th percentile of **known-validation min distances only** (global min distance per known-val sample).
- Unknown-validation distances are NOT used to choose τ (avoids optimistic bias on validation FAR).
- CICIoT2023 τ (0.01360210180282595) is NOT reused; recalibrate on DNN-EdgeIIoT known-validation.
- Once calibrated, τ is frozen: no sweeping on unknown-val, no sweep on test.

## Decision rule

- Compute per-sample global min distance d_min = min_c D_c and nearest class c* = argmin_c D_c.
- Predicted: known class c* if d_min < τ (strict), else UNKNOWN.

## Evaluation populations (six disjoint)

1. Known training — not evaluated (used for fit only).
2. Known validation — model selection / known-class monitoring (before τ calibration).
3. Unknown validation — sanity/reporting only (not used to choose τ).
4. Known test — final KRR/known-accuracy measurement (locked, single pass).
5. Unknown test — final FAR measurement (locked, single pass).
6. Excluded (MITM, Fingerprinting) + held-out unknown (Uploading ~26,344) — not part of the experiment.

## Procedure (future implementation)

1. Train known-train only → best checkpoint by known-val loss.
2. Calibrate τ on known-validation min distances (90th percentile).
3. Validation inference (gate check): report val KRR (known-val), val FAR (unknown-val, sanity), confirm no leakage.
4. Single locked **test** inference: known-test + unknown-test; compute KRR, FAR, full metric suite, confusion matrix, per-class metrics, AUROC/AUPRC if permitted.
5. Archive: τ + percentile + calibration population; tn/fp/fn/tp (val + test); full metric suite; per-class metrics CSV; AUROC/AUPRC with operating points; feature set + input_dim; model config; seed + split spec; checkpoint hash.
6. **Test set consumed once and closed.** No re-evaluation, no threshold retuning on test results.

## Distinctions to preserve

- **Threshold calibration** (choose τ on known-val distances) ≠ **validation model selection** (choose best checkpoint by known-val loss) ≠ **final test evaluation** (single locked pass, report only).
- Unknown-val is for sanity/reporting, never for calibration. Unknown-test is for the single final FAR, never touched before.

## Acceptance criteria (illustrative — MUST be re-registered for DNN-EdgeIIoT)

Per Task 6C these carried meaning on CICIoT2023 and are NOT yet validated here:
- val KRR < 0.100000
- val FAR ≤ frozen validation FAR (to be established by baseline)
- per-class KRR increase ≤ 0.05 for classes with val n ≥ 100

These are starting points; the baseline training run must establish the actual DNN-EdgeIIoT operating point before any acceptance bar is set.
