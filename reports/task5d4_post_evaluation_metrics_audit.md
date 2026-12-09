# Task 5D.4 Post-Evaluation Metrics Audit (READ-ONLY)

**Source:** `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/results/open_set_evaluation.json`  
**Model checkpoint:** `best_model.pth` (epoch 79, val_loss 0.028767704820127128)  
**Date audited:** 2026-12-06  
**Restrictions observed:** No test-set reruns, no forward passes, no threshold changes, no model/source modifications, no historical artifact changes. AUROC not invented (not stored). All count-derived metrics independently calculated from the existing confusion matrix and labeled accordingly.

---

## 1. Frozen Threshold and Calibration Method

| Item | Value |
|---|---|
| Threshold | `0.01360210180282595` |
| Calibration method | 90th percentile of known-validation min distances |
| Calibration set | Validation known samples only (1,167,915 samples) |
| Applied to | Test set only (frozen, not re-calibrated) |

The threshold was computed from validation data only, frozen, and then applied once to the test set. It was not tuned against test results.

---

## 2. Confusion Matrix (Positive Class = UNKNOWN)

| | Predicted Known | Predicted Unknown | Total |
|---|---|---|---|
| **Actual Known** | tn = 1,050,414 | fp = 117,365 | 1,167,779 |
| **Actual Unknown** | fn = 137 | tp = 8,935 | 9,072 |
| **Total** | 1,050,551 | 126,300 | 1,176,851 |

**Positive class = UNKNOWN** (per the project's open-set convention):
- tp = unknown correctly rejected as unknown = 8,935
- fn = unknown incorrectly accepted as known = 137
- fp = known incorrectly rejected as unknown = 117,365
- tn = known correctly accepted as known = 1,050,414

This matches the definitions stored in `open_set_evaluation.json`.

---

## 3. Unknown-Class Precision, Recall, F1 (Independently Calculated)

| Metric | Formula | Value |
|---|---|---|
| Precision (unknown) | tp / (tp + fp) | **0.0707442597** |
| Recall (unknown) | tp / (tp + fn) | **0.9848985891** |
| F1 (unknown) | 2·P·R / (P + R) | **0.1320066188** |

*Note: These metrics are not stored in `open_set_evaluation.json`; they were independently calculated from the existing confusion matrix.*

---

## 4. Known-Class Precision, Recall, F1 and Accuracy (Independently Calculated)

| Metric | Formula | Value |
|---|---|---|
| Precision (known) | tn / (tn + fn) | **0.9998695922** |
| Recall (known) | tn / (tn + fp) | **0.8994972508** |
| F1 (known) | 2·P·R / (P + R) | **0.9470313254** |
| Known accuracy | tn / (tn + fp) | **0.8994972508** |

*Note: Precision (known), F1 (known) are not stored; independently calculated. Known accuracy matches the stored `known_accuracy` value exactly.*

---

## 5. Macro F1 and Weighted F1 (Independently Calculated — Both Include Unknown Class)

| Metric | Formula | Value |
|---|---|---|
| Macro F1 | (F1_known + F1_unknown) / 2 | **0.5395189721** |
| Weighted F1 | (known·F1_known + unknown·F1_unknown) / total | **0.9407485384** |

*Note: Neither metric is stored in `open_set_evaluation.json`; both were independently calculated. Both include the unknown class.*

---

## 6. AUROC

**Not available.** `open_set_evaluation.json` does not contain an `auc_roc` field, and no ROC curve data (threshold sweep) was generated during evaluation. Per restrictions, AUROC was not calculated from the confusion matrix (it cannot be derived from a single operating point).

---

## 7. Overall Accuracy and Balanced Accuracy (Independently Calculated)

| Metric | Formula | Value |
|---|---|---|
| Overall accuracy | (tn + tp) / total | **0.9001555847** |
| Balanced accuracy | (recall_known + recall_unknown) / 2 | **0.9421979199** |

*Note: Neither metric is stored in `open_set_evaluation.json`; both were independently calculated.*

---

## 8. Audited Project Metrics: FAR and KRR

| Metric | Formula | Value | Stored match? |
|---|---|---|---|
| FAR | fn / (fn + tp) | **0.0151014109** | Yes (stored: 0.015101410934744267) |
| KRR | fp / (fp + tn) | **0.1005027492** | Yes (stored: 0.10050274923594275) |

Independent calculations reproduce the stored values exactly (difference < 1e-12).

---

## 9. Confusion Matrix Totals vs. Task 5B Test Counts

| Split | Expected | Actual (tn+fp / fn+tp) | Match? |
|---|---|---|---|
| Known test samples | 1,167,779 | 1,050,414 + 117,365 = 1,167,779 | Yes |
| Unknown test samples | 9,072 | 137 + 8,935 = 9,072 | Yes |
| Total test samples | 1,176,851 | 1,176,851 | Yes |

Both class totals match the Task 5B verified test-set counts exactly.

---

## 10. Single Evaluation, No Test-Set Threshold Tuning

Confirmed:
- The training process exited after epoch 99; evaluation ran exactly once (no reruns).
- The threshold (90th percentile of known-validation min distances = 0.013602) was calibrated on the **validation** set only and frozen before touching the test set.
- `open_set_evaluation.json` records `test_pass_time_seconds` for a single test pass (~30.7s); there is no evidence of threshold sweeping or test-set retuning.
- No test-set forward passes were performed as part of this audit — all metrics were read from the existing JSON.

---

## Summary Table (All Metrics)

| Metric | Value | Source |
|---|---|---|
| Threshold (p90 known-val) | 0.013602 | Stored |
| tn (known accepted) | 1,050,414 | Stored |
| fp (known rejected) | 117,365 | Stored |
| fn (unknown accepted) | 137 | Stored |
| tp (unknown rejected) | 8,935 | Stored |
| FAR = fn/(fn+tp) | 0.015101 | Stored + verified |
| KRR = fp/(fp+tn) | 0.100503 | Stored + verified |
| Known accuracy | 0.899497 | Stored + verified |
| Precision (unknown) | 0.070744 | Independently calculated |
| Recall (unknown) | 0.984899 | Independently calculated |
| F1 (unknown) | 0.132007 | Independently calculated |
| Precision (known) | 0.999870 | Independently calculated |
| Recall (known) | 0.899497 | Independently calculated |
| F1 (known) | 0.947031 | Independently calculated |
| Macro F1 (incl. unknown) | 0.539519 | Independently calculated |
| Weighted F1 (incl. unknown) | 0.940749 | Independently calculated |
| Overall accuracy | 0.900156 | Independently calculated |
| Balanced accuracy | 0.942198 | Independently calculated |
| AUROC | Not stored / not calculated | N/A |

---

**Conclusion:** All stored metrics (FAR, KRR, known accuracy) are internally consistent and reproduce exactly from the confusion matrix. Confusion matrix totals match Task 5B verified test counts. Threshold was frozen on validation and applied once to test; no tuning occurred. AUROC and class-wise F1/precision/recall values are not stored in the JSON; where reported above, they were independently calculated and clearly labeled as such.
