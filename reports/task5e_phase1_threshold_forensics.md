# Task 5E Phase 1 — Threshold Behavior and KRR Forensic Analysis (READ-ONLY)

**Task:** 5E — False Positive and Threshold Forensic Analysis (ProtoIDS open-set IDS)  
**Phase:** 1 — Threshold behavior assessment on validation data  
**Status:** COMPLETE  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)  
**Frozen model:** `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/best_model.pth` (epoch 79)  
**Frozen threshold:** `0.01360210180282595` (90th percentile of known-validation min distances, from `open_set_evaluation.json`)

---

## Scope and restrictions observed

- Single forward pass over the **validation** set only (Task 5B memmap, 1,176,851 samples, ~21 s).
- **Test set NOT touched** — no test-set inference, no test-set reruns (per Task 5E restrictions).
- No model, source, or threshold changes; no per-sample artifacts persisted; nothing written to experiment or Task 5B paths.
- All numbers below were computed during this session from the frozen model + validation data and are **not** stored in any artifact; they are labeled as session-computed.

---

## 1. Validation confusion matrix from distances (session-computed)

| | Predicted known | Predicted unknown (31) | Total |
|---|---|---|---|
| Actual known | tn = 1,051,123 | fp = 116,792 | 1,167,915 |
| Actual unknown (31) | fn = 125 | tp = 8,811 | 8,936 |

Derived:
- **Val KRR = fp / (fp + tn) = 116,792 / 1,167,915 = 0.100000** — exactly 10.00%, as designed by the p90 calibration (p90 of known distances leaves exactly 10% above threshold).
- **Val FAR = fn / (fn + tp) = 125 / 8,936 = 0.0140** (~1.40%).
- Comparison with stored test results: test KRR = 0.100503 (117,365 fp), test FAR = 0.015101 (137 fn). Threshold behavior transfers almost one-to-one from validation to test (ΔKRR +0.05 pp, ΔFAR +0.11 pp) — the threshold is stable across splits; this is **not** a validation/test calibration mismatch.

---

## 2. Distance distributions (session-computed)

| Statistic | Known-validation min distances | Unknown-validation min distances |
|---|---|---|
| Count | 1,167,915 | 8,936 |
| Min | 0.000003 | 0.003761 |
| Median | 0.003070 | 0.113316 |
| Mean | 0.009265 | 0.141638 |
| Std | 0.029128 | 0.104415 |
| Max | 0.668010 | 0.680016 |
| Fraction below threshold t | 90.00% | 1.40% |
| Fraction at/above t | 10.00% | 98.60% |

Unknown distances are well separated from the threshold (median 0.113 vs t = 0.0136): only 125 of 8,936 unknowns fall below t. The detector separates unknowns well; the KRR problem is on the **known-tail side**, not the unknown side.

Known-distance bands (fractions of 1,167,915 known validation samples):

| Band | Count | Fraction |
|---|---|---|
| [0, t/2) | 787,677 | 67.44% |
| [t/2, 0.75t) | 200,084 | 17.13% |
| [0.75t, 0.90t) | 49,983 | 4.28% |
| [0.90t, t) | 13,379 | 1.15% |
| [t, 1.10t) | 15,519 | 1.33% |
| [1.10t, 1.25t) | 15,057 | 1.29% |
| [1.25t, 2t) | 27,708 | 2.37% |
| [2t, ∞) | 58,508 | 5.01% |

---

## 3. Near-threshold concentration

| Band | Count | Fraction of known |
|---|---|---|
| [0.90t, t) | 13,379 | 1.15% |
| [t, 1.10t) | 15,519 | 1.33% |
| [0.95t, 1.05t) | 17,403 | 1.49% |

The zone around the threshold is sparse (~1.1–1.5% of known samples within ±10%). Moving the threshold would move relatively few samples and cannot explain — nor materially fix — a 10% known rejection rate: **half of all rejected known samples (58,508 / 116,792 ≈ 50%) lie at ≥ 2× the threshold (≥ 0.0272)**, i.e. they are far rejections, not borderline cases. KRR is driven by known samples whose embeddings sit far from every prototype of their class, not by threshold placement.

---

## 4. Per-class known rejection rate on validation (session-computed)

Compact class indices as stored in the Task 5B label mapping (original label → compact; compact→name name table absent on disk, so classes are reported by compact index only). Withheld originals 17 (DictionaryBruteForce), 22 (MITM-ArpSpoofing), 32 (VulnerabilityScan) map to unknown class 31 and do not appear here.

| Compact class | Known n | Rejected (≥ t) | Class KRR |
|---|---:|---:|---:|
| 0 | 93 | 93 | 1.000000 |
| 2 | 158 | 158 | 1.000000 |
| 3 | 132 | 132 | 1.000000 |
| 5 | 706 | 706 | 1.000000 |
| 11 | 620 | 620 | 1.000000 |
| 17 | 1,833 | 1,833 | 1.000000 |
| 26 | 45 | 45 | 1.000000 |
| 28 | 148 | 148 | 1.000000 |
| 29 | 35 | 35 | 1.000000 |
| 30 | 91 | 91 | 1.000000 |
| 24 | 3,482 | 3,477 | 0.998564 |
| 27 | 2,083 | 2,068 | 0.992799 |
| 16 | 4,565 | 4,514 | 0.988828 |
| 25 | 2,500 | 2,452 | 0.980800 |
| 1 | 27,519 | 22,385 | 0.813438 |
| 22 | 18,867 | 4,476 | 0.237240 |
| 18 | 51,115 | 11,304 | 0.221148 |
| 15 | 7,221 | 1,522 | 0.210774 |
| 20 | 83,446 | 14,808 | 0.177456 |
| 4 | 7,194 | 1,232 | 0.171254 |
| 10 | 102,644 | 13,484 | 0.131367 |
| 14 | 136,466 | 14,855 | 0.108855 |
| 21 | 24,910 | 2,547 | 0.102248 |
| 19 | 67,056 | 3,577 | 0.053343 |
| 7 | 11,430 | 497 | 0.043482 |
| 12 | 90,795 | 3,720 | 0.040971 |
| 13 | 113,888 | 2,725 | 0.023927 |
| 23 | 22,314 | 490 | 0.021959 |
| 8 | 102,985 | 1,987 | 0.019294 |
| 6 | 182,011 | 533 | 0.002928 |
| 9 | 101,563 | 278 | 0.002737 |

Reading:
- **10 compact classes (compact 0, 2, 3, 5, 11, 17, 26, 28, 29, 30) reject 100% of their validation samples** — small classes (35–1,833 samples, 3,861 total). Their embeddings are uniformly far from their prototypes: prototype under-coverage (K-means on their few train samples did not span the validation spread) or these classes are inherently distant in this embedding space.
- Classes 24, 27, 16, 25: ≥ 98% rejection on small-to-mid populations.
- On large populations, the highest rejection rates: class 1 (81.34%, 22,385 rejected), class 18 (22.11%, 11,304), class 20 (17.75%, 14,808), class 10 (13.14%, 13,484), class 14 (10.89%, 14,855).
- Absolute fp contributors: class 14 (14,855), class 20 (14,808), class 1 (22,385), class 10 (13,484), class 18 (11,304) ≈ 77,236 of 116,792 known rejections (~66%).

---

## 5. What this implies for the test-set KRR of 10.05%

- Validation KRR (10.00%) and test KRR (10.05%) track closely; the frozen p90 threshold generalizes across splits. The test KRR is therefore a property of the model's embedding/prototype geometry on this data distribution, not of threshold miscalibration.
- The validation per-class pattern above is the best available diagnostic proxy for the test set: a per-class test breakdown is **not available** (no per-sample test predictions saved, and test-set inference is prohibited under Task 5E restrictions). Compact class names are likewise unavailable (name mapping artifact absent on disk).
- The unknown side is healthy on both splits (val FAR 1.40%, test FAR 1.51%): unknowns are well separated from knowns in distance space.

---

## 6. Forensic hypotheses (unacted — within read-only mandate)

1. **Prototype under-coverage for specific classes:** ten compact classes reject every validation sample; several more reject ≥ 98%. K-means-initialized prototypes (3 per class) followed by compactness loss (λ=0.1) appear insufficient to cover those classes' embedding spread. No source/prototype changes were made.
2. **Class-imbalance-driven absolute rejections:** the largest absolute fp contributors are very large classes (14, 20, 10, 1, 18) with moderate rejection rates — rejections scale with population.
3. **Not a threshold problem:** the near-threshold band is sparse and half of rejected knowns are ≥ 2× threshold; retuning the percentile cannot materially reduce KRR without destroying FAR.

None of the above was acted upon — no retraining, no threshold change, no source/model modification.

---

## 7. Phase 1 conclusion

Threshold behavior: the p90-frozen threshold yields exactly 10.00% known rejection on validation and 10.05% on test — stable, by design, and not the root cause of the high KRR. The KRR is concentrated in specific compact classes (notably 0, 2, 3, 5, 11, 17, 26, 28, 29, 30 at 100% rejection; 1, 18, 20, 10, 14 in absolute volume), with unknowns well separated (FAR ~1.4–1.5%).

Gaps that remain (would need new approvals to close): per-class test breakdown (prohibited test-set inference), compact→class-name mapping (artifact absent on disk), distance distributions on the test set (prohibited). Phase 1 complete — no artifacts modified.
