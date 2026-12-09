# Task 6C Phase 5 — Preprocessing Specification (DNN-EdgeIIoT ProtoIDS)

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C — Frozen open-set experimental protocol for DNN-EdgeIIoT (DESIGN AND VERIFICATION ONLY)
**Phase:** 5 of 8 — Preprocessing specification
**Status:** FROZEN — design-only specification. No fitting, no transformation, no pipeline executed.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` (SHA-256 `1d3ef6c7…46cb5`)
**Depends on:** Phase 1 feature selection (`tcp.len`, `http.content_length`, `mqtt.hdrflags`), Phase 4 split (train/val/test)

---

## 1. Feature set entering preprocessing (FROZEN)

| Feature | Position | dtype | Decision | Role |
|---|---|---|---|---|
| tcp.len | 30 | float64 | RETAIN | Core TCP payload magnitude |
| http.content_length | 12 | float64 | RETAIN_WITH_CAVEAT | HTTP-response-size / HTTP-presence indicator (98% zero) |
| mqtt.hdrflags | 48 | float64 | RETAIN_WITH_CAVEAT | MQTT control-packet type indicator (85% zero; values {0,16,32,48,224}) |

- **input_dim = 3** (NOT 8 — five of Task 6B's eight Strategy-A features verified near-constant zero and removed)
- All three features are numeric flow measurements; **no categorical encoding required**
- Zero fractions: tcp.len 70.4%, http.content_length 98.0%, mqtt.hdrflags 85.0%

---

## 2. Missing / non-finite handling (FROZEN)

Task 6A canonical form verified **0 missing and 0 infinite values** across all 63 columns. The preprocessing specification therefore:

- Does **not** impute missing values (none exist; imputation would introduce synthetic data)
- Does **not** filter infinite values (none exist)
- If, at implementation, any missing/non-finite value is discovered in the three retained columns, the row is flagged and handled by a pre-registered rule (e.g., exclude that row from all partitions and record the count) — **never** silently imputed. This contingency rule is recorded but not executed here.

---

## 3. Scaling (FROZEN — train-only fit)

| Element | Specification |
|---|---|
| **Scaler** | StandardScaler (zero mean, unit variance) fitted **on known-train only** |
| **Fit population** | Known training samples only (70% of known classes, group-aware) |
| **Unknown samples in fit** | Excluded — withheld-unknown samples never enter the scaler fit |
| **Validation/test/unknown transform** | Transformed with the **frozen** known-train fit (no refit) |
| **Persistence** | Scaler parameters (mean_, scale_, n_samples_seen_) recorded and archived; n_samples_seen_ must equal the known-train row count (no val/test leakage) |
| **Per-feature** | Each of the 3 features scaled independently; no feature dropped by variance threshold (all three have non-zero variance) |

### Why train-only fit (leakage prevention)
Fitting the scaler on validation or unknown data would leak their distribution into the feature scaling, corrupting distance-based prototype comparison. The known-train-only fit is a hard invariant, checked at implementation by asserting `scaler.n_samples_seen_ == n_known_train_rows`.

---

## 4. Categorical encoding (FROZEN — none required)

All three retained features are numeric. No one-hot, ordinal, or target encoding is part of this protocol. If Strategy B categorical features are ever adopted (a future, non-frozen experiment), their encoder must also be fitted on known-train only and frozen for val/test/unknown.

---

## 5. Unknown-class exclusion from loss (FROZEN)

Unknown (withheld) samples:
- Are **never** present in known-train
- Are **never** fitted into the scaler
- Are **never** used to compute classification or compactness loss
- Are **never** used to calibrate the threshold
- Appear only in validation/test as the unknown (positive) population, transformed with the frozen known-train scaler fit

This matches the CICIoT2023 `withheld_classes`/`open_set=True` contract and avoids any supervision signal from unknowns leaking into the model.

---

## 6. What is explicitly NOT done in this phase

- No scaler is fitted.
- No data is transformed or saved.
- No preprocessing pipeline file is created or executed.
- No train/validation/test arrays are materialized.
- No source under `src/preprocessing/` or `src/protoids/` is modified.

---

## 7. Verification checklist (design-only)

| Check | Status |
|---|---|
| Feature set = tcp.len, http.content_length, mqtt.hdrflags (input_dim=3) | FROZEN |
| All features numeric; no categorical encoding | FROZEN |
| Scaler = StandardScaler fitted on known-train only | FROZEN |
| Unknown samples excluded from scaler fit | FROZEN |
| Val/test/unknown transformed with frozen fit, never refit | FROZEN |
| scaler.n_samples_seen_ must equal known-train row count (asserted at impl) | FROZEN |
| N_samples_seen_ guard prevents val/test leakage | FROZEN |
| No fitting, transformation, or pipeline executed in this phase | FROZEN |
| Source CSV bitwise-identical; no modification | FROZEN |

**Stopping rule:** Design-only. No fitting or transformation is performed. Proceed to Phase 6 (model configuration).
