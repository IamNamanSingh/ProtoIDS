# Task 6C Phase 7 — Leakage Prevention Checklist (DNN-EdgeIIoT ProtoIDS)

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C — Frozen open-set experimental protocol for DNN-EdgeIIoT (DESIGN AND VERIFICATION ONLY)
**Phase:** 7 of 8 — Leakage prevention checklist
**Status:** FROZEN — design-only checklist. No checks executed against data.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## Purpose

A pre-registered, phase-gated checklist that a future implementation must pass before any result is considered valid. Each item names the leakage vector, the control, and the phase where the control is specified. All items are design-only in Task 6C; none is executed here.

---

## A. Data & source isolation

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| A1 | Original source CSV modified/moved | Original CSV never moved or written; SHA-256 `1d3ef6c7…46cb5` recorded; isolated working copy bitwise-identical | 6A / 6C | FROZEN |
| A2 | CICIoT2023 artifacts contaminated | Nothing under `experiments/reproducibility_2026_12_05/` or any existing checkpoint/source touched | 6C | FROZEN |
| A3 | Existing Task 5B–5P reports/artifacts overwritten | No existing file overwritten | 6C | FROZEN |
| A4 | Source code modified | No source under `src/` modified | 6C | FROZEN |

---

## B. Feature selection

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| B1 | Validation/test labels used to pick features | Features selected only from Task 6A schema/statistics (count/zero/missing/inf/min/max/unique) — **never** from val/test labels or per-class separability on held-out data | 1 | FROZEN |
| B2 | Identifier / leakage columns retained as features | 35 identifier/leakage candidates excluded; only 3 flow measurements retained (`tcp.len`, `http.content_length`, `mqtt.hdrflags`) | 1 | FROZEN |
| B3 | Near-constant features forced in | 5 near-constant-zero features removed; final defensible set = 3 (smaller set preferred over forcing 8) | 1 | FROZEN |

---

## C. Unknown-class manufacturing

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| C1 | Unknown samples in supervised training | Unknown (withheld) samples excluded from training loss, scaler fit, prototype init, threshold calibration | 5, 6 | FROZEN |
| C2 | Withheld families chosen after seeing results | Withheld families (Uploading for A; Uploading/Backdoor/Port_Scanning/XSS/Ransomware for B) frozen in this protocol **before** any metrics seen | 2 | FROZEN |
| C3 | CICIoT2023 threshold reused | τ = 0.01360210180282595 explicitly **not reusable**; recalibrated on DNN-EdgeIIoT known-validation | 6 | FROZEN |

---

## D. Splitting

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| D1 | Duplicate groups split across partitions (memorization) | Group-aware split keyed on duplicate-group ID (retained features only); zero cross-partition group overlap enforced + reported | 3, 4 | FROZEN |
| D2 | Labels/indexes/timestamps in grouping key | Grouping key uses retained features only — never `Attack_type`, `Attack_label`, row index, or timestamp | 3 | FROZEN |
| D3 | Stratification leaks label info into split | Stratification by `Attack_type` only; seed 42 fixed; no data-driven re-splitting | 4 | FROZEN |

---

## E. Preprocessing / fitting

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| E1 | Scaler fit on validation/test/unknown | StandardScaler fitted on **known-train only**; val/test/unknown transformed with frozen fit | 5 | FROZEN |
| E2 | `n_samples_seen_` includes val/test | `scaler.n_samples_seen_` must equal known-train row count; asserted at implementation | 5 | FROZEN |
| E3 | Missing/non-finite imputation introduces synthetic data | 0 missing / 0 inf verified; no imputation; contingency rule flags rather than imputes | 5 | FROZEN |
| E4 | Categorical encoder fit on held-out data | No categorical features in retained set; if added later, fit on known-train only | 5 | FROZEN |

---

## F. Threshold calibration

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| F1 | Unknown distances used to set τ | τ = 90th percentile of **known-validation** min distances only; unknown-validation distances never used | 6 | FROZEN |
| F2 | Test-set used to tune τ | Test set consumed once (locked); τ frozen after known-val calibration; no post-hoc tuning | 6 | FROZEN |
| F3 | Threshold optimism from sweeping | Single percentile-based τ; no threshold sweep | 6 | FROZEN |

---

## G. Evaluation

| # | Leakage vector | Control | Phase | Status |
|---|---|---|---|---|
| G1 | Accuracy used as primary open-set criterion | KRR and FAR are primary; accuracy reported but never acceptance criterion | 6 | FROZEN |
| G2 | KRR/FAR denominators wrong | KRR over all known; FAR over all unknown; denominators explicit | 6 | FROZEN |
| G3 | Cross-dataset magnitude claims | Descriptive only; never claim better/worse than CICIoT2023 on raw KRR/FAR | 6 | FROZEN |
| G4 | Test set consumed more than once | Test inference run once (locked); all metrics from that single locked run | 6 | FROZEN |

---

## H. Verification gate (to be executed at implementation)

Before any result is reported, the implementation must confirm every FROZEN item above and record:
- Scaler `n_samples_seen_ == n_known_train_rows`
- Zero duplicate-group IDs shared across train/validation/test
- Unknown-sample rows in training == 0
- τ derived from known-validation only; value + percentile archived
- Test set consumed exactly once
- Source CSV SHA-256 unchanged

---

## Notes

- This checklist is **pre-registered** (written before any implementation) and **frozen** in Task 6C.
- No checklist item is executed against data in Task 6C; it is a specification for the future implementation phase.
- Any violation of a FROZEN item at implementation is a hard stop requiring review.
