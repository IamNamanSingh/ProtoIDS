# Task 6G-X21 — Dataset Readiness Blocker Resolution

**Task:** 6G-X21 (dataset readiness blocker resolution for X-IIoTID and UNSW-NB15)
**Status:** COMPLETE — read-only investigation and specification; STOPPED after X21 awaiting explicit user approval
**Date:** 2026-12-08
**Deliverables dir:** `experiments/protoids_task6g_x21_readiness_blocker_resolution/` (12 files incl. `output_hashes.json`)
**Report:** this file

---

## 1. Scope, constraints, and what was NOT done

This task resolves the scientific and provenance blockers identified in X20 before authorizing ProtoIDS experiments on X-IIoTID and UNSW-NB15.

**Read-only investigation and specification only. None of the following was performed:** partition creation, model training, inference, threshold calibration, test-set evaluation, prototype initialization, dataset modification/cleanup, ProtoIDS source/config changes, CICIoT2023 reruns, existing-artifact deletion, git commits/pushes. No imputer/scaler/encoder was fitted or persisted. No records removed or modified. No dataset partition exists as a result of this task.

CICIoT2023 remains frozen and untouched.

---

## 2. X-IIoTID blocker resolution (read-only investigation)

### 2.1 Source of ≥18% missingness

Missingness arises from **sentinel-marker null conversion** during CSV→Parquet cleaning: empty fields, `?`, `-`, and `#DIV/0!` are converted to null. It is **not random sampling loss**. Host telemetry (Avg/Std user/nice/system/iowait/ideal/tps/rtps/wtps/ldavg_1/kbmemused/num_Proc/s/num_cswch/s) and network metrics (Duration, bytes, pkts, rates) carry 0.02%–27.27% missingness. 14 predictors exceed 18% missingness; 7 of those exceed 27%.

### 2.2 Missingness concentrated in particular classes — YES, class-dependent

From `missing-by-class.parquet` and the dropna A/B experiment (`dropna-ab.parquet`), normalized complete-case deletion drop rates by class2:

- crypto-ransomware 95.41%, Fake_notification 100.00% (why both are excluded)
- RDOS 45.53%, Weaponization 40.84%, Reconnaissance 26.27%, Exfiltration 26.52%, Tampering 27.04%
- C&C 22.60%, Lateral_movement 19.40%, Exploitation 18.18%, Normal 20.13%

Missingness varies 0%→100% by class → **MNAR / availability-driven**, not MCAR. All crypto-ransomware rows lack packet/byte metrics; all Fake_notification rows lack all host resource measurements; RDOS lacks packet metrics. Complete-case deletion would distort class distribution, so it is not the primary policy.

### 2.3 Negative values — real readings, not repaired

25 negative numeric cells across 11 std/rate columns:
- Std_ldavg_1: 12 (−0.164 to −0.003); Std_iowait_time: 4 (−0.50 to −0.08); Std_system_time: 2 (−0.20)
- single cells in Avg_tps (−45.5), Std_tps (−19.15), Avg_wtps (−46.3), Std_wtps (−42.04), Avg_num_Proc/s (−11.9), Std_num_proc/s (−24.7), Avg_num_cswch/s (−861.4), std_num_cswch/s (−1918)

Standard deviations and rates are non-negative by definition, so these are **not physically valid**. Not confirmed as sentinels (irregular magnitudes). Retained visible in canonical release; not silently repaired. <<0.01% of cells — not a blocker, but handling must be documented and fit on known-only train only.

### 2.4 Feature-specific missing-value policy (specified, not fitted)

- Primary: preserve nulls (canonical release policy). No imputation applied to release.
- If encoder needs complete inputs: SimpleImputer fit on **known-only train**, identical transform to val/test; never refit on val/test/unknown.
- Optional feature-subset or missingness-indicator sensitivity experiments, documented separately.
- Not allowed: dropna as primary policy; fill-nulls-with-zero; imputer fit on val/test/unknown.

### 2.5 Imputation vs indicators vs exclusion — scientifically justified

Imputation (fit known-train only) and missing-indicators are justifiable sensitivity options; row exclusion (dropna) is NOT defensible as primary (destroys crypto-ransomware/Fake_notification/RDOS coverage). Feature exclusion reserved for the 5 leakage/constant columns (see below).

### 2.6 Duplicate-vector co-location policy

- 6,222 source-level exact duplicate rows beyond first; 119,689 predictor-level repeated vectors beyond first (14.58%).
- Source dup < predictor dup because identical flows recur across different identifiers → **source-row grouping would split identical flows; predictor-vector co-location is the correct leak-control key**.
- 8 rows share identical predictor vectors but contradictory labels → preserved as irreducible label noise.
- Policy: NO deduplication of the canonical release; when constructing splits, co-locate all rows sharing an identical 59-column predictor vector in one split.

### 2.7 Group-aware split feasibility

Not feasible on a semantic group key (no device/session/capture identifier in predictors; metadata identifiers excluded). Predictor-vector co-location + class2 stratification is the strongest available control. 5-fold group CV not expressible from predictors alone.

### 2.8 Reproducible seed and split specification

Fixed RNG seed required; drop crypto-ransomware/Fake_notification; set aside Weaponization (test-only unknown); co-locate predictor-vector groups; stratify known classes 70/15/15 (group-weighted); document seed and assignments.

**54 leakage-safe predictors** (59 raw minus 5 excluded: Bad_checksum, is_SYN_with_RST constants; anomaly_alert/OSSEC_alert/OSSEC_alert_level detector outputs; metadata identifiers/time excluded).

---

## 3. UNSW-NB15 provenance and overlap investigation

### 3.1 Source provenance (resolved at authoritative level; mirror gap documented)

- Local archive: `unswnb15.zip`, SHA-256 `3dadc85e…806fd`, integrity PASS, 2 parquet members (train 175,341 / test 82,332 × 36).
- X19 recorded it as a **Kaggle mirror (uploader "dhoogla"), mirror URL not captured, mirror license unverified**.
- **Authoritative source located:** `research.unsw.edu.au/projects/unsw-nb15-dataset` — publisher UNSW Sydney / UNSW Research; Nour Moustafa (UNSW Canberra) and Jill Slay.
- Authoritative file set includes `UNSW_NB15_training-set.csv` (175,341 records) and `UNSW_NB15_testing-set.csv` (82,332 records) — **exact row-count match with local parquet**.
- Authoritative download hosted on UNSW SharePoint.

### 3.2 License and academic use

- **Authoritative statement:** "Free use of the UNSW-NB15 dataset for academic research purposes is hereby granted in perpetuity." → **academic research use PERMITTED**; a university capstone is covered.
- Commercial use requires author agreement; five specified papers must be cited.
- **Kaggle mirror license could not be verified** (JavaScript-rendered page; no license text captured). Per instruction: do not assume a Kaggle mirror has the same license as the original dataset.
- Local files obtained via unverified mirror; cannot prove byte-identity to authoritative release (row counts match, strong but not conclusive).
- **Condition before non-read-only use:** re-download from authoritative UNSW SharePoint URL, capture source URL + license, confirm match with local files before partitioning/training/inference/calibration.

### 3.3 Overlap multiplicity audit (read-only over exact-row SHA-256 hashes, all 36 columns)

| Measure | Value |
|---|---|
| Unique shared hashes | 1,571 |
| Affected train rows | 48,549 (27.69%) |
| Affected test rows | 18,596 (22.59%) |
| Within-train exact dups beyond first | 78,519 (44.78%) |
| Within-test exact dups beyond first | 32,361 (39.30%) |
| Shared hashes multi>1 in train | 1,147 |
| Shared hashes multi>1 in test | 1,043 |
| Shared hashes multi in both | 951 |
| Max multiplicity train | 2,535 |
| Max multiplicity test | 476 |
| Label mismatches on shared hashes | 0 (all 1,571 consistent) |

Every overlapping exact row carries identical `(label, attack_cat)` → **near-duplicate leakage, not label noise**. Generic dominates overlap (28,358 / 48,549 overlap train rows = 58.4%). DoS (withheld unknown): 3,945 of 12,264 train DoS rows also in test; 1,350 of 4,089 test DoS rows also in train → **all DoS must be removed from train**, not just overlap rows.

### 3.4 Duplicate policy (specified, not executed)

- Official test split **preserved and closed** (82,332 rows); consumed exactly once. Within-test dups retained; report raw-test (82,332) AND deduped-unique-test (49,971) metrics.
- Train cleaning (at experiment time): remove cross-split-overlap rows (48,549 → 126,792 remain), then remove ALL remaining DoS (8,319 → 118,473 known-only train rows), then dedupe within train → train-unique.
- Zero DoS in train/scaler/prototype/val/threshold. Worms excluded (130 train / 44 test; below n<500 floor).

---

## 4. Finalized experiment protocols (read-only specifications)

### X-IIoTID — final preprocessing + split
See `xiiotid_final_preprocessing_spec.json` and `xiiotid_final_split_spec.json`:
- Label level: class2; known = Normal, RDOS, Reconnaissance, Lateral_movement, Exfiltration, Tampering, C&C, Exploitation (8 classes); withheld unknown = Weaponization (67,260); excluded = crypto-ransomware (458), Fake_notification (28) (both below n<500 floor).
- 25 leakage-safe predictors; missing-values preserved + known-train-only imputation option; negatives documented not repaired; encoder/scaler fit on known-only train.
- Split: predictor-vector co-location, fixed seed, 70/15/15 group-weighted; Weaponization test-only; stop-before-test rule.

### UNSW-NB15 — final open-set protocol
See `unsw_final_open_set_protocol.json`:
- Known = Normal, Generic, Exploits, Fuzzers, Reconnaissance, Analysis, Backdoor, Shellcode (8); withheld unknown = DoS; excluded = Worms; 34/34 leakage-safe features (clean release).
- Predefined test closed; train cleaned (overlap + all DoS + dedupe → 118,473 known-only train); stratified val; threshold from known-val 90th-percentile min-distance; frozen; test consumed once.
- License condition: authoritative-source re-download + capture URL/license before non-read-only use.

### Val gate (both datasets)
val KRR < 0.100000 AND val FAR ≤ frozen 0.0139884 (CICIoT23 Task 5 reference gate). Test KRR/FAR reported once, locked.

---

## 5. Cross-dataset analysis (reassessed with X21 evidence)

**Direct cross-dataset transfer (train on one, evaluate on another): NOT DEFENSIBLE.** Confirmed and strengthened versus X20:
- No shared full feature set (41 / 59-54 / 34 predictors). Only a small network-flow subset (bytes/packets/duration/rates) semantically overlaps; units/definitions not identical.
- X-IIoTID adds 18+ host/OS telemetry columns absent elsewhere; UNSW-NB15 adds TCP-window/handshake/connection-count fields absent elsewhere.
- Label taxonomies differ (IoT vs IIoT vs enterprise); no 1:1 class mapping; withheld-unknown classes differ (Task-5 unknown vs Weaponization vs DoS).
- Domains differ → domain shift inseparable from model quality.
- Encoder/prototypes/threshold are dataset-specific.

**Defensible alternative:** independent per-dataset ProtoIDS evaluation (own encoder, prototypes, frozen threshold), then a **descriptive side-by-side comparison of KRR/FAR patterns** (hypothesis-generating only, no controlled transfer claim, no statistical test of transfer). Guardrails: separate encoders/prototypes/thresholds; no shared prototypes; no merging; no CICIoT2023 access.

---

## 6. Final readiness verdicts (one per dataset)

| Dataset | Verdict |
|---|---|
| X-IIoTID | **READY WITH EXPLICIT LIMITATIONS** |
| UNSW-NB15 | **READY WITH EXPLICIT LIMITATIONS** |
| CICIoT2023 | READY FOR EXPERIMENT (Task 5 baseline, frozen; not part of X21 execution) |

Neither additional dataset is forced to unconditional readiness. Neither is BLOCKED:

- **X-IIoTID:** upstream Kaggle license unknown (independent cleaned release, not official author release); class-dependent MNAR-ish missingness; 14.58% repeated predictor vectors; 25 unrepaired negative cells; no native group key. All data-quality and leakage controls are specified read-only.
- **UNSW-NB15:** authoritative publisher (UNSW Sydney, Moustafa/Slay) permits academic research in perpetuity, and row counts match the authoritative release — adequate for capstone intent — BUT local files came via an unverified Kaggle mirror (mirror license/download URL not captured). Conditional on authoritative-source re-download + capture of URL/license before non-read-only use.

A dataset must not be marked ready if source provenance, label integrity, split strategy or leakage controls remain unresolved. Here label integrity, split strategy, and leakage controls are resolved for both; source provenance is resolved at the authoritative level for UNSW-NB15 and documented-with-unknown-upstream-license for X-IIoTID. Both are therefore READY WITH EXPLICIT LIMITATIONS, not BLOCKED.

---

## 7. Recommendation for next step (X22)

**Recommended next task:** X22 — implement and run ProtoIDS experiments on X-IIoTID and/or UNSW-NB15 per the finalized specs (construct splits, fit scaler/encoder/prototypes on known-only train, calibrate frozen threshold on known-val, locked-test KRR/FAR). **Only after explicit user approval**, and only after the conditions in the decision matrix are satisfied:
- X-IIoTID: lock split+seed+co-location policy; imputation/negative-value handling policy; known-only fit discipline.
- UNSW-NB15: re-download from authoritative SharePoint; capture source URL + license; execute overlap/DoS cleaning + dedupe; official test closed.

**STOP after X21.** No partition creation, training, inference, calibration, prototype initialization, or source/config modification without further explicit user approval.

---

Hashes: see `experiments/protoids_task6g_x21_readiness_blocker_resolution/output_hashes.json` (SHA-256 of all 12 deliverables + this report).