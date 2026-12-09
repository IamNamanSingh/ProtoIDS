# Task 6G-X20 — Dataset Protocol Design for X-IIoTID and UNSW-NB15

**Task:** 6G-X20 (dataset discovery/acquisition follow-on: protocol design)
**Status:** COMPLETE — read-only protocol specification; STOPPED after X20 awaiting explicit user approval
**Date:** 2026-12-08
**Deliverables dir:** `experiments/protoids_task6g_x20_protocol_design/` (17 files incl. `output_hashes.json`)
**Report:** this file

---

## 1. Scope, constraints, and what was NOT done

This task designs scientifically defensible, dataset-specific ProtoIDS open-set experiment protocols for two additional datasets:

- **X-IIoTID** (820,834 rows × 59 predictors + separate labels/metadata; single table, no predefined split)
- **UNSW-NB15** (train 175,341 × 36 / test 82,332 × 36; predefined split; 34 features + `attack_cat` + `label`)

Design is based on the verified ProtoIDS reference method (Task 5 lineage): encoder `41→128→64→32` (BN/ReLU/Dropout 0.2), L2-normalized 32-D embeddings, 3 L2 prototypes per known class, cosine distance `d = 1 − z·p`, class distance = min over prototypes, logits `= −16 × D_c`, frozen threshold `τ` calibrated on known-val min-distance (90th percentile), unknown class index 31 withheld from training/scaler/prototype/threshold, metrics `KRR = FP/(FP+TN)` on known and `FAR = FN/(FN+TP)` with unknown as positive.

**Read-only protocol specification only. None of the following was performed:** partition creation, training, inference, calibration, prototype initialization, feature extraction for model training, dataset merging, ProtoIDS source-code changes, config changes, CICIoT2023 access/reruns/test-set access, deletion/cleanup of artifacts, commits/pushes. No existing file was overwritten or deleted. CICIoT23 remains frozen.

---

## 2. Evidence base (all from read-only inspection)

Both dataset archives were verified against the X19 manifest `download_hashes.json`: X-IIoTID SHA-256 `efed3830…11486`, UNSW-NB15 SHA-256 `3dadc85e…806fd` — exact matches.

Inspection scripts (repo root, read-only): `x20_xiiotid_inspect.py` → `x20_xiiotid_report.json`; `x20_unsw_overlap.py` → `x20_unsw_overlap_report.json`; `x20_unsw_debug.py` (label consistency). No dataset content was modified.

### X-IIoTID (verified)

| Fact | Value |
|---|---|
| Rows × predictors | 820,834 × 59 |
| Total missing cells | 2,725,512 (5.63%) |
| Exact duplicate predictor rows beyond first | 119,689 (14.58%) |
| Constant columns | `Bad_checksum`, `is_SYN_with_RST` |
| Detector-output columns (leakage) | `anomaly_alert`, `OSSEC_alert`, `OSSEC_alert_level` |
| Negative-value structural artifacts | 11 columns (e.g. `Std_ldavg_1` 12 rows) |
| Metadata (excluded from predictors) | Source File/Row, Date, Timestamp, Scr_IP/port, Des_IP/port, Timestamp Numeric |

Label hierarchy (class2, 10 classes): Normal 421,417 / RDOS 141,261 / Reconnaissance 127,590 / Weaponization 67,260 / Lateral_movement 31,596 / Exfiltration 22,134 / Tampering 5,122 / C&C 2,863 / Exploitation 1,133 / crypto-ransomware 458. Class3 attack ⊆ class2 attack subcats with 0 violations; class3 Normal ⇔ class1 Normal with 0 violations.

### UNSW-NB15 (verified)

| Fact | Value |
|---|---|
| Train / test rows × cols | 175,341 × 36 / 82,332 × 36 |
| Missing cells | 0 (both splits) |
| Negatives / constants | none / none |
| Label convention | label 0 = Normal, label 1 = attack; `attack_cat` redundant with `label`; 0 mismatches over 257,673 rows |
| Attack cats | Normal 56,000 / Generic 40,000 / Exploits 33,393 / Fuzzers 18,184 / DoS 12,264 / Reconnaissance 10,491 / Analysis 2,000 / Backdoor 1,746 / Shellcode 1,133 / Worms 130 (train); test totals per deliverable `unsw_class_distribution.csv` |

Cross-split exact-row-overlap investigation (1,571 shared hashes): **48,549 train rows (27.69%) and 18,596 test rows (22.59%) are exact duplicates of rows in the opposite split; all 1,571 overlap hashes label-consistent (0 mismatch)**. Concentrated in Generic (28,358 train-overlap rows, 58.4%), Exploits, Reconnaissance, DoS, Normal; Worms overlap only 2 rows/split. Within-test duplicates beyond first: 32,361 (39.3%).

---

## 3. Per-dataset protocols and readiness verdicts

### 3.1 X-IIoTID — READY WITH LIMITATIONS

**Design decisions (in `xiiotid_open_set_protocol.json`, `xiiotid_cross_validation_protocol.json`):**

- Label level: **class2** (primary). class1 (19 classes, tail to n=28) and class3 (binary) not usable as primary open-set level.
- Known (8 classes): Normal, RDOS, Reconnaissance, Lateral_movement, Exfiltration, Tampering, C&C, Exploitation.
- Withheld unknown: **Weaponization** (67,260 — ample for reliable FAR/KRR; fully withheld from train/scaler/prototype/val/threshold; test only).
- Excluded: crypto-ransomware (458, below n<500 reliability floor).
- Leakage-safe predictors: **54 of 59** — exclude `Bad_checksum`, `is_SYN_with_RST` (constant), `anomaly_alert`, `OSSEC_alert`, `OSSEC_alert_level` (third-party detector outputs → shortcut/dependency). 12 high-missingness (≥18%) and 11 negative-value columns flagged for preprocessing policy, not auto-excluded.
- Split: fixed stratified train/val/test with exact-duplicate-predictor-vector co-location (14.58% of rows are repeated flow vectors), fixed seed, unknown only in test. Group-aware 5-fold CV not feasible — no native group key; Source-Row grouping (metadata only) needs release-policy approval.
- Minimum support OK: smallest known Exploitation 1,133 (≥~226/fold at 5-fold).

**Limitations:** no predefined split (policy must be constructed and documented); 14.58% repeated predictor vectors; missingness up to 27.27% on 12 predictors; negative structural artifacts; no native group key; metadata identifiers/IP/port/timestamp excluded from predictors.

### 3.2 UNSW-NB15 — READY WITH LIMITATIONS

**Design decisions (in `unsw_open_set_protocol.json`, `unsw_cross_validation_protocol.json`, `unsw_overlap_investigation.json`):**

- Predefined split preserved and closed (test consumed exactly once).
- Known (8 classes): Normal, Generic, Exploits, Fuzzers, Reconnaissance, Analysis, Backdoor, Shellcode.
- Withheld unknown: **DoS** (train 12,264 / test 4,089; ALL DoS removed from train, not just overlap rows).
- Excluded: Worms (130 train / 44 test; below reliability floor).
- Leakage-safe predictors: **34 of 34** (release parquet clean: 0 missing, 0 negatives, no constants).
- Train cleaning: remove train rows whose exact content appears in test (48,549 → 126,792 remain); remove all remaining DoS (8,319 → 118,473 known-only train rows); dedupe exact within train. Stratified val carved from cleaned train (fixed seed). Test: 78,243 known + 4,089 DoS unknown; raw-test (82,332) and deduped-unique-test (49,971) metrics both reported.
- Within-test duplicates (32,361 beyond first) documented.
- **License:** mirror redistribution/re-use license NOT independently verified — confirmation required before any non-read-only use.

**Limitation:** 27.69% of train rows appear in test (near-duplicate leakage; dedupe treatment is mandatory before training).

---

## 4. Cross-dataset compatibility and generalisation

**Feature compatibility (`cross_dataset_feature_compatibility.csv`):** PARTIAL for all three datasets. Only a small network-flow subset (bytes/packets/duration/rates) semantically overlaps across X-IIoTID (59 predictors), UNSW-NB15 (34), CICIoT23 (41); units/definitions differ; label taxonomies differ; no 1:1 class mapping; no shared encoder input space.

**Generalisation verdict (`cross_dataset_generalisation_protocol.json`): direct cross-dataset transfer (train on one, evaluate on another) is NOT DEFENSIBLE** — it would conflate domain shift, feature-set mismatch, and label-taxonomy mismatch with model quality, and there is no shared input space. Defensible alternative: **independent per-dataset ProtoIDS evaluation**, then a **descriptive side-by-side comparison** of KRR/FAR patterns (hypothesis-generating only, no controlled transfer claim, no statistical test of transfer). Guardrails: separate encoders/prototypes/thresholds per dataset; no shared prototypes; no merging; no cross-dataset prototype reuse.

---

## 5. Adaptation specification

`protoids_dataset_adaptation_specification.json` specifies per dataset: input_dim (X-IIoTID 54, UNSW-NB15 34), encoder in/out (→32 L2), 3 prototypes/class, KMeans-k=3 init on known-train embeddings (empty-class random fallback), loss CE + 0.1·compactness, unknown index 31, threshold from known-val 90th-percentile min-distance (frozen), scaler fit on known-only train, metrics KRR/FAR, split policies. Stop-before-test rule applies to every dataset.

---

## 6. Readiness verdicts (decision matrix: `protocol_decision_matrix.csv`)

| Dataset | Verdict | Why not stronger | Conditions before experiment |
|---|---|---|---|
| X-IIoTID | **READY WITH LIMITATIONS** | no native group key; 14.58% repeated vectors; missingness up to 27.27%; no predefined split | lock split+seed+co-location policy; preprocessing policy for missingness/negatives; known-only fit discipline |
| UNSW-NB15 | **READY WITH LIMITATIONS** | 27.69% train/test exact overlap; within-test dups; mirror license unverified | execute overlap/DoS cleaning; confirm license; official test closed; known-only fit discipline |
| CICIoT23 | READY FOR EXPERIMENT | Task 5 baseline complete (frozen) | reference only; untouched |

Neither additional dataset is forced to "READY FOR EXPERIMENT" unconditionally: X-IIoTID carries data-quality and split-construction burdens; UNSW-NB15 carries cross-split leakage and a license-verification item. Both are READY WITH LIMITATIONS and can proceed once the listed conditions are satisfied.

---

## 7. Deliverables inventory (all under `experiments/protoids_task6g_x20_protocol_design/`)

1. `xiiotid_schema_and_label_audit.json` — full 59-column schema, missingness/duplicates/negatives, label-level distributions, hierarchy consistency
2. `xiiotid_class_distribution.csv` — class1/class2/class3 distributions with recommended roles
3. `xiiotid_feature_quality_audit.csv` — per-feature exclusion/preprocessing recommendations (54 leakage-safe predictors)
4. `xiiotid_group_and_leakage_audit.json` — grouping-key feasibility, duplicate-vector analysis, leakage risks
5. `xiiotid_open_set_protocol.json` — known/withheld/excluded classes, leakage-safe set, split and metrics policy
6. `xiiotid_cross_validation_protocol.json` — group-aware 5-fold infeasibility; fixed stratified split with co-location
7. `unsw_schema_and_label_audit.json` — 36-column schema, label convention, clean-parquet verification
8. `unsw_class_distribution.csv` — train/test attack_cat distributions with roles (known=8, withheld=DoS, excluded=Worms)
9. `unsw_feature_quality_audit.csv` — per-feature audit (0 missing; no exclusions required)
10. `unsw_overlap_investigation.json` — 1,571 overlapping hashes; 48,549 train / 18,596 test rows; 0 mismatches; class concentration; dedupe treatment
11. `unsw_open_set_protocol.json` — known/withheld/excluded classes; train cleaning; metrics; license note
12. `unsw_cross_validation_protocol.json` — official test preserved; cleaned train carve; within-test dup reporting
13. `cross_dataset_feature_compatibility.csv` — X-IIoTID vs UNSW-NB15 vs CICIoT23: PARTIAL compatibility
14. `cross_dataset_generalisation_protocol.json` — direct transfer not defensible; independent-per-dataset alternative + guardrails
15. `protoids_dataset_adaptation_specification.json` — per-dataset input dim, prototypes, loss, threshold, scaler discipline
16. `protocol_decision_matrix.csv` — readiness verdicts, blockers, conditions
17. `output_hashes.json` — SHA-256 manifest for deliverables 1–16 + this report

Report (outside the deliverables dir): `reports/task6g_x20_dataset_protocol_design_report.md` (this file).

---

## 8. Unresolved concerns and limitations

- X-IIoTID has no native group key; exact-predictor-vector co-location is the strongest available control; semantic (device/capture) grouping not expressible from predictors.
- X-IIoTID source-level exact duplicates beyond first = 6,222 (per cleaning report) vs predictor-level 119,689 — the two duplication notions differ; split construction must commit to one definition (predictor-vector co-location specified here).
- UNSW-NB15 mirror license not verified; confirmation required before non-read-only use.
- UNSW-NB15 overlap removal changes train class composition (DoS fully removed; overlap Generic/Exploits/etc. removed from train) — known-class train counts shrink accordingly; documented in `unsw_overlap_investigation.json`.
- Cross-dataset generalisation can only be descriptive; no controlled transfer claim is supported by this protocol set.

---

## 9. Next step and stopping rule

**Recommended next task:** X21 — implement and run the X-IIoTID and/or UNSW-NB15 experiments per these protocols (partition creation, training, val-calibrated threshold, locked-test evaluation), **only after explicit user approval**, and only after the conditions in the decision matrix are met (split policy locked for X-IIoTID; overlap/DoS cleaning and license confirmation for UNSW-NB15). CICIoT23 remains frozen and is not part of any next step.

**STOP after X20.** No partitions, training, inference, calibration, prototype initialization, or ProtoIDS modifications may proceed without further explicit user approval.

---

Hashes: see `experiments/protoids_task6g_x20_protocol_design/output_hashes.json` (SHA-256 of all 17 deliverables + this report).