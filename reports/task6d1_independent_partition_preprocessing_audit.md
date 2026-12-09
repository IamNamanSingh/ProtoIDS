# Task 6D.1 — Independent Audit: DNN-EdgeIIoT Partitioning & Preprocessing

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)  
**Task:** Task 6D.1 — independent, strict read-only audit of Task 6D deterministic partitioning + preprocessing  
**Status:** COMPLETE (audit finished; overall verdict **BLOCKED**)  
**Date:** 2026-12-06  
**Audit directory:** `experiments/dnn_edgeiiot_task6d1_independent_audit/`  
**Audit script:** `experiments/dnn_edgeiiot_task6d1_independent_audit/audit_task6d1.py`  
**Task 6D directory (audited, read-only):** `experiments/dnn_edgeiiot_task6d/`  
**Dataset (read-only):** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## Scope and restrictions (all honored)

| Restriction | Status |
|---|---|
| No model construction / KMeans / training / checkpoints | PASS — none performed |
| No inference / threshold calibration / FAR/KRR evaluation | PASS — none performed |
| No modification of Task 6D sources or artifacts | PASS — writes only under the audit directory |
| Dataset never moved or rewritten | PASS — opened read-only |
| Dataset SHA-256 unchanged | PASS — verified before and after the audit |
| No prior Task 6A–6C.3 artifacts touched | PASS — snapshotted read-only only |
| No access to X-IIoTID / CICIoT23 / Task 5 artifacts | PASS |
| No test-set model evaluation | PASS |
| No new partitions generated, no scaler refit, no arrays rewritten by the audit | PASS |
| Chunked (100k-row) streaming over the 2.2M-row / ~1.13 GB CSV | PASS |

---

## Executive summary

This audit independently re-derived every primary property of the Task 6D partitioning/preprocessing artifacts **directly from the original CSV**, without trusting Task 6D's own verification scripts:

- Dataset hash matches the frozen expected value; 32/32 expected Task 6D artifacts present.
- Per-partition row counts: all 8 partitions match expectations exactly (total 2,219,201 rows).
- Class×partition allocations match protocol (Uploading train = 0; all 12 known classes in training).
- No row across partitions; no duplicate group spans partitions; no label↔partition violations; per-row label↔partition agreement over all 2,219,201 rows: 0 mismatches.
- Duplicate grouping reproduced independently: 2,218,386 unique row-hashes, 8 duplicate groups (823 rows), all single-label and single-partition; computed hashes match the saved manifest with 0 mismatches.
- Feature arrays: 5 active partitions, `float32` `(n,3)` / `int64` `(n,)`, all finite, label order matches CSV exactly (0 mismatches in all 5 partitions).
- Label encoding: manifest↔CSV mismatch 0 in both directions; held-out Uploading manifest (26,344 rows, all label 12) matches the held-out partition exactly.
- **`train_only_scaler`: BLOCKED.** The saved `scaler.joblib` reports `n_samples_seen_ = 1,525,545` (matches the known-train count), but its fitted statistics do **not** match an independent StandardScaler fit over the known-train rows (two independent computations agree): max |Δmean| = 74.41 (tcp.len: 120.15 vs 45.75), max |Δscale| = 188.10 (tcp.len: 365.99 vs 221.56). The processed arrays are internally self-consistent with the saved (mis-fitted) scaler (transform diff ≤ 7.71e-06), but the fit statistics themselves do not match the data. Downstream model training would therefore use mis-scaled features.
- Reproducibility: PASS WITH LIMITATION (determinism verified from saved manifests + script inspection; full pipeline re-run not performed per the read-only rule).
- Implementation safety: PASS (read-only, deterministic seed 42, no training/model keywords in Task 6D scripts).

**Overall audit verdict: BLOCKED** — one blocking finding (`train_only_scaler`).  
**Task 6E can NOT safely begin.** The scaler discrepancy must be resolved (refit the scaler over known-train rows only, re-derive the processed arrays, and re-run this audit) before any Task 6E work that consumes these artifacts.

---

## Method (nothing trusted from Task 6D's own verification)

1. **Dataset hash:** SHA-256 streamed over the original CSV in 1 MiB blocks.
2. **Artifact inventory:** all 32 expected Task 6D artifacts checked for existence and hashed (read-only record).
3. **Taxonomy:** loaded independently from `experiments/dnn_edgeiiot_protocol_verification/verified_class_taxonomy.csv`: 12 known classes (indices 0–11), Uploading → 12, MITM + Fingerprinting excluded (−1).
4. **Single CSV pass (labels + features):** 2,219,201 rows streamed in 100k-row chunks (`dtype=str`). Independently checked CSV labels vs manifest labels, CSV-derived encoded labels vs manifest encoded labels, missing feature values per partition, and accumulated per-feature count/mean/M2 for known-train rows only via the numerically stable Chan et al. parallel algorithm (independent scaler recomputation).
5. **Partition accounting:** actual partition counts vs expected; per-row attack-class → partition-code agreement; violation sampling.
6. **Feature/label arrays:** loaded each saved `X_*.npy` / `y_*.npy`; compared shape, dtype, finiteness, label domain, and label order against the independently accumulated CSV labels (in global row order within each partition). Held-out Uploading manifest checked for class/label/content and row-set equality with the held-out partition.
7. **Duplicate-group integrity:** SHA-256 recomputed independently over all 61 non-label columns (CSV header order, `\x1f` delimiter, UTF-8, `fillna('')`) for all 2,219,201 rows; duplicate groups enumerated from the manifest and checked single-label/single-partition; group manifest coverage summed to N.
8. **Scaler verification:** loaded saved `scaler.joblib`; compared `n_samples_seen_`, feature names, feature count; compared saved mean/scale against the independent Chan accumulation; re-transformed each active partition with the saved scaler and compared against saved arrays.
9. **Implementation safety:** read-only source inspection of the three Task 6D scripts for training/model keywords, seed-42 determinism evidence, output-path scoping, and manifest re-read hash stability.
10. Verdict rules applied strictly; `train_only_scaler` additionally requires the independent fit statistics to match the saved scaler within 1e-6 relative tolerance.

---

## Phase results

### Phase 1 — source and artifact integrity

| Check | Result |
|---|---|
| Dataset SHA-256 | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — matches frozen expected |
| Expected artifacts present | 32/32 |
| Manifest rows | 2,219,201 |
| Manifest dense 0..N-1 | True |
| Taxonomy | 12 known (0–11), Uploading → 12, excluded {MITM, Fingerprinting} |

Verdict: **PASS** (`source_integrity_audit.json`)

### Phase 2 — partition accounting (independently recomputed from CSV)

| Partition | Code | Expected | Actual | Match |
|---|---:|---|---|---|
| known_train | 0 | 1,525,545 | 1,525,545 | True |
| known_val | 1 | 326,901 | 326,901 | True |
| known_test | 2 | 326,906 | 326,906 | True |
| unknown_val (Uploading) | 3 | 5,645 | 5,645 | True |
| unknown_test (Uploading) | 4 | 5,645 | 5,645 | True |
| held_out_unknown (Uploading) | 5 | 26,344 | 26,344 | True |
| excluded_mitm (MITM) | 6 | 1,214 | 1,214 | True |
| excluded_fingerprinting | 7 | 1,001 | 1,001 | True |
| **Total** | | **2,219,201** | **2,219,201** | |

- Uploading in training: 0 (withheld from training, as required for open-set evaluation).
- All 12 known classes present in training.
- MITM/Fingerprinting rows: 0 outside their excluded partitions.
- Label index 12 in known-training rows: 0; encoded −1 rows in active partitions: 0.
- Per-row label↔partition agreement over all 2,219,201 rows: **0 violations**.

Verdict: **PASS** (`partition_accounting_audit.csv`)

### Class × partition reconciliation (independent, from CSV + manifest)

| Class | Train | Val | Test | Unk. val | Unk. test | Held-out | Excl. MITM | Excl. FP | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Backdoor | 17,403 | 3,729 | 3,730 | 0 | 0 | 0 | 0 | 0 | 24,862 |
| DDoS_HTTP | 34,938 | 7,487 | 7,486 | 0 | 0 | 0 | 0 | 0 | 49,911 |
| DDoS_ICMP | 81,505 | 17,465 | 17,466 | 0 | 0 | 0 | 0 | 0 | 116,436 |
| DDoS_TCP | 35,043 | 7,509 | 7,510 | 0 | 0 | 0 | 0 | 0 | 50,062 |
| DDoS_UDP | 85,098 | 18,235 | 18,235 | 0 | 0 | 0 | 0 | 0 | 121,568 |
| Normal | 1,130,950 | 242,346 | 242,347 | 0 | 0 | 0 | 0 | 0 | 1,615,643 |
| Password | 35,107 | 7,523 | 7,523 | 0 | 0 | 0 | 0 | 0 | 50,153 |
| Port_Scanning | 15,795 | 3,385 | 3,384 | 0 | 0 | 0 | 0 | 0 | 22,564 |
| Ransomware | 7,647 | 1,639 | 1,639 | 0 | 0 | 0 | 0 | 0 | 10,925 |
| SQL_injection | 35,842 | 7,680 | 7,681 | 0 | 0 | 0 | 0 | 0 | 51,203 |
| Vulnerability_scanner | 35,077 | 7,516 | 7,517 | 0 | 0 | 0 | 0 | 0 | 50,110 |
| XSS | 11,140 | 2,387 | 2,388 | 0 | 0 | 0 | 0 | 0 | 15,915 |
| Uploading | 0 | 0 | 0 | 5,645 | 5,645 | 26,344 | 0 | 0 | 37,634 |
| Fingerprinting | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1,001 | 1,001 |
| MITM | 0 | 0 | 0 | 0 | 0 | 0 | 1,214 | 0 | 1,214 |
| **TOTAL** | 1,525,545 | 326,901 | 326,906 | 5,645 | 5,645 | 26,344 | 1,214 | 1,001 | 2,219,201 |

Note: Normal is 74.1% of training (1,130,950 / 1,525,545); smallest train class is Ransomware (7,647).

Verdict: **PASS** (`class_partition_reconciliation.csv`, part of `label_encoding_audit.json`)

### Phase 3 — duplicate-group integrity (independent hash recomputation)

| Check | Result |
|---|---|
| Unique row-hashes | 2,218,386 (expected 2,218,386) |
| Duplicate groups | 8 (expected 8) |
| Rows in duplicate groups | 823 (expected 823) |
| Computed hash matches manifest group_hash | True |
| Hash mismatches | 0 |
| Groups spanning partitions | 0 |
| Conflicting-label duplicate groups | 0 |
| Duplicate group detail | 7 MITM groups (480+155+120+58+4+2+2 = 821 rows) all in `excluded_mitm`; 1 DDoS_UDP group (2 rows) in `known_train`; every group single-label and single-partition |

Verdict: **PASS** (`duplicate_group_integrity_audit.json`)

### Phase 4 — feature/label array verification

| Partition | X shape | dtype | y shape | dtype | Finite | Label range | Order vs CSV mismatches |
|---|---|---|---|---|---|---|---|
| known_train | (1,525,545, 3) | float32 | (1,525,545,) | int64 | true | 0–11 | 0 |
| known_val | (326,901, 3) | float32 | (326,901,) | int64 | true | 0–11 | 0 |
| known_test | (326,906, 3) | float32 | (326,906,) | int64 | true | 0–11 | 0 |
| unknown_val | (5,645, 3) | float32 | (5,645,) | int64 | true | 12 | 0 |
| unknown_test | (5,645, 3) | float32 | (5,645,) | int64 | true | 12 | 0 |

Feature order frozen: `tcp.len`, `http.content_length`, `mqtt.hdrflags`. Held-out Uploading manifest: 26,344 rows, all class Uploading, all encoded 12, row set equals held-out partition exactly.

Verdict: **PASS** (`feature_array_audit.json`)

### Phase 5 — label encoding

- manifest encoded_label vs CSV-derived labels: **0 mismatches**.
- CSV Attack_type vs manifest attack_type: **0 mismatches**.
- Held-out manifest vs held-out partition: exact match (26,344 rows).
- All 12 known classes in training.

Verdict: **PASS** (`label_encoding_audit.json`)

### Phase 5b — train-only scaler independent verification ⇒ BLOCKED

| Check | Result |
|---|---|
| Scaler class | sklearn StandardScaler (with_mean=True, with_std=True, ddof=0) |
| Feature names | match (`tcp.len`, `http.content_length`, `mqtt.hdrflags`) |
| n_features_in_ | 3 (expected 3) |
| n_samples_seen_ | 1,525,545 — matches known-train count |
| Independent fit count | 1,525,545 — matches |
| **Independent mean vs saved mean** | **MISMATCH** (max |Δmean| = 74.41) |
| **Independent scale vs saved scale** | **MISMATCH** (max |Δscale| = 188.10) |
| Transform self-consistency (saved scaler × saved arrays) | ≤ 7.71e-06 across all 5 partitions |

Independent recomputation of the fit over known-train rows (two methods, both agree):

| Feature | Independent mean | Saved mean | Δmean | Independent scale | Saved scale | Δscale |
|---|---:|---:|---:|---:|---:|---:|
| tcp.len | 120.1516 | 45.7451 | 74.4066 | 365.9926 | 221.5577 | 144.4349 |
| http.content_length | 4.9173 | 45.7048 | 40.7875 | 110.4842 | 231.5629 | 121.0787 |
| mqtt.hdrflags | 12.1941 | 45.8132 | 33.6191 | 43.5789 | 231.6812 | 188.1023 |

Interpretation: `n_samples_seen_` and the count guard are consistent with a fit over the 1,525,545 known-train rows, but the saved mean/scale statistics do **not** correspond to those rows. The processed arrays are mutually self-consistent with the saved (mis-fitted) scaler object, so Task 6D's own checks cannot detect this. The provenance of the saved statistics is indeterminable from the read-only artifacts; they match none of the natural row subsets (known-train, all rows, any partition grouping, excluded-only, unknown-only) tested during diagnosis.

**Consequence:** downstream Task 6E model training would consume features scaled with incorrect statistics (features not zero-centered / unit-variance as intended).

Required remediation (outside this read-only audit): refit `StandardScaler` over known-train rows only, re-save `scaler.joblib`, re-derive the five processed arrays with the corrected scaler, then re-run this audit. Until then, **Task 6D preprocessing artifacts should not be consumed by Task 6E.**

Verdict: **BLOCKED** (`scaler_independent_verification.json`)

### Phase 6 — implementation safety

- Scripts inspected: `run_task6d_partitioning.py`, `run_task6d_preprocessing.py`, `task6d_lib.py` (32 KB total).
- No torch/tensorflow/keras/KMeans/.fit/optimizer/scheduler/checkpoint/threshold/inference keywords outside the documented sklearn StandardScaler use.
- Seed 42 hardcoded; group-aware stratified split via `random.Random(seed)` with whole-group assignment; `Uploading` withheld from training by construction; scaler fit on `known_train` rows only; `os.remove(temp_map_path)` after pass 2 (no temp files remain).
- All output paths resolve under `experiments/dnn_edgeiiot_task6d/`; manifest re-read hash stable across two reads.

Verdict: **PASS** (`implementation_safety_audit.md`)

---

## Reproducibility

PASS WITH LIMITATION — determinism evidenced from saved manifests (dense row index, stable manifest SHA-256 on re-read) and script inspection (seed 42, deterministic group hash, single scaler fit). A full pipeline re-run was **not** performed, per the Task 6D.1 read-only rule. Note: audit environment loads the saved scaler under sklearn 1.5.2 while it was saved under 1.9.1 (an `InconsistentVersionWarning` is emitted on unpickle); this affects forward compatibility only — unpickling restores the stored attributes unchanged — and does not explain the mean/scale discrepancy above.

---

## Final verdict

| Verdict item | Result |
|---|---|
| source_integrity | PASS |
| partition_accounting | PASS |
| class_allocation | PASS |
| duplicate_group_integrity | PASS |
| feature_arrays | PASS |
| label_encoding | PASS |
| train_only_scaler | **BLOCKED** |
| reproducibility | PASS WITH LIMITATION |
| artifact_provenance | PASS |
| implementation_safety | PASS |

**OVERALL: BLOCKED** — blocking finding: `train_only_scaler`.

**Task 6E can NOT safely begin.** The train-set StandardScaler statistics saved in `experiments/dnn_edgeiiot_task6d/scaler/scaler.joblib` do not match an independent fit over the known-train rows (max |Δmean| = 74.41, max |Δscale| = 188.10). All partitioning, allocation, grouping, array, and encoding properties verified PASS; only the scaler fit statistics fail independent verification. Resolve the scaler discrepancy (refit on known-train rows only, re-process arrays, re-audit) before any Task 6E work, then seek explicit approval to proceed.

---

## Audit deliverables

| # | Path | Type |
|---|---|---|
| 1 | `experiments/dnn_edgeiiot_task6d1_independent_audit/audit_task6d1.py` | Python — independent audit script |
| 2 | `experiments/dnn_edgeiiot_task6d1_independent_audit/source_integrity_audit.json` | JSON — dataset hash + artifact inventory |
| 3 | `experiments/dnn_edgeiiot_task6d1_independent_audit/partition_accounting_audit.csv` | CSV — per-partition expected vs actual counts |
| 4 | `experiments/dnn_edgeiiot_task6d1_independent_audit/class_partition_reconciliation.csv` | CSV — class × partition matrix from CSV + manifest |
| 5 | `experiments/dnn_edgeiiot_task6d1_independent_audit/duplicate_group_integrity_audit.json` | JSON — independent hash recomputation + 8 duplicate groups |
| 6 | `experiments/dnn_edgeiiot_task6d1_independent_audit/feature_array_audit.json` | JSON — array shape/dtype/finiteness/order checks |
| 7 | `experiments/dnn_edgeiiot_task6d1_independent_audit/label_encoding_audit.json` | JSON — label mismatch counts + held-out manifest checks |
| 8 | `experiments/dnn_edgeiiot_task6d1_independent_audit/scaler_independent_verification.json` | JSON — scaler fit statistics vs saved (BLOCKED finding) |
| 9 | `experiments/dnn_edgeiiot_task6d1_independent_audit/implementation_safety_audit.md` | MD — read-only source inspection + determinism evidence |
| 10 | `experiments/dnn_edgeiiot_task6d1_independent_audit/final_audit_manifest.json` | JSON — artifact hashes + audit output inventory |
| 11 | `experiments/dnn_edgeiiot_task6d1_independent_audit/audit_results.json` | JSON — consolidated phase results + verdicts |
| 12 | `experiments/dnn_edgeiiot_task6d1_independent_audit/audit_run.log` | Log — full timed audit run |
| 13 | `reports/task6d1_independent_partition_preprocessing_audit.md` | MD — this report |

---

## Read-only attestation

The audit script writes **only** under `experiments/dnn_edgeiiot_task6d1_independent_audit/`. The dataset, all Task 6D artifacts, and all Task 6A–6C.3 artifacts were opened read-only. No partitions were regenerated, no scaler was refit, and no arrays were rewritten. Per the Task 6D.1 instructions: **STOP — await explicit user approval before Task 6E or any model-related work.**
