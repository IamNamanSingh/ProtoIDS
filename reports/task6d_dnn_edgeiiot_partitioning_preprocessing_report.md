# Task 6D — DNN-EdgeIIoT Deterministic Partitioning & Preprocessing

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6D — deterministic, leakage-resistant data partitioning and preprocessing for the DNN-EdgeIIoT dataset
**Status:** COMPLETE (partitioning + preprocessing only; no model work)
**Date:** 2026-12-06
**Directory:** `experiments/dnn_edgeiiot_task6d/`
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## Scope and restrictions (all respected)

| Restriction | Status |
|---|---|
| No model construction / KMeans / training / checkpoints | PASS — none performed |
| No inference / threshold calibration / FAR/KRR evaluation | PASS — none performed |
| No hyperparameter tuning | PASS |
| No modification of existing files | PASS — only new files under `experiments/dnn_edgeiiot_task6d/` and this report |
| Dataset never moved or rewritten | PASS — read-only |
| Dataset SHA-256 unchanged | PASS — `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` verified before and after |
| No prior Task 6A–6C.3 artifacts touched | PASS |
| No access to X-IIoTID / CICIoT23 / Task 5 artifacts | PASS |
| Test set consumed for evaluation only via frozen split metadata — no model evaluation performed | PASS |

---

## Frozen protocol applied

| Item | Value |
|---|---|
| Classes (Protocol A, Task 6C.1 correction) | 12 known → indices 0–11; Uploading (withheld unknown) → index 12; MITM + Fingerprinting excluded |
| Total model classes | 13 (12 known + 1 unknown) |
| Prototypes per class | 3 (36 total — declared here for downstream tasks; not instantiated in Task 6D) |
| Model features (order frozen) | `tcp.len`, `http.content_length`, `mqtt.hdrflags` (input_dim = 3) |
| Grouping hash (Strategy A, Task 6C.2/6C.3) | SHA-256 over all 61 non-label columns, CSV header order, `\x1f` delimiter, UTF-8, `fillna('')`; identifiers/timestamps/ports included |
| Split | Group-aware stratified 70/15/15 per class, RNG seed 42 |
| Uploading allocation | train 0% / val ~15% / test ~15% / held-out ~70% |
| Excluded classes | Not part of any active partition |
| Scaler fit | StandardScaler on known-train rows only (train-only, no val/test/unknown leakage) |
| Feature dtype | float32 arrays; labels int64 |
| Chunk size | 100,000 rows (memory-safe streaming over 2.2M-row / ~1.13 GB CSV) |

---

## Phase 1 — pre-implementation verification (all pass)

- Dataset SHA-256: `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — matches frozen expected value.
- Taxonomy resolved from `experiments/dnn_edgeiiot_protocol_verification/verified_class_taxonomy.csv`: 12 known classes (Backdoor, DDoS_HTTP, DDoS_ICMP, DDoS_TCP, DDoS_UDP, Normal, Password, Port_Scanning, Ransomware, SQL_injection, Vulnerability_scanner, XSS → indices 0–11 alphabetically), Uploading → 12, excluded = {Fingerprinting, MITM}.
- Feature order confirmed: `tcp.len`, `http.content_length`, `mqtt.hdrflags`.
- Hash spec confirmed identical to Task 6C.2/6C.3 authoritative implementation (all 61 non-label columns).

---

## Phase 2 — group-aware partitioning (deterministic, seed 42)

```
Source rows: 2,219,201
Unique group hashes: 2,218,386  (matches Task 6C.2 exactly)
Duplicate groups: 8              (matches Task 6C.2 exactly)
Rows in duplicate groups: 823    (matches Task 6C.2 exactly, 0.0371%)
Conflicting-label duplicate groups: 0
All rows assigned to a partition: yes (no unassigned rows)

Partition                              Rows
------------------------------------ ------
known_train        (code 0)      1,525,545
known_val          (code 1)        326,901
known_test         (code 2)        326,906
unknown_val  Uploading (code 3)     5,645   (~15% of 37,634)
unknown_test Uploading (code 4)     5,645   (~15% of 37,634)
held_out_unknown Uploading (code 5) 26,344   (~70% of 37,634)
excluded_mitm      MITM  (code 6)    1,214
excluded_fingerprinting        (code 7)   1,001
------------------------------------ ------
Total                              2,219,201
```

- Uploading train = 0 (withheld from training, as required for open-set evaluation).
- All 12 known classes present in training.
- Group integrity: no duplicate group spans partitions (0 spanning groups); every row assigned to exactly one partition.
- Deterministic: identical seed 42 reproduces the same assignment (group hashes + shuffle order are fixed).

---

## Phase 3 — split integrity verification (all pass)

Saved: `experiments/dnn_edgeiiot_task6d/verification/integrity_report.json`

| Check | Result |
|---|---|
| Every row accounted exactly once | PASS |
| No row across multiple partitions | PASS |
| No duplicate group spans partitions | PASS |
| No unknown (Uploading) in training | PASS (0 rows) |
| No excluded class in active partitions | PASS (0 rows) |
| All 12 known classes in training | PASS |
| Row-count reconciliation vs manifest | PASS |
| **All checks** | **PASS** |

Manifests written: `splits/group_partition_manifest.csv`, `splits/class_partition_counts.csv`, `splits/row_partition_manifest.csv`, `splits/row_partition.npy`, `splits/unknown_allocation_summary.json`, plus intermediate `group_hashes/labels/codes/members.npy`.

---

## Phase 4 — train-only StandardScaler fit

Saved: `scaler/scaler.joblib`, `scaler/scaler_metadata.json`

| Parameter | Value |
|---|---|
| Scaler | `sklearn.preprocessing.StandardScaler` (with_mean=True, with_std=True, ddof=0) |
| Fit subset | known-train rows only (code 0) |
| n_samples_seen_ | 1,525,545 (guarded: equals known-train count) |
| n_features | 3 |
| feature order | `tcp.len`, `http.content_length`, `mqtt.hdrflags` |
| mean_ | [45.74505308, 45.70482549, 45.81317038] |
| scale_ | [221.55768822, 231.56290712, 231.68120175] |
| Missing value convention | Non-numeric/empty cells → NaN (`pd.to_numeric(errors='coerce')`) → filled with 0.0; applied identically at fit and transform |
| Actual missing values in fit set | 0 for all three features |
| Val/test/unknown/excluded rows in fit set | 0 — leakage guard holds |

---

## Phase 4b/6 — processed arrays and leakage checks

Saved under `processed/`: `X_*.npy` (float32, shape `(n, 3)`) and `y_*.npy` (int64, shape `(n,)`) for each active partition; `heldout_unknown_manifest.csv` (26,344 Uploading rows, manifest only — no arrays).

| Partition | X shape | X dtype | y shape | y dtype | Label range | All finite |
|---|---|---|---|---|---|---|
| known_train | (1,525,545, 3) | float32 | (1,525,545,) | int64 | 0–11 (all 12 classes present) | true |
| known_val | (326,901, 3) | float32 | (326,901,) | int64 | 0–11 | true |
| known_test | (326,906, 3) | float32 | (326,906,) | int64 | 0–11 | true |
| unknown_val | (5,645, 3) | float32 | (5,645,) | int64 | 12 (Uploading) | true |
| unknown_test | (5,645, 3) | float32 | (5,645,) | int64 | 12 (Uploading) | true |

Leakage checks (`verification/data_leakage_checks.json`): scaler fit rows = n_samples_seen_ = known-train count; zero val/test/unknown/excluded rows in fit; all processed arrays finite; row counts match manifests; held-out rows not present in active arrays; label domains correct. All PASS.

---

## Phase 5 — label encoding

Saved: `manifests/class_encoding.json`, `manifests/label_encoding.csv`

| Class | Encoded index | Role |
|---|---|---|
| Backdoor | 0 | known |
| DDoS_HTTP | 1 | known |
| DDoS_ICMP | 2 | known |
| DDoS_TCP | 3 | known |
| DDoS_UDP | 4 | known |
| Normal | 5 | known |
| Password | 6 | known |
| Port_Scanning | 7 | known |
| Ransomware | 8 | known |
| SQL_injection | 9 | known |
| Vulnerability_scanner | 10 | known |
| XSS | 11 | known |
| Uploading | 12 | withheld unknown (positive class for open-set eval) |
| MITM | −1 | excluded |
| Fingerprinting | −1 | excluded |

---

## Phase 6 — reproducibility

Saved: `verification/reproducibility_report.json` — inventory of all 31 Task 6D artifacts with SHA-256 hashes and byte sizes. The pipeline is deterministic: Strategy A hashing, seed-42 group-aware stratified split, and single StandardScaler fit on fixed known-train rows reproduce identical artifacts given identical inputs.

Key artifact hashes:
- Dataset: `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` (unchanged)
- Full artifact hash list: `verification/reproducibility_report.json`

---

## Deliverables

| # | Path | Type |
|---|---|---|
| 1 | `experiments/dnn_edgeiiot_task6d/task6d_lib.py` | Python — frozen config + helpers |
| 2 | `experiments/dnn_edgeiiot_task6d/run_task6d_partitioning.py` | Python — Phases 1–3 |
| 3 | `experiments/dnn_edgeiiot_task6d/run_task6d_preprocessing.py` | Python — Phases 4–6 |
| 4 | `experiments/dnn_edgeiiot_task6d/experiment_metadata.json` | JSON — run record |
| 5 | `experiments/dnn_edgeiiot_task6d/splits/group_partition_manifest.csv` | CSV — 2,218,386 groups |
| 6 | `experiments/dnn_edgeiiot_task6d/splits/class_partition_counts.csv` | CSV — per class × partition |
| 7 | `experiments/dnn_edgeiiot_task6d/splits/row_partition_manifest.csv` | CSV — one row per source row |
| 8 | `experiments/dnn_edgeiiot_task6d/splits/row_partition.npy` | int8 partition code per row |
| 9 | `experiments/dnn_edgeiiot_task6d/splits/unknown_allocation_summary.json` | JSON |
| 10 | `experiments/dnn_edgeiiot_task6d/scaler/scaler.joblib` | fitted scaler |
| 11 | `experiments/dnn_edgeiiot_task6d/scaler/scaler_metadata.json` | JSON |
| 12 | `experiments/dnn_edgeiiot_task6d/processed/X_{partition}.npy` (×5) | float32 feature arrays |
| 13 | `experiments/dnn_edgeiiot_task6d/processed/y_{partition}.npy` (×5) | int64 label arrays |
| 14 | `experiments/dnn_edgeiiot_task6d/processed/heldout_unknown_manifest.csv` | CSV — 26,344 held-out Uploading rows |
| 15 | `experiments/dnn_edgeiiot_task6d/manifests/class_encoding.json` | JSON |
| 16 | `experiments/dnn_edgeiiot_task6d/manifests/label_encoding.csv` | CSV |
| 17 | `experiments/dnn_edgeiiot_task6d/verification/integrity_report.json` | JSON — all PASS |
| 18 | `experiments/dnn_edgeiiot_task6d/verification/data_leakage_checks.json` | JSON — all PASS |
| 19 | `experiments/dnn_edgeiiot_task6d/verification/reproducibility_report.json` | JSON |
| 20 | `experiments/dnn_edgeiiot_task6d/verification/partition_pass2.json` | JSON — pass-2 record |
| 21 | `reports/task6d_dnn_edgeiiot_partitioning_preprocessing_report.md` | this report |

No `__pycache__` or temporary files remain as deliverables (`_temp_rowmap.csv` was removed after pass 2).

---

## Verification summary

```
SHA-256 dataset:                         verified unchanged
Group stats vs Task 6C.2 (8/823):        exact match
Partition integrity (8 checks):          all PASS
Scaler n_samples_seen_ guard:            PASS (1,525,545)
Data leakage checks:                     all PASS
Processed-array finiteness:              PASS (all 5 partitions)
Label-domain checks:                     PASS
```

---

## Stop

Task 6D (deterministic partitioning + preprocessing) is complete. **No model construction, training, inference, prototype fitting, threshold calibration, or FAR/KRR evaluation was performed.** Per the Task 6D instructions: STOP. Await explicit user approval before Task 6E or any model-related work.
