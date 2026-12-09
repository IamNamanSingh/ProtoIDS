# Task 6A — DNN-EdgeIIoT Dataset Isolation & Initial Audit (read-only)

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6A — safely isolate the DNN-EdgeIIoT dataset for future work without disturbing completed CICIoT2023 work
**Status:** COMPLETE — Phases 1–5 finished; stopped after audit per stopping rule. No preprocessing, training, or inference performed.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## 1. Purpose

Isolate the DNN-EdgeIIoT CSV for future work (never disturbing the completed CICIoT2023/ProtoIDS work) and perform a read-only, chunked initial audit plus a compatibility assessment against the ProtoIDS input schema (41 numeric features, 31 known classes + unknown, 32-D embeddings, 3 prototypes/class, cosine distance, frozen threshold).

**Hard restrictions respected (all phases):**
- Never move the original CSV — copy only
- Original file never opened for write; read-only
- Never load the full 1.13 GB file into memory (chunksize = 100,000 rows)
- No model training, no inference/evaluation, no scaler/encoder/prototype fitting
- No train/validation/test split created
- No source code, artifact, or existing experiment modified

---

## 2. Phase summary

| Phase | Action | Status |
|---|---|---|
| Phase 1 | Project inventory + safety baseline | COMPLETE |
| Phase 2 | Conservative cleanup (`src/protoids/__pycache__` removed — disposable bytecode outside protected dirs) | COMPLETE |
| Phase 3 | Copy original CSV to `datasets/DNN-EdgeIIoT/` (never move); hash-verify bitwise identity | COMPLETE |
| Phase 4 | Chunked read-only audit of the full CSV (2,219,201 rows × 63 columns) | COMPLETE |
| Phase 5 | Compatibility assessment vs ProtoIDS 41-feature input schema | COMPLETE |

**Stopping rule:** Task 6A stops after the audit. No preprocessing, splitting, scaling, training, or inference will be performed without explicit user approval.

---

## 3. Deliverables

| Path | Contents |
|---|---|
| `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` | Bitwise-identical copy of the original CSV (1,217,413,981 bytes) |
| `experiments/dnn_edgeiiot_initial_audit/audit_dataset.py` | Chunked audit script (read-only) |
| `experiments/dnn_edgeiiot_initial_audit/dataset_inventory.json` | File inventory + hash verification |
| `experiments/dnn_edgeiiot_initial_audit/dataset_schema_report.json` | Columns, dtypes, label candidates, leakage candidates, row samples |
| `experiments/dnn_edgeiiot_initial_audit/class_distribution_label.csv` | `Attack_label` value counts |
| `experiments/dnn_edgeiiot_initial_audit/class_distribution_type.csv` | `Attack_type` value counts |
| `experiments/dnn_edgeiiot_initial_audit/feature_statistics.csv` | Per-column missing, inf, min/max, mean, std, constant flags, unique samples |
| `experiments/dnn_edgeiiot_initial_audit/compatibility_assessment.md` | Phase 5 ProtoIDS compatibility assessment |
| `experiments/dnn_edgeiiot_initial_audit/verification_manifest.json` | Operations performed / not performed, output inventory |
| `reports/task6a_dnn_edgeiiot_initial_audit.md` | This report |

---

## 4. Item 1 — File inventory & hash verification (integrity)

The copy at `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` was produced by copying (never moving)
`DNN-EdgeIIoT-dataset.csv/DNN-EdgeIIoT-dataset.csv`.

| Property | Value |
|---|---|
| Original path | `DNN-EdgeIIoT-dataset.csv/DNN-EdgeIIoT-dataset.csv` |
| Copy path | `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` |
| Original SHA-256 | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` |
| Copy SHA-256 | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` |
| Original size | 1,217,413,981 bytes |
| Copy size | 1,217,413,981 bytes |
| Hashes match | YES |
| Bitwise identical | YES |
| Original unchanged | YES (read-only access) |

---

## 5. Item 2 — Schema profile

| Property | Value |
|---|---|
| Total columns | 63 |
| Total rows | 2,219,201 |
| File size | ~1.13 GB (1,217,413,981 bytes) |
| Numeric-typed columns | 52 (incl. `Attack_label` int64) |
| Object / non-numeric columns | 11 (`frame.time`, `ip.src_host`, `ip.dst_host`, `arp.dst.proto_ipv4`, `arp.src.proto_ipv4`, `tcp.options`, `tcp.payload`, `mqtt.conack.flags`, `mqtt.msg`, `mqtt.protoname`, `mqtt.topic`) |
| Label columns | `Attack_label` (int64, binary 0/1), `Attack_type` (object, 15 classes) |
| First-row sample | `frame.time=" 2021 11:44:10.081753000 "`, `ip.src_host="192.168.0.128"`, `ip.dst_host="192.168.0.101"`, …, `Attack_label=0`, `Attack_type="Normal"` |

Full column list and dtypes: `experiments/dnn_edgeiiot_initial_audit/dataset_schema_report.json`.

---

## 6. Item 3 — Class distribution

### `Attack_label` (binary)

| Value | Meaning | Count | % of rows |
|---|---|---|---|
| 0 | Normal | 1,615,643 | 72.80% |
| 1 | Attack | 603,558 | 27.20% |
| **Total** | | **2,219,201** | **100.00%** |

### `Attack_type` (multiclass, 15 classes)

| Class | Count | % of rows |
|---|---|---|
| Normal | 1,615,643 | 72.80% |
| DDoS_UDP | 121,568 | 5.48% |
| DDoS_ICMP | 116,436 | 5.25% |
| SQL_injection | 51,203 | 2.31% |
| Password | 50,153 | 2.26% |
| Vulnerability_scanner | 50,110 | 2.26% |
| DDoS_TCP | 50,062 | 2.26% |
| DDoS_HTTP | 49,911 | 2.25% |
| Uploading | 37,634 | 1.70% |
| Backdoor | 24,862 | 1.12% |
| Port_Scanning | 22,564 | 1.02% |
| XSS | 15,915 | 0.72% |
| Ransomware | 10,925 | 0.49% |
| MITM | 1,214 | 0.05% |
| Fingerprinting | 1,001 | 0.05% |
| **Total** | **2,219,201** | **100.00%** |

`Attack_label == 0` ↔ `Attack_type == "Normal"` exactly (1,615,643 rows); `Attack_label == 1` covers all 14 attack families (603,558 rows).

**Observation:** severe class imbalance — Normal is 72.8%; the five rarest classes (Fingerprinting, MITM, Ransomware, XSS, Backdoor) are each ≤1.12%. Consistent bookkeeping: `Attack_label` count for value 1 equals the sum of all 14 attack-family counts (603,558).

---

## 7. Item 4 — Missing values, infinite values, duplicates

- **Missing values:** 0 columns have any missing values — every column fully populated across all 2,219,201 rows.
- **Infinite values:** 0 columns contain `inf` — no numeric infinities anywhere.
- **Duplicate rows:**
  - Exact within-chunk duplicates: **819 rows**
  - Cross-chunk approximate duplicates: **807 rows detected** (the 2M unique-row tracking cap was hit during the single pass, so this is a lower bound; the true cross-chunk duplicate count may be higher)
- No missing/inf imputation is required by this audit; duplicate handling would be a preprocessing decision for future work.

---

## 8. Item 5 — Constant / near-constant features

Of the 61 feature columns (excluding the 2 label columns):

| Category | Count | Examples |
|---|---|---|
| Constant (min == max) | 18 | `icmp.unused`, `http.tls_port`, `tcp.options`, `tcp.payload`, `dns.qry.type`, `dns.msg_decoded_as`, `mqtt.conack.flags`, `mqtt.msg`, `mqtt.protoname`, `mqtt.topic` |
| Near-constant (≤2 distinct values) | 15 additional | `arp.hw.size`, `http.response`, `tcp.connection.fin/rst/syn/synack`, `dns.qry.name.len`, `dns.retransmit_request`, `mqtt.conflag.cleansess`, `mqtt.proto_len`, `mqtt.topic_len`, `mqtt.ver`, `Attack_label` |
| **Constant or near-constant (any feature)** | **33** | — |

33 of 61 feature columns carry little or no variance and would not contribute to a ProtoIDS-style encoder.

---

## 9. Item 6 — Numeric ranges & descriptive statistics

Per-column min/max/mean/std were accumulated chunk-by-chunk (Welford-style sum/sum-of-squares) and written to `feature_statistics.csv`. Notable ranges:

| Column | Min | Max | Mean | Notes |
|---|---|---|---|---|
| `tcp.ack` | 0 | 3,949,528,703 | 2.28e7 | 32-bit sequence/ack space |
| `tcp.ack_raw` | 0 | 4,294,947,151 | 1.57e9 | near uint32 range |
| `tcp.seq` | 0 | 4,294,967,019 | 8.7e6 | near uint32 range |
| `tcp.dstport` / `tcp.srcport` | 0 | 65,535 | ~26k | full port space |
| `udp.port` | 0 | 60,976 | 28.7 | |
| `icmp.checksum` | 0 | 65,533 | 1,730 | |
| `tcp.len` | 0 | 65,228 | 121.4 | |
| `arp.opcode` | 0 | 2 | 0.003 | ARP request/reply/other |
| `http.content_length` | 0 | 83,655 | 4.8 | |

Several columns parsed as `float64` hold non-numeric semantics (e.g. `http.request.method` contains `GET`/`POST` strings; `dns.qry.name.len` contains domain names such as `raspberrypi.local`), so column names alone are unreliable for feature selection — domain inspection would be needed.

---

## 10. Item 7 — Identifier / timestamp / IP / leakage columns

35 feature columns are name-matched identifier / leakage candidates (37 including the 2 label columns):

`frame.time`, `ip.src_host`, `ip.dst_host`, `arp.dst.proto_ipv4`, `arp.src.proto_ipv4`, `icmp.checksum`, `icmp.seq_le`, `icmp.transmit_timestamp`, `http.request.uri.query`, `http.referer`, `http.request.full_uri`, `http.tls_port`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `tcp.connection.synack`, `tcp.dstport`, `tcp.flags.ack`, `tcp.options`, `tcp.payload`, `tcp.seq`, `tcp.srcport`, `udp.port`, `udp.stream`, `udp.time_delta`, `dns.qry.name`, `dns.qry.name.len`, `mqtt.conack.flags`, `mqtt.msg_decoded_as`, `mqtt.msg`, `mqtt.msgtype`, `mqtt.topic`, `mqtt.topic_len`, `mbtcp.trans_id`, `mbtcp.unit_id`

These include per-packet timestamps, src/dst IP addresses, ports, sequence/ack numbers, checksums, DNS query names, MQTT topics and message payloads, and full HTTP URIs — all of which must be **dropped** before any ProtoIDS-style encoding, and would be leakage-dangerous if retained (e.g. timestamps/IPs can correlate with split boundaries).

---

## 11. Item 8 — Memory requirements

| Metric | Estimate |
|---|---|
| File size | 1,217,413,981 bytes (~1,161 MB) |
| Rows × columns | 2,219,201 × 63 |
| Naive full in-memory pandas load | Several GB (object columns store Python strings; header-only inference already shows mixed types) — a full load is not safe on constrained hosts; chunked or dtype-reduced loading is required |
| ProtoIDS-style float32 matrix (41 features × 2,219,201 rows) | ~364 MB |

---

## 12. Item 9 — Compatibility assessment vs ProtoIDS input schema

ProtoIDS contract (CICIoT2023-derived): flat 41-column numeric feature matrix, 31 known classes + unknown class (index 31), encoder input dim 41 → 32-D L2-normalized embedding, 3 prototypes per class (93 vectors), cosine distance `d = 1 − z·p`, frozen threshold `τ = 0.01360210180282595`.

| ProtoIDS requirement | DNN-EdgeIIoT finding | Verdict |
|---|---|---|
| 41 numeric features | 50 numeric-typed feature columns, but only 26 are non-leakage, and 14 of those are constant/near-constant → **≤12 informative** | **FAIL** — ≥29 features short; semantics differ entirely from CICIoT2023 features |
| Single class target | `Attack_label` (binary) or `Attack_type` (15 classes) available | OK for target selection only |
| 31 known classes + 1 unknown | 15 classes (Normal + 14 attack families) | **FAIL** — 15 ≠ 32; no subdivision data; no merging basis defined |
| Unknown-class samples available | None — file is 100% labeled, closed-set | **FAIL** — unknowns would need to be manufactured (class withholding) |
| No identifier/leakage columns | 35 feature-level leakage candidates present | **FAIL** — must all be dropped |
| Clean numeric matrix (no missing/inf/objects) | 0 missing, 0 inf, but 11 object columns + 33 constant/near-constant | **FAIL** — encoding + cleaning required before use |
| Train/val/test split present | None in file | **FAIL** — split design + unknown withholding = future work |

**Compatibility verdict: NOT DIRECTLY COMPATIBLE.** The dataset is safe to hold for future work, but it cannot be ingested into the ProtoIDS pipeline as-is. Gaps: feature count (≤12 vs 41 informative), class count (15 vs 31 known), no unknown samples, 35 leakage columns, no split, and schema semantics unrelated to the CICIoT2023 feature set.

See `experiments/dnn_edgeiiot_initial_audit/compatibility_assessment.md` for the full Phase 5 assessment and the conditional future-work path (requires explicit approval — outside Task 6A scope).

---

## 13. Restriction compliance

| Restriction | Status | Evidence |
|---|---|---|
| Original CSV never moved | PASS | Copy created; source path unchanged |
| Original CSV never written | PASS | Read-only file access; hash identical before/after |
| Full file never loaded into memory | PASS | Audit iterated with chunksize = 100,000 rows |
| No model training | PASS | No ProtoIDS code invoked |
| No inference / evaluation | PASS | No model checkpoint or threshold used |
| No scaler / encoder / prototype fitting | PASS | None performed |
| No train/validation/test split | PASS | None created |
| No source/artifact modification | PASS | No files under `experiments/` (CICIoT2023) or `reports/` (prior tasks) altered; only new Task 6A files written |

---

## 14. PASS/FAIL table

| # | Audit check | Criterion | Result |
|---|---|---|---|
| 1 | File copy integrity | Copy bitwise identical to original (SHA-256 + size) | **PASS** |
| 2 | Original file protection | Original unchanged, read-only, never moved | **PASS** |
| 3 | Memory-safe ingestion | Chunked pass, no full-file load | **PASS** |
| 4 | Audit completeness | Full 2,219,201-row single pass completed | **PASS** |
| 5 | Missing values | All 63 columns fully populated | **PASS** |
| 6 | Infinite values | No `inf` in any column | **PASS** |
| 7 | Label columns | `Attack_label` + `Attack_type` both present | **PASS** |
| 8 | Class mapping to ProtoIDS | 15 classes vs required 31 known + unknown | **FAIL** (gap) |
| 9 | Feature count ≥ 41 numeric | ≤12 informative non-leakage features vs 41 required | **FAIL** (gap) |
| 10 | No leakage columns retained | 35 identifier/leakage feature candidates present | **FAIL** (drop required) |
| 11 | Unknown-class samples present | None (fully labeled closed-set file) | **FAIL** (gap) |
| 12 | Train/val/test split present | None present in file | **FAIL** (future work) |

**Overall:** Audit phase — PASS (dataset isolated and fully profiled read-only). ProtoIDS compatibility — NOT MET without future work (items 8–12). No changes to any existing CICIoT2023/ProtoIDS work were made.

---

## 15. Conclusion & stopping point

Task 6A is complete through Phase 5 (audit + compatibility assessment). The DNN-EdgeIIoT dataset has been isolated as a bitwise-identical, hash-verified, read-only copy and fully profiled. It is **not** directly usable with the ProtoIDS pipeline (fails on feature count, class count, unknown-class availability, leakage columns, and split presence); any future ingestion would require new feature engineering, class mapping, split design, and threshold re-derivation — all outside Task 6A's scope and requiring explicit user approval.

Per the Task 6A stopping rule, work stops here. No preprocessing, training, or inference was performed, and no existing artifact was touched.

**Artifacts:** all new files under `experiments/dnn_edgeiiot_initial_audit/` and this report at `reports/task6a_dnn_edgeiiot_initial_audit.md`. Nothing under `experiments/reproducibility_2026_12_05/` or `final_submission/` was modified.
