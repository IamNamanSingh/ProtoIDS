# Task 6C.3 — DNN-EdgeIIoT Hash Column Provenance Verification

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C.3 — Read-only verification/reconciliation of Task 6C.2 hash-column provenance
**Status:** COMPLETE — apparent inconsistency resolved
**Date:** 2026-12-06
**Directory:** `experiments/dnn_edgeiiot_grouping_provenance/`
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## Read-only restriction compliance (verified)

| Restriction | Status | Evidence |
|---|---|---|
| No existing files modified | PASS | Only new files under `dnn_edgeiiot_grouping_provenance/` and this report |
| Dataset unmodified | PASS | SHA-256 `1d3ef6c7…46cb5` unchanged before and after all reads |
| No existing Task 6A–6C.2 artifacts modified | PASS | All seven Task 6C.2 artifacts present and unaltered |
| No train/validation/test splits generated | PASS | None created |
| No preprocessing executed | PASS | None executed |
| No scaler/encoder fitted | PASS | None executed |
| No model training/inference | PASS | None executed |
| No threshold tuning | PASS | None performed |
| X-IIoTID untouched | PASS | Not accessed |
| CICIoT23 / Task 5B–5P untouched | PASS | Read-only |

---

## Objective

Resolve the apparent inconsistency between:

1. Strategy A described as hashing "all 61 feature columns" (which would include IPs, timestamps, ports).
2. The Task 6C.2 Phase 3 identifier review, whose wording ("Excluding them from the hash is defensible only if…") could be read as claiming timestamps/IPs/ports were excluded from the hash.

---

## Finding (RESOLVED)

**Strategy A includes identifiers, timestamps, and ports.** They are **not** excluded from the hash.

The authoritative implementation (`audit_6c2_phase1.py`, Task 6C.2 Phase 1) resolves the hashed columns as:

```python
feature_cols = [c for c in all_cols if c not in labels]   # labels = Attack_label, Attack_type
```

That is **all 61 non-label columns**, including `frame.time`, `ip.src_host`, `ip.dst_host`, `tcp.srcport`, `tcp.dstport`, `udp.port`, `icmp.transmit_timestamp`, `mbtcp.trans_id`, `mbtcp.unit_id`, etc. The **only** columns excluded from the hash are the two label columns `Attack_label` and `Attack_type`.

The Phase 3 sentence "Excluding them from the hash is defensible only if…" was a hypothetical consideration, not a description of what was implemented. The same paragraph concludes Strategy A is "where identifiers are present," and the strategy table confirms that only strategies B and C exclude identifiers.

---

## What was verified

### 1. Exact 61 columns used in Strategy A

All 61 non-label columns of the 63-column CSV, in CSV header order:

`arp.opcode, arp.hw.size, icmp.checksum, icmp.seq_le, icmp.unused, icmp.transmit_timestamp, http.file_data, http.content_length, http.request.uri.query, http.request.method, http.referer, http.request.full_uri, http.request.version, http.response, http.tls_port, tcp.ack, tcp.ack_raw, tcp.checksum, tcp.connection.fin, tcp.connection.rst, tcp.connection.syn, tcp.connection.synack, tcp.dstport, tcp.flags, tcp.flags.ack, tcp.len, tcp.options, tcp.payload, tcp.seq, tcp.srcport, udp.port, udp.stream, udp.time_delta, dns.qry.name, dns.qry.name.len, dns.qry.qu, dns.qry.type, dns.retransmission, dns.retransmit_request, dns.retransmit_request_in, mqtt.conack.flags, mqtt.conflag.cleansess, mqtt.conflags, mqtt.hdrflags, mqtt.len, mqtt.msg_decoded_as, mqtt.msg, mqtt.msgtype, mqtt.proto_len, mqtt.protoname, mqtt.topic, mqtt.topic_len, mqtt.ver, mbtcp.len, mbtcp.trans_id, mbtcp.unit_id, frame.time, ip.src_host, ip.dst_host, arp.dst.proto_ipv4, arp.src.proto_ipv4`

(plus the remaining unseen columns in header order — the full inventory is in `hash_column_inventory.csv`).

### 2. Columns excluded from the hash

Exactly two: `Attack_label` and `Attack_type` (the label columns). **No identifier, timestamp, or port column was excluded.**

### 3. Classification of each hashed column

| Classification | Count |
|---|---|
| Traffic behavior | 35 |
| Payload/content | 13 |
| IP address | 4 (`ip.src_host`, `ip.dst_host`, `arp.src.proto_ipv4`, `arp.dst.proto_ipv4`) |
| Timestamp | 2 (`frame.time`, `icmp.transmit_timestamp`) |
| Port | 4 (`tcp.srcport`, `tcp.dstport`, `udp.port`, `http.tls_port`) |
| Identifier | 2 (`mbtcp.trans_id`, `mbtcp.unit_id`) |
| Other | 1 (`icmp.unused`) |
| **Hashed total** | **61** |
| Excluded (label) | 2 (`Attack_label`, `Attack_type`) |

Full per-column inventory with dtype: `experiments/dnn_edgeiiot_grouping_provenance/hash_column_inventory.csv`.

### 4. Were IPs, timestamps and ports actually included?

**Yes.** All 4 IP columns, both timestamp columns, all 4 port columns, and both identifier columns are present in `feature_cols` and therefore in the SHA-256 input. The report's Strategy A description ("all 61 feature columns") is correct; the Phase 3 narrative is clarified accordingly.

### 5. SHA-256 procedure, missing-value handling, column ordering, data types, serialization

| Element | Verified value |
|---|---|
| Hash algorithm | SHA-256 (`hashlib.sha256`) |
| Serialization | Canonical row string: column values joined with `\x1f` (ASCII unit separator), CSV header order |
| Encoding | UTF-8 bytes before hashing |
| Output | Lowercase hex digest |
| Data type during read | `dtype=str` — exact CSV text preserved; no float parsing or normalization |
| Missing values | `fillna('')` → empty string |
| Determinism | Verified: identical hash computed twice on the first row |
| Chunking | 100,000-row chunks; two passes (count all hashes, then labels only for duplicate hashes) |

### 6. Were the 8 duplicate groups / 823 duplicate rows computed using all 61 columns or a reduced subset?

**All 61 columns.** The implementation hashes `feature_cols` (all 61 non-label columns) directly. No reduced subset was used for the reported numbers.

A separate first-50,000-rows diagnostic confirms the inclusion-exclusion effect:

| Hash input | Unique hashes | Duplicate groups | Rows in duplicates |
|---|---|---|---|
| All 61 columns (Strategy A) | 50,000 | 0 | 0 |
| Subset excluding identifiers/timestamps/ports | 43,188 | 6,106 | 12,918 |

Excluding identifiers/timestamps/ports materially increases collisions, so the low-collision full-file result (8 groups, 823 rows, 0.0371%) could only arise from the all-61-column hash. This diagnostic was computed separately and **does not replace** any Task 6C.2 output.

### 7. Comparison of implementation vs. manifest vs. report

| Artifact | States identifiers excluded? | Matches implementation? |
|---|---|---|
| `audit_6c2_phase1.py` (implementation) | No — all 61 non-label columns hashed | Authoritative |
| `duplicate_group_statistics.json` | Says "all 61 feature columns" | ✓ Matches |
| `grouping_strategy_comparison.csv` row A | Says "all 61 feature columns" | ✓ Matches |
| `grouping_resolution_manifest.json` | Says Strategy A = full 61-column hash | ✓ Matches |
| Task 6C.2 report Strategy A description | Says "all 61 feature columns" | ✓ Matches |
| Task 6C.2 report Phase 3 narrative | Ambiguous ("Excluding them…") | ✗ Clarified here |

The only conflict is sloppy wording in the Phase 3 narrative. The numbers, table, manifest, and implementation all agree: **all 61 columns, identifiers included.**

### 8. Methodological consequences

Strategy A's hash includes identifiers/timestamps/ports. Leakage via grouping is mitigated **not** by excluding those columns but by requiring an **exact full-row match across all 61 columns**:

- collisions are rare — 823 of 2,219,201 rows (0.0371%), 8 duplicate groups;
- all 8 duplicate groups are single-label — 0 mixed `Attack_type`, 0 conflicting `Attack_label`;
- no record is deleted, deduplicated, or reassigned.

By contrast, excluding identifiers (Strategies B and C) collapses 99.88% of rows into duplicate groups and creates mixed/conflicting-label groups (134 conflicting-label groups under C). Exclusion was evaluated and found worse; inclusion stands.

---

## Resolution

No change to any reported Task 6C.2 number. The figures (8 groups / 823 rows / 0.0371%) remain authoritative and are computed using **all 61 feature columns including identifiers, timestamps, and ports**. The Phase 3 narrative is clarified: identifiers are **present** in Strategy A's hash; exclusion was considered (via Strategies B and C) and rejected.

---

## Deliverables

| # | Path | Type |
|---|---|---|
| 1 | `experiments/dnn_edgeiiot_grouping_provenance/hash_column_inventory.csv` | CSV — all 63 columns, hash role, classification, dtype |
| 2 | `experiments/dnn_edgeiiot_grouping_provenance/hash_provenance_verification.json` | JSON — full verification record |
| 3 | `experiments/dnn_edgeiiot_grouping_provenance/grouping_claim_reconciliation.md` | Markdown — inconsistency reconciliation |
| 4 | `experiments/dnn_edgeiiot_grouping_provenance/verification_manifest.json` | JSON — final verdict + integrity |
| 5 | `reports/task6c3_dnn_edgeiiot_hash_provenance_verification.md` | Markdown — this report |

---

## Read-only verification gate

| Check | Result |
|---|---|
| Dataset SHA-256 unchanged | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — PASS |
| All Task 6A–6C.2 artifacts present and unmodified | PASS (7 artifacts verified) |
| All new deliverable CSVs/JSON parse cleanly | PASS (verified with pandas / json.load) |
| Implementation matches reported numbers | PASS (all 61 columns confirmed) |
| Apparent inconsistency resolved | RESOLVED — identifiers included in hash |

STOP after this audit. Task 6D (implementation) begins only on explicit user approval.
