# Task 6C.2 — DNN-EdgeIIoT Duplicate Grouping Resolution Audit

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C.2 — Resolve the duplicate-grouping blocker left by Task 6C.1 (READ-ONLY)
**Status:** COMPLETE — read-only audit; verdict **RESOLVED**
**Date:** 2026-12-06
**Directory:** `experiments/dnn_edgeiiot_grouping_resolution/`
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## Read-only restriction compliance (verified)

| Restriction | Status | Evidence |
|---|---|---|
| No existing files modified | PASS | Only new files created under `dnn_edgeiiot_grouping_resolution/` and this report |
| Dataset unmodified | PASS | SHA-256 `1d3ef6c7…46cb5` verified before and after all passes |
| No train/validation/test splits generated | PASS | No partition files created |
| No preprocessing executed | PASS | No scaling/encoding fitted |
| No scaler or encoder fitted | PASS | None executed |
| No model training | PASS | None executed |
| No inference | PASS | None executed |
| No threshold tuning | PASS | τ not calibrated or swept |
| X-IIoTID untouched | PASS | Not accessed |
| CICIoT23 / Task 5B–5P untouched | PASS | Read-only |
| Test data not accessed for evaluation | PASS | Dataset-integrity audit only |
| No records deleted or deduplicated | PASS | Duplicates only counted, never removed |

---

## Objective

Resolve the Task 6C.1 blocker: **duplicate grouping**. Task 6C.1 rejected Task 6C's frozen Option B (hash of the three retained model features `tcp.len`, `http.content_length`, `mqtt.hdrflags`) because the all-zero triple forms one mixed-label group of 1,563,132 rows (70.4% of data), making group-aware stratified splitting impractical. Task 6C.1 recommended Option A (hash of the full non-label feature row) but noted the exact duplicate count above an 819+807 lower bound was never fully enumerated. Task 6C.2 fully enumerates it and compares alternatives.

---

## Phase 1 — Exact full-row duplicate groups (Strategy A)

**Method:** Chunked single pass (chunksize = 100,000) over all 2,219,201 rows. Each row is hashed with SHA-256 over a canonical string of all **61 feature columns** (`Attack_label` and `Attack_type` excluded). The file was read with `dtype=str` so the exact CSV text is preserved deterministically; no float parsing or normalization is applied. Two passes were used: pass 1 counts every row hash; pass 2 collects `Attack_type`/`Attack_label` composition only for hashes that occur more than once.

### Results

| Metric | Value |
|---|---|
| Unique row hashes | 2,218,386 |
| Duplicate groups (count > 1) | 8 |
| Rows belonging to duplicate groups | 823 (0.0371% of data) |
| Singleton groups | 2,218,378 |
| Duplicate group size: min / median / p90 / p95 / p99 / max | 2 / 31 / 155 / 480 / 480 / 480 |
| Largest duplicate group | 480 rows |

### Duplicate-group composition (all 8 groups are single-label)

| Group size | Attack_type | Attack_label | Mixed-type? | Conflicting label? |
|---|---|---|---|---|
| 480 | MITM | 1 | no | no |
| 155 | MITM | 1 | no | no |
| 120 | MITM | 1 | no | no |
| 58 | MITM | 1 | no | no |
| 4 | MITM | 1 | no | no |
| 2 | MITM | 1 | no | no |
| 2 | MITM | 1 | no | no |
| 2 | DDoS_UDP | 1 | no | no |

- **Mixed `Attack_type` groups: 0**
- **Conflicting `Attack_label` groups: 0**

Every duplicate group is pure single-label. The heaviest duplication is in **MITM** (excluded class): 821 of its 1,214 rows (67.6%) are exact full-row duplicates spread across 7 groups, the largest being 480 identical rows. This is plausible for a rare, highly repetitive attack family and does not affect the known classes.

---

## Phase 2 — Grouping alternatives compared

### Strategy A — Full non-label feature row hash (61 columns)
This is Phase 1 above.

| Aspect | Assessment |
|---|---|
| Over-grouping risk | **LOW** — 8 groups, largest 480 rows; no dominating group |
| Under-grouping risk | Low — only exact full-row duplicates are grouped |
| Mixed-label groups | **0** |
| Conflicting-label groups | **0** |
| Prevents exact duplicate leakage | **Yes** — identical flows cannot land in separate partitions |
| Split practicality | **Practical** — groups are tiny; group-aware stratified 70/15/15 behaves like stratified splitting while protecting rare exact repeats |

### Strategy B — Non-leakage feature columns only (26 columns)
All feature columns except the 35 identifier/timestamp/leakage candidates identified in Task 6A (IPs, ports, timestamps, sequence/ack numbers, checksums,DNS query names, MQTT topics/payloads, HTTP URIs, stream/transaction IDs, etc.).

| Aspect | Assessment |
|---|---|
| Unique row hashes | 5,554 |
| Duplicate groups | 2,959 |
| Rows in duplicate groups | 2,216,606 (**99.88%**) |
| Largest group | 661,992 rows (**29.8%** of data) |
| Mixed `Attack_type` groups | 59 |
| Conflicting `Attack_label` groups | 0 |
| Over-grouping risk | **SEVERE** |
| Split practicality | **IMPRACTICAL** |

Strategy B remains severely over-grouped: ~99.9% of rows share a hash with at least one other row, and one group alone is ~30% of the data. Removing identifiers helps, but the remaining sparse indicator columns still collide massively.

### Strategy C — Justified informative non-identifier subset (12 columns)
Subset of Strategy B dropping the constant/near-constant columns flagged in Task 6A (`icmp.unused`, `dns.qry.type`, `mqtt.protoname`, `arp.hw.size`, `http.response`, `tcp.connection.fin/rst/syn`, `dns.retransmit_request`, `mqtt.conflag.cleansess`, `mqtt.proto_len`, `mqtt.ver`, `mbtcp.len`), leaving: `http.file_data`, `http.content_length`, `http.request.method`, `http.request.version`, `tcp.flags`, `tcp.len`, `dns.qry.qu`, `dns.retransmission`, `dns.retransmit_request_in`, `mqtt.conflags`, `mqtt.hdrflags`, `mqtt.len`.

| Aspect | Assessment |
|---|---|
| Unique row hashes | 5,399 |
| Duplicate groups | 2,823 |
| Rows in duplicate groups | 2,216,625 (**99.88%**) |
| Largest group | 677,172 rows (**30.5%** of data) |
| Mixed `Attack_type` groups | 162 |
| Conflicting `Attack_label` groups | **134** (Normal mixed with attacks) |
| Over-grouping risk | **SEVERE** |
| Mixed-label risk | **SEVERE** |
| Split practicality | **IMPRACTICAL** |

Strategy C is **worse than B**: fewer unique hashes, and now 134 groups mix `Attack_label == 0` (Normal) with `Attack_label == 1` (attacks). Such a group cannot be assigned to one partition without contaminating it with both labels, nor split without violating group-awareness.

### Strategy D — Session/flow identifiers (IPs, ports, timestamps)
Not computed on data. **BLOCKED** by the Task 6A leakage review: 35 feature columns are identifier/leakage candidates. Using them as a grouping key reintroduces split leakage (partitions correlate with endpoint/timing identity). No verified flow/session identifier exists in the dataset to invent, and the task prohibits inventing one.

### Comparison summary

| Strategy | Columns | Unique hashes | Rows in duplicates | Largest group | Mixed-type groups | Conflicting-label groups | Verdict |
|---|---|---|---|---|---|---|---|
| A | 61 (all features excl. labels) | 2,218,386 | 823 (0.04%) | 480 | 0 | 0 | **DEFENSIBLE — selected** |
| B | 26 (non-leakage) | 5,554 | 2,216,606 (99.88%) | 661,992 | 59 | 0 | Rejected — severe over-grouping |
| C | 12 (justified subset) | 5,399 | 2,216,625 (99.88%) | 677,172 | 162 | 134 | Rejected — severe over-grouping + conflicts |

---

## Phase 3 — Identifier and timestamp review (from Task 6A)

Task 6A classified 35 of the 61 feature columns as identifier/leakage candidates:

- **Direct identifiers / endpoints:** `ip.src_host`, `ip.dst_host`, `arp.src/dst.proto_ipv4`, `tcp.srcport/dstport`, `udp.port`, `mbtcp.trans_id/unit_id`, `udp.stream`.
- **Timestamp-like:** `frame.time`, `icmp.transmit_timestamp`.
- **Per-packet / flow state:** `tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `icmp.checksum`, `icmp.seq_le`, `tcp.connection.synack`, `tcp.flags.ack`, `tcp.options`, `tcp.payload`, `udp.time_delta`.
- **Content / payload fields:** `http.request.uri.query`, `http.referer`, `http.request.full_uri`, `dns.qry.name`, `mqtt.msg`, `mqtt.msg_decoded_as`, `mqtt.msgtype`, `mqtt.topic`, `mqtt.conack.flags`.
- **Other leakage-adjacent:** `http.tls_port`, `dns.qry.name.len`, `mqtt.topic_len`.

**Defensibility:** These columns must be **excluded from model inputs** (Task 6A). For **grouping**, including them is also unsafe: IPs/ports/timestamps/sequence numbers can correlate with split boundaries and leak timing or endpoint identity into the grouping; content fields (MQTT topics, HTTP URIs, DNS names) are semi-payload. Excluding them from the hash is defensible *only if* the remaining columns still support grouping — they do not (Strategies B and C over-group severely). Therefore the grouping key must be the **full non-label feature row** (Strategy A), where identifiers are present but the exact-match requirement makes leakage via grouping implausible: two rows must match on *all* 61 columns to collide, and such collisions are rare (0.04%) and single-label. A column excluded from model inputs can still be part of a grouping key when collision requires an exact full-row match; here it is, and the evidence supports it.

No dedicated flow/session identifier exists in the schema, and none was invented (per restriction).

---

## Phase 4 — Class preservation feasibility (Strategy A)

Group counts per class (singleton rows each count as one group; duplicate groups counted once per class they touch):

| Class | Rows | Distinct groups touching class | Rows in duplicate groups | % of class in duplicates |
|---|---|---|---|---|
| Normal | 1,615,643 | 1,615,643 | 0 | 0.0% |
| DDoS_UDP | 121,568 | 121,567 | 2 | 0.0016% |
| DDoS_ICMP | 116,436 | 116,436 | 0 | 0.0% |
| SQL_injection | 51,203 | 51,203 | 0 | 0.0% |
| Password | 50,153 | 50,153 | 0 | 0.0% |
| Vulnerability_scanner | 50,110 | 50,110 | 0 | 0.0% |
| DDoS_TCP | 50,062 | 50,062 | 0 | 0.0% |
| DDoS_HTTP | 49,911 | 49,911 | 0 | 0.0% |
| Uploading (withheld unknown) | 37,634 | 37,634 | 0 | 0.0% |
| Backdoor | 24,862 | 24,862 | 0 | 0.0% |
| Port_Scanning | 22,564 | 22,564 | 0 | 0.0% |
| XSS | 15,915 | 15,915 | 0 | 0.0% |
| Ransomware | 10,925 | 10,925 | 0 | 0.0% |
| MITM (excluded) | 1,214 | 400 | 821 | 67.6% |
| Fingerprinting (excluded) | 1,001 | 1,001 | 0 | 0.0% |

- **Every known class (Protocol A: 12 classes) plus Uploading is ~100% singleton groups** — groups == rows. Class stratification is fully supported; a group-aware split is behaviorally equivalent to a stratified split while still protecting the rare exact duplicates.
- **No known class has few independent groups.** The only class with few groups relative to its row count is MITM (excluded), and Fingerprinting (excluded) is 100% singleton.
- **Mixed-label groups:** 0 under Strategy A. The standing rule — flag groups whose members carry >1 distinct `Attack_type`, log them, do not silently relabel or drop — is trivially satisfiable because no such group exists. Had any existed, the group would be kept intact and excluded from automatic partition assignment pending manual review; no deletion or relabeling.

The frozen allocation is feasible under Strategy A:
- 12 known classes → group-aware stratified 70/15/15 over singletons (plus 8 tiny single-label duplicate groups, 7 MITM + 1 DDoS_UDP)
- Uploading (withheld unknown): train 0%, distributed into val/test/held-out per the Task 6C.1 allocation (no duplicates, so no group to split across partitions)
- MITM + Fingerprinting: excluded, not part of train/val/test

---

## Phase 5 — Recommendation and verdict

**Selected strategy: A** — deterministic SHA-256 hash of the full non-label feature row (all 61 feature columns excluding `Attack_label` and `Attack_type`), computed chunked, exact match required for grouping.

### Why A is the only defensible choice

1. **Over-grouping:** Strategies B and C collapse 99.88% of the dataset into duplicate groups with one group ~30% of the data — the same fundamental failure as Task 6C's frozen Option B, just slightly less extreme. Strategy A leaves 99.96% of rows as singletons.
2. **Label integrity:** Strategy A has zero mixed-type and zero conflicting-label groups. Strategy C introduces 134 conflicting-label groups (Normal mixed with attacks), which would directly break stratified partitioning.
3. **Leakage prevention:** Exact full-row equality is a strict, falsifiable memorization defense; identical flows cannot be split across partitions. Hashing sparse indicator subsets (B/C) does not achieve this — most rows collide despite being different flows.
4. **No identifier invention:** No flow/session identifier exists; none was created. Identifiers/timestamps were not used to avoid the leakage Task 6A flagged, and they are not needed because exact full-row matching already prevents duplicate leakage at 0.04% collision rate.

### What remains (not a grouping blocker)

- The Task 6C.1 class-count and prototype-count corrections (N_known=12, unknown index=12, total classes=13 Protocol A; total classes=9 Protocol B; prototypes=36 Protocol A) must still be applied to Task 6C's design files before implementation — documentation corrections, not a grouping blocker.
- Hyperparameter validation and input sufficiency remain blocked pending a baseline training run (Task 6D, not authorized).

**Final verdict: RESOLVED.** Duplicate grouping is resolved: adopt Strategy A. All 12 known classes and the withheld Uploading unknown support group-aware stratified 70/15/15 splitting. No blocker remains on the duplicate-grouping decision. Task 6D remains unauthorized pending explicit user approval.

---

## Deliverables

| # | Path | Type |
|---|---|---|
| 1 | `experiments/dnn_edgeiiot_grouping_resolution/duplicate_group_statistics.json` | JSON (Phase 1 statistics) |
| 2 | `experiments/dnn_edgeiiot_grouping_resolution/grouping_strategy_comparison.csv` | CSV (A vs B vs C) |
| 3 | `experiments/dnn_edgeiiot_grouping_resolution/mixed_label_group_audit.csv` | CSV (8 duplicate groups, composition) |
| 4 | `experiments/dnn_edgeiiot_grouping_resolution/class_group_coverage.csv` | CSV (per-class group counts) |
| 5 | `experiments/dnn_edgeiiot_grouping_resolution/grouping_resolution_manifest.json` | JSON (final verdict + rationale) |
| 6 | `reports/task6c2_dnn_edgeiiot_grouping_resolution.md` | Markdown (this report) |

---

## Read-only verification gate

| Check | Result |
|---|---|
| Dataset SHA-256 verified unchanged | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — PASS |
| No existing files modified | PASS |
| No splits/preprocessing/training/inference | PASS |
| All deliverable CSVs parse cleanly | PASS (verified with pandas) |
| Manifest JSON valid | PASS |
| Grouping verdict | **RESOLVED — Strategy A** |

STOP after this audit. Task 6D (implementation) begins only on explicit user approval.
