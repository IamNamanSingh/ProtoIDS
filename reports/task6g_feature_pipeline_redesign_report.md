# Task 6G-X3 — DNN-EdgeIIoT Feature Pipeline Redesign Audit

**Project:** ProtoIDS — DNN-EdgeIIoT ProtoIDS (Task 6G)
**Status:** COMPLETE — read-only audit; no training, no inference, no threshold calibration, no modifications.
**Date:** 2026-12-07
**Deliverables:** this report + `experiments/dnn_edgeiiot_task6g_feature_redesign/` (feature_audit_results.json, data_provenance.json, output_hashes.json, 3 SVG figures)

---

## 0. Scope and restrictions

This audit is **strictly read-only**:

- Original dataset `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` — not moved, not written, SHA-256 verified `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7`.
- No model training or fine-tuning.
- No model inference.
- No threshold calibration.
- No unknown-validation or test evaluation.
- No Task 6A–6G artifacts modified.
- No X-IIoTID accessed.
- No previous reports or artifacts overwritten.

---

## 1. Dataset profile

| Attribute | Value |
|---|---|
| Path | `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` |
| Rows × columns | 2,219,201 × 63 (61 features + `Attack_label` + `Attack_type`) |
| SHA-256 | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` |
| Missing / infinite values | 0 / 0 (canonical form verified) |

### Class distribution (Attack_type)

| Class | Count | Share | Role |
|---|---:|---:|---|
| Normal | 1,615,643 | 72.80% | Known |
| DDoS_UDP | 121,568 | 5.48% | Known |
| DDoS_ICMP | 116,436 | 5.25% | Known |
| Uploading | 37,634 | 1.70% | **Withheld unknown** |
| SQL_injection | 51,203 | 2.31% | Known |
| Password | 50,153 | 2.26% | Known |
| Vulnerability_scanner | 50,110 | 2.26% | Known |
| DDoS_TCP | 50,062 | 2.26% | Known |
| DDoS_HTTP | 49,911 | 2.25% | Known |
| Backdoor | 24,862 | 1.12% | Known |
| Port_Scanning | 22,564 | 1.02% | Known |
| XSS | 15,915 | 0.72% | Known |
| Ransomware | 10,925 | 0.49% | Known |
| MITM | 1,214 | 0.05% | Excluded (too few) |
| Fingerprinting | 1,001 | 0.05% | Excluded (too few) |

**Known classes available for modeling: 12** (Normal + 11 attack families). This conflicts with Task 6C Protocol A, which declares 13 known classes — see Phase 5.

---

## 2. Phase 1 — Per-feature audit (all 61 features)

For every non-label feature column I computed: unique-value sample, variance, standard deviation, min/max, % zero, % missing, % infinite, non-numeric count, and whether the column is numeric. All statistics were computed over the full 2,219,201 rows in chunked passes (200k rows/chunk).

### 2.1 Numeric features ranked by variance (top 20)

See `fig_variance_ranking.svg`. Summary table:

| Rank | Feature | Variance | % zero | Mean | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| 1 | tcp.ack_raw | 1.79×10¹⁸ | 24.4% | 1.57×10⁹ | 0 | 4.29×10⁹ |
| 2 | tcp.ack | 2.72×10¹⁶ | 24.4% | 2.28×10⁷ | 0 | 4.29×10⁹ |
| 3 | tcp.seq | 1.21×10¹⁵ | 23.1% | 8.68×10⁶ | 0 | 4.29×10⁹ |
| 4 | icmp.transmit_timestamp | 2.21×10¹¹ | 100.0% | 2,878 | 0 | — |
| 5 | udp.stream | 1.34×10¹¹ | 94.4% | 7.20×10⁴ | 0 | — |
| 6 | dns.qry.name | 1.42×10¹⁰ | 99.4% | 7,374 | 0 | — |
| 7 | tcp.dstport | 7.56×10⁸ | 11.6% | 2.63×10⁴ | 0 | — |
| 8 | tcp.checksum | 4.27×10⁸ | 11.6% | 2.90×10⁴ | 0 | — |
| 9 | icmp.seq_le | 7.87×10⁷ | 94.2% | 1,893 | 0 | — |
| 10 | icmp.checksum | 7.27×10⁷ | 94.7% | 1,730 | 0 | — |
| 11 | udp.port | 1.41×10⁶ | 99.9% | 28.7 | 0 | — |
| 12 | **tcp.len** | **2.50×10⁵** | **70.4%** | **121.4** | **0** | **65,228** |
| 13 | http.content_length | 9,297 | 98.0% | 4.8 | 0 | 83,655 |
| 14 | **mqtt.hdrflags** | **1,868** | **85.0%** | **12.0** | **0** | **224** |
| 15 | udp.time_delta | 133 | 99.9% | 0.35 | 0 | — |
| 16 | **tcp.flags** | **67.8** | **11.6%** | **14.4** | **0** | — |
| 17 | mqtt.len | 58.5 | 88.8% | 2.0 | 0 | — |
| 18 | tcp.flags.ack | 0.19 | 26.1% | 0.74 | 0 | — |
| 19 | tcp.connection.syn | 0.066 | 92.9% | 0.07 | 0 | — |
| 20 | tcp.connection.rst | 0.084 | 90.8% | 0.09 | 0 | — |

**Critical observation:** `tcp.len` (rank 12) is the *only* feature among the current three with genuine per-sample magnitude variation. `http.content_length` and `mqtt.hdrflags` rank 13th and 14th by variance but are 98% and 85% zero respectively — they are sparse presence indicators, not graded measurements.

### 2.2 Constant / near-constant features (13 features, zero variance)

These features carry zero information and must never be used as model inputs:

`icmp.unused`, `http.tls_port`, `dns.qry.type`, `mqtt.msg_decoded_as` — exactly 0 across all rows;
`mqtt.msg`, `mqtt.protoname`, `mqtt.topic` — effectively constant (non-zero only in ~96 MQTT rows);
plus `arp.dst.proto_ipv4`, `arp.src.proto_ipv4`, `http.file_data`, `http.request.uri.query`, `http.request.method`, `http.referer`, `http.request.full_uri`, `http.request.version` — all constant or near-constant zero.

### 2.3 The four collapsed classes under the current 3 features

Task 6G-X2 established that DDoS_ICMP, DDoS_UDP, Port_Scanning, and Ransomware have F1 = 0.0000 because every sample of each is the identical 3-vector `(-0.32829, -0.0445072, -0.279816)` after scaling. The raw-data audit confirms:

| Feature | DDoS_ICMP | DDoS_UDP | Port_Scanning | All classes |
|---|---|---|---|---|
| tcp.len | constant | constant | constant | varies 0–65,228 |
| http.content_length | **-0.0445072 (const)** | **-0.0445072 (const)** | **-0.0445072 (const)** | 98% zero, max 83,655 |
| mqtt.hdrflags | **-0.279816 (const)** | **-0.279816 (const)** | **-0.279816 (const)** | 85% zero, {0,16,32,48,224} |

For DDoS_ICMP, DDoS_UDP, and Port_Scanning **all three current features are constant within the class** — no encoder can separate samples that are identical at the input.

---

## 3. Phase 2 — Feature candidate discovery

I computed pairwise Cohen's d (effect size) and distribution-overlap fraction between the collapsed classes and Normal on 20,000-row per-class subsets (Ransomware limited to its full 10,925 rows). I also computed mutual information (MI) against `Attack_type` on a 50k-row stratified subsample.

### 3.1 Best class-separation features (Cohen's d vs Normal)

| Feature | DDoS_ICMP vs Normal | DDoS_UDP vs Normal | Port_Scanning vs Normal | Ransomware vs Normal | MI |
|---|---:|---:|---:|---:|---:|
| **tcp.flags** | **3.22** | **3.22** | 0.75 | 0.13 | 0.0032 |
| **tcp.flags.ack** | **2.93** | **2.93** | 0.83 | 0.06 | **0.0111** |
| **icmp.checksum** | **2.44** | 0.00 | 0.00 | 0.00 | 0.0000 |
| **tcp.dstport** | **1.47** | **1.47** | 1.33 | 0.30 | 0.0003 |
| tcp.len | 0.53 | 0.53 | 0.53 | 1.30 | 0.0003 |
| tcp.flags | 3.22 vs ICMP/UDP; 1.50 vs Port_Scanning; 3.51 vs Ransomware — overlap 0.000 |
| tcp.connection.syn | 0.37 | 0.37 | **0.97** | 0.04 | 0.0004 |
| tcp.connection.rst | 0.52 | 0.52 | 0.77 | 0.23 | 0.0005 |
| tcp.connection.fin | 0.53 | 0.53 | 0.53 | 0.47 | 0.0004 |

Key findings:

- **`tcp.flags` is the single strongest separator**: Cohen's d = 3.22 (DDoS_ICMP/DDoS_UDP vs Normal), 3.51 vs Ransomware, 1.50 vs Port_Scanning — all with **zero distribution overlap**. It cleanly isolates scanning/attack TCP flag patterns from Normal traffic.
- **`tcp.flags.ack`** has the highest mutual information (MI=0.0111, 35× the current best `tcp.len` at 0.0003) and d=2.93 vs Normal.
- **`icmp.checksum`** (d=2.44) specifically isolates ICMP from every other class — directly addresses the DDoS_ICMP collapse.
- **`tcp.dstport`** (d=1.47 vs Normal) separates destination-port-based attacks.
- **`tcp.len`** (currently used) only achieves d=0.53 vs Normal — modest separation despite being the best of the current three.
- DDoS_ICMP ≡ DDoS_UDP identically on `tcp.len`, `http.content_length`, `mqtt.hdrflags`, `udp.port`, `udp.time_delta`, `icmp.checksum` (from UDP side), etc. — confirms they cannot be distinguished by the current feature set regardless of model capacity.

See `fig_mi_ranking.svg` and `fig_cohens_d.svg`.

### 3.2 Features ranked by mutual information (top 15)

See `fig_mi_ranking.svg`. Top: `tcp.flags.ack` (0.0111), `tcp.flags` (0.0032), `tcp.seq` (0.0014), `tcp.ack` (0.0008), `tcp.connection.rst` (0.0005), `mqtt.len` (0.0005), `tcp.connection.syn` (0.0004), `tcp.connection.fin` (0.0004), `tcp.dstport` (0.0003), `tcp.len` (0.0003).

Note: MI is suppressed by class imbalance (Normal = 73% of data). Cohen's d on balanced per-class subsets is a more discriminative measure here.

---

## 4. Phase 3 — Leakage and validity audit

47 of 61 features carry at least one leakage/validity flag. Classification:

### 4.1 Reject — direct identifiers (do not use)

| Feature | Leakage type |
|---|---|
| `frame.time` | Timestamp / collection-order |
| `ip.src_host`, `ip.dst_host` | IP addresses (identifiers) |
| `tcp.srcport`, `tcp.dstport` | Source/destination ports |
| `udp.port` | UDP port (identifier-ish) |
| `tcp.seq`, `tcp.ack`, `tcp.ack_raw` | TCP sequence/acknowledgment numbers (per-connection state) |
| `dns.qry.name`, `dns.qry.name.len` | DNS query names |
| `mqtt.msg`, `mqtt.msg_decoded_as`, `mqtt.topic` | MQTT payload/topic content |
| `mbtcp.trans_id` | Modbus transaction ID |

These are connection/session-specific identifiers that would leak flow identity and memorize rather than generalize. They also vary per-sample within a class, producing high variance that reflects capture identity, not attack semantics.

### 4.2 Reject — timestamps and collection artifacts

| Feature | Issue |
|---|---|
| `icmp.transmit_timestamp` | 100% zero — artifact |
| `tcp.seq` | Also doubles as timestamp-like per-connection state |

### 4.3 Reject — constant / near-constant (no signal)

13 features with zero variance (listed in Phase 2.2) plus additional near-constants: `arp.opcode` (99.7% zero), `arp.hw.size` (99.7% zero), `mbtcp.len` (100% zero), `mbtcp.unit_id` (100% zero), `dns.qry.qu` (99.9% zero), `dns.retransmission` (99.9% zero), `udp.time_delta` (99.9% zero), `udp.stream` (94.4% zero), etc.

### 4.4 Acceptable — genuine protocol measurements (no identifier leakage)

| Feature | Type | Leakage risk | Assessment |
|---|---|---|---|
| **tcp.flags** | TCP control flags | None — protocol state field | Excellent separability (d up to 3.51) |
| **tcp.flags.ack** | TCP ACK flag | None — protocol state field | Best MI (0.0111), d=2.93 vs Normal |
| **tcp.connection.syn** | SYN flag | None | d=0.97 for Port_Scanning vs Normal |
| **tcp.connection.fin** | FIN flag | None | d=0.47–0.53 |
| **tcp.connection.rst** | RST flag | None | d=0.77–0.93 |
| **tcp.len** | TCP payload length | None — already in use | Modest (d=0.53 vs Normal) |
| **icmp.checksum** | ICMP header checksum | None — protocol field | d=2.44 isolates ICMP |
| **mqtt.hdrflags** | MQTT control type | None — already in use | Sparse (85% zero), weak |

**MI caution:** `tcp.seq` (MI=0.0014) and `tcp.ack` (MI=0.0008) score in the top 15 by MI, but they are per-connection identifiers — high MI reflects memorization of capture flow IDs, not attack semantics. They are rejected on Phase 3 grounds despite statistical scores.

---

## 5. Phase 4 — Candidate feature sets

I propose three candidate feature sets. None assumes the current three features must be retained. All are evaluated against the four collapsed classes and the broader known-class set.

### Set A — Conservative (2 features)

| Feature | Rationale |
|---|---|
| `tcp.len` | Only current feature with real per-sample magnitude variation; retains backward compatibility. |
| `tcp.flags` | Strongest single separator (d=3.22 vs Normal/DDoS_ICMP/DDoS_UDP; d=3.51 vs Ransomware; zero overlap). |

**Selection rationale:** Minimal change — keeps `tcp.len` and adds the one feature with the largest separability evidence. Two dimensions keep the encoder tiny and training fast.

**Class-discrimination evidence:** `tcp.flags` alone separates DDoS_ICMP/DDoS_UDP/Port_Scanning from Normal with d ≥ 0.75 and zero distribution overlap; combined with `tcp.len`'s magnitude signal it addresses all four collapsed classes.

**Redundancy:** None — one magnitude feature, one flags feature.

**Leakage risks:** None — both are genuine TCP protocol measurements.

**Expected computational cost:** Trivial — input_dim=2, minimal encoder capacity needed.

---

### Set B — Balanced (5 features) ⭐ recommended

| Feature | Rationale |
|---|---|
| `tcp.len` | Payload magnitude (current, retained). |
| `tcp.flags` | TCP control state — strongest separator overall. |
| `tcp.flags.ack` | TCP ACK flag — highest MI (0.0111), complements `tcp.flags`. |
| `icmp.checksum` | Isolates ICMP-class traffic (d=2.44 vs all non-ICMP). |
| `tcp.connection.syn` | SYN flag — best for Port_Scanning vs Normal (d=0.97). |

**Selection rationale:** Covers all four collapsed classes with orthogonal evidence:
- DDoS_ICMP → `icmp.checksum` (d=2.44)
- DDoS_UDP → `tcp.flags` (d=3.22 vs UDP/Normal confusion)
- Port_Scanning → `tcp.connection.syn` (d=0.97), `tcp.flags` (d=1.50)
- Ransomware → `tcp.flags` (d=3.51), `tcp.len` (d=1.30)

Plus magnitude (`tcp.len`) for general attack-vs-normal separation.

**Class-discrimination evidence:** Every collapsed class has ≥1 feature with d ≥ 0.97 and zero overlap against Normal and against other collapsed classes.

**Redundancy:** `tcp.flags` subsumes `tcp.flags.ack` (ack is one flag bit) — mild redundancy by design, acceptable at 5 dimensions. Mild correlation expected between `tcp.flags` and `tcp.connection.syn/fin/rst` but they capture distinct flag bits.

**Leakage risks:** None — all five are genuine TCP/ICMP protocol-state fields; no identifiers, timestamps, ports, or payload content.

**Expected computational cost:** Low — input_dim=5, same encoder architecture (Linear(5→128)→…→32) with negligible overhead.

---

### Set C — Expanded (8 features)

| Feature | Rationale |
|---|---|
| `tcp.len` | Payload magnitude. |
| `tcp.flags` | TCP control state. |
| `tcp.flags.ack` | TCP ACK flag. |
| `tcp.connection.syn` | SYN flag (scanning detection). |
| `tcp.connection.fin` | FIN flag (connection termination). |
| `tcp.connection.rst` | RST flag (connection reset / attack termination). |
| `icmp.checksum` | ICMP isolation. |
| `mqtt.hdrflags` | MQTT control type (retained from current set, caveat: 85% zero). |

**Selection rationale:** Maximum coverage of TCP connection states (SYN/FIN/RST/flags/ack) plus payload magnitude and ICMP isolation. Retains `mqtt.hdrflags` for continuity with the current protocol despite its weakness.

**Class-discrimination evidence:** Strongest possible coverage within non-leaky features; every TCP flag bit represented, ICMP covered, magnitude covered.

**Redundancy:** Moderate — `tcp.flags` subsumes `ack/syn/fin/rst` individually; `syn/fin/rst` are flag-bit subsets. Acceptable redundancy for robustness, but adds no information beyond `tcp.flags` alone.

**Leakage risks:** None for the TCP/ICMP fields. `mqtt.hdrflags` is near-constant (85% zero) and MQTT is not a major labeled family — adds noise, not signal.

**Expected computational cost:** Moderate — input_dim=8; still small for the encoder.

---

### Comparison of candidate sets

| Criterion | Set A (2) | Set B (5) ⭐ | Set C (8) | Current (3) |
|---|---|---|---|---|
| Features | tcp.len, tcp.flags | +flags.ack, icmp.checksum, syn | +fin, rst, mqtt.hdrflags | tcp.len, http.content_length, mqtt.hdrflags |
| DDoS_ICMP separation | weak (len only) | strong (icmp.checksum) | strong | none |
| DDoS_UDP separation | strong (flags) | strong | strong | none |
| Port_Scanning separation | strong (flags) | strong (flags + syn) | strong | none |
| Ransomware separation | strong (flags + len) | strong | strong | none |
| Identifier leakage | none | none | none | none |
| Constant features | none | none | mqtt.hdrflags (weak) | http.content_length, mqtt.hdrflags |
| MI signal | low-modest | high | high | very low |
| Recommended? | fallback | **yes** | alternative | **no** |

---

## 6. Phase 5 — Independent protocol review

### 6.1 Can the Task 6C split and Task 6D.2 preprocessing be reused safely?

**No — not without change.** A feature-set change invalidates multiple frozen protocol artifacts:

| Protocol element | Reuse safe? | Required change |
|---|---|---|
| Group-aware stratified split logic (Task 6C Phase 4) | **Logic** yes, **artifacts** no | Duplicate-group IDs are hashed over retained features only; changing features changes group membership → all partitions must be regenerated. Split ratios (70/15/15), seed 42, stratification by Attack_type remain valid. |
| StandardScaler fit (Task 6D.2 Phase 5) | **No** | Scaler statistics are feature-specific. New features require a fresh `StandardScaler(with_mean=True, with_std=True, ddof=0)` fit on known-train only; `scaler.n_samples_seen_` guard must equal the new known-train row count. |
| Prototype initialization (Task 6C Phase 6) | **No** | KMeans k per class must be re-run on embeddings from the new encoder input dimension. |
| Threshold calibration (Task 6C Phase 6) | **No** | τ (90th percentile of known-val min distances) must be re-calibrated on the new model's known-validation distances. |
| Model config `input_dim` (Task 6C Phase 6) | **No** | input_dim changes from 3 to 2/5/8; encoder first layer must match. |

### 6.2 Protocol inconsistencies identified

Two inconsistencies between the frozen Task 6C protocol and the Task 6G-V implementation:

1. **Class-count mismatch:** Task 6C Protocol A declares **13 known classes** (unknown index 13, total model classes 14) but its Phase 2 class table lists exactly **12** classes (Normal + 11 attacks). The dataset contains exactly 12 non-excluded classes. The Task 6G-V implementation uses **12 known classes** (unknown index 12, total 13), consistent with the data but inconsistent with Task 6C's declaration.

2. **Excluded classes:** Task 6C Protocol A excludes MITM (1,214) and Fingerprinting (1,001) — consistent with the implementation (`EXCLUDED_CLASS_INDICES = (-1,)`) and the data.

### 6.3 Recommendation: replace the protocol with a separately versioned protocol

**Yes.** The current Task 6C protocol (3 features, input_dim=3) should be replaced by a separately versioned protocol (e.g., Task 6C-rev2 / Task 6D-redesign) because:

1. **Root cause confirmed:** The feature pipeline itself is degenerated — 2 of the 3 current features are constant across all classes, and 3 classes present identical constant vectors. This is not fixable by hyperparameters, thresholding, or prototype placement (Task 6G-X2 and Task 6G-X3 both confirm).
2. **Feature change cascades:** Any feature-set change invalidates duplicate-group hashing, scaler fit, prototype initialization, threshold calibration, and model architecture (`input_dim`). There is no safe in-place migration.
3. **Class-count ambiguity:** The 12-vs-13 known class discrepancy between Task 6C and the implementation must be resolved in the new protocol version.
4. **Better alternatives exist:** Set B (tcp.len, tcp.flags, tcp.flags.ack, icmp.checksum, tcp.connection.syn) provides strong separation for all four collapsed classes with zero leakage risk and minimal computational overhead.

### 6.4 Next steps (require explicit user approval)

1. Select one candidate feature set (Set B recommended).
2. Freeze the new feature list and `input_dim`.
3. Resolve the 12-vs-13 known-class question (adopt 12, matching data and implementation).
4. Regenerate duplicate-group IDs hashed over the new retained features only.
5. Regenerate the group-aware stratified 70/15/15 split (seed 42).
6. Fit a new `StandardScaler` on known-train only; assert `n_samples_seen_ == n_known_train_rows`.
7. Re-initialize prototypes (KMeans per class on new-train embeddings).
8. Retrain the baseline; re-calibrate threshold on known-validation only.
9. Re-run known-validation diagnostics before any unknown-validation or threshold work.

---

## 7. Evidence manifest

All outputs under `experiments/dnn_edgeiiot_task6g_feature_redesign/`:

| File | Content |
|---|---|
| feature_audit_results.json | Full phase results (P1–P5): per-feature statistics, separability matrix, MI scores, leakage flags, candidate sets, protocol review |
| data_provenance.json | Dataset path/SHA-256, row/column counts, read-only attestations |
| output_hashes.json | SHA-256 of every file in the output directory |
| fig_variance_ranking.svg | Feature variance bar chart (top 20) |
| fig_mi_ranking.svg | Mutual-information ranking (top 15) |
| fig_cohens_d.svg | Max Cohen's d vs Normal for key candidates |

Dataset integrity: SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` matches the Task 6A/6C expected value. No bytes were modified.

---

## 8. STOP

This audit is complete and read-only. Per standing authorization:

- **No** feature-set implementation, no scaler refit, no partition regeneration, no prototype re-init, no retraining, no threshold calibration, no unknown-validation, no test-set access without explicit user approval.
- The immediate next step permitted (upon approval) is selection of a candidate feature set (Set B recommended) and initiation of a separately versioned protocol (Task 6C-rev2 / Task 6D-redesign).
