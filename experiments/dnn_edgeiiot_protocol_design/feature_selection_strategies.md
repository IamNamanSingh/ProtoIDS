# Task 6B Phase 2 — Feature Selection Strategies (DNN-EdgeIIoT)

**Status:** Design only — read-only. No implementation, no training, no preprocessing pipeline created.
**Source of truth:** `feature_inventory.csv` + Task 6A audit (`experiments/dnn_edgeiiot_initial_audit/feature_statistics.csv`, `dataset_schema_report.json`).

## Context confirmed by the audit

| Property | Value |
|---|---|
| Rows | 2,219,201 |
| Total columns | 63 (61 features + `Attack_label` + `Attack_type`) |
| Non-leakage, non-constant candidate features (verified) | `http.content_length`, `tcp.len`, `udp.time_delta`, `dns.qry.qu`, `dns.retransmission`, `mqtt.hdrflags`, `mqtt.len`, `mbtcp.len` |
| Other non-leakage but near-constant / low-signal | `arp.opcode`, `mqtt.msgtype`, `tcp.flags`, `mbtcp.unit_id`, `http.request.method`, `http.request.version`, `mqtt.conack.flags`, `dns.qry.name.len` |
| Constant / near-constant to drop | 33 columns (Task 6A: 18 constant + 15 near-constant) |
| Direct-identifier / leakage to drop | IPs (`ip.src_host`, `ip.dst_host`, `arp.*proto_ipv4`), ports (`tcp.srcport`, `tcp.dstport`, `udp.port`), stream/transaction IDs (`udp.stream`, `mbtcp.trans_id`) |
| Timestamp leakage | `frame.time`, `icmp.transmit_timestamp` |
| Target-leakage / payload content | `http.file_data`, `http.request.uri.query`, `http.referer`, `http.request.full_uri`, `tcp.payload`, `mqtt.msg`, `dns.qry.name` |
| Protocol per-packet fingerprints | `icmp.checksum`, `icmp.seq_le`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `tcp.seq`, `tcp.options` |

The existing ProtoIDS CICIoT2023 contract (41 input features) **cannot** be reused as-is: DNN-EdgeIIoT yields at most ~8–12 clearly-safe numeric flow measurements, and its feature semantics (MQTT, Modbus, ARP, ICMP, DNS, HTTP) differ entirely from CICIoT2023. The encoder input dimension must therefore be re-derived from the selected feature set, not fixed at 41.

---

## Strategy A — Conservative flow-based features

**Definition:** Retain only robust, non-identifier network-flow magnitude/timing measurements that carry no identity, payload, or per-packet state.

### Candidate feature set
| Feature | Rationale |
|---|---|
| `http.content_length` | HTTP response size; flow measurement |
| `tcp.len` | TCP segment payload size; flow measurement |
| `udp.time_delta` | Inter-packet timing; flow-timing measurement |
| `dns.qry.qu` | DNS query class field; sparse but numeric |
| `dns.retransmission` | DNS retransmission count; flow resilience |
| `mqtt.hdrflags` | MQTT control-message type/flags; protocol semantics |
| `mqtt.len` | MQTT control-packet length; flow measurement |
| `mbtcp.len` | Modbus TCP length; flow measurement |

### Expected feature count
8 features (all numeric-typed, all non-leakage, none constant/near-constant).

### Advantages
- Zero identifiers, zero timestamps, zero payloads, zero per-packet state → no leakage surface.
- All values are magnitude-style measurements compatible with `StandardScaler` and the ProtoIDS encoder (raw numeric vector).
- Smallest input dimension → fastest training, smallest memmap footprint, least overfitting risk given ~2.2M rows.
- Easiest to defend in a capstone/viva: every retained column has an explicit, defensible reason.

### Disadvantages
- Drops protocol semantics that could separate some attack families (e.g. MQTT message type distinguishes PUBLISH vs SUBSCRIBE behavior).
- May under-represent DNS-, MQTT-, and Modbus-specific attack families, capping achievable per-class recall for those families.
- 8-D input is much smaller than CICIoT2023's 41-D; the ProtoIDS encoder (41→128→64→32) would need its first layer resized (8→128→64→32) — a deliberate, documented architecture change.

### Generalization risks
- Low leakage risk; moderate underfitting risk if rare attack families (Fingerprinting, MITM, Ransomware) are signaled only by dropped protocol fields.
- Class imbalance (Normal 72.8%) still applies; Strategy A does not address imbalance itself (handled in split + evaluation design).

### Interpretability
- High: every feature is a self-explanatory flow measurement.

### Compatibility with ProtoIDS encoder
- Compatible after resizing `ProtoIDSEncoder.fc1` from 41 to 8 inputs; remainder (128→64→32, BN/ReLU/Dropout 0.2, L2 norm) unchanged. Explicitly **not** forcing the CICIoT2023 41-D schema.

### Categorical encoding required?
No. All 8 features are numeric-typed.

---

## Strategy B — Extended protocol-aware features

**Definition:** Strategy A plus protocol-semantics fields that are non-identifier and non-payload, where the protocol information is plausibly generalizable attack behavior (not environment-specific), plus categorical fields given an explicit encoding strategy.

### Candidate feature set (Strategy A +)
| Feature | Type | Encoding needed? | Rationale |
|---|---|---|---|
| `http.content_length` | numeric | No | flow measurement |
| `tcp.len` | numeric | No | flow measurement |
| `udp.time_delta` | numeric | No | flow-timing measurement |
| `dns.qry.qu` | numeric | No | DNS field |
| `dns.retransmission` | numeric | No | DNS field |
| `mqtt.hdrflags` | numeric | No | MQTT semantics |
| `mqtt.len` | numeric | No | flow measurement |
| `mbtcp.len` | numeric | No | flow measurement |
| `tcp.flags` | numeric (bitmask) | Yes (one-hot per flag, or verified bit interpretation) | TCP protocol state |
| `mqtt.msgtype` | numeric (categorical, 0–14) | Yes (one-hot) | MQTT message type |
| `arp.opcode` | numeric (categorical, 0/1/2) | Yes (one-hot) | ARP operation |
| `http.request.method` | object-in-float64 (GET/POST/...) | Yes (label-encode then one-hot) | HTTP verb — mixed storage must be cleaned first |
| `mbtcp.unit_id` | numeric (near-constant) | No | Modbus unit — provisional |

### Expected feature count
14 numeric columns before encoding; ~20–24 after one-hot expansion of categorical fields.

### Advantages
- Captures protocol-state differences between attack families (e.g. DDoS floods vs SQL injection vs MQTT abuse).
- Better per-class recall potential for protocol-specific families than Strategy A.
- Still avoids all identifiers, timestamps, payloads, and per-packet fingerprints.

### Disadvantages
- `http.request.method` and `dns.qry.name.len` were found to hold string/domain content despite numeric dtypes (schema/content mismatch) — **requires verification** before encoding; risk of silent garbage features.
- One-hot expansion raises input dimension and changes encoder first-layer size; more parameters to fit on imbalanced rare classes.
- `tcp.flags` as a raw integer bitmask is semantically misleading (not an ordinal scale); incorrect encoding injects noise.

### Generalization risks
- Moderate: categorical protocol fields (MQTT msgtype, ARP opcode) are environment-stable in principle but could capture capture-specific broker/device configurations rather than attack semantics. Must be validated on held-out classes.
- `mbtcp.unit_id` is near-constant and environment-specific — include only if verified non-constant across partitions.

### Interpretability
- Moderate: numeric flow measurements remain self-explanatory; one-hot protocol fields are interpretable per flag/type.

### Compatibility with ProtoIDS encoder
- Compatible after resizing `fc1` to the post-encoding dimension. One-hot fields produce 0/1 inputs; BatchNorm handles them, but sparse one-hot columns may need careful initialization.

### Categorical encoding required?
Yes — `tcp.flags`, `mqtt.msgtype`, `arp.opcode`, `http.request.method` (and possibly `http.request.version`, `mqtt.conack.flags`) all need explicit one-hot or label-then-one-hot encoding, fitted on training data only.

---

## Strategy C — Data-driven feature selection (training-only)

**Definition:** Begin from a defensible superset of non-leakage features (Strategy B's 14 numeric columns, minus any that fail content verification), then apply a training-only selection procedure whose decisions are learned exclusively from the training partition. No selection statistic is ever computed on validation or test data.

### Candidate superset (pre-selection)
`http.content_length`, `tcp.len`, `udp.time_delta`, `dns.qry.qu`, `dns.retransmission`, `mqtt.hdrflags`, `mqtt.len`, `mbtcp.len`, `tcp.flags`, `mqtt.msgtype`, `arp.opcode`, `http.request.method`.

### Selection steps (future implementation, not performed here)
1. **Variance threshold:** drop any column with near-zero variance on training data only (catches `mbtcp.unit_id`, `arp.opcode` if constant in train).
2. **Univariate filter:** compute ANOVA F-score / mutual information against `Attack_type` on training data only; retain top-K by score.
3. **Correlation filter:** drop one of any pair of features with |Pearson| > 0.95 computed on training data only (reduces redundancy before the encoder).
4. **Wrapper/sanity:** optionally train a shallow probe on the training partition and rank features by contribution, again training-only.

### Expected feature count
Data-dependent; estimated 6–14 after selection. Not fixed by this design.

### Advantages
- Selection is anchored to actual DNN-EdgeIIoT training signal, not assumed.
- Explicitly guards against validation/test leakage by construction (statistics from train only).
- Adapts to class imbalance via the selection metric choice (e.g. class-weighted F).

### Disadvantages
- Adds complexity and a hyperparameter (top-K, correlation cutoff) that itself must be fixed before seeing validation results.
- Risk of selecting features that separate common classes (Normal/DDoS) while ignoring rare families (Fingerprinting, MITM); macro-F1 guardrail recommended.
- Resulting feature set is experiment-specific and must be fully documented for reproducibility.

### Generalization risks
- Low leakage risk by construction; moderate overfitting risk if top-K is tuned to the training label distribution. Mitigate by fixing K a priori and evaluating on withheld classes.

### Interpretability
- Moderate-to-low: final feature set is data-dependent; must be reported explicitly (column names + selection scores) for auditability.

### Compatibility with ProtoIDS encoder
- Compatible after resizing `fc1` to the selected count. The encoder architecture (128→64→32, BN/ReLU/Dropout 0.2, L2 norm) is independent of input dimension.

### Categorical encoding required?
Yes, for categorical columns in the superset; encoding (one-hot) must be fitted on training data only before any selection statistics.

---

## Strategy comparison

| Criterion | Strategy A | Strategy B | Strategy C |
|---|---|---|---|
| Expected feature count | 8 | ~20–24 (post one-hot) | 6–14 (data-dependent) |
| Categorical encoding | No | Yes | Yes (if categoricals in superset) |
| Leakage surface | Minimal | Low–moderate (protocol fields verified clean) | Low (train-only statistics) |
| Underfitting risk (rare families) | Moderate | Lower | Moderate–low |
| Interpretability | High | Moderate | Moderate–low |
| ProtoIDS encoder compatible? | Yes (fc1 resized to 8) | Yes (fc1 resized) | Yes (fc1 resized) |
| Reproducibility burden | Low | Moderate | High (must record selection pipeline) |
| Defensibility in capstone | Highest | High | Moderate (depends on rigorous logging) |

## Recommended strategy

**Strategy A (conservative flow-based features) is recommended as the starting point.**

Rationale:
1. It is the only strategy whose retained set is fully verified clean from the existing audit (no pending schema/content investigations).
2. It minimizes leakage surface — the highest priority for an open-set IDS where false confidence is the main failure mode.
3. If per-class recall for protocol-specific families proves inadequate, Strategy B can be adopted as a controlled extension **only after** the unverified columns (`http.request.method`, `dns.qry.name.len`, `tcp.flags` encoding, `mqtt.msgtype`) are content-verified.
4. Strategy C is a reasonable refinement for a later experiment once a baseline is established, but its added complexity is not justified for a first DNN-EdgeIIoT ProtoIDS configuration.

**No implementation occurs in this task.** The recommendation is a design input for a future user-approved implementation phase.
