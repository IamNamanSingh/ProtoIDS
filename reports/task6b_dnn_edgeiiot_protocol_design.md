# Task 6B — DNN-EdgeIIoT Feature Engineering & Open-Set Experimental Protocol Design

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6B — READ-ONLY research and experimental-design audit for the DNN-EdgeIIoT dataset
**Directory:** `experiments/dnn_edgeiiot_protocol_design/`
**Report:** `reports/task6b_dnn_edgeiiot_protocol_design.md`
**Status:** COMPLETE — design only. No implementation, training, inference, splitting, preprocessing, or threshold tuning performed.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` (2,219,201 rows × 63 columns, ~1.13 GB)

---

## Executive summary

The DNN-EdgeIIoT CSV has been safely isolated (Task 6A) and is now profiled in full. It is **not** ready to drop into the existing ProtoIDS CICIoT2023 pipeline: it has 63 columns with a wholly different schema (MQTT/Modbus/ARP/ICMP/DNS/HTTP fields rather than the CICIoT2023 41 features), 15 `Attack_type` categories rather than 31 known classes, no unknown-class samples, 33 constant/near-constant feature columns, 35 identifier/leakage candidates, and no train/validation/test split.

This document presents a read-only design audit across eight phases — feature inventory, feature-selection strategies, duplicate handling, open-set protocols, split & leakage prevention, ProtoIDS adaptation, evaluation plan, and research recommendations — for a **future** user-approved implementation phase. No code that trains, fits, splits, or preprocesses was created or executed. All deliverables are Markdown, JSON, and CSV documentation only.

Key design conclusions:
- **Recommended feature strategy:** Strategy A (conservative flow-based), 8 verified-clean numeric features (`http.content_length`, `tcp.len`, `udp.time_delta`, `dns.qry.qu`, `dns.retransmission`, `mqtt.hdrflags`, `mqtt.len`, `mbtcp.len`), resizing the ProtoIDS encoder first layer accordingly.
- **Recommended duplicate policy:** group-aware splitting with no record deletion; zero duplicate-group overlap across partitions enforced and reported.
- **Recommended open-set protocol:** Protocol A-style (Normal + selected known attacks train; withheld attack families as unknown in validation/test), manufactured by class withholding since the file has no unknown samples.
- **ProtoIDS adaptation:** reuse the encoder/prototype/distance methodology; re-derive input dimension, class count, prototypes/class, and **recalibrate the threshold** on DNN-EdgeIIoT validation data (never reuse the CICIoT2023 τ = 0.01360210180282595).
- **Evaluation:** use corrected KRR = FP/(FP+TN) and FAR = FN/(FN+TP) with UNKNOWN as the positive class (verified against archived CICIoT2023 JSONs in `test_open_set_metrics.py`); accuracy alone is insufficient.

---

## Phase 1 — Feature inventory (verified)

A complete inventory of all 63 columns was produced at `experiments/dnn_edgeiiot_protocol_design/feature_inventory.csv`. Every feature is classified as:
1. Retain candidate
2. Remove: constant or near-constant
3. Remove: direct identifier
4. Remove: timestamp or time-derived leakage risk
5. Remove: target leakage risk
6. Requires further investigation
7. Categorical feature requiring an explicit encoding strategy

`Attack_label` and `Attack_type` are classified as supervisory targets, not features.

### Headline results

| Category | Count | Examples |
|---|---|---|
| Retain candidate (verified clean) | 8 | `http.content_length`, `tcp.len`, `udp.time_delta`, `dns.qry.qu`, `dns.retransmission`, `mqtt.hdrflags`, `mqtt.len`, `mbtcp.len` |
| Remove: constant or near-constant | 33 | `icmp.unused`, `http.tls_port`, `tcp.connection.*`, `dns.qry.type`, `mqtt.proto_len`, `mqtt.ver`, … |
| Remove: direct identifier | IPs, ports, stream/transaction IDs | `ip.src_host`, `ip.dst_host`, `tcp.srcport`, `tcp.dstport`, `udp.port`, `udp.stream`, `mbtcp.trans_id` |
| Remove: timestamp leakage | 2 | `frame.time`, `icmp.transmit_timestamp` |
| Remove: target leakage / payload | 6 | `http.file_data`, `http.request.uri.query`, `http.referer`, `http.request.full_uri`, `tcp.payload`, `mqtt.msg` |
| Remove: protocol per-packet fingerprint | ~9 | `icmp.checksum`, `icmp.seq_le`, `tcp.ack`, `tcp.ack_raw`, `tcp.checksum`, `tcp.seq`, `tcp.options` |
| Requires further investigation | ~9 | `arp.opcode`, `tcp.flags`, `mqtt.msgtype`, `http.request.method`, `dns.qry.name.len`, … |
| Label columns (not features) | 2 | `Attack_label`, `Attack_type` |

Two schema/content mismatches were flagged for investigation before any use:
- `dns.qry.name.len` (dtype int64) contains domain names such as `raspberrypi.local`, not lengths.
- `http.request.method` (dtype float64) contains `GET`/`POST` strings.

These must be domain-verified before encoding; they are **not** assumed safe.

---

## Phase 2 — Feature selection strategies

Three strategies documented in `feature_selection_strategies.md`:

### Strategy A — Conservative flow-based features (RECOMMENDED)
8 verified-clean numeric flow measurements. No categorical encoding. Minimal leakage surface. Encoder first layer resized 41→8. Best for a first DNN-EdgeIIoT ProtoIDS configuration.

### Strategy B — Extended protocol-aware features
Strategy A + ~6 protocol-semantics fields (`tcp.flags`, `mqtt.msgtype`, `arp.opcode`, `http.request.method`, etc.) requiring one-hot encoding. ~20–24 features post-encoding. Better per-family recall potential but depends on verifying the schema/mismatch columns first.

### Strategy C — Data-driven feature selection (training-only)
Training-only variance threshold, univariate filter (ANOVA F / mutual information), and correlation filter. 6–14 features data-dependent. Higher reproducibility burden; suitable as a refinement after a baseline exists.

**Recommendation:** adopt Strategy A as the starting point; promote to Strategy B only after the unverified columns are content-verified; consider C in a later experiment.

---

## Phase 3 — Duplicate analysis & handling strategy

Full details in `duplicate_handling_strategy.md`.

### Verified findings
- Exact within-chunk duplicates: **819 rows** (chunksize 100,000).
- Cross-chunk duplicates: **≥807 rows** — lower bound only; the 2M-entry hash cap was hit, so the true count is higher.
- Total duplicate count is **unknown** without a second pass.

### Recommended policy (not implemented)
1. **Do not delete or rewrite any records.**
2. Compute a duplicate-group ID (stable hash of selected feature columns) per row.
3. **Group-aware splitting:** all members of a duplicate group go to the same partition; zero duplicate-group overlap across train/validation/test.
4. Report per-partition duplicate statistics (group count, rows, max group size).
5. Separately audit conflicting-label duplicates (identical features, different `Attack_type`) as a read-only data-quality check; flag, do not silently relabel.

This prevents the encoder from memorizing flows that appear in both training and test, which would inflate KRR/FAR.

---

## Phase 4 — Class taxonomy & open-set protocols

Full details in `open_set_protocols.md`.

### Verified taxonomy (`Attack_type`, 15 classes)

| Class | Count | % |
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

`Attack_label == 0` ⟺ `Attack_type == "Normal"` exactly. Severe imbalance: Normal 72.8%; MITM and Fingerprinting (~1k each) are too small for reliable per-class prototype learning.

### Open-set manufacturing
The file has **no unknown-class samples**. Unknowns must be manufactured by **class withholding**: entire `Attack_type` families held out of training and presented only in validation/test as the unknown class (ProtoIDS unknown index = N_known). This matches the CICIoT2023 `withheld_classes`/`open_set=True` design and avoids inventing attack-family mappings.

### Protocol A — Known Normal + known attacks + withheld attacks (RECOMMENDED)
Train on Normal + selected attack families; withhold 4–5 diverse families (e.g. Backdoor, Port_Scanning, XSS, Ransomware — each ≥10k samples for stable FAR) as unknown in validation/test. N_known ≈ 9, unknown index = 9, total model classes = 10.

### Protocol B — Multiple unknown attack families
Train on Normal + a smaller core (e.g. 5 known); withhold 8–9 families as unknown. Stresses the detector with diverse unseen behavior, but FAR becomes an aggregate over dissimilar families and small families (MITM, Fingerprinting) yield unstable per-family FAR.

### Guardrails (pre-registered)
- Withheld families chosen **before** seeing validation/test results; recorded and frozen.
- Validation/test labels never used to select features, choose withheld families, or tune τ beyond the pre-specified calibration.
- Normal included as a known class in both protocols.
- Unknown samples never enter supervised training loss.

---

## Phase 5 — Split design & leakage prevention

Full details in `split_and_leakage_prevention.md`.

### Recommended specification (design, not implemented)
- **Primary method:** group-aware stratified splitting keyed on duplicate-group ID (all members of an identical-feature group in one partition).
- **Ratios:** train 70% / validation 15% / test 15% of known-class samples (group-level), stratified by class.
- **Seed:** fixed (e.g. 42), recorded.
- **Unknown samples:** excluded from training; validation and test only.
- **Scaler:** fitted on known-train only; validation/test/unknown transformed with the frozen fit.
- **Categorical encoder:** fitted on known-train only (if any categorical features adopted).
- **Threshold τ:** calibrated on known-validation min distances (90th percentile); unknown-validation distances never used.
- **Post-split check:** zero duplicate-group IDs shared across partitions; report if violated.

### Alternatives evaluated
- **Stratified random:** simple but does not separate duplicates/campaigns — acceptable only as a sensitivity baseline with duplicate-group separation added.
- **Time-aware:** conditional on `frame-time` parseability/continuity verification (not yet done); candidate for a secondary robustness experiment.

### Why random splitting alone is insufficient
Duplicate flows (819 within-chunk + ≥807 cross-chunk) and time-correlated attack campaigns mean a random split can place near-identical flows across partitions, letting the model memorize rather than generalize — inflating KRR/FAR. Group-aware splitting directly mitigates this.

---

## Phase 6 — ProtoIDS adaptation design

Full details in `protoids_adaptation_design.md`.

### Carried over from CICIoT2023 (methodology)
- Encoder skeleton: Linear→BN→ReLU→Dropout→Linear→ReLU→Linear→L2 norm.
- Cosine distance `d = 1 − z·p` on L2-normalized embeddings.
- Nearest-prototype classification; UNKNOWN by `min_distance > τ`.
- Unknown class excluded from supervised loss (known-mask in `training.py`).
- Adam optimizer, ReduceLROnPlateau scheduler, K-means prototype init (random_state=42).

### Must be re-derived for DNN-EdgeIIoT (NOT assumed)
| Element | CICIoT2023 | DNN-EdgeIIoT |
|---|---|---|
| Input features | 41 | 8 (Strategy A) or post-encoding count |
| Encoder `fc1` size | 41 | resized to `input_dim` |
| Known classes | 31 | N_known per protocol (e.g. 5 or 9) |
| Unknown class index | 31 | N_known |
| Prototypes total | 93 | N_known × prototypes/class |
| Threshold τ | 0.01360210180282595 (frozen) | **recalibrated** on DNN-EdgeIIoT validation |
| Embedding dim | 32 | keep 32 (reusable) |
| Prototypes/class | 3 | re-validate (1–4 candidates) |

All DNN-EdgeIIoT artifacts must live under a separate experiment directory; nothing under `experiments/reproducibility_2026_12_05/` or any existing checkpoint/source is touched.

---

## Phase 7 — Evaluation plan

Full details in `evaluation_protocol.md`.

### Positive class & denominators
UNKNOWN is the positive class:
- **KRR** = FP / (FP + TN) [known rejected as unknown], denominator = all known.
- **FAR** = FN / (FN + TP) [unknown accepted as known], denominator = all unknown.
These corrected definitions were verified against every archived CICIoT2023 open-set JSON in `test_open_set_metrics.py`.

### Metric suite
Overall accuracy, known-class accuracy, macro precision/recall/F1, weighted F1, KRR, FAR, unknown precision/recall/F1, confusion matrix, per-class KRR & acceptance, AUROC, AUPRC.

### Why accuracy is insufficient
Normal is 72.8%; accepting everything gives ~72.8% accuracy with FAR = 100%. KRR and FAR measure the two distinct open-set failure modes; accuracy cannot.

### Cross-dataset comparison rules
Descriptive only. Never claim better/worse than CICIoT2023 on raw KRR/FAR (different features, classes, imbalance, threshold). Compare methodology, not magnitudes; AUROC/AUPRC only comparatively fair (threshold-independent but prior-sensitive).

---

## Phase 8 — Final research recommendations

| # | Recommendation | Basis |
|---|---|---|
| 1 | **Feature-selection strategy:** Strategy A (8 verified-clean flow features) | Verified clean from audit; minimal leakage |
| 2 | **Duplicate policy:** group-aware split, zero cross-partition overlap, no deletion | Prevents memorization leakage; preserves distribution |
| 3 | **Open-set protocol:** Protocol A (Normal + known attacks train; withheld families as unknown) | Matches ProtoIDS contract; withholding manufactures unknowns |
| 4 | **Split method:** group-aware stratified, train 70/val 15/test 15, fixed seed | Honest generalization; separable duplicates |
| 5 | **Model architecture:** ProtoIDS skeleton, `input_dim=8` (A) or post-encoding count, embedding 32, prototypes/class re-validated (1–4), unknown index = N_known | Methodology reused; hyperparameters re-derived |
| 6 | **Evaluation:** corrected KRR/FAR, UNKNOWN positive, full metric suite, τ recalibrated on known-validation | Consistent with verified CICIoT2023 definitions |
| 7 | **Do not reuse CICIoT2023 τ (0.01360210180282595)** | Dataset- and feature-specific; must be recalibrated |

### Fact vs. recommendation vs. assumption

**Verified facts (from dataset):**
- 2,219,201 rows × 63 columns; ~1.13 GB; SHA-256 `1d3ef6c7…46cb5` (bitwise-identical copy, original untouched).
- `Attack_label`: 0=1,615,643 / 1=603,558. `Attack_type`: 15 classes; Normal 72.8%; MITM/Fingerprinting ~1k each.
- 0 missing, 0 infinite values; 33 constant/near-constant feature columns; 819 within-chunk + ≥807 cross-chunk duplicates.
- 35 identifier/leakage candidates; ≤12 verified-clean informative non-leakage features; 8 Strategy-A features.

**Evidence-based recommendations:** all items in the table above (strategies, policies, protocols, architecture shape) — grounded in the audit but **not experimentally validated**.

**Assumptions still requiring testing:**
- `frame.time` parseability/continuity (for time-aware splitting).
- Conflicting-label duplicate rows (data-quality audit).
- Content of schema/mismatch columns (`dns.qry.name.len`, `http.request.method`).
- `num_prototypes_per_class`, learning rate, λcompact, threshold percentile — require a training experiment.

---

## Limitations

- Design only: no training, inference, splitting, scaling, encoding, or threshold tuning was performed; all numeric proposals (ratios, prototype counts, λ, percentile) are unverified on DNN-EdgeIIoT.
- Unknown-class performance cannot be estimated without choosing withheld families and running validation inference.
- Feature effectiveness (can 8 flow measurements separate 14 attack families?) is unknown until training.
- Rare families (MITM, Fingerprinting) may be too small for stable prototype learning or per-family FAR estimates.
- Cross-dataset claims vs CICIoT2023 are explicitly out of scope as valid comparisons.

---

## Final verification checklist

| Check | Status |
|---|---|
| All 8 Phase 2–8 deliverables exist under `experiments/dnn_edgeiiot_protocol_design/` | PASS |
| Main report exists at `reports/task6b_dnn_edgeiiot_protocol_design.md` | PASS |
| Original CSV at `DNN-EdgeIIoT-dataset.csv/DNN-EdgeIIoT-dataset.csv` untouched | PASS |
| Isolated CSV at `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` untouched (SHA-256 matches Task 6A) | PASS |
| No model training performed | PASS |
| No inference / evaluation performed | PASS |
| No scaler or encoder fitted | PASS |
| No train/validation/test split generated | PASS |
| No threshold tuning performed | PASS |
| No source code modified | PASS |
| No model checkpoints or prototypes modified | PASS |
| No existing Task 5B–5P artifact or report modified | PASS |
| No executable preprocessing pipeline created | PASS |
| All deliverables are Markdown / JSON / CSV only | PASS |
| Task 6B stops here; no Task 6C started | PASS |

**Stopping rule:** Task 6B is complete. No implementation (Task 6C) begins without explicit user approval.
