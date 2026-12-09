# Task 6C.1 — DNN-EdgeIIoT Frozen Protocol Verification and Ambiguity Resolution

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C.1 — Independent audit of the Task 6C frozen DNN-EdgeIIoT protocol (READ-ONLY)
**Status:** COMPLETE — read-only audit; no implementation performed
**Date completed:** 2026-12-06
**Directory:** `experiments/dnn_edgeiiot_protocol_verification/`
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## Read-only restriction compliance (verified)

| Restriction | Status | Evidence |
|---|---|---|
| Original CSV never moved / written | PASS | SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` unchanged |
| Isolated CSV hash unchanged | PASS | Same hash as Task 6A |
| No train/validation/test split generated | PASS | No partition files created |
| No preprocessing executed | PASS | No scaling/encoding fitted |
| No scaler or encoder fitted | PASS | None executed |
| No model training | PASS | None executed |
| No inference | PASS | None executed |
| No threshold tuning | PASS | τ not calibrated or swept |
| No source code modified | PASS | `src/` untouched |
| CICIoT2023 untouched | PASS | `experiments/reproducibility_2026_12_05/` untouched |
| Task 5B–5P artifacts untouched | PASS | Read-only |
| Task 6A–6C artifacts untouched | PASS | Not overwritten; only new files created in the verification directory |
| X-IIoTID untouched | PASS | Not accessed |
| No files deleted | PASS | None deleted |

**STOP after this report.** Task 6D (implementation) is NOT authorized and begins only on explicit user approval.

---

## Executive summary

Task 6C.1 independently re-verified the Task 6C frozen protocol against the actual DNN-EdgeIIoT CSV (full 2,219,201-row chunked pass) and found:

1. **Class-count error (CORRECTED):** There are exactly **15 `Attack_type` values** (matching Task 6A), not 16. Task 6C's Protocol A listed 12 known classes but claimed `N_known=13` / total model classes=14. Corrected: **N_known=12**, `unknown_class_index=12`, total model classes=**13** (Protocol A). Protocol B total model classes corrected from 13 to **9** (8 known + 1 unknown index). Prototypes total Protocol A corrected 39→36.

2. **Feature suitability (PROVISIONAL):** The three retained features are confirmed sparse but each carries distinct signal. `tcp.len` is nonzero for most TCP classes but **100% zero for DDoS_ICMP, DDoS_UDP, Fingerprinting, Port_Scanning**. `http.content_length` is 98% zero and meaningful mainly for Vulnerability_scanner. `mqtt.hdrflags` is nonzero only in Normal (~20%), zero for all attacks. They are protocol-presence indicators, not rich flow magnitudes. Input thinness for 12-class open-set discrimination is an untested assumption.

3. **Duplicate grouping (BLOCKED — critical):** Task 6C's frozen Option B (hash of the three retained features) creates one all-zero group of **1,563,132 rows = 70.4% of the dataset**, mixing Normal + DDoS_ICMP + DDoS_UDP + Fingerprinting + Port_Scanning + other attacks in a single mixed-label group. This makes group-aware stratified splitting **impractical as specified**. Recommended fix: Option A (hash of the full non-label/non-leakage feature row), where exact duplicates are rare (~0.04–0.07%) and groups are mostly singletons.

4. **Unknown allocation (PROVISIONAL):** Uploading (37,634 rows) allocated train 0% / val ~15% / test ~15% / held-out ~70%. Unknown-validation distances must NOT be used for threshold calibration; τ calibrated on known-validation distances only. Test set consumed once, locked.

5. **Model configuration (PROVISIONAL):** Encoder architecture, cosine distance, unknown-masked loss, Adam, KMeans init carried over from CICIoT2023 methodology. input_dim=3 and N_known corrected (see above). `prototypes_per_class=3`, epoch_limit=100, λ values, threshold percentile are untested first-cut assumptions (BLOCKED pending training).

6. **Evaluation (PROVISIONAL):** KRR = FP/(FP+TN), FAR = FN/(FN+TP) with UNKNOWN as positive class — correct and verified convention. Accuracy not primary. Cross-dataset comparison descriptive only. Acceptance criteria marked illustrative (must be re-registered).

**Overall verdict: NOT READY FOR IMPLEMENTATION.** The duplicate-grouping decision is BLOCKED and must be resolved (Option B → Option A) before Task 6D. Class-count and prototype-count corrections must be applied to Task 6C's design files. All other areas are PROVISIONAL pending a baseline training run.

---

## Phase 1 — Class-count inconsistency: resolved

### Independent enumeration from the CSV (full file, chunked)

| # | Exact label | Exact count | % of rows | Proposed role |
|---|---|---|---|---|
| 1 | Normal | 1,615,643 | 72.80% | known (both protocols) |
| 2 | DDoS_UDP | 121,568 | 5.48% | known (both protocols) |
| 3 | DDoS_ICMP | 116,436 | 5.25% | known (both protocols) |
| 4 | SQL_injection | 51,203 | 2.31% | known (both protocols) |
| 5 | Password | 50,153 | 2.26% | known (both protocols) |
| 6 | Vulnerability_scanner | 50,110 | 2.26% | known (both protocols) |
| 7 | DDoS_TCP | 50,062 | 2.26% | known (both protocols) |
| 8 | DDoS_HTTP | 49,911 | 2.25% | known (both protocols) |
| 9 | Uploading | 37,634 | 1.70% | withheld unknown (both protocols) |
| 10 | Backdoor | 24,862 | 1.12% | known (A) / unknown (B) |
| 11 | Port_Scanning | 22,564 | 1.02% | known (A) / unknown (B) |
| 12 | XSS | 15,915 | 0.72% | known (A) / unknown (B) |
| 13 | Ransomware | 10,925 | 0.49% | known (A) / unknown (B) |
| 14 | MITM | 1,214 | 0.05% | excluded (too few samples) |
| 15 | Fingerprinting | 1,001 | 0.05% | excluded (too few samples) |
| | **TOTAL** | **2,219,201** | **100.0%** | |

### Verification results

- **Distinct `Attack_type` values: 15** (verified against the CSV; matches Task 6A). Task 6C's implication of 16 is incorrect.
- Missing `Attack_type`: 0. Missing `Attack_label`: 0.
- No spelling, whitespace, or capitalization variants (all 15 stripped forms match raw forms exactly).
- `Attack_label == 0 ⟺ Attack_type == "Normal"` exactly; 0 mismatches.
- **Normal IS included in the count of known classes** (it is known class #1 in both protocols).

### Arithmetic correction

Task 6C's Protocol A stated "Normal + 12 attack families = 13 known." The listed known classes are Normal + **11** attack families (DDoS_UDP, DDoS_ICMP, SQL_injection, Password, Vulnerability_scanner, DDoS_TCP, DDoS_HTTP, Backdoor, Port_Scanning, XSS, Ransomware) = **12 known**, not 13.

| Item | Task 6C value | Corrected value |
|---|---|---|
| Protocol A N_known | 13 | **12** |
| Protocol A unknown_class_index | 13 | **12** |
| Protocol A total model classes | 14 | **13** |
| Protocol B total model classes | 13 | **9** (8 known + 1 unknown index) |
| Protocol A prototypes total | 39 | **36** (12 × 3) |

> Task 6C incorrectly conflated "15 distinct Attack_type values" with "total model classes." The ProtoIDS model has N_known known classes plus **one** unknown class index; all withheld families map to that single unknown class. Protocol A: 12 + 1 = 13. Protocol B: 8 + 1 = 9.

---

## Phase 2 — Three-feature suitability audit

### Verified statistics (full file, chunked)

| Feature | Zero % | Nonzero % | Missing | Inf | Min | Max | Mean | Std | Unique values | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| `tcp.len` | 70.4367 | 29.5633 | 0 | 0 | 0 | 65,228 | 121.443 | 499.681 | 1,485 | RETAIN |
| `http.content_length` | 98.0021 | 1.9979 | 0 | 0 | 0 | 83,655 | 4.808 | 96.423 | 43 | RETAIN WITH CAVEAT |
| `mqtt.hdrflags` | 85.0359 | 14.9641 | 0 | 0 | 0 | 224 | 11.971 | 43.217 | 5 | RETAIN WITH CAVEAT |
| `udp.time_delta` | 99.8831 | 0.1169 | 0 | 0 | 0 | 529 | 0.354 | 11.532 | 441 | REMOVE |
| `dns.qry.qu` | 99.9066 | 0.0934 | 0 | 0 | 0 | 1,028 | 0.072 | 6.182 | 68 | REMOVE |
| `dns.retransmission` | 99.9169 | 0.0831 | 0 | 0 | 0 | 28 | 0.012 | 0.564 | 4 | REMOVE |
| `mqtt.len` | 88.7767 | 11.2233 | 0 | 0 | 0 | 39 | 1.983 | 7.649 | 4 | REMOVE |
| `mbtcp.len` | 99.9932 | 0.0068 | 0 | 0 | 0 | 27 | 0.001 | 0.171 | 8 | REMOVE |

### Feature-by-feature assessment

**`tcp.len` (RETAIN).** Genuine magnitude variation when nonzero: nonzero median = 41, p75 = 495, p90 = 1,440, max = 65,228. It separates TCP-carrying flows from ICMP/UDP-only flows. However, it is **100% zero for DDoS_ICMP, DDoS_UDP, Fingerprinting, and Port_Scanning** — those classes contribute no signal on this feature. Nonzero is concentrated in Vulnerability_scanner (84%), DDoS_TCP (58%), Backdoor (46%), Ransomware (39%), MITM (32%), DDoS_HTTP (35%).

**`http.content_length` (RETAIN WITH CAVEAT).** 98% zero. When nonzero (44,337 rows), values concentrate at 277 (p25–p90 all = 277) with a long tail to 83,655. It is meaningful chiefly as a **Vulnerability_scanner-presence indicator** (77% nonzero), with minor signal in Password (7%), XSS (7%), DDoS_HTTP (1.4%). Zero for Normal and all other classes. Sparse = under-signal, not leakage.

**`mqtt.hdrflags` (RETAIN WITH CAVEAT).** 85% zero but exactly 5 discrete nonzero values {16, 32, 48, 224} = MQTT control-packet types (CONNECT/CONNACK/PUBLISH/etc.). Nonzero **only in Normal (~20%)**, zero for every attack class. It is a protocol-category indicator specific to Normal MQTT traffic, not a general flow magnitude. Medium leakage risk (MQTT-specific, environment-dependent coverage).

### Do the three features provide independent information?

Partially. Each fires on a different subset:
- `tcp.len` → TCP-carrying flows (most classes except ICMP/UDP attacks)
- `http.content_length` → Vulnerability_scanner / Password / XSS / DDoS_HTTP
- `mqtt.hdrflags` → Normal MQTT traffic only

They are **protocol-presence indicators**, not rich per-flow magnitudes. Combined they give the encoder TCP-ness, HTTP-ness (vuln-scanner), and MQTT-ness (normal). This is thin information for 12-class open-set discrimination, but it is the defensible maximum among verified-clean numeric columns.

### Alternative representation

No fourth verified-clean numeric column clears the near-constant threshold among previously audited columns. Remaining candidates (`tcp.flags`, `arp.opcode`, `mqtt.msgtype`, `http.request.method`, `dns.qry.name.len`, etc.) either require categorical encoding (not yet verified) or are flagged as leakage/quality-issues in Task 6A (`dns.qry.name.len` contains domain names; `http.request.method` contains GET/POST strings). **A larger input_dim is BLOCKED pending column verification.**

### Conclusion on feature count

**Do not force exactly three.** Three is the defensible maximum given verified-clean columns. Fewer (e.g. `tcp.len` only, or `tcp.len` + `http.content_length`) would be acceptable if the team wants maximal simplicity, but would discard the Vulnerability_scanner and Normal-MQTT signals respectively. Retaining three is defensible; the critical caveat is that they are sparse presence indicators and the open-set separation capacity is untested until training.

**Verdict: PROVISIONAL.** Three features retained, but characterized honestly as thin/sparse; input sufficiency for 12-class open-set detection is an untested assumption requiring a baseline training run.

---

## Phase 3 — Duplicate grouping: BLOCKED (critical finding)

Task 6C froze Option B: duplicate-group ID = hash of the three retained features only. This is **not defensible** for this dataset.

### The killer finding

The all-zero retained-feature triple (`tcp.len=0`, `http.content_length=0`, `mqtt.hdrflags=0`) covers **1,563,132 rows = 70.4367% of the dataset**. This single "group" mixes multiple `Attack_type` labels:
- DDoS_ICMP (116,436) — tcp.len 100% zero
- DDoS_UDP (121,568) — tcp.len 100% zero
- Fingerprinting (1,001) — tcp.len 100% zero
- Port_Scanning (22,564) — tcp.len 100% zero
- Plus many Normal rows and other attacks where all three indicators are zero

Under Option B, ~29 groups hold 96.8% of all rows; the all-zero group alone holds 70.4%. Because this group spans multiple classes, it **cannot be assigned to one partition without destroying class stratification**, and splitting it would violate the group-aware invariant. Conflicting-label duplicates within it would number in the hundreds of thousands.

### Option comparison

| Option | Key | Over-grouping | Under-grouping | Conflicting-label | Leakage quality | Split practicality | Verdict |
|---|---|---|---|---|---|---|---|
| A | Full non-label row minus identifiers/timestamps/leakage | LOW (exact dups rare ~0.04–0.07%) | Low | Low (rare) | HIGH | PRACTICAL | **RECOMMENDED** |
| B | 3 retained features (frozen) | SEVERE (1 group = 70% of data) | Semantically meaningless | SEVERE (confirmed) | POOR | IMPRACTICAL | **REJECTED** |
| C | Retained + safe attribute (e.g. udp.port) | Still SEVERE (~70.3% in one group) | Low | SEVERE | POOR | IMPRACTICAL | INSUFFICIENT |
| D | Session/flow identifiers (IPs, ports) | Low | Low | N/A | POOR (leakage) | Practical but unsafe | **BLOCKED** |

### Recommendation

Replace Task 6C's frozen Option B with **Option A** (hash of the full feature row excluding labels, identifiers, timestamps, and leakage columns). Exact full-row duplicates are rare (Task 6B: 819 within-chunk + ≥807 cross-chunk lower bound), so groups are mostly singletons, stratification is preserved, and exact repeated-flow memorization is prevented without deletion. Retain the "flag conflicting labels, do not relabel" rule.

**Limitation:** Exact duplicate count above the 819+807 lower bound was not fully enumerated (Task 6B hit a 2M-entry hash cap), but this does not change the verdict.

**Verdict: BLOCKED.** Task 6D cannot proceed with Option B as specified; the grouping key must be revised to Option A (or equivalent) first.

---

## Phase 4 — Unknown-class allocation: resolved / provisional

### Verified population (Protocol A)

| Population | Class(es) | Total | Train | Validation | Test | Held-out |
|---|---|---|---|---|---|---|
| Known | 12 known classes | 2,179,352 | ~70% | ~15% | ~15% | — |
| Unknown | Uploading | 37,634 | **0%** | ~15% (~5,645) | ~15% (~5,645) | ~70% (~26,344) |
| Excluded | MITM + Fingerprinting | 2,215 | — | — | — | 2,215 |

### Unambiguous rules

- **Unknown samples never enter supervised training.** train share = 0%.
- **Withheld 70% (~26,344 Uploading rows) is excluded from the experiment** — not added to training (would violate open-set contract / invalidate FAR), not used to fit preprocessing (would leak unknown distribution into the scaler).
- **Unknown validation samples (~5,645) used for reporting/sanity check only**, NOT for threshold calibration. τ calibrated on **known-validation min distances only** (90th percentile).
- **Unknown test samples (~5,645) used once** (locked) for the final FAR measurement. Never used for threshold selection, model selection, or any tuning. Test set closed after.
- **Classification populations:** known training / known validation / known test / unknown validation / unknown test / excluded (MITM, Fingerprinting) are six disjoint populations.

### Why unknown validation must not calibrate τ

Using unknown-distances to choose τ optimistically biases the reported validation FAR and does not generalize to the locked test set. The frozen 90th-percentile rule on known-validation distances stands.

**Verdict: PROVISIONAL.** Allocation table is explicit and defensible; the 15/15/70 split is a reasonable first choice but the 70% hold-out vs. 100%-to-val+test tradeoff is a controlled sensitivity decision (BLOCKED pending training).

---

## Phase 5 — Model configuration review

### Parameter classification

| Parameter | Value | Classification | Basis |
|---|---|---|---|
| Encoder skeleton | Linear→BN→ReLU→Dropout→Linear→ReLU→Linear→L2 norm | Reused methodology | Carried over from CICIoT2023 |
| Distance / loss | Cosine `d=1−z·p`; unknown masked from loss | Reused methodology | Required open-set contract |
| Optimizer | Adam, lr=0.001 | Reused lr value (untested on this data) | Carried over; dataset-specific in practice |
| Scheduler | ReduceLROnPlateau(factor=0.5, patience=10) | Reused methodology | First-cut patience |
| Prototype init | KMeans k=3 per class, seed 42 | Reused methodology | k is untested candidate |
| Embedding dim | 32 | Reused | Compatible prototype space |
| input_dim | **3** (corrected) | Dataset-specific | Verified defensible feature set |
| N_known / unknown index / total classes | **12 / 12 / 13** (corrected) | Dataset-specific | Verified from CSV (15 − 1 − 2) |
| Prototypes total | **36** (corrected from 39) | Dataset-specific | 12 × 3 |
| Threshold τ | **recalibrated** (90th percentile known-val) | Dataset-specific | CICIoT2023 τ NOT reused |
| prototypes_per_class | 3 | UNTESTED ASSUMPTION | Candidate 1–4; needs training |
| epoch_limit | 100 | UNTESTED ASSUMPTION | First-cut |
| batch size | 256 | UNTESTED ASSUMPTION | First-cut |
| λ_scale / λ_compact | 16.0 / 0.1 | UNTESTED ASSUMPTION | Loss balance unknown |
| threshold percentile | 90th | UNTESTED ASSUMPTION | KRR/FAR tradeoff unknown |

### Is an encoder with 3 inputs reasonable?

**As a frozen baseline: yes, minimally** — the 3→128→64→32 stack has capacity and 32-D L2 embeddings are prototype-compatible.

**As an open-set solution: uncertain** — all three features are sparse protocol-presence indicators (see Phase 2). Input information thinness, not architecture depth, is the likely bottleneck. Whether 3 features suffice for 12-class open-set discrimination is an untested assumption requiring a baseline training run. If training shows poor separation, the remedy is additional verified-clean features (currently BLOCKED), not a deeper encoder.

### Corrections applied

Task 6C's Protocol A model configuration overcounted classes (N_known 13→12, unknown index 13→12, total classes 14→13, prototypes 39→36). Protocol B total model classes corrected 13→9.

**Verdict: PROVISIONAL.** Architecture and dataset-specific values are now corrected; all hyperparameters (prototypes/class, epoch, lr, λ, percentile) are untested and BLOCKED pending a baseline training run.

---

## Phase 6 — Final protocol verdict

| Area | Current decision | Verdict | Classification |
|---|---|---|---|
| Class taxonomy | 13 known + 1 unknown + 2 excluded (=16 claimed) | **CORRECTED:** 12 known + 1 unknown + 2 excluded (=15 actual); Protocol A unknown_class_index=12, total classes=13; Protocol B total classes=9 | CORRECTED (was wrong) |
| Feature selection | 3 features (tcp.len, http.content_length, mqtt.hdrflags) | **PASS as defensible set** but characterized as thin/sparse presence indicators; input sufficiency untested | PROVISIONAL |
| Duplicate grouping | Option B — hash of 3 retained features | **BLOCKED:** all-zero triple = 70.4% of data, mixed labels, makes stratified splitting impractical; revise to Option A | BLOCKED |
| Unknown allocation | Train 0% / val ~15% / test ~15% / hold-out ~70%; τ on known-val only | **PASS** explicit and defensible | PROVISIONAL (hold-out split is a sensitivity choice) |
| Split methodology | Group-aware stratified 70/15/15, seed 42 | **PROVISIONAL:** sound in principle but depends on resolving grouping key (Option A) | PROVISIONAL |
| Model configuration | input_dim=3, N_known=12, 3 prototypes/class, 90th-percentile τ | **PROVISIONAL:** values corrected, but prototypes/class, epoch, lr, λ, percentile untested | PROVISIONAL |
| Evaluation | KRR=FP/(FP+TN), FAR=FN/(FN+TP), UNKNOWN positive; accuracy not primary | **PASS** correct convention; acceptance criteria illustrative (must re-register) | PROVISIONAL |

### Overall

**Task 6C protocol is NOT ready for implementation.** One area is BLOCKED (duplicate grouping) and must be resolved before Task 6D. The class-count arithmetic and prototype count require correction in Task 6C's design files. All other areas are PROVISIONAL pending a baseline training run to validate hyperparameters and input sufficiency.

---

## Corrections to previous design (Task 6C)

| File | Item | Task 6C stated | Corrected value |
|---|---|---|---|
| `known_unknown_class_protocol.csv` | Protocol A N_known | 13 | **12** |
| `known_unknown_class_protocol.csv` | Protocol A unknown_class_index | 13 | **12** |
| `known_unknown_class_protocol.csv` | Protocol A total model classes | 14 | **13** |
| `known_unknown_class_protocol.csv` | Protocol B withheld count | 5 | 5 (correct) |
| `known_unknown_class_protocol.csv` | Protocol B total model classes | 13 | **9** |
| `model_configuration.json` | Protocol A prototypes total | 39 | **36** |
| `model_configuration.json` | Prototypes/class | 3 | 3 (unchanged, but untested candidate) |
| `duplicate_grouping_specification.md` | Grouping key | 3 retained features (Option B) | **REVISE to Option A** (full non-label row) |
| `split_specification.md` | Group-aware stratified split | — | **Sound, contingent on grouping fix** |

> Previous Task 6A/6B/6C files were **not modified** (read-only). These corrections are documented here in Task 6C.1 and must be applied to Task 6C's design files before implementation.

---

## Remaining blockers

1. **Duplicate grouping key** (BLOCKED): Task 6C Option B rejected; adopt Option A. Required before any split is generated.
2. **Class-count correction** (required): Apply N_known=12, unknown index=12, total classes=13 (Protocol A), total classes=9 (Protocol B), prototypes=36 (Protocol A) to Task 6C design files.
3. **Hyperparameter validation** (BLOCKED pending training): prototypes/class ∈ {1,2,3,4}, lr, λ_scale, λ_compact, threshold percentile, epoch_limit — require a baseline training run.
4. **Input sufficiency** (untested): 3 sparse features for 12-class open-set discrimination; validate via baseline training.
5. **Additional features** (BLOCKED): a 4th+ verified-clean column requires verifying schema/mismatch columns (`http.request.method`, `dns.qry.name.len`, etc.) — currently leakage/quality-flagged.
6. **Conflicting-label duplicate audit** (read-only, not yet performed): quantify groups with >1 Attack_type under the chosen grouping key.
7. **Time-aware splitting** (BLOCKED): `frame.time` parseability/continuity unverified.

---

## Deliverables

| # | Path | Type |
|---|---|---|
| 1 | `experiments/dnn_edgeiiot_protocol_verification/verified_class_taxonomy.csv` | CSV |
| 2 | `experiments/dnn_edgeiiot_protocol_verification/feature_suitability_audit.csv` | CSV |
| 3 | `experiments/dnn_edgeiiot_protocol_verification/feature_distribution_summary.csv` | CSV |
| 4 | `experiments/dnn_edgeiiot_protocol_verification/duplicate_grouping_comparison.md` | Markdown |
| 5 | `experiments/dnn_edgeiiot_protocol_verification/unknown_sample_allocation.md` | Markdown |
| 6 | `experiments/dnn_edgeiiot_protocol_verification/model_configuration_review.md` | Markdown |
| 7 | `experiments/dnn_edgeiiot_protocol_verification/protocol_verification_manifest.json` | JSON |
| 8 | `reports/task6c1_dnn_edgeiiot_protocol_verification.md` | Markdown (this report) |

---

## Final stopping rule

Task 6C.1 is read-only and complete. **No implementation (Task 6D) is authorized.** Wait for explicit user approval before: revising Task 6C's design files, generating splits, fitting preprocessors, training, calibrating thresholds, or running inference.
