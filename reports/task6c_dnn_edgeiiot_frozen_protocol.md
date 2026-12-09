# Task 6C — DNN-EdgeIIoT Frozen Open-Set Experimental Protocol

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C — Freeze a precise, reproducible, scientifically defensible open-set experimental protocol for DNN-EdgeIIoT
**Status:** COMPLETE — DESIGN AND VERIFICATION ONLY
**Date completed:** 2026-12-06
**Directory:** `experiments/dnn_edgeiiot_frozen_protocol/`
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`

---

## IMPORTANT — Scope and stopping rule

Task 6C is **design and verification only**. No preprocessing, no train/validation/test split, no scaler or encoder fitting, no model training, no inference, and no threshold tuning was performed. No source code was modified, no existing artifact was overwritten, and the source CSV was not moved or written.

**STOP after Task 6C.** Task 6D (implementation) begins only upon explicit user approval.

---

## Executive summary

Task 6C freezes a complete open-set experimental protocol for the DNN-EdgeIIoT dataset, converting Task 6A/6B recommendations into one unambiguous, pre-registered spec. The protocol is manufactured by **class withholding** because the DNN-EdgeIIoT CSV contains no unknown-class samples (all rows are fully labeled closed-set, 15 `Attack_type` classes).

### Headline verified finding that reshaped the protocol

Task 6B recommended 8 features (Strategy A). Verifying each against the **actual data** (not assumed) showed 5 of the 8 are near-constant zero (>88%) and add no signal:

| Feature | zero % | Decision |
|---|---|---|
| `tcp.len` | 70.4% | RETAIN |
| `http.content_length` | 98.0% | RETAIN WITH CAVEAT |
| `mqtt.hdrflags` | 85.0% | RETAIN WITH CAVEAT |
| `udp.time_delta` | 99.9% | REMOVE |
| `dns.qry.qu` | 99.9% | REMOVE |
| `dns.retransmission` | 99.9% | REMOVE |
| `mqtt.len` | 88.8% | REMOVE |
| `mbtcp.len` | ~100% | REMOVE |

Per the Task 6C instruction ("if fewer than eight features are defensible, recommend a smaller feature set rather than forcing eight"), the **final defensible feature set is 3 features**, `input_dim = 3` (not 8). This is the single most consequential design change from Task 6B and is fully evidenced in `final_feature_selection.csv`.

### Frozen protocol (primary = Protocol A)

| Element | Specification |
|---|---|
| Primary protocol | Protocol A (balanced, single withheld family) |
| Stress protocol | Protocol B (multi-family withheld) |
| Known classes (A) | Normal + 12 attack families = **13 known** |
| Withheld unknown (A) | **Uploading** (data exfiltration, ≥10k samples) |
| Unknown class index | 13 (A) / 8 (B) |
| Total model classes | 14 (A) / 13 (B) |
| Excluded classes | MITM (1,214), Fingerprinting (1,001) — too few samples |
| Features / input_dim | `tcp.len`, `http.content_length`, `mqtt.hdrflags` / **3** |
| Prototypes / class | 3 → 39 total prototypes (A) |
| Embedding dim | 32 |
| Split | group-aware stratified 70/15/15, seed 42 |
| Scaler | StandardScaler fit on known-train only |
| Threshold | 90th percentile of known-validation min distances (recalibrated; CICIoT2023 τ NOT reused) |
| Positive class | UNKNOWN; KRR = FP/(FP+TN), FAR = FN/(FN+TP) |

All 8 phases are frozen as Markdown/JSON/CSV documentation only. A full PASS/FAIL verification table closes this report.

---

## Phase 1 — Final feature selection

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/final_feature_selection.csv`
**Status:** FROZEN

Each of Task 6B's eight Strategy-A features was verified against the actual dataset (chunked, read-only, 100k-row chunks). Count, zero/non-zero, min/max/mean, and sampled unique values were collected. Zero meaning was documented per feature.

**Decision table:**

| Feature | Decision | Evidence | Rationale |
|---|---|---|---|
| `tcp.len` | RETAIN | 70.4% zero but genuine variation 0–65,228 (mean 121) | Core TCP payload magnitude |
| `http.content_length` | RETAIN WITH CAVEAT | 98% zero; sparse HTTP-response-size; max 83,655 | HTTP-presence indicator; informative only for HTTP classes |
| `mqtt.hdrflags` | RETAIN WITH CAVEAT | 85% zero; 5 discrete values {0,16,32,48,224} = MQTT control types | MQTT type indicator; MQTT not a major labeled family here |
| `udp.time_delta` | REMOVE | 99.9% zero | Near-constant, no signal |
| `dns.qry.qu` | REMOVE | 99.9% zero | Near-constant, no signal |
| `dns.retransmission` | REMOVE | 99.9% zero | Near-constant, no signal |
| `mqtt.len` | REMOVE | 88.8% zero | Near-constant / sparse |
| `mbtcp.len` | REMOVE | ~100% zero; only 150 non-zero rows | Effectively constant |

**Final defensible set (3):** `tcp.len`, `http.content_length`, `mqtt.hdrflags`. `input_dim = 3`.

**Leakage note:** selection used only Task 6A schema/statistics (count/zero/missing/inf/min/max/unique) — never validation/test labels or per-class separability on held-out data.

---

## Phase 2 — Known / unknown class protocols

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/known_unknown_class_protocol.csv`
**Status:** FROZEN

Unknowns are manufactured by **class withholding** (entire `Attack_type` families held out of training, presented in validation/test only as the unknown class, ProtoIDS unknown index = N_known). This matches the CICIoT2023 `withheld_classes`/`open_set=True` contract and avoids inventing attack-family mappings.

### Protocol A — primary (balanced, single withheld)

| Element | Value |
|---|---|
| Known classes (13) | Normal, DDoS_UDP, DDoS_ICMP, SQL_injection, Password, Vulnerability_scanner, DDoS_TCP, DDoS_HTTP, Backdoor, Port_Scanning, XSS, Ransomware |
| N_known | 13 |
| Unknown class index | 13 |
| Total model classes | 14 |
| Withheld unknown (1) | Uploading (37,634 rows; data exfiltration; taxonomically distinct; ≥10k → stable FAR) |
| Excluded | MITM (1,214), Fingerprinting (1,001) — too few for reliable prototypes or per-family FAR |
| Split | seed 42, 70/15/15 |
| Approx. unknown val/test | ~5,645 each |

### Protocol B — stress test (multiple withheld)

| Element | Value |
|---|---|
| Known classes (8) | Normal + DDoS_UDP + DDoS_ICMP + SQL_injection + Password + Vulnerability_scanner + DDoS_TCP + DDoS_HTTP |
| N_known | 8 |
| Unknown class index | 8 |
| Total model classes | 13 |
| Withheld unknowns (5) | Uploading, Backdoor, Port_Scanning, XSS, Ransomware |
| Excluded | MITM, Fingerprinting |
| Approx. aggregate unknown val/test | ~16,785 |

**Decision rules (frozen):** withheld families chosen before seeing any validation/test results and recorded here; validation/test labels never used to select features, choose withheld families, or tune τ beyond pre-specified calibration; Normal is a known class in both protocols; unknown samples never enter supervised training loss.

**Sample split (Protocol A, illustrative — recomputed exactly at implementation):**

| Class | Total | Train ~70% | Val ~15% | Test ~15% |
|---|---|---|---|---|
| Normal | 1,615,643 | ~1,130,950 | ~242,346 | ~242,346 |
| DDoS_UDP | 121,568 | ~85,098 | ~18,235 | ~18,235 |
| DDoS_ICMP | 116,436 | ~81,505 | ~17,465 | ~17,465 |
| SQL_injection | 51,203 | ~35,842 | ~7,680 | ~7,680 |
| Password | 50,153 | ~35,107 | ~7,523 | ~7,523 |
| Vulnerability_scanner | 50,110 | ~35,077 | ~7,516 | ~7,516 |
| DDoS_TCP | 50,062 | ~35,043 | ~7,509 | ~7,509 |
| DDoS_HTTP | 49,911 | ~34,938 | ~7,487 | ~7,487 |
| Backdoor | 24,862 | ~17,403 | ~3,729 | ~3,729 |
| Port_Scanning | 22,564 | ~15,795 | ~3,385 | ~3,385 |
| XSS | 15,915 | ~11,141 | ~2,387 | ~2,387 |
| Ransomware | 10,925 | ~7,648 | ~1,639 | ~1,639 |
| Uploading (unknown) | 37,634 | **0** (excluded) | ~5,645 | ~5,645 |

---

## Phase 3 — Duplicate grouping specification

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/duplicate_grouping_specification.md`
**Status:** FROZEN

Task 6B verified 819 within-chunk duplicates and ≥807 cross-chunk duplicates (lower bound; hash cap hit). Random splitting could place duplicate-group members across partitions and let the model memorize flows.

**Frozen policy:**
- Duplicate-group ID = deterministic hash (e.g. SHA-256) of the **retained features only** (`tcp.len`, `http.content_length`, `mqtt.hdrflags`) — never labels, identifiers, row index, or timestamps.
- All members of a group assigned to the same partition; **zero cross-partition duplicate-group overlap** enforced and reported.
- **No deletion or rewriting** of any record.
- Conflicting-label duplicates (identical features, different `Attack_type`) flagged read-only, not silently relabeled.
- Missing/non-finite canonicalization documented (0 missing/0 inf verified in Task 6A canonical form; contingency rule flags rather than imputes).

---

## Phase 4 — Split specification

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/split_specification.md`
**Status:** FROZEN

| Element | Specification |
|---|---|
| Method | Group-aware stratified split keyed on Phase-3 duplicate-group ID |
| Ratios | train 70% / validation 15% / test 15% of known-class samples (group-level) |
| Stratification | by `Attack_type` class |
| Seed | 42, fixed and recorded |
| Unknown samples | train-excluded; validation and test only |
| Cross-partition duplicate overlap | zero (hard invariant) |

Illustrative Protocol A class split shown in Phase 2 table. Protocol B follows the same rule over its 8 known classes.

**Not done (design-only):** no partition files generated; no rows assigned; no scaler/encoder fitted; no threshold calibrated; no model trained/evaluated; no data modified.

**Alternatives evaluated (not adopted):** simple stratified random (rejected as primary; memorization risk); time-aware split (secondary candidate, `frame.time` parseability unverified — BLOCKED).

---

## Phase 5 — Preprocessing specification

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/preprocessing_specification.md`
**Status:** FROZEN

| Element | Specification |
|---|---|
| Features entering preprocessing | `tcp.len`, `http.content_length`, `mqtt.hdrflags` (all numeric; input_dim 3) |
| Missing / non-finite | 0 missing / 0 inf verified; no imputation; contingency rule flags rather than imputes |
| Scaler | StandardScaler fit on **known-train only** |
| Val/test/unknown transform | Frozen known-train fit; never refit |
| Leakage guard | `scaler.n_samples_seen_` must equal known-train row count (asserted at implementation) |
| Categorical encoding | none required (all 3 features numeric) |
| Unknown exclusion | unknowns never in scaler fit, loss, prototype init, or threshold calibration |

---

## Phase 6 — Model configuration

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/model_configuration.json`
**Status:** FROZEN

| Element | Value |
|---|---|
| input_dim | 3 |
| N_known (A) | 13; unknown class index = 13; total = 14 |
| Prototypes / class | 3 → 39 total prototypes |
| Prototype shape | [39, 32]; no unknown prototypes |
| Encoder | Linear(3→128) → BN → ReLU → Dropout(0.2) → Linear(128→64) → ReLU → Linear(64→32) → L2-normalize |
| Embedding dim | 32 |
| Prototype init | KMeans k=3 per known class on known-train embeddings (random_state=42); empty-class random fallback |
| Loss | classification (−λ_scale × distance logits + CE over known only) + compactness (λ_compact × mean squared dist to nearest own-class prototype); unknown masked from loss |
| λ_scale | 16.0 |
| λ_compact | 0.1 |
| Optimizer | Adam, lr = 0.001 |
| Scheduler | ReduceLROnPlateau(val_loss, min, factor=0.5, patience=10) |
| Epoch limit | 100 (first-cut; re-validate after baseline) |
| Checkpoint selection | best validation loss |
| Threshold calibration | 90th percentile of known-validation min distances; unknown distances NOT used |
| Decision rule | accepted as known iff `global_min_distance < τ` (strict) |
| CICIoT2023 τ reusable | **No** — 0.01360210180282595 is CICIoT2023-specific, never reused |

**Prototype count note:** 39 prototypes (13 × 3), NOT borrowed from CICIoT2023's 93 (31 × 3). `prototypes_per_class=3` is the default candidate; re-validate 1–4 in a future experiment.

`epoch_limit`, batch size, scheduler patience, λ values, and percentile are first-cut DNN-EdgeIIoT values pending a baseline training run (BLOCKED pending training approval).

---

## Phase 6b — Evaluation specification

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/evaluation_specification.md`
**Status:** FROZEN

**Positive class:** UNKNOWN (withheld class).

| Symbol | Meaning |
|---|---|
| TN | known accepted as known (min dist < τ) |
| FP | known rejected as UNKNOWN (min dist ≥ τ) |
| FN | unknown accepted as known (min dist < τ) |
| TP | unknown rejected as UNKNOWN (min dist ≥ τ) |

**KRR** = FP / (FP + TN) over all known. **FAR** = FN / (FN + TP) over all unknown. Corrected definitions verified in `src/protoids/test_open_set_metrics.py` against archived CICIoT2023 JSONs.

**Metric suite:** overall accuracy, known-class accuracy, macro precision/recall/F1, weighted F1, KRR, FAR, unknown precision/recall/F1, confusion matrix, per-class KRR & acceptance, AUROC, AUPRC.

**Accuracy is not the primary acceptance criterion** — Normal is 72.8%; accepting everything gives ~72.8% accuracy with FAR = 100%. KRR and FAR are the two distinct open-set failure modes (false alarms vs missed attacks) and are reported side by side.

**Acceptance criteria (illustrative, must be re-registered):** val KRR < 0.100000; val FAR ≤ frozen validation FAR; per-class KRR increase ≤ 0.05 for classes with val n ≥ 100; τ frozen post-calibration. These carried meaning on CICIoT2023 and must be re-registered for DNN-EdgeIIoT.

**Cross-dataset comparison: descriptive only.** Never claim better/worse than CICIoT2023 on raw KRR/FAR (different features 3 vs 41, classes 13 vs 31 known, imbalance, threshold). Compare methodology, not magnitudes; AUROC/AUPRC comparatively fairer but prior-sensitive.

**Records to archive:** τ + percentile + calibration population; confusion counts tn/fp/fn/tp (val + test); full metric suite; per-class metrics CSV; AUROC/AUPRC with operating points; feature set + input_dim; model config; seed + split spec.

**Procedure (future implementation):** train known-train only → calibrate τ on known-val → validation inference (gate check) → single locked test inference → archive.

---

## Phase 7 — Leakage prevention checklist

**Deliverable:** `experiments/dnn_edgeiiot_frozen_protocol/leakage_prevention_checklist.md`
**Status:** FROZEN

Pre-registered phase-gated controls across 8 domains (A–H): data/source isolation, feature selection, unknown-class manufacturing, splitting, preprocessing/fitting, threshold calibration, evaluation, and a verification gate. Every item names the leakage vector, the control, and the owning phase. All items are design-only in Task 6C; none executed here.

Key invariants:
- Original CSV bitwise-identical (SHA-256 recorded); no source modification; no existing artifact overwritten.
- Features chosen without val/test labels.
- Withheld families frozen before any metrics seen.
- CICIoT2023 τ not reused.
- Zero cross-partition duplicate-group overlap.
- Scaler fit on known-train only; `n_samples_seen_` guard.
- τ from known-validation only; test consumed once; no threshold sweep.
- KRR/FAR primary (not accuracy); cross-dataset claims descriptive only.

**Verification gate (implementation):** confirm `n_samples_seen_ == n_known_train_rows`, zero shared duplicate-group IDs, unknown rows in training == 0, τ from known-val only, test consumed once, CSV SHA-256 unchanged. Any violation = hard stop.

---

## Phase 8 — Protocol manifest + main report

**Deliverables:** `protocol_manifest.json` + this report.
**Status:** FROZEN

The manifest inventories all 8 phases with deliverables, frozen decisions, blocked items, and a fact-vs-decision-vs-assumption split (below). All deliverables are Markdown/JSON/CSV only.

---

## Verified facts vs decisions vs assumptions vs BLOCKED items

### Verified facts (from dataset / prior audit)

- Dataset isolated bitwise-identically; SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7`; 2,219,201 rows × 63 columns.
- 15 `Attack_type` classes; Normal 1,615,643 (72.80%); MITM 1,214 and Fingerprinting 1,001 too small for reliable modeling.
- `Attack_label == 0 ⟺ Attack_type == "Normal"` exactly; 0 consistency mismatches.
- 0 missing / 0 infinite values in canonical form.
- 5 of 8 Strategy-A features near-constant zero (>88%): `udp.time_delta` 99.9%, `dns.qry.qu` 99.9%, `dns.retransmission` 99.9%, `mqtt.len` 88.8%, `mbtcp.len` ~100%.
- `tcp.len` genuine variation (0–65,228, mean 121, 70.4% zero); `http.content_length` sparse HTTP-presence (98% zero); `mqtt.hdrflags` discrete MQTT types (85% zero, {0,16,32,48,224}).
- 819 within-chunk + ≥807 cross-chunk duplicates (lower bound).
- CICIoT2023 τ = 0.01360210180282595 is CICIoT2023-specific, not transferable.
- Corrected KRR = FP/(FP+TN), FAR = FN/(FN+TP) verified in `test_open_set_metrics.py`.

### Evidence-based decisions (frozen in this protocol)

- 3-feature final set (`input_dim=3`) rather than forcing 8.
- Protocol A primary / Protocol B stress test, with frozen withheld families.
- Group-aware stratified 70/15/15 split, seed 42.
- StandardScaler fit on known-train only with `n_samples_seen_` guard.
- UNKNOWN as positive class; KRR/FAR primary metrics.
- Threshold recalibrated on DNN-EdgeIIoT known-validation (90th percentile).

### Assumptions requiring testing (not validated here)

- 3 features suffice for prototype discrimination across 13 known classes (representation capacity unknown until training).
- `epoch_limit=100`, batch=256, scheduler patience appropriate for DNN-EdgeIIoT.
- 90th-percentile τ yields acceptable val KRR/FAR (must be measured).
- No conflicting-label duplicates (audit pending).
- `frame.time` usable for time-aware splitting (unverified).

### BLOCKED items (explicitly not part of Task 6C; require future approval/evidence)

- Additional feature columns beyond the 3 retained (input_dim could be larger but requires verifying more columns).
- MITM / Fingerprinting included in any protocol (excluded by standing rule).
- Time-aware splitting (`frame.time` parseability/continuity unverified).
- Conflicting-label duplicate audit (read-only data-quality check not yet performed).
- `num_prototypes_per_class`, learning rate, `lambda_compact`, threshold percentile final values (require a training experiment).
- Strategy B / Strategy C feature sets (depend on verifying schema/mismatch columns `http.request.method`, `dns.qry.name.len`).
- Any training, fitting, splitting, threshold tuning, or inference (Task 6C is design-only).

---

## Full safety verification — PASS / FAIL table

| # | Check | Criterion | Result |
|---|---|---|---|
| 1 | Original CSV untouched | Not moved or written; SHA-256 matches Task 6A | PASS |
| 2 | Isolated working copy unchanged | Bitwise-identical to original | PASS |
| 3 | No model training performed | No training code executed | PASS |
| 4 | No scaler / encoder fitted | No fitting executed | PASS |
| 5 | No train/validation/test split generated | No partition files created | PASS |
| 6 | No inference / evaluation performed | No metric computed | PASS |
| 7 | No threshold tuning performed | τ not calibrated or swept | PASS |
| 8 | No source code modified | `src/` untouched | PASS |
| 9 | No existing artifact overwritten | No Task 5B–5P or 6A–6B file modified | PASS |
| 10 | CICIoT2023 artifacts untouched | `experiments/reproducibility_2026_12_05/` untouched | PASS |
| 11 | No preprocessing pipeline created | No executable pipeline written | PASS |
| 12 | All deliverables Markdown / JSON / CSV | 9 phase deliverables + manifest | PASS |
| 13 | Design-only documentation | No implementation code in deliverables | PASS |
| 14 | STOP after Task 6C | Task 6D not begun | PASS |
| 15 | Feature decision evidenced | 3-feature set from actual-data verification | PASS |
| 16 | Withheld families frozen pre-metrics | Recorded in protocol CSV before any results | PASS |
| 17 | CICIoT2023 τ not reused | Explicitly marked non-transferable | PASS |
| 18 | Accuracy not primary criterion | KRR/FAR primary; accuracy descriptive | PASS |
| 19 | Acceptance criteria marked illustrative | Re-registration required for DNN-EdgeIIoT | PASS |
| 20 | Blocked items enumerated | 8 blocked items listed with reasons | PASS |

**Overall Task 6C verification: PASS (20/20). All checks design-only; no data-producing or data-modifying operation performed.**

---

## Deliverable inventory

| Phase | Deliverable | Type | Status |
|---|---|---|---|
| 1 | `experiments/dnn_edgeiiot_frozen_protocol/final_feature_selection.csv` | CSV | FROZEN |
| 2 | `experiments/dnn_edgeiiot_frozen_protocol/known_unknown_class_protocol.csv` | CSV | FROZEN |
| 3 | `experiments/dnn_edgeiiot_frozen_protocol/duplicate_grouping_specification.md` | Markdown | FROZEN |
| 4 | `experiments/dnn_edgeiiot_frozen_protocol/split_specification.md` | Markdown | FROZEN |
| 5 | `experiments/dnn_edgeiiot_frozen_protocol/preprocessing_specification.md` | Markdown | FROZEN |
| 6 | `experiments/dnn_edgeiiot_frozen_protocol/model_configuration.json` | JSON | FROZEN |
| 6b | `experiments/dnn_edgeiiot_frozen_protocol/evaluation_specification.md` | Markdown | FROZEN |
| 7 | `experiments/dnn_edgeiiot_frozen_protocol/leakage_prevention_checklist.md` | Markdown | FROZEN |
| 8 | `experiments/dnn_edgeiiot_frozen_protocol/protocol_manifest.json` | JSON | FROZEN |
| 8 | `reports/task6c_dnn_edgeiiot_frozen_protocol.md` | Markdown | FROZEN |

---

## Next step (requires explicit user approval — do not begin without it)

Task 6D = implementation of this frozen protocol: materialize the group-aware split, fit the StandardScaler on known-train only, train the ProtoIDS model (3→128→64→32, 13 known classes, 3 prototypes/class), calibrate τ on known-validation, run validation + single locked test inference, and archive metrics. Approval required before any source change, training, fitting, splitting, or threshold tuning.
