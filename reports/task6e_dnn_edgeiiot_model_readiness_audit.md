# Task 6E — DNN-EdgeIIoT Model Readiness and Experimental Design Audit

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6E — model readiness audit + implementation design for the next experimental stage (Task 6F)
**Status:** COMPLETE — read-only audit and design; no implementation performed
**Date:** 2026-12-06
**Directory:** `experiments/dnn_edgeiiot_task6e_readiness_audit/`
**Report:** `reports/task6e_dnn_edgeiiot_model_readiness_audit.md`

---

## Executive summary

Task 6E conducted a comprehensive, read-only audit of whether the DNN-EdgeIIoT pipeline is ready for model implementation (Task 6F), and produced an implementation blueprint. All work is design/verification only: **no model constructed, no training, no inference, no prototype fitting, no threshold calibration, no FAR/KRR computed, no test-set access, no changes to existing source files or artifacts.**

**Final verdict: READY WITH EXPLICIT LIMITATIONS.**

The corrected Task 6D.2 artifacts pass integrity and partition accounting; the label contract and architecture are dimensionally consistent with the corrected frozen protocol; training and evaluation boundaries are explicit; there is no test leakage. Two classes of limitation prevent an unqualified READY verdict: (1) only 3 sparse protocol-presence features, whose sufficiency for 12-class open-set discrimination is untested until a baseline training run; and (2) all hyperparameters (prototypes/class=3, lr=0.001, λ values, threshold percentile=90, epoch_limit=100) are first-cut values carried from the CICIoT2023 methodology and require baseline validation. Neither is a blocker to implementation; both must be validated by a baseline run before final acceptance bars are set.

---

## Scope and safety rules

Task 6E is strictly read-only. Honored:

- No model construction / training / forward inference.
- No prototype initialization / KMeans fitting.
- No threshold calibration; no FAR/KRR computation.
- No test samples accessed for model experimentation.
- No preprocessing changes; no frozen protocol modifications; no split regeneration.
- No existing source files or artifacts modified; no overwrites.
- No X-IIoTID accessed; no CICIoT23 or Task 5B–5P modifications.
- All new outputs under `experiments/dnn_edgeiiot_task6e_readiness_audit/`.

Task 6E stops here. Task 6F is NOT started; explicit user approval is required before any implementation, training, or evaluation.

---

## Phase 1 — Authoritative artifact integrity: PASS

Verified the corrected Task 6D.2 artifacts independently (this script does not call `remediate_scaler.py`).

| Check | Result |
|---|---|
| Corrected scaler exists and loads (`standard_scaler.joblib`) | PASS |
| Scaler `n_samples_seen_` == 1,525,545 | PASS |
| Feature order `tcp.len, http.content_length, mqtt.hdrflags` | PASS |
| `n_features_in_` == 3 | PASS |
| All five active feature arrays exist (`X_*.npy`) | PASS |
| All five active label arrays exist (`y_*.npy`) | PASS |
| All five row manifests exist (`manifests/row_manifests/rows_*.csv`) | PASS |
| Feature arrays float32 | PASS |
| Label arrays int64 | PASS |
| No NaN/Inf in any feature array | PASS |
| Array shapes match row manifests | PASS |
| Class encoding matches frozen protocol (0–11 known, 12 unknown, −1 excluded) | PASS |
| Scaler stats match `scaler_metadata.json` and the remediation report | PASS |
| Original Task 6D artifacts distinguishable from corrected (different dir, different scaler stats) | PASS |
| Original Task 6D artifacts preserved byte-identical (per Task 6D.2 baseline) | PASS |

Corrected scaler: mean=[120.1516, 4.9173, 12.1941], scale=[365.9926, 110.4842, 43.5789], n=1,525,545. Original (suspect) scaler: mean≈[45.75, 45.70, 45.81], scale≈[221.56, 231.56, 231.68] — substantial corruption confirmed, now remediated.

Deliverable: `experiments/dnn_edgeiiot_task6e_readiness_audit/artifact_integrity.json`

---

## Phase 2 — Dataset and split accounting: PASS

Actual vs expected partition counts (every row accounted exactly once; no overlap; no duplicates):

| Partition | Expected | Actual | Match |
|---|---:|---:|:---:|
| known_train | 1,525,545 | 1,525,545 | ✓ |
| known_val | 326,901 | 326,901 | ✓ |
| known_test | 326,906 | 326,906 | ✓ |
| unknown_val | 5,645 | 5,645 | ✓ |
| unknown_test | 5,645 | 5,645 | ✓ |
| held_out_unknown | 26,344 | 26,344 | ✓ |
| excluded_mitm | 1,214 | 1,214 | ✓ |
| excluded_fingerprinting | 1,001 | 1,001 | ✓ |
| **Total** | **2,219,201** | **2,219,201** | **✓** |

Additional checks:
- Total rows == 2,219,201; codes match manifest; one partition code per row (no overlap).
- Training labels contain only indices 0–11, all 12 known classes present, no label 12 / −1.
- unknown_val / unknown_test: all label 12 (Uploading only).
- known_val / known_test: labels ⊆ 0–11.
- excluded partitions: all label −1.
- Corrected-array row counts equal partition row counts.
- Duplicate grouping (Task 6C.2 Strategy A): 0 mixed-label groups, 0 conflicting-label groups, groups class-pure — no train/val/test group leakage.

Deliverable: `.../partition_accounting.json`

---

## Phase 3 — Model input and label contract: PASS

Frozen interface documented:

| Item | Value |
|---|---|
| input_dim | 3 |
| Features (order) | tcp.len → http.content_length → mqtt.hdrflags |
| Processed array dtype | float32 X / int64 y |
| Embedding dim | 32 |
| N_known | 12 (indices 0–11) |
| Unknown class | Uploading, index 12 |
| Excluded | MITM, Fingerprinting (label −1, not in model) |
| Total model classes | 13 (12 trainable known + unknown index for open-set decision) |
| Prototypes | 3/class → 36 total, matrix (36, 32), no unknown prototypes |
| Class distance matrix | (batch, 12), D_c = min over 3 prototypes per class |
| Logits | (batch, 12) = −16 × D_c |
| Supervised loss | CE over 12 known classes only; unknown index 12 masked |
| Compactness | mean squared distance to nearest own-class prototype, λ=0.1 |
| Scaler | StandardScaler fit on known-train only, n=1,525,545 |

Key contract point: the model has **12 trainable known classes, not 13**. Unknown (index 12) is not a supervised output and receives no prototype; it enters only through the distance-vs-threshold decision.

Deliverable: `.../model_input_contract.json`

---

## Phase 4 — Architecture compatibility audit: COMPATIBLE

Proposed ProtoIDS architecture:

```
Linear(3→128) → BatchNorm → ReLU → Dropout(0.2)
→ Linear(128→64) → ReLU → Linear(64→32) → L2-normalize
+ 36 prototypes (36×32), cosine distance d=1−z·p,
+ class distance = min over 3 prototypes/class,
+ logits = −16 × D_c, CE over 12 known + compactness λ=0.1
```

All 12 audit items (input dims, output dims, prototype shape, indexing, distance, logit sign/scaling, loss compatibility, L2 norm, BatchNorm, Dropout, scheduler, CPU memory/runtime) are **compatible** with the corrected artifacts and protocol. BatchNorm/Dropout are safe in eval mode; validation/test inference must use `model.eval()`.

Outstanding conventions (document, do not silently assume):
- Prototype matrix row-major convention: `prototypes[3c:3c+3]` → class `c`, matching `(batch, 12, 3).min(dim=2)`.
- λ_scale=16.0, λ_compact=0.1, lr=0.001, epoch_limit=100, threshold percentile=90 are **first-cut values carried from CICIoT2023 methodology** — explicitly untested on DNN-EdgeIIoT (Task 6C.1). Frozen as proposed defaults for Task 6F, to be validated by baseline training.

Deliverable: `.../architecture_compatibility_audit.md`

---

## Phase 5 — Prototype initialization design: DESIGNED (not executed)

A safe, deterministic initialization strategy is specified but **not run**:

- KMeans k=3 per known class on **known-training embeddings only** (1,525,545 rows, frozen encoder, eval mode).
- Seed 42; sklearn `KMeans(init='k-means++', n_init=10, random_state=42)` per class.
- Empty/underpopulated-cluster fallback: 3 random rows from that class's embeddings (random_state=42), logged.
- L2-normalize all 36 prototypes; class-major ordering `prototypes[3c:3c+3]` → class c.
- Persist `prototypes.npy` (float32, (36, 32)) + manifest + SHA-256.
- No validation/test/held-out/excluded row participates; no unknown-class prototypes; reproducibility guaranteed given identical checkpoint + seed + input order.

Expected artifacts (checksums recorded at implementation time): `prototypes.npy` + `prototype_init_manifest.json`.

Deliverable: `.../prototype_initialization_design.md`

---

## Phase 6 — Training protocol design: DESIGNED (not executed)

Frozen (must not change): input_dim=3, N_known=12/unknown index 12/total 13, 36 prototypes (36×32), embedding 32, encoder skeleton, cosine distance, logits −16×D_c, CE over known 0–11 + compactness λ=0.1, λ_scale=16.0, Adam lr=0.001, ReduceLROnPlateau(min, 0.5, patience=10), seed 42, group-aware stratified 70/15/15 (already materialized), scaler fit on known-train only, threshold calibration NOT part of training.

First-cut (untested, require baseline validation): epoch_limit=100, batch_size=256 (recommended), prototypes/class=3, threshold percentile=90.

Specified: known_train-only training loader; known_val for model selection + known-class monitoring; unknown_val for sanity-only (never in loss/prototype-fitting/threshold); test untouched; checkpoint saves model+optimizer+scheduler+RNG+epoch+best_val_loss/config with config-compatibility check and overwrite protection; `--resume` support; RNG-state preservation; per-epoch history fields; optional early stopping (patience 15 on val_loss).

Hard boundaries: unknown never in supervised loss; threshold never calibrated during training/validation; test never opened during training.

Settings requiring explicit approval before implementation: input_dim changes, N_known/prototype-count changes, any hyperparameter departure from the first-cut values.

Deliverable: `.../training_protocol_design.md`

---

## Phase 7 — Open-set evaluation design: DESIGNED (not executed)

Positive class = UNKNOWN (Uploading). Definitions:

- TN = known predicted known (d_min < τ); FP = known predicted unknown (d_min ≥ τ)
- FN = unknown predicted known (d_min < τ); TP = unknown predicted unknown (d_min ≥ τ)
- **KRR = FP / (FP + TN)**; **FAR = FN / (FN + TP)**
- Also: known accuracy, unknown precision/recall/F1, macro & weighted F1, confusion matrix (13×13), per-class KRR & acceptance counts; AUROC/AUPRC only if score-based evaluation is explicitly defined and permitted.

Threshold: τ = 90th percentile of **known-validation min distances only**; unknown-val distances NOT used; CICIoT2023 τ not reused; τ frozen after calibration; no test-driven adjustment.

Decision rule: predict known class `argmin D_c` if `global_min_distance < τ` (strict), else UNKNOWN.

Boundaries: threshold calibration ≠ validation model selection ≠ final locked test evaluation; unknown-val = sanity/reporting only; unknown-test = single locked final FAR; test consumed once then closed.

Acceptance criteria (illustrative, MUST be re-registered for DNN-EdgeIIoT after baseline): val KRR < 0.100000; val FAR ≤ frozen validation FAR; per-class KRR increase ≤ 0.05 for val n ≥ 100.

Deliverable: `.../open_set_evaluation_design.md`

---

## Phase 8 — Risk register: 12 risks documented

| ID | Priority | Type | Risk |
|---|---|---|---|
| R-01 | high | confirmed (representation) | Only 3 sparse features; sufficiency for 12-class open-set untested until baseline |
| R-02 | high | potential (imbalance) | Normal ~72.8%; per-class KRR for small classes may be unstable |
| R-03 | medium | potential (small class) | Ransomware/XSS/Backdoor small; KMeans k=3 instability possible |
| R-04 | medium | potential (BatchNorm) | Small-batch BN instability in train; use eval mode for inference |
| R-05 | medium | potential (prototype collapse) | Underutilized prototypes; log win counts |
| R-06 | high | potential (threshold) | 90th-percentile τ first-cut; KRR/FAR tradeoff unmeasured |
| R-07 | high | controlled (leakage) | Duplicate grouping — resolved to Strategy A; verify zero shared group IDs at gate |
| R-08 | medium | potential (unknown shift) | 70% of Uploading held out; FAR generalizes only to presented split |
| R-09 | medium | potential (CPU time) | 1.5M train rows × 100 epochs on CPU may be slow; benchmark one epoch |
| R-10 | medium | potential (checkpoint) | Reproducibility requires full RNG+config save/restore |
| R-11 | low | controlled (test leakage) | Test untouched; threshold not calibrated during training |
| R-12 | medium | potential (grouping claim) | Full-feature-hash grouping sufficient; collision rate 0.0371%, single-label |

Types: confirmed / potential; separation into questions-requiring-experiments (R-01, R-03, R-05, R-06, R-09) and questions-requiring-user-approval (R-06 threshold approach, hyperparameter departures). No risk is solved by modifying the frozen protocol.

Deliverable: `.../risk_register.csv`

---

## Phase 9 — Implementation blueprint: SPECIFIED (not implemented)

New artifact dir `experiments/dnn_edgeiiot_task6f_training/`; suggested scripts (`task6f_model.py`, `task6f_dataset.py`, `task6f_proto_init.py`, `task6f_train.py`, `task6f_checkpoint.py`, `task6f_validate.py`, `task6f_calibrate_threshold.py`, `task6f_evaluate.py`, `task6f_verify_gate.py`); model/dataset/prototype/training/checkpoint/validation/logging interfaces; unit tests and reproducibility tests; safety-check verification gate (hard stop on scaler n, unknown-in-train, -1 labels, duplicate-group sharing, dataset hash, resume config mismatch, overwrite protection); failure/stop conditions requiring user approval. Implementation kept separate from CICIoT23 pipeline; Task 6D.2 arrays referenced read-only.

Deliverable: `.../task6f_implementation_blueprint.md`

---

## Phase 10 — Final readiness verdict

### Verdict: READY WITH EXPLICIT LIMITATIONS

Readiness criteria assessment:

| Criterion | Status |
|---|---|
| Corrected artifact integrity passes | PASS (Phase 1) |
| Partition accounting passes | PASS (Phase 2) |
| Label contract passes | PASS (Phase 3) |
| Architecture dimensionally consistent | PASS (Phase 4) |
| No unresolved critical design ambiguity | RESOLVED (class count fixed by 6C.1 → 12 known / index 12 / total 13 / 36 prototypes; grouping fixed by 6C.2 → Strategy A; scaler fixed by 6D.2) |
| Training & evaluation boundaries explicit | PASS (Phases 6–7) |
| No test leakage | PASS |
| No preprocessing or protocol changes required | PASS (6D.2 remediated; protocol consistent) |

### Limitations (why not unqualified READY)

- **L-1:** Only 3 sparse protocol-presence features (`tcp.len`, `http.content_length`, `mqtt.hdrflags`); tcp.len is 100% zero for DDoS_ICMP/DDoS_UDP/Fingerprinting/Port_Scanning; http.content_length 98% zero; mqtt.hdrflags nonzero only in Normal (~20%). Sufficiency for 12-class open-set discrimination is untested until baseline training (R-01).
- **L-2:** All hyperparameters are first-cut values carried from CICIoT2023 methodology (prototypes/class=3, lr=0.001, λ_scale=16.0, λ_compact=0.1, threshold percentile=90, epoch_limit=100); explicitly untested on DNN-EdgeIIoT (R-02…R-06).
- **L-3:** Architecture carried over from CICIoT2023; not validated on DNN-EdgeIIoT (R-01, R-05).
- **L-4:** CPU batch size 256 and runtime for 1,525,545 train rows × 100 epochs unmeasured (R-09).
- **L-5:** Per-class KRR for small classes (Ransomware, XSS, Backdoor) may be unstable; per-class reporting + guardrail recommended (R-02, R-03).

None of these block implementation; all are limitations to be validated by a baseline training run before final acceptance bars are set.

### Recommended next step

Proceed to **Task 6F implementation** per `experiments/dnn_edgeiiot_task6e_readiness_audit/task6f_implementation_blueprint.md`, then run a **baseline training/evaluation** to validate input sufficiency and the first-cut hyperparameters before setting final acceptance bars. Do not set performance claims or acceptance criteria on unverified assumptions.

**STOP after this audit.** Read-only rules remain in force: no model work, no training, no inference, no threshold calibration, no test evaluation. **Task 6F awaits explicit user approval.**

---

## Deliverables inventory

| # | Path | Type | Phase | Status |
|---|---|---|---|---|
| 1 | `experiments/dnn_edgeiiot_task6e_readiness_audit/artifact_integrity.json` | JSON | 1 | PASS |
| 2 | `experiments/dnn_edgeiiot_task6e_readiness_audit/partition_accounting.json` | JSON | 2 | PASS |
| 3 | `experiments/dnn_edgeiiot_task6e_readiness_audit/model_input_contract.json` | JSON | 3 | frozen |
| 4 | `experiments/dnn_edgeiiot_task6e_readiness_audit/architecture_compatibility_audit.md` | Markdown | 4 | compatible |
| 5 | `experiments/dnn_edgeiiot_task6e_readiness_audit/prototype_initialization_design.md` | Markdown | 5 | designed |
| 6 | `experiments/dnn_edgeiiot_task6e_readiness_audit/training_protocol_design.md` | Markdown | 6 | designed |
| 7 | `experiments/dnn_edgeiiot_task6e_readiness_audit/open_set_evaluation_design.md` | Markdown | 7 | designed |
| 8 | `experiments/dnn_edgeiiot_task6e_readiness_audit/risk_register.csv` | CSV | 8 | 12 risks |
| 9 | `experiments/dnn_edgeiiot_task6e_readiness_audit/task6f_implementation_blueprint.md` | Markdown | 9 | specified |
| 10 | `experiments/dnn_edgeiiot_task6e_readiness_audit/audit_manifest.json` | JSON | manifest | complete |
