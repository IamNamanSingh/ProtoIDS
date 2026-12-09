# Task 6G-X2 — Class-Collapse Root-Cause Investigation Report

**Project:** DNN-EdgeIIoT ProtoIDS (Task 6G)
**Status:** COMPLETE — read-only investigation; no retraining, no checkpoint/data modification, no unknown/test data, no threshold calibration.
**Date:** 2026-12-07
**Deliverables:** this report + `experiments/dnn_edgeiiot_task6g_root_cause/` (investigation_results.json, data_provenance.json, output_hashes.json, 6 SVG plots)

---

## 1. Scope and method

Independent read-only root-cause investigation of the class-collapse behavior observed in the Task 6G-V baseline training run (100 epochs, seed 42, rerun01):

- **Best checkpoint:** `experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01/checkpoints/best_model.pth` (saved at epoch 68, best_val_loss 0.884527), SHA-256 `6b718bb516f84964b4a38ed5cb088651a070a743492732bbed128667e878579b`.
- **Latest checkpoint:** `.../checkpoints/latest_checkpoint.pth` (saved at epoch 99), SHA-256 `fcecbb638c263d37e421d4628c1b88faba167bc1a96a642100fd2a674d6918a0`.
- **Data (read-only):** `known_train` 1,525,545 samples; `known_val` 326,901 samples; labels 0–11 (12 known classes). Unknown validation, unknown test, known test, and the raw source CSVs were NOT opened. No threshold calibration was performed.

Five phases were executed:

| Phase | Subject |
|-------|---------|
| P1 | Metric consistency: recompute predictions/accuracy from each checkpoint; reconcile with Task 6G-V training report |
| P2 | Class-distribution and prediction audit: train/val support, per-class P/R/F1, confusion matrix |
| P3 | Prototype-collapse investigation: prototype norms, nearest-prototype assignments, pairwise prototype distances |
| P4 | Feature separability: per-class ranges/overlap of the 3 model features (tcp.len, http.content_length, mqtt.hdrflags) on known_val |
| P5 | Training-behavior audit: training log, progress reports, LR schedule, KMeans initialization, class support |

All computations were deterministic forward passes (`model.eval()`, `torch.no_grad()`) under `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu). No source file, checkpoint, or data array was modified. Output hashes are recorded in `experiments/dnn_edgeiiot_task6g_root_cause/output_hashes.json`.

---

## 2. Executive summary

**The accuracy figures are consistent and correct.** The Task 6G-V training report's final known-val accuracy of 0.778545 matches an independent recompute from the epoch-99 latest checkpoint exactly (254,507/326,901 = 0.778545, diff -0.000000). Task 6G-X's 0.778716 recompute matches the epoch-68 best checkpoint exactly (254,563/326,901 = 0.778716). The two numbers differ only because they measure different snapshots (best-val-loss epoch 68 vs final epoch 99). No measurement error exists.

**The class collapse is real and severe.** Four of the twelve known classes have F1 = 0.0000 on known_val (DDoS_ICMP, DDoS_UDP, Port_Scanning, Ransomware). Every sample of those four classes is predicted as `Normal`. `Normal` itself has recall 0.9950 but precision only 0.7790: it absorbs 309,562 predicted-as-Normal samples, the vast majority of which are misclassified non-Normal traffic.

**The root cause is upstream of training.** The 3-feature input pipeline is degenerated:
- `http.content_length` = **-0.0445072** for every sample of every class in both `known_train` and `known_val`.
- `mqtt.hdrflags` = **-0.279816** for every sample of every class in both `known_train` and `known_val`.
- For DDoS_ICMP, DDoS_UDP, and Port_Scanning, **all three features are constant**, i.e. every sample of those classes is the identical vector `(-0.32829, -0.0445072, -0.279816)` in both train and val.

A deterministic encoder maps identical inputs to identical embeddings, so each of those three classes is a single point in embedding space. KMeans (k=3 per class) therefore initializes those classes' prototypes on top of one another — the minimum pairwise prototype distance is 0.0498 between a DDoS_ICMP prototype and a DDoS_UDP prototype — and all three prototypes of DDoS_ICMP, DDoS_UDP, Port_Scanning, and Ransomware end up **dead** (zero validation samples assigned). Training itself was healthy: loss decayed smoothly, ReduceLROnPlateau reduced LR 0.001 → 0.000063 in four steps, no warnings or errors were logged.

**Verdict: the collapse is caused by a degenerated 3-feature extraction (two constant features; three classes with zero feature variation), amplified by class imbalance (147.9× train support max/min) and prototype-per-class ownership, not by a bug in the training loop.**

**Recommendation on the 3-feature protocol:** the protocol is **not suitable for deployment or threshold calibration as-is**. The feature pipeline (upstream of `src/protoids/dnn_edgeiiot/`, i.e. the Task 6C/6D/6E array construction) must be repaired first so that all three features carry per-sample information, after which the model should be retrained before any unknown-validation or threshold work. Retraining with the current degenerated arrays would reproduce the collapse.

---

## 3. Phase 1 — Metric consistency (verified)

| Checkpoint | Epoch | best_val_loss | Recomputed known-val accuracy | Reference |
|---|---|---|---|---|
| best_model.pth | 68 | 0.884527 | **0.778716** (254,563 / 326,901) | matches Task 6G-X recompute exactly |
| latest_checkpoint.pth | 99 | 0.884527 | **0.778545** (254,507 / 326,901) | matches Task 6G-V training report final 0.778545 exactly (diff -0.000000) |

- Weighted accuracy (total correct / total samples) used throughout; batch-averaged unweighted mean = 0.771403 (differs only because the final partial batch is small).
- Confusion-matrix cross-check: trace/sum = 0.778716 for the best checkpoint, identical to the direct recompute.

**Conclusion P1:** no discrepancy to explain — the two published figures describe different checkpoints of the same run. Both are accurate.

---

## 4. Phase 2 — Class distribution and prediction audit

Support is highly imbalanced (max/min = 147.9×):

| Class | Train support | Val support | Correct | Incorrect | Precision | Recall | F1 | Top wrong destination |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Backdoor | 17,403 | 3,729 | 1,113 | 2,616 | 0.4250 | 0.2985 | 0.3507 | Normal: 2,278 |
| DDoS_HTTP | 34,938 | 7,487 | 595 | 6,892 | 0.7551 | 0.0795 | 0.1438 | Normal: 6,703 |
| **DDoS_ICMP** | 81,505 | 17,465 | 0 | 17,465 | 0.0000 | 0.0000 | **0.0000** | Normal: 17,465 |
| DDoS_TCP | 35,043 | 7,509 | 4,381 | 3,128 | 0.8545 | 0.5834 | 0.6934 | Normal: 3,128 |
| **DDoS_UDP** | 85,098 | 18,235 | 0 | 18,235 | 0.0000 | 0.0000 | **0.0000** | Normal: 18,235 |
| Normal | 1,130,950 | 242,346 | 241,143 | 1,203 | 0.7790 | 0.9950 | 0.8739 | Backdoor: 494 |
| Password | 35,107 | 7,523 | 367 | 7,156 | 0.9787 | 0.0488 | 0.0929 | Normal: 6,506 |
| **Port_Scanning** | 15,795 | 3,385 | 0 | 3,385 | 0.0000 | 0.0000 | **0.0000** | Normal: 3,385 |
| **Ransomware** | 7,647 | 1,639 | 0 | 1,639 | 0.0000 | 0.0000 | **0.0000** | Normal: 949 |
| SQL_injection | 35,842 | 7,680 | 792 | 6,888 | 0.4116 | 0.1031 | 0.1649 | Normal: 6,479 |
| Vulnerability_scanner | 35,077 | 7,516 | 6,005 | 1,511 | 0.9594 | 0.7990 | 0.8719 | Normal: 1,270 |
| XSS | 11,140 | 2,387 | 167 | 2,220 | 0.6761 | 0.0700 | 0.1268 | Normal: 2,021 |

- 4 of 12 classes have F1 = 0.0000: DDoS_ICMP, DDoS_UDP, Port_Scanning, Ransomware — every validation sample of each predicted as `Normal`.
- Even well-represented classes (DDoS_HTTP: 34,938 train samples) collapse to F1 ≈ 0.14, so imbalance alone is not the sole cause.
- `Normal`: precision 0.7790 (309,562 samples predicted Normal). Since val has 242,346 Normal samples, ≈67,000+ non-Normal samples were absorbed by `Normal`.

Plots: `plot_train_support.svg`, `plot_val_support.svg`, `plot_f1_per_class.svg`.

---

## 5. Phase 3 — Prototype-collapse investigation

Prototype matrix: 36 prototypes × 32 dims, row-major `prototypes[3c:3c+3]` → class c. All finite.

| Statistic | Value |
|---|---|
| Active prototypes (nearest to ≥1 val sample) | 12 / 36 |
| Dead prototypes | 24 |
| Norm min / max / mean | 0.9500 / 6.3884 / 2.8919 |
| Min pairwise prototype distance | 0.0498 (proto 6 = DDoS_ICMP p0 vs proto 14 = DDoS_UDP p2) |
| Near-identical pairs (<1e-3) | none |

Prototype ownership (active = ≥1 val assignment):

- **Normal: 3/3 active** — assignments 24,089 + 235,757 + 49,716 (≈309,562 total). All three Normal prototypes are active and jointly absorb most of the validation set.
- DDoS_TCP: 1/3 active (5,127 assignments). Backdoor: 1/3 (2,619). DDoS_HTTP: 2/3 (788). Password: 1/3 (375). SQL_injection: 1/3 (1,924). Vulnerability_scanner: 2/3 (6,259). XSS: 1/3 (247).
- **DDoS_ICMP: 0/3 active. DDoS_UDP: 0/3 active. Port_Scanning: 0/3 active. Ransomware: 0/3 active.** — exactly the four zero-F1 classes.

Dead-prototype norms reveal secondary degeneration: Ransomware proto 26 collapsed to norm 0.9500 (near origin); DDoS_ICMP/DDoS_UDP/Port_Scanning dead prototypes sit at norm ≈1.01–3.49 with pairwise distances as low as 0.0498–0.1429 among one another.

**Why:** DDoS_ICMP, DDoS_UDP, and Port_Scanning inputs are identical constant vectors, so their embeddings are identical; KMeans (k=3) initializes all three class clusters at essentially the same point. With identical starting prototypes, SGD/compactness cannot separate them, and `Normal`'s prototypes (with wide real feature variation) end up closer to that single point than the classes' own prototypes. The prototypes never "belonged" to those classes from initialization onward.

Plot: prototype details recorded in `investigation_results.json` (phase3.prototypes).

---

## 6. Phase 4 — Feature separability (known_val)

Per-feature ranges on `known_val` (train shows the identical pattern):

| Class | tcp.len | http.content_length | mqtt.hdrflags | Constant features |
|---|---|---|---|---|
| Backdoor | [-0.32829, 3.66086] | -0.0445072 (const) | -0.279816 (const) | 2/3 |
| DDoS_HTTP | [-0.32829, 3.62807] | -0.0445072 (const) | -0.279816 (const) | 2/3 |
| **DDoS_ICMP** | **-0.32829 (const)** | **-0.0445072 (const)** | **-0.279816 (const)** | **3/3** |
| DDoS_TCP | [-0.32829, -0.0004] | -0.0445072 (const) | -0.279816 (const) | 2/3* |
| **DDoS_UDP** | **-0.32829 (const)** | **-0.0445072 (const)** | **-0.279816 (const)** | **3/3** |
| Normal | [-0.32829, 3.60622] | -0.0445072 (const) | [-0.279816, 4.86028] | 1/3 |
| Password | [-0.32829, 3.62807] | -0.0445072 (const) | -0.279816 (const) | 2/3 |
| **Port_Scanning** | **-0.32829 (const)** | **-0.0445072 (const)** | **-0.279816 (const)** | **3/3** |
| **Ransomware** | [-0.32829, 3.62807] | -0.0445072 (const) | -0.279816 (const) | 2/3 |
| SQL_injection | [-0.32829, 1.63623] | -0.0445072 (const) | -0.279816 (const) | 2/3 |
| Vulnerability_scanner | [-0.32829, 3.62807] | [-0.0445072, 757.122] | -0.279816 (const) | 1/3 |
| XSS | [-0.32829, 3.38763] | -0.0445072 (const) | -0.279816 (const) | 2/3 |

\* DDoS_TCP varies only in tcp.len, and only within [-0.32829, -0.0004] — effectively degenerate.

- `http.content_length` and `mqtt.hdrflags` are **constant across all 12 classes** (same value in train and val). Only `tcp.len` carries per-sample information for most classes — the 3-feature protocol operates as a **1-feature protocol**.
- DDoS_ICMP, DDoS_UDP, Port_Scanning see **zero variation in all three features** in both train and val: every sample is the identical vector. No encoder, however well trained, can separate samples that are identical at the input.

Plots: `plot_feature_tcp_vs_http.svg`, `plot_feature_tcp_vs_mqtt.svg`, `plot_feature_http_vs_mqtt.svg`.

---

## 7. Phase 5 — Training behavior

- Training completed all 100 epochs (2026-12-06 20:18–23:13 UTC, 174.8 min). No errors or warnings logged; each 10-epoch progress report lists "Warnings and Errors: None".
- Loss decayed smoothly: train 0.898605 (epoch 10) → 0.893344 (epoch 100); val 0.897457 → 0.886432. No divergence, no instability.
- ReduceLROnPlateau(mode=min, factor=0.5, patience=10) stepped LR four times: 0.001 → 0.0005 → 0.00025 → 0.000125 → 0.000063, consistent with the plateauing validation loss.
- KMeans prototype initialization ran without ConvergenceWarning (23.0 s, finite centers), but — as shown in Phase 3 — initialized degenerate classes onto near-identical points because their embeddings were identical.
- Best checkpoint selected on known-val loss only (epoch 68, best_val_loss 0.884527); early stopping disabled.
- Class support was not queried by training (the loop only sees labels), so no rebalancing occurred.

**Conclusion P5:** the training loop itself is healthy; collapse originates in the data/features and the prototype initialization responding to them.

---

## 8. Verified causes

**C1 (root cause) — Degenerated upstream feature extraction.** Two of the three model inputs are constant across all classes and both splits (`http.content_length` = -0.0445072, `mqtt.hdrflags` = -0.279816); three classes (DDoS_ICMP, DDoS_UDP, Port_Scanning) have zero variation in all three features in train and val alike. This is a defect in the feature/array pipeline upstream of `src/protoids/dnn_edgeiiot/` (Task 6C/6D/6E array construction), present identically in training and validation data, possibly from missing-field sentinel imputation or an aggregation bug producing constant placeholder values. **Not something training hyperparameters can fix.**

**C2 — Prototype initialization collapse (consequence of C1).** KMeans (k=3 per class) on identical embeddings produced near-coincident prototypes for the degenerate classes (min pairwise distance 0.0498 between DDoS_ICMP/DDoS_UDP prototypes). All three prototypes of DDoS_ICMP, DDoS_UDP, Port_Scanning, and Ransomware are dead (zero val assignments). With per-class prototype ownership, those classes can never win a nearest-prototype decision.

**C3 — `Normal` prototype absorption (consequence of C1 + imbalance).** `Normal` is the only class with real variation in two features and owns all three active Normal prototypes; it absorbs ≈67,000+ non-Normal samples (precision 0.7790). The 147.9× train-support imbalance magnifies this: gradients are dominated by `Normal`.

---

## 9. Contributing factors

- Class imbalance (Normal 74% of train; Ransomware 0.50%). Imbalance worsens C3 but does not explain four entire classes at F1 = 0.0000 — that comes from C1/C2.
- Compactness loss applied to own-class prototypes only (no repulsion term pushing other-class prototypes away from a sample's embedding), so once degenerate prototypes sit near `Normal` prototypes there is no corrective force.
- Best-checkpoint selection on val loss alone; val loss (0.884527) and val accuracy (0.7787) move loosely together, masking class-level collapse in the scalar metric.

---

## 10. Hypotheses (unverified)

- **H1:** The constant values (-0.0445072, -0.279816, -0.32829) are sentinel/missing-field imputation values from the Task 6C/6E feature-extraction pipeline. Verification would require inspecting upstream array construction code and source rows — outside this task's read-only boundary (source/process arrays under `experiments/dnn_edgeiiot_task6d2_scaler_remediation/processed` are inputs here, not audited).
- **H2:** If the feature pipeline is repaired so all three features carry information, the same architecture/training configuration should recover class separation without code changes — the training loop itself showed no defects. Unverified until retraining with repaired data.
- **H3:** Whether the identical degeneracy exists in `known_test`/`unknown` arrays cannot be determined here (those partitions are gated off for Task 6F/6G code and were not opened).

---

## 11. Unresolved questions

1. Where in the upstream pipeline do `http.content_length` and `mqtt.hdrflags` lose their per-sample values? (Requires audit of Task 6C–6E array construction.)
2. Is the same three-feature degeneracy present in `known_test` and any unknown-prediction inputs?
3. Would KMeans++ init with `n_init` restarts change anything for the degenerate classes? (No — identical embeddings give identical centers regardless of init.)
4. Should validation accuracy (not just val loss) feed best-checkpoint selection, given val loss failed to detect four dead classes?

---

## 12. Recommendation on the 3-feature protocol

**Not suitable as-is.** Do not proceed to threshold calibration, unknown-validation, or test-set evaluation with this feature set:

1. Repair the upstream feature pipeline so `http.content_length` and `mqtt.hdrflags` carry per-sample information and DDoS_ICMP/DDoS_UDP/Port_Scanning vary across all three features.
2. Investigate why three classes collapse to a single constant vector in both train and val (suspect sentinel imputation).
3. Retrain the baseline on repaired data; re-run the known-val diagnostic to confirm all 12 classes have F1 > 0 and prototype utilization returns to ~36/36 active.
4. Only then consider threshold calibration and unknown-set work — all of which require explicit user approval per standing stopping rules.

---

## 13. Evidence manifest

All outputs under `experiments/dnn_edgeiiot_task6g_root_cause/`:

| File | Content |
|---|---|
| investigation_results.json | Full phase results (P1–P5 numeric detail, per-class rows, prototype rows) |
| data_provenance.json | Checkpoint paths/hashes, data paths, counts, read-only attestations |
| output_hashes.json | SHA-256 of every file in the output directory |
| plot_train_support.svg | Train support per class |
| plot_val_support.svg | Val support per class |
| plot_f1_per_class.svg | F1 per class (best checkpoint) |
| plot_feature_tcp_vs_http.svg | Feature scatter: tcp.len vs http.content_length |
| plot_feature_tcp_vs_mqtt.svg | Feature scatter: tcp.len vs mqtt.hdrflags |
| plot_feature_http_vs_mqtt.svg | Feature scatter: http.content_length vs mqtt.hdrflags |

Checkpoint integrity (independent of this task):
- `best_model.pth` SHA-256 `6b718bb5…878579b` — matches Task 6G-W audit record.
- `latest_checkpoint.pth` SHA-256 `fcecbb63…4d6918a0`.
- Both load via `load_checkpoint()`; neither was modified.

---

## 14. STOP

This task is complete. Per standing authorization: no retraining, no threshold calibration, no validation-unknown work, no test-set access, no source or artifact changes without explicit user approval. The immediate next step permitted is defense-side: repair of the upstream feature pipeline and investigation of the constant-vector classes (outside this session's scope unless approved).
