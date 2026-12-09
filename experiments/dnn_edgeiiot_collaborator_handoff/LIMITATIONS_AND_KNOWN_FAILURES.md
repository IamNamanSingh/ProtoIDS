# DNN-EdgeIIoT — Limitations and Known Failures

**Reading order:** read this *before* any investigation of the DNN-EdgeIIoT implementation. Companion: `DNN_EDGEIIOT_DEBUGGING_GUIDE.md` at repository root.

**Summary:** the DNN-EdgeIIoT line is a separate-namespace, synthetic-tested diagnostic implementation (Task 6F verdict IMPLEMENTATION PASS; Task 6G stopping points). It is **not** a benchmark, **not** production-ready, and **stopped** before any real training, inference, calibration, or test-set evaluation. Known failures listed below are documented from read-only diagnostic artifacts; they must not be repeated as successes or hidden from collaborators.

---

## 1. Validation diagnostic: four known classes at exactly zero F1 (read-only, no retraining)

Source: `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/diagnostic_metrics.json`; corroborating report `reports/task6g_known_validation_diagnostic_report.md`. Forward pass over 326,901 `known_val` samples with frozen prototypes (Task 6E init convention: class `c` owns `prototypes[3c:3c+3]`).

| Class | Support | TP | Precision | Recall | F1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| DDoS_UDP | 18,235 | 0 | 0.0000 | 0.0000 | **0.0000** — predicts `Normal` every time | |
| DDoS_ICMP | 17,465 | 0 | 0.0000 | 0.0000 | **0.0000** — predicts `Normal` every time | |
| Port_Scanning | 3,385 | 0 | 0.0000 | 0.0000 | **0.0000** — predicts `Normal` every time | |
| Ransomware | 1,639 | 0 | 0.0000 | 0.0000 | **0.0000** — predicts `Normal` every time | |
| Normal | 242,142 | 240,932 | 0.7790 | 0.9950 | 0.8778 | error sink: absorbs 68,419 non-Normal FPs |

Overall known-val accuracy = 0.7787 (reported number 0.778545 differs at 1e-4; recompute flagged in the diagnostic report — do not use either number as a performance claim). `Normal` is 74.1% of the validation set, so accuracy alone fully masks the collapse: 4 of 12 known classes are never recovered.

---

## 2. Prototype collapse — 24 of 36 prototypes dead

Source: `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/prototype_stats.csv`.

- 12 of 36 prototypes ever nearest to any validation sample; 24 (66.7%) are dead.
- Zero active own-class prototypes for the four zero-recall classes above.
- `Normal` dominates: all 3 Normal prototypes active; ~69.4% of Normal samples captured by a single prototype (index 16).

Working hypothesis (outside package scope): KMeans k=3-per-class initialization on degenerated embeddings initializes some classes' prototypes on top of one another (minimum pairwise prototype distance 0.0498 between a DDoS_ICMP and a DDoS_UDP prototype), so those classes never own validation space.

---

## 3. Root cause: degenerated feature pipeline (upstream of `src/protoids/dnn_edgeiiot/`)

Source: `reports/task6g_class_collapse_root_cause_report.md` and `experiments/dnn_edgeiiot_task6g_root_cause/investigation_results.json` (read-only; no retraining performed).

- `http.content_length` = −0.0445072 for **every** sample of every class in train and validation.
- `mqtt.hdrflags` = −0.279816 for **every** sample of every class in train and validation.
- For DDoS_ICMP, DDoS_UDP, and Port_Scanning, **all three features are constant**: every sample of those classes is the identical vector `(−0.32829, −0.0445072, −0.279816)` in both train and validation.

A deterministic encoder maps identical inputs to identical embeddings, so each of those three classes collapses to a single point and KMeans cannot separate them. Training itself was healthy (smooth loss decay, ReduceLROnPlateau lr 0.001→0.000063, no errors) — the failure is in the upstream feature arrays (Task 6C/6D/6E array construction), not in `dnn_edgeiiot.train`.

**Verdict: the 3-feature protocol is not suitable as-is.** Do not threshold-calibrate, do not unknown-validate, and do not evaluate on the test set until the upstream feature pipeline carries per-sample information for all three features.

---

## 4. Class imbalance

Max/min train-support ratio ≈ 147.9× (Normal 1,130,950 vs Ransomware 7,647). Imbalance and collapse reinforce each other; address alongside feature repair, not the loss alone.

---

## 5. Label-origin limitation — labels did not establish independent attack-capture validation

Task 6G-X11 (external independent attack-capture discovery; public web research only, no downloads) found zero fully verified independent Ransomware PCAP datasets and zero fully verified independent Backdoor PCAP datasets:

- **malware-traffic-analysis.net** PCAP archive: ad-hoc, labels/count/license/integrity undocumented — not usable as independent per-class validation evidence.
- **University of Navarra** ransomware PCAP repository: unreachable (no connection).
- **Zenodo** ransomware set: CSV-only, no PCAP.

There is currently no independent per-class labeled PCAP evidence validating attack capture for Ransomware or Backdoor. Do not treat Edge-IIoTset-derived labels as independently validated.

---

## 6. What has NOT been done (scope boundary)

- No real training through `dnn_edgeiiot.train.fit` (defined, never invoked on real data)
- No real-data inference/forward pass through the encoder
- No KMeans/prototype fitting on real embeddings
- No decision threshold exists in the package; no threshold calibration
- No unknown-validation, FAR, or KRR on real data
- No test-array loading (`ACTIVE_PARTITIONS = (known_train, known_val, unknown_val)`; test partitions absent by design)
- No X-IIoTID access of any kind

Repairing any of these requires explicit user approval before execution.

---

## 7. Historical results preserved, never to be modified

| Artifact | Location | Status |
|---|---|---|
| Known-validation diagnostics (CSV/JSON/SVG) | `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/` | read-only |
| Root-cause investigation outputs | `experiments/dnn_edgeiiot_task6g_root_cause/` | read-only |
| Task 6F synthetic suite results | `experiments/dnn_edgeiiot_task6f_implementation/test_results.json` | 79/79 historical; do not edit |
| Baseline training logs + reports (2 experiments) | `experiments/dnn_edgeiiot_task6g_baseline_seed42/`, `..._rerun01/` | preserved; checkpoints excluded from git |
| Task reports | `reports/task6*.md` | preserved |

---

## 8. Evidence required before claiming the methodology is fixed

Do not claim success on overall accuracy alone (0.7787 masks the collapse). Minimum credible evidence, each item gated behind explicit approval:

1. Per-class precision/recall/F1 for all 12 known classes on `known_val`, with previously zero-recall classes recovered (target agreed before the run).
2. Zero dead prototypes after initialization on real embeddings (every known class has active nearest prototypes on validation, or a documented reason).
3. Feature pipeline carries per-sample information for `tcp.len`, `http.content_length`, `mqtt.hdrflags`; no all-constant class vectors.
4. Threshold (if introduced) fitted on known-val only — never unknown or test; documented and frozen.
5. Val operating point agreed in advance and met; stop-before-test rule retained — no model/prototype/threshold selection on the test set.
6. Full synthetic regression green: 79/79 DNN-EdgeIIoT + open-set metrics + training reliability suites.
7. SHA-256 integrity of all historical artifacts verified before/after; new results written to new directories only.

---

## 9. Standing stop rules

- No real-dataset training, inference, calibration, prototype initialization on real embeddings, or test evaluation without explicit user direction.
- No X-IIoTID access (license BLOCKED, unresolved).
- No changes to frozen CICIoT2023 / Task 5 results.
- No force-push, history rewrite, or deletion of historical artifacts on the remote.
- When in doubt: stop and ask — do not auto-approve long CPU runs (disk headroom ~0.6 GB above a 30 GB floor).
