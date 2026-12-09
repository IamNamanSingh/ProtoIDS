# DNN-EdgeIIoT Debugging Guide — ProtoIDS

**Purpose:** help a collaborator inspect, reproduce, and (only after explicit user approval) repair the DNN-EdgeIIoT (Edge-IIoTset) diagnostic implementation. This is a debugging guide, not a green light for experiments. The DNN-EdgeIIoT line of work is **stopped before any real training, inference, calibration, or test evaluation** (Task 6F/6G stopping rules).

**Audience:** the friend/takeover developer continuing the ProtoIDS project.
**Precondition:** read `README.md`, `COLLABORATOR_HANDOFF.md`, `EXPERIMENT_STATUS.md`, `NEXT_STEPS_FOR_COLLABORATOR.md`, `DATASET_PROVENANCE_AND_LICENSE_STATUS.md`, `REPRODUCIBILITY.md` in that order.
**Repository state:** this guide accompanies branch `protoids-x24-handoff` on `https://github.com/IamNamanSingh/ProtoIDS.git` (Task 6G-X24 publication).

---

## 1. What DNN-EdgeIIoT is (and is not)

DNN-EdgeIIoT is a **secondary, separate-namespace diagnostic study** of the ProtoIDS open-set method on the Edge-IIoTset-derived 3-feature protocol:

| Item | Value (frozen Task 6E contract, `src/protoids/dnn_edgeiiot/config.py`) |
|---|---|
| Role | Diagnostic — NOT a second benchmark, NOT production-ready |
| Features (fixed order) | `tcp.len`, `http.content_length`, `mqtt.hdrflags` (3 dims, float32) |
| Known classes | 12 (indices 0–11): Backdoor, DDoS_HTTP, DDoS_ICMP, DDoS_TCP, DDoS_UDP, Normal, Password, Port_Scanning, Ransomware, SQL_injection, Vulnerability_scanner, XSS |
| Unknown class | "Uploading", index 12 — never a CE output, never assigned a prototype |
| Excluded | MITM (-1), Fingerprinting (-1) |
| Prototypes | 36 = 3 per known class × 12; convention `prototypes[3c:3c+3]` → class `c` |
| Embedding | 32-D, L2-normalized |
| Distance | cosine distance `d = 1 − z·p`; class distance `D_c = min` over the 3 class prototypes |
| Logits | `logits = −16 × D_c` |
| Objective | `CE(logits, y) + 0.1 × compactness(z, y)` |
| Labels in supervised loss | `[0, 11]` only; label 12 / negative / ≥13 raises `ValueError` (never silently filtered) |
| Scaler | StandardScaler fit on known-train only; `scaler_n_samples_seen_ = 1,525,545` |
| Seed | 42 (Python/NumPy/PyTorch CPU) |
| Optimizer/scheduler (first-cut defaults) | Adam(lr=0.001), ReduceLROnPlateau(min, 0.5, patience=10), max 100 epochs |

**Task 6F final verdict: IMPLEMENTATION PASS** — all files implemented, 9 safety rules verified PASS, synthetic suite 79/79 PASS under `.venv_repro`.

**Scope limit:** no real training run has ever been executed through this package (`fit()` is defined but never invoked), no test arrays are loadable by design, no decision threshold exists in the package, and no open-set metrics (KRR/FAR) have been computed on real data.

---

## 2. Where everything lives

All paths are relative to the repository root (`Capstone Project/`).

### Implementation (committed at repo root)
| Path | Contents |
|---|---|
| `src/protoids/dnn_edgeiiot/` | Package: `config.py`, `model.py`, `loss.py`, `prototype_init.py`, `dataset.py`, `checkpoint.py`, `train.py`, `progress_report.py`, `__init__.py` |
| `tests/dnn_edgeiiot/` | Synthetic-only unit suite (unittest): `test_model.py`, `test_loss.py`, `test_prototype_init.py`, `test_dataset.py`, `test_training.py`, `test_checkpoint.py` — 79 tests |

### Handoff package (this publication)
| Path | Contents |
|---|---|
| `experiments/dnn_edgeiiot_collaborator_handoff/README.md` | This publication: what is included, how to inspect, key hashes |
| `experiments/dnn_edgeiiot_collaborator_handoff/LIMITATIONS_AND_KNOWN_FAILURES.md` | Methodological limitations and known failures (read before investigating) |
| `experiments/dnn_edgeiiot_collaborator_handoff/manifest.json` | Filenames, sizes, SHA-256 hashes of every published DNN-EdgeIIoT file |

### Original diagnostic readings / result files (committed at repo root, read-only)
| Directory | What it contains |
|---|---|
| `experiments/dnn_edgeiiot_task6f_implementation/` | Task 6F Phase 10 deliverables: `test_results.json` (79/79), `synthetic_test_summary.md`, `implementation_manifest.json`, `implementation_integrity.json`, `configuration_snapshot.json`, `artifact_provenance.json`, `safety_audit.json` |
| `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/` | Read-only forward pass over `known_val` (326,901 samples): `diagnostic_metrics.json`, `confusion_matrix.csv`, `per_class_metrics.csv`, `prototype_stats.csv`, `class_distance_statistics.json`, `data_provenance.json`, `output_hashes.json`, 8 SVG plots |
| `experiments/dnn_edgeiiot_task6g_root_cause/` | Root-cause investigation: `investigation_results.json`, `data_provenance.json`, `output_hashes.json`, small SVG plots |
| `experiments/dnn_edgeiiot_task6g_baseline_seed42/` and `..._seed42_rerun01/` | Task 6G-V fresh baseline training logs, progress reports (epochs 10–100), pre/post-training integrity scripts, `output_hashes.json` |
| `reports/task6f_dnn_edgeiiot_implementation_report.md` | Task 6F full report |
| `reports/task6g_dnn_edgeiiot_baseline_training_report.md` | Task 6G-V training report |
| `reports/task6g_known_validation_diagnostic_report.md` | Known-validation accuracy recompute (0.778716 vs report 0.778545) |
| `reports/task6g_class_collapse_root_cause_report.md` | Root-cause report (feature pipeline degenerated) |
| `reports/task6g_progress_reporting_implementation_report.md` | Progress-report integration report |
| `reports/task6g_fresh_training_preflight_report.md` | Preflight report (rerun01) |
| `reports/task6g_reliability_remediation_report.md` | Reliability remediation report |
| All remaining `reports/task6*.md` | Task 6A–6G DNN-EdgeIIoT reports |

**Excluded from this publication (not committed):** model checkpoints (`*.pth`, `final_prototypes.npy`, `training_run.json`), large processed `.npy` arrays under `experiments/dnn_edgeiiot_task6d/.../processed/` and `task6d2/.../processed/`, `standard_scaler.joblib`, three bloated SVG plots (~22 MB each) under `experiments/dnn_edgeiiot_task6g_root_cause/`, `experiments/reproducibility_2026_12_05/` (~3.2 GB), `.venv*/`, `datasets/` (raw PCAPs/parquet), `__pycache__/`. See `PUBLICATION_MANIFEST.json` for exact excluded paths and sizes. Excluded historical artifacts remain available locally and are **not** modified or deleted.

---

## 3. Environment setup

Authoritative reference: `REPRODUCIBILITY.md`. Short version:

```bash
# in the repository root (Git Bash on Windows)
python -m venv .venv_repro
. .venv_repro/Scripts/activate
# Linux/macOS: source .venv_repro/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check   # should report "No broken requirements"
```

- Python 3.12.x (validated 3.12.4); torch 2.15.0+cpu, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0.
- Do **not** use the system `python3` (msys64) — it lacks pandas and other dependencies.
- Disk headroom on this machine is tiny (~0.6 GB above a 30 GB floor after venv install) — no large downloads.

---

## 4. How to run the existing tests

All suites are CPU-safe, quick, synthetic, and touch **no raw datasets, no checkpoints, and no network**:

```bash
# From the repository root, with .venv_repro activated:

# DNN-EdgeIIoT synthetic suite (unittest, 79 tests) — the suite referenced throughout this guide
python -m unittest discover -s tests/dnn_edgeiiot -v

# ProtoIDS open-set metric correctness (Task 5E-relevant)
python -m pytest src/protoids/test_open_set_metrics.py -q   # or: python src/protoids/test_open_set_metrics.py

# ProtoIDS training reliability (Task 5D.2: checkpoint resume, label validation, known-only val)
python -m pytest src/protoids/test_training_reliability.py -q
```

Historical results (reported at completion, **re-verify against the current tree before trusting**):
- DNN-EdgeIIoT: 79/79 PASS (test_model 17, test_loss 10, test_prototype_init 13, test_dataset 15, test_training 8, test_checkpoint 16)
- `test_open_set_metrics.py`: PASS still after Task 5D.2 changes
- `test_training_reliability.py`: 11/11 PASS
- Full local regression historically 96/96 PASS

If anything is red, stop and investigate before touching anything else.

---

## 5. Known failures and methodological weaknesses (read before investigating)

These are documented observations from the committed diagnostic artifacts — **not** claims the collaborator should repeat or paper over.

### 5.1 Four known classes at exactly zero F1 (zero recall)
Known-validation diagnostic (`reports/task6g_known_validation_diagnostic_report.md`, `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/diagnostic_metrics.json`) over 326,901 `known_val` samples:

| Class | Support | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| DDoS_UDP | 18,235 | 0 | 0.0000 | 0.0000 | **0.0000** |
| DDoS_ICMP | 17,465 | 0 | 0.0000 | 0.0000 | **0.0000** |
| Port_Scanning | 3,385 | 0 | 0.0000 | 0.0000 | **0.0000** |
| Ransomware | 1,639 | 0 | 0.0000 | 0.0000 | **0.0000** |

Every sample of those four classes is predicted as `Normal`. `Normal` itself recalls 0.9950 but its precision is only 0.7790: it absorbs 68,419 non-Normal false positives. Overall known-val accuracy is 0.7787 — the headline is dominated by `Normal` (74.1% of the validation set).

### 5.2 Prototype collapse / dead prototypes
Of 36 prototypes (3 per class × 12 classes), only **12 are ever nearest to any validation sample; 24 (67%) are dead**. The four zero-recall classes have **zero active own-class prototypes**. `Normal` uses all three of its prototypes, ~69.4% of Normal samples captured by a single prototype (index 16).

### 5.3 Root cause is upstream of the package (feature pipeline)
`reports/task6g_class_collapse_root_cause_report.md` and `experiments/dnn_edgeiiot_task6g_root_cause/investigation_results.json` (read-only, no retraining):

- `http.content_length` = −0.0445072 for **every** sample of every class in train and val.
- `mqtt.hdrflags` = −0.279816 for **every** sample of every class in train and val.
- For DDoS_ICMP, DDoS_UDP, and Port_Scanning, **all three features are constant**: every sample of those classes is the identical vector `(−0.32829, −0.0445072, −0.279816)` in both train and val.

A deterministic encoder maps identical inputs to identical embeddings, so each of those three classes collapses to a single point; KMeans (k=3/class) therefore initializes those classes' prototypes on top of one another (minimum pairwise prototype distance 0.0498 between a DDoS_ICMP and a DDoS_UDP prototype), and the prototypes end up dead. Training itself was healthy (smooth loss decay, ReduceLROnPlateau 0.001 → 0.000063, no errors).

**Verdict from the root-cause report:** the 3-feature protocol is **not suitable for deployment or threshold calibration as-is**. The upstream feature pipeline (Task 6C/6D/6E array construction) must be repaired so all three features carry per-sample information, then the model retrained, before any unknown-validation or threshold work. Retraining with the degenerated arrays reproduces the collapse.

### 5.4 Class imbalance
Max/min train-support ratio ≈ 147.9× (`Normal` 1,130,950 vs Ransomware 7,647). Imbalance and collapse reinforce each other.

### 5.5 PCAP-derived labels did not establish independent attack-capture validation
Task 6G-X11 (external independent attack-capture discovery, public web research only, no downloads) found **zero** fully verified independent Ransomware PCAP datasets and **zero** fully verified independent Backdoor PCAP datasets. The strongest PCAP lead (malware-traffic-analysis.net) is an ad-hoc archive with undocumented labels/count/license/integrity; the University of Navarra ransomware PCAP repository is unreachable; the Zenodo ransomware set is CSV-only (no PCAP). **Conclusion: no independent per-class labeled PCAP evidence currently exists to validate attack capture.** Do not treat the Edge-IIoTset-derived labels as independently validated.

### 5.6 What has NOT been done (boundary of this work)
- No real training through `dnn_edgeiiot.train.fit`
- No real-data inference/forward pass
- No KMeans/prototype fitting on real embeddings
- No threshold calibration (no threshold exists in the package)
- No unknown-validation, FAR, or KRR on real data
- No test-array loading (by design: `ACTIVE_PARTITIONS = (known_train, known_val, unknown_val)`)
- No X-IIoTID access

---

## 6. Historical results that must NOT be overwritten or deleted

| Path | Kind | Note |
|---|---|---|
| `experiments/dnn_edgeiiot_task6g_baseline_seed42/checkpoints/best_model.pth` | checkpoint | epoch 68, best_val_loss 0.884527 — preserved, excluded from git |
| `..._seed42_rerun01/checkpoints/best_model.pth` | checkpoint | epoch 99 partial/latest state — preserved, excluded from git |
| `..._seed42_rerun01/checkpoints/latest_checkpoint.pth` | checkpoint | epoch 99 — preserved, excluded from git |
| `..._seed42_rerun01/checkpoints/final_prototypes.npy` | prototypes | preserved, excluded from git |
| `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/` | diagnostic outputs | read-only; do not modify metrics |
| `experiments/dnn_edgeiiot_task6g_root_cause/` | root-cause outputs | read-only; do not modify |
| `experiments/dnn_edgeiiot_task6f_implementation/test_results.json` | synthetic test record | 79/79 historical; do not edit |

---

## 7. Recommended first investigations (in order)

None of these authorize a real training run or test-set access; each requires explicit user approval before execution on real data.

1. **Repair the feature pipeline first.** The collapse root cause is the degenerated 3-feature extraction (two constant features, three zero-variance classes), which is upstream of `src/protoids/dnn_edgeiiot/` (Task 6C/6D/6E array construction). Investigate `experiments/dnn_edgeiiot_task6g_pcap_stage1/`, `task6g_pcap_stage2/`, `task6g_feature_redesign/` for the PCAP feature extraction and separability evidence before touching the model package.
2. **Re-examine prototype allocation.** With a repaired pipeline, revisit `prototype_init.py` (KMeans k=3/class, seed 42, deterministic small-class/empty-cluster fallbacks) — consider per-class prototype counts or rebalancing instead of uniform 3/class.
3. **Control prototype movement.** If movement experiments are attempted, apply per-prototype movement caps and unknown-distance guards (findings from Tasks 5I/5J: unconstrained prototype movement inflated unknown FAR; threshold retuning cannot separate because candidate-vs-baseline winner–runner-up gap medians ~0.0034 vs baseline ~0.028).
4. **Run a small authorized training run** on `known_train`/`known_val` only (unknown held out), then compute per-class precision/recall/F1 and prototype utilization on `known_val` — all 326,901 known-validation samples, no unknown, no test.
5. **Only then** threshold calibration on known val, then unknown-validation evaluation — each gated behind explicit approval; test set stays closed until separately approved.

---

## 8. Evidence required before claiming the methodology is fixed

Do not claim success on the basis of overall accuracy alone (0.7787 masks the collapse). Minimum credible evidence:

- Per-class precision/recall/F1 reported for all 12 known classes on `known_val`, with the previously zero-recall classes recovered (specific target to be agreed before the run).
- Zero dead prototypes: after initialization on real embeddings, every known class must have active nearest prototypes on validation (or a documented, justified reason).
- No modification of `experiments/reproducibility_2026_12_05/`, historical checkpoints, logs, or reports; any new results written to new directories only.
- Threshold fitted on known-val only (never on unknown or test), documented, frozen.
- Val gate established and met (e.g., known-val KRR/FAR-style operating point agreed in advance); **stop-before-test rule**: no model/prototype/threshold selection on the test set.
- Full synthetic regression still green: 79/79 DNN-EdgeIIoT + open-set metrics + training reliability suites.
- SHA-256 integrity of all historical artifacts verified before and after (see `output_hashes.json` files and `PUBLICATION_MANIFEST.json`).

---

## 9. Boundaries (standing stop rules)

- **No** real-dataset training, inference, calibration, prototype initialization on real embeddings, or test-set evaluation without explicit user direction.
- **No** X-IIoTID access of any kind (license unresolved — BLOCKED).
- **No** changes to frozen CICIoT2023/Task 5 results.
- **No** force-push, history rewrite, or deletion of historical artifacts on the remote.
- When in doubt: ask. Do not auto-approve long CPU runs (disk headroom ~0.6 GB above a 30 GB floor).
