# DNN-EdgeIIoT collaborator handoff — ProtoIDS Task 6G-X24

**Sibling documents (repository root):** `COLLABORATOR_HANDOFF.md`, `NEXT_STEPS_FOR_COLLABORATOR.md`, `EXPERIMENT_STATUS.md`, `DATASET_PROVENANCE_AND_LICENSE_STATUS.md`, `DNN_EDGEIIOT_DEBUGGING_GUIDE.md`, `REPRODUCIBILITY.md`.

**Branch:** `protoids-x24-handoff` at `https://github.com/IamNamanSingh/ProtoIDS.git`.
**Status:** documentation + debuggable synthetic-tested implementation published; real training/inference/calibration/test-evaluation stopped before execution (Tasks 6F/6G stopping rules).

---

## What this directory is

A labelled collaborator-handoff package for the DNN-EdgeIIoT line of work: a separate-namespace, synthetic-tested diagnostic implementation of the ProtoIDS open-set method on an Edge-IIoTset-derived 3-feature protocol, with its read-only diagnostic readings.

**This is not a benchmark.** The implementation passed its synthetic contract suite (79/79, Task 6F) but no real training run has ever been executed through this package, no decision threshold exists in it, and no open-set metrics (KRR/FAR) have been computed on real data. Validation diagnostics exposed a class-collapse problem (four known classes at zero F1; 24/36 prototypes dead) whose root cause is the degenerated upstream feature pipeline.

---

## What is included (paths relative to repository root)

| Path | Description |
|---|---|
| `src/protoids/dnn_edgeiiot/` | Implementation (9 files): `config.py`, `model.py`, `loss.py`, `prototype_init.py`, `dataset.py`, `checkpoint.py`, `train.py`, `progress_report.py`, `__init__.py`. Frozen Task 6E contract. No real training executed. |
| `tests/dnn_edgeiiot/` | Synthetic unit suite (unittest), 79 tests, CPU-safe, no datasets/checkpoints/network. Run: `python -m unittest discover -s tests/dnn_edgeiiot -v` |
| `experiments/dnn_edgeiiot_task6f_implementation/` | Task 6F Phase 10 deliverables (7 files): synthetic test results, summary, manifests, config snapshot, provenance, safety audit. |
| `experiments/dnn_edgeiiot_collaborator_handoff/` | This package: README, `LIMITATIONS_AND_KNOWN_FAILURES.md`, per-file `manifest.json`. |
| `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/` | Read-only known-validation forward pass (326,901 samples): metrics, confusion matrix, per-class metrics, prototype stats, distance statistics, data provenance, output hashes, 8 SVG plots. |
| `experiments/dnn_edgeiiot_task6g_root_cause/` | Root-cause read-only investigation: constant-feature discovery, hashes, small SVG plots (three ~22 MB bloated SVGs excluded from git). |
| `experiments/dnn_edgeiiot_task6g_baseline_seed42/` and `.../rerun01/` | Task 6G-V fresh baseline training logs (100 epochs, epochs 10–100 progress reports), pre/post-training integrity scripts, `output_hashes.json`. Checkpoints excluded from git. |
| All remaining `reports/task6*.md` | Task 6A–6G DNN-EdgeIIoT reports (see `PUBLICATION_MANIFEST.json`). |

---

## What is excluded (and why)

| Excluded | Reason |
|---|---|
| `experiments/reproducibility_2026_12_05/` (~3.2 GB) | CICIoT2023 processed memmaps (Task 5); not regenerated here (~0.6 GB disk headroom above 30 GB floor) |
| `experiments/dnn_edgeiiot_task6d/.../processed/`, `task6d2/.../processed/`, `standard_scaler.joblib` | Large processed training/input arrays (>700 MB total) |
| `*.pth` checkpoints, `final_prototypes.npy`, `training_run.json` | Model artifacts — recovered best_model.pth (Task 6G-V) and epoch-99 partial checkpoint preserved locally, not redistributed |
| Root-cause bloated SVGs (~22 MB each × 3) | Size; small SVG equivalents retained |
| `.venv*/`, `__pycache__/`, `*.pyc` | Virtual environment / caches |
| `datasets/` | Raw PCAPs + parquet — license/identity unresolved; not redistributed |
| X-IIoTID anything | BLOCKED — license unresolved |

Full per-file inventory with SHA-256: `manifest.json` in this directory. Repository-wide publication manifest: `PUBLICATION_MANIFEST.json` at root (includes excluded-path sizes).

---

## Environment and tests

See `REPRODUCIBILITY.md` (authoritative). Short version:

```bash
# repository root, Git Bash on Windows
python -m venv .venv_repro
. .venv_repro/Scripts/activate      # Linux/macOS: source .venv_repro/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check   # expect: "No broken requirements"
```

Tests (all CPU-safe, synthetic, no datasets, no network):

```bash
python -m unittest discover -s tests/dnn_edgeiiot -v   # DNN-EdgeIIoT, expect 79/79
python -m pytest src/protoids/test_open_set_metrics.py -q          # ProtoIDS open-set metrics
python -m pytest src/protoids/test_training_reliability.py -q      # ProtoIDS checkpoint/label/val reliability
```

Re-verification is expected before trusting historical numbers — run the suites against the current tree.

---

## Known failures (short form — full detail in `LIMITATIONS_AND_KNOWN_FAILURES.md`)

- 4 of 12 known classes at zero F1 on known_val (DDoS_UDP, DDoS_ICMP, Port_Scanning, Ransomware); `Normal` is an error sink (68,419 false positives).
- 24/36 prototypes dead; zero active own-class prototypes for the four zero-recall classes.
- Root cause upstream: `http.content_length` and `mqtt.hdrflags` constant across all samples; three classes have all-constant 3D vectors in train and val.
- Train/val imbalance ≈ 147.9× (Normal vs Ransomware).
- No independent per-class labeled PCAP evidence found for Ransomware or Backdoor attack capture (Task 6G-X11 research).

Repair order: feature pipeline → prototype allocation → small authorized known_train/known_val run → threshold calibration on known val only → unknown validation; each gated behind explicit approval; test set stays closed until separately approved.

---

## SHA-256 integrity

`manifest.json` lists every published DNN-EdgeIIoT file with size and SHA-256. Verify after cloning:

```bash
# example spot check (run any tool that computes SHA-256, e.g. shasum -a 256 or python hashlib)
```

`PUBLICATION_MANIFEST.json` at repository root covers the whole publication (including excluded paths with sizes + reasons).
