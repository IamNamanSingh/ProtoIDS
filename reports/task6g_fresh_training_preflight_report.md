# Task 6G-U — Fresh Training Preflight Report

**Generated:** 2026-12-07 (UTC)
**Status:** COMPLETE — preflight verification only; no training started.
**Authorization:** PREFLIGHT ONLY. Training is NOT authorized.

---

## 1. Mandate and Scope

Prepared the environment for a fresh DNN-EdgeIIoT baseline training run
(Task 6G-U). This is a preflight — verification and configuration only. No
training, no KMeans on real embeddings, no validation inference, no threshold
calibration, no test evaluation was performed.

**Explicitly NOT done:**
- No real-data training started.
- No KMeans on real embeddings.
- No validation inference.
- No threshold calibration or test evaluation.
- No deletion, rename, move, or overwrite of any previous run artifact.

---

## 2. Previous Run Preservation

The original Task 6G experiment directory is preserved completely:

```
experiments/dnn_edgeiiot_task6g_baseline_seed42/
  checkpoints/best_model.pth        (Run 2 epoch-0 checkpoint — INTACT)
  logs/training_log.txt             (preserved)
  logs/training_stdout.log          (preserved)
  logs/training_stdout2.log         (preserved)
  prototype_init/initial_prototypes.npy   (preserved)
  prototype_init/prototype_init_metadata.json (preserved)
  scripts/train_baseline.py         (preserved, modified for configurability)
  scripts/test_*.py                 (preserved)
  verification/pre_training_integrity.json  (preserved)
```

**Run 2's epoch-0 checkpoint** (`checkpoints/best_model.pth`, epoch=0,
val 0.901516) is preserved as forensic evidence. It still trips overwrite
protection in the original experiment directory.

**No files were deleted, renamed, moved, or overwritten** in the original
directory.

---

## 3. New Experiment Directory

Created (empty, unique):

```
experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01/
├── checkpoints/          (empty)
├── logs/                 (empty)
├── prototype_init/       (empty)
├── verification/         (empty)
├── progress_reports/     (empty — reports will be written here)
└── scripts/              (empty)
```

**Verified:** All subdirectories are empty and unique. No collision with the
original `dnn_edgeiiot_task6g_baseline_seed42` directory.

---

## 4. Training Script Configuration

**Changes made to:**
`experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/train_basaline.py`

### Additions

1. **`import argparse`** added to imports.

2. **`parse_args()`** — parses `--experiment-dir` CLI argument.

3. **`resolve_experiment_dir(cli_dir)`** — resolves the experiment directory
   with priority: CLI argument (`--experiment-dir`) > environment variable
   (`TASK6G_EXPERIMENT_DIR`) > default
   (`experiments/dnn_edgeiiot_task6g_baseline_seed42`).

4. **`PROGRESS_REPORT_DIR`** — added to the list of subdirectories created
   at module load (`os.makedirs(..., exist_ok=True)`).

### How to target rerun01

```bash
# Via environment variable:
TASK6G_EXPERIMENT_DIR=experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01 \
  python experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/train_baseline.py

# Or via CLI argument:
python experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/train_baseline.py \
  --experiment-dir experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01
```

### Default (original directory, unchanged behavior)

When no `--experiment-dir` and no `TASK6G_EXPERIMENT_DIR` are provided,
`train_baseline.py` targets the original directory exactly as before. Backward
compatible.

---

## 5. Training Configuration Verification

All values verified against the frozen Task 6C protocol and Task 6D.2
corrected preprocessing artifacts:

| Parameter | Value | Source |
|---|---|---|
| Seed | 42 | `config.SEED` |
| Max epochs | 100 | `config.MAX_EPOCHS` |
| Batch size | 256 | `config.BATCH_SIZE` |
| Learning rate | 0.001 | `config.LEARNING_RATE` |
| Compactness lambda | 0.1 | `config.COMPACTNESS_LAMBDA` |
| Logit scale | 16.0 | `config.LOGIT_SCALE` |
| Embedding dim | 32 | `config.EMBEDDING_DIM` |
| Known classes | 12 (indices 0–11) | `config.N_KNOWN_CLASSES` |
| Unknown index | 12 (Uploading) | `config.UNKNOWN_CLASS_INDEX` |
| Prototypes per class | 3 | `config.PROTOTYPES_PER_CLASS` |
| Total prototypes | 36 | `config.TOTAL_PROTOTYPES` |
| Input dim | 3 | `config.INPUT_DIM` |
| Feature order | tcp.len, http.content_length, mqtt.hdrflags | `config.FEATURE_NAMES` |
| Scaler n_samples_seen_ | 1,525,545 | `config.SCALER_N_SAMPLES_SEEN` |

### Data sources (Task 6D.2 corrected artifacts, read-only)

```
Processed dir: experiments/dnn_edgeiiot_task6d2_scaler_remediation/processed/

Required for training (present):
  X_known_train.npy  (~1.5M rows, float32, labels 0–11)
  y_known_train.npy
  X_known_val.npy    (~326K rows, float32, labels 0–11)
  y_known_val.npy

Isolated — NOT loaded by training:
  X_unknown_val.npu, y_unknown_val.npy   (label 12 only — open-set sanity)
  X_unknown_test.npy, y_unknown_test.npy  (test set — never opened)
  X_known_test.npy, y_known_test.npy     (test set — never opened)
```

- **Known training data only** — supervised loss uses `known_train_loader`
  (labels 0–11). Unknown label 12 raises `ValueError` before any loss
  computation.
- **Known validation data for monitoring and model selection** —
  `known_val_loader` (labels 0–11). Best checkpoint selected on known-val loss
  only.
- **No unknown validation data used** — `unknown_val_loader` exists as a
  separate interface but is never called by `fit()`.
- **No test dataset loaded or accessed** — `dataset.ACTIVE_PARTITIONS` =
  `("known_train", "known_val", "unknown_val")`; `"known_test"` and
  `"unknown_test"` are intentionally absent.
- **No threshold calibration or test evaluation** — no threshold calibration
  code path in `train.py`; no test evaluation in `train_basaline.py`.

---

## 6. Model Architecture (Task 6F Frozen Contract)

Verified via `build_model()`:

```
DnnEdgeIIoTProtoIDS(
  input_dim=3, embed_dim=32, n_known=12,
  prototypes_per_class=3, total_prototypes=36,
  unknown_index=12, lambda_scale=16.0, lambda_compact=0.1,
  dropout_rate=0.2, seed=42
)
```

Architecture: `Linear(3→128) → BatchNorm1d(128) → ReLU → Dropout(0.2) →
Linear(128→64) → ReLU → Linear(64→32) → L2-normalize`

Prototype layer: 36 learnable prototypes (12 known classes × 3), shape (36, 32),
row-major convention `prototypes[3c:3c+3]` → class c.

Loss: `CE(logits, y) + 0.1 × compactness(z, y)` over known classes only.
Unknown index 12 raises `ValueError` in both loss terms.

---

## 7. Checkpoint Strategy

### Best checkpoint (`best_model.pth`)
- Saved when validation loss improves (known-val loss only).
- Saved via `save_checkpoint_atomic()` (temp file + verify-before-replace +
  `os.replace`).
- Overwrite protection: `train_basaline.py` aborts if `best_model.pth` already
  exists in the target directory.

### Latest checkpoint (`latest_checkpoint.pth`)
- Saved after **every completed epoch** via `save_checkpoint_atomic()`.
- Same atomic write + verify-before-replace + `os.replace` guarantee.

### Checkpoint schema (all keys required)
```
model_state_dict, optimizer_state_dict, scheduler_state_dict,
epoch, best_val_loss, config, rng, training_history, artifact_provenance
```

### Checkpoint load verification
- `load_checkpoint()` validates config compatibility against the frozen contract
  **before** restoring any state.
- `CheckpointCompatibilityError` raised on mismatch; targets left untouched.
- Provenance check: `scaler_n_samples_seen_` must equal 1,525,545.
- Prototype tensor shape must be (36, 32).

### Preflight verification (synthetic)
All checkpoint operations verified with synthetic models/optimizers:
- Atomic save + verify-before-replace: PASS
- Atomic overwrite with verification: PASS
- Checkpoint load restores epoch, best_val_loss, config: PASS

---

## 8. Progress Report Strategy

### Report schedule
Reports generated **after** every completed epoch where
`should_report(epoch)` is True:

| Epoch (1-based) | Report generated? |
|---|---|
| 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 | Yes |
| All other epochs | No |

### Report location
```
experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01/progress_reports/
  epoch_010_report.md
  epoch_020_report.md
  ...
  epoch_100_report.md
  training_progress_summary.md   (appended per report, flushed+fsync'd)
```

### Report contents (per report)
1. **Epoch Progress** — current/max epochs, interval, progress %
2. **Training Metrics** — train loss, val loss, known-only val accuracy, LR
3. **Best Metrics So Far** — best val loss, best epoch
4. **Timing** — time for latest 10 epochs, total elapsed
5. **Checkpoint Status** — latest checkpoint status, best checkpoint status
6. **Warnings and Errors** — list or "None"

**No unknown-validation metrics** — `val_known_accuracy` only (known_val, labels
0–11).

### Reliability guarantees
- Report generated **after** checkpoint save + verification (never before).
- Report failure caught by `try/except`, logged as `[WARNING]`, returns `False`.
- Training never interrupted or corrupted by report failure.
- `flush()` + `os.fsync()` after each report and summary write.
- Resume safety: `report_exists(epoch)` checked first; existing reports are
  never duplicated or overwritten (content + mtime unchanged).
- Reporter writes only under `progress_reports/`; cannot corrupt checkpoints.

### Preflight verification (synthetic)
All progress report operations verified:
- Reports due at epochs 10–100: PASS
- No reports at epochs 9, 11, 19, 21, 91, 99: PASS
- Sample report contains all required fields: PASS
- Report has NO "unknown" string: PASS
- Resume: existing report not overwritten (mtime unchanged): PASS

---

## 9. Reliability Verification Results

Full preflight verification script executed — **all 35 checks PASS**:

| Category | Checks | Result |
|---|---|---|
| Training configuration | 13 | PASS |
| Data sources / isolation | 5 | PASS |
| Model architecture | 7 | PASS |
| Checkpoint reliability | 7 | PASS |
| Progress report strategy | 16 | PASS |
| Directory preservation | 3 | PASS |
| **Total** | **35** | **35 PASS, 0 FAIL** |

Regression check after `train_basaline.py` modification:
- `test_progress_reports.py` — 7/7 PASS
- `test_training_reliability.py` — 10/10 PASS

Environment: `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4,
pandas 2.3.3, sklearn 1.9.1, joblib 1.6.0, pip check clean).

---

## 10. Final Deliverable

This report: `reports/task6g_fresh_training_preflight_report.md`

---

## 11. Stopping Rule

**STOP** — Wait for explicit user approval before:

1. Launching the fresh baseline training run:
   ```bash
   TASK6G_EXPERIMENT_DIR=experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01 \
     python experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/train_baseline.py
   ```

2. Deleting or overwriting `experiments/dnn_edgeiiot_task6g_baseline_seed42/
   checkpoints/best_model.pth` (Run 2 epoch-0 forensic evidence).

3. Any modification of Task 5*, Task 6A–6F, or CICIoT23 artifacts.

The environment is configured, verified, and ready. Awaiting your explicit
approval to proceed with training.
