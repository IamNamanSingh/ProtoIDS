# Task 5D.3 Final Artifact Verification
**Task:** 5D.3 — Fresh ProtoIDS training run (read-only verification)  
**Date verified:** 2026-12-06  
**Verifier:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)  
**Restrictions honored:** No source/artifact modification, no retraining/resume, no threshold calibration, no test-set evaluation, no historical result changes.

---

## Result summary

| # | Check | Status |
|---|-------|--------|
| 1 | `model/best_model.pth` loads via `.venv_repro` | PASS |
| 2 | Checkpoint epoch + full-precision val loss reported | PASS (epoch 79, 0.028767704820127128) |
| 3 | Matches min val loss / epoch in training_history.json | PASS (exact match) |
| 4 | Prototype tensor shape (93, 32); 31×3×32 architecture | PASS |
| 5 | Checkpoint contains model/optimizer/scheduler/RNG/config/history | PASS (all keys present) |
| 6 | `model/model.pth` is final epoch-99 checkpoint | PASS (100 epochs; final metrics match run log) |
| 7 | `experiment_record.json`: seed, environment, counts, compliance | PASS |
| 8 | Training process exited; no test-set forward passes | PASS |
| 9 | Task 5B + historical artifacts untouched | PASS |

**Overall: ALL CHECKS PASS.**

---

## 1–2. Best checkpoint load, epoch, and full-precision validation loss

File: `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/best_model.pth`
Loaded with `torch.load(..., map_location='cpu', weights_only=False)`.

- **Checkpoint epoch:** 79
- **Validation loss (full precision):** `0.028767704820127128`
- `best_val_loss` field: `0.028767704820127128` (identical)

This is the best model selected during training (lowest validation loss over 100 epochs).

---

## 3. Comparison against `results/training_history.json`

File: `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/results/training_history.json`

- Number of epochs recorded in history: **100**
- Minimum `val_loss` in history: `0.028767704820127128`
- Epoch of minimum `val_loss`: **79**
- Best checkpoint epoch (79) == history min epoch (79): **true**
- Best checkpoint val loss == history min val loss (within 1e-9): **true**

**Finding:** The `best_model.pth` checkpoint exactly matches the minimum validation loss and corresponding epoch recorded in `training_history.json`. No discrepancy.

---

## 4. Prototype tensor shape and architecture

From `best_model.pth` model state dict, key `prototype_layer.prototypes`:
- **Shape:** `[93, 32]` (exactly 93 × 32)

Standalone file `model/prototypes.npy`:
- **Shape:** `[93, 32]`, dtype `float32`

`protoids_args` embedded in checkpoint:
- `input_dim`: 41
- `num_classes`: 32
- `embedding_dim`: 32
- `num_prototypes_per_class`: 3
- `dropout_rate`: 0.2
- `unknown_class_index`: 31

**Interpretation:** 31 known classes × 3 prototypes × 32-dimensional embeddings = 93 prototype vectors; no prototype for unknown class 31. Matches the audited open-set architecture exactly.

---

## 5. Checkpoint state completeness

All resume-relevant keys present in `best_model.pth`:

| Key | Present |
|---|---|
| `model_state_dict` | yes |
| `optimizer_state_dict` | yes |
| `scheduler_state_dict` | yes |
| `rng_state` (torch, numpy, python) | yes (all three) |
| `epoch` | yes (79) |
| `best_val_loss` | yes |
| `protoids_args` | yes |
| `training_config` | yes (`learning_rate`: 0.001, `lambda_compact`: 0.1) |
| `training_history` | yes |

**Finding:** The checkpoint is fully resume-ready (model, optimizer, scheduler, RNG, training configuration, and history state all present). No training was resumed as part of this verification.

---

## 6. Final model (`model/model.pth`) is epoch 99

File: `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/model.pth`

Keys: `experiment_id`, `model_state_dict`, `protoids_args`, `train_start`, `train_end`, `training_history`, `training_time_seconds`.

- Training history length: **100 epochs** → final epoch is 99 (0-indexed).
- Final `val_loss`: `0.029553655035799452` (matches run log closing line "Final val loss: 0.029554")
- Final `train_loss`: `0.0478145171811853`
- Final `val_accuracy` (known-only): `0.9908657670021057` (matches run log "Final val accuracy (known-only): 0.9909")
- `training_time_seconds`: 32841.17 (~9.12 hours)
- `train_start`: 2026-12-05 19:21:09; `train_end`: 2026-12-06 04:28:30

Note: `model.pth` does not store an explicit `epoch` key (the final-run driver persists history + metadata rather than an epoch counter), but the 100-entry history and final metrics unambiguously identify it as the post-epoch-99 checkpoint.

---

## 7. `experiment_record.json` confirmation

File: `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/experiment_record.json`

| Field | Recorded value |
|---|---|
| `experiment_id` / task | `task5d3_fresh_31class_seed42` / `5D.3` |
| `status` | `COMPLETED` |
| Seed | 42 (via `training_config.seed` and experiment id) |
| Python | 3.12.4 |
| torch | 2.15.0+cpu |
| numpy | 1.26.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| Platform / processor | Windows-11-10.0.26300-SP0 / Intel64 |
| Device | cpu |
| Venv | `.venv_repro` |
| Git branch / commit | `protoids-next` / `78a6dacc4c16` (working tree dirty due to new/untracked files only) |

Dataset counts (match Task 5B verified values exactly):
- Train: 5,449,718 total / 5,449,718 known / 0 unknown
- Validation: 1,176,851 total / 1,167,915 known / 8,936 unknown
- Test: 1,176,851 total / 1,167,779 known / 9,072 unknown
- Scaler `n_samples_seen_`: 5,449,718 (known-only train, no val/test leakage)

Protocol compliance flags (`preservation`):
- `historical_checkpoint_loaded`: false
- `task5b_artifacts_overwritten`: false
- `source_modified_during_training`: false
- `test_set_evaluated`: false

---

## 8. Process exit and no test-set forward passes

- The training process (PID 189, launched 2026-12-05 19:21) is no longer running; `ps` shows no `protoids` training python process. Training exited successfully at 2026-12-06 04:28:30 after epoch 99. (The only python process observed during verification was the short-lived verification script itself, which has exited.)
- `experiment_record.json` `preservation.test_set_evaluated`: **false** — the test set was never forwarded through the model during this run. No test-set evaluation was performed as part of this verification either.

---

## 9. Task 5B and historical artifacts untouched (read-only stat)

All artifacts exist and were **not modified** (mtimes predate or coincide with training start; verification was read-only):

| Artifact | Path | Exists | Size | mtime |
|---|---|---|---|---|
| Train features | `experiments/.../processed/train/features.dat` | yes | 893,753,752 | before training start |
| Train labels | `.../processed/train/labels.dat` | yes | 43,597,744 | before training start |
| Val features | `.../processed/validation/features.dat` | yes | 193,003,564 | before training start |
| Val labels | `.../processed/validation/labels.dat` | yes | 9,414,808 | before training start |
| Test features | `.../processed/test/features.dat` | yes | 193,003,564 | before training start |
| Test labels | `.../processed/test/labels.dat` | yes | 9,414,808 | before training start |
| Scaler (preprocessor) | `.../results/ciciot_preprocessor.joblib` | yes | 1,551 | before training start |
| Label mapping | `.../results/ciciot_label_mapping.json` | yes | 386 | before training start |
| Baseline feature manifest | `results/baselines/ciciot_feature_manifest.json` | yes | 1,952 | older (untouched) |
| Baseline label mapping | `results/baselines/ciciot_label_mapping.json` | yes | 3,247 | older (untouched) |
| Historical checkpoint | `experiments/models/protoids_v1/model.pth` | yes | 92,251 | older (untouched, never loaded) |

Note on path correction: the baseline manifest/mapping reside at workspace-root `results/baselines/` (not `experiments/reproducibility_2026_12_05/results/baselines/`, which does not exist). They were located via read-only glob and confirmed present and unmodified. None of these files were read into training, overwritten, or altered.

---

## Conclusion

All nine verification checks PASS. `model/best_model.pth` holds epoch 79 with val loss `0.028767704820127128`, exactly matching the minimum in `training_history.json`. The prototype tensor is (93, 32) corresponding to 31 known classes × 3 prototypes × 32 dims. The checkpoint is fully resume-ready. `model/model.pth` is the final epoch-99 checkpoint (final val loss 0.029553655035799452, known-only val accuracy 0.9908657670021057). `experiment_record.json` confirms seed 42, the audited environment, exact Task 5B dataset counts, and all protocol-compliance flags. The training process exited cleanly with no test-set evaluation. Task 5B artifacts and all historical experiment artifacts remain untouched.

Report produced read-only; no files modified except this verification report.
