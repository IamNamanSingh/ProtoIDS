# Task 6G-S — Training Pipeline Reliability Remediation Report

**Generated:** 2026-12-07 (UTC)
**Status:** COMPLETE — implementation + synthetic testing only; no real-data training performed.

---

## 1. Mandate and Scope

Authorized read-only implementation audit and reliability remediation for the DNN-EdgeIIoT ProtoIDS training pipeline (Task 6G-S). Triggered by the Task 6G forensic audit which found:

- **Run 1** completed all 100 epochs (18:04:53 UTC, proven by `logs/training_stdout.log`) but the post-training summary crashed with `IndexError: list index out of range` due to a history key mismatch: `fit()` wrote `"epoch"` while `train_baseline.py` read `"epochs"`.
- **Run 1's `best_model.pth`** was accidentally deleted after completion.
- **Run 2** (unauthorized restart) was killed on the TEXT-ONLY directive and left `checkpoints/best_model.pth` = epoch-0 partial state, which now trips overwrite protection.

This remediation: **no real training, no deletion, no modification of Task 5*, Task 6A-6F, or CICIoT23 artifacts.** All changes are confined to:
- `src/protoids/dnn_edgeiiot/train.py`
- `src/protoids/dnn_edgeiiot/checkpoint.py`
- `experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/train_baseline.py`
- New: `experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/test_training_reliability.py`
- New: `reports/task6g_reliability_remediation_report.md` (this file)

---

## 2. Phase 1 — Preserve (Verified)

| Requirement | Status |
|---|---|
| All Task 6G files and logs preserved | PASS — no files deleted or overwritten |
| No checkpoint deleted or overwritten | PASS — `checkpoints/best_model.pth` (run 2 epoch-0 state) is untouched as forensic evidence |
| Task 6A–6F and CICIoT23 artifacts unmodified | PASS — only the three source/script files above were edited |

All surviving Task 6G artifacts remain at their original paths and hashes (see forensic state: `memory/task6g-forensic-state.md`).

---

## 3. Phase 2 — Fix the Bookkeeping Defect

### Defect 1: History key mismatch (root cause of Run 1 crash)

`src/protoids/dnn_edgeiiot/train.py` `fit()` appended per-epoch history under key `"epoch"` (singular), but `train_baseline.py` read `"epochs"` (plural). After 100 epochs, `history["val_loss"]` had 100 entries while `history["epochs"]` was always `[]`, so `history["epochs"][np.argmin(...)]` raised `IndexError`.

**Fix:** Changed `train.py:246` — history entry key `"epoch"` → `"epochs"` so both writer and reader agree.

### Defect 2: No defensive metadata writing

`training_run.json` was written only at the very end of `train_baseline.py`'s `main()`, after post-training steps (prototype save, hash manifest). If any earlier step crashed, no run metadata existed.

**Fix:** Restructured `train_baseline.py` post-training section so the run summary dictionary is computed immediately after `fit()` returns (with empty-history guards) and written to `training_run.json` before potentially-failing post-training steps. Metadata is now always produced for a run that completed, even if later steps fail. No Run 1 metadata is fabricated — Run 1's loss is still unrecoverable.

### Defect 3: Redundant post-training latest checkpoint save

`train_baseline.py` called `save_checkpoint(latest_path)` after `fit()` returned, but `fit()` now saves `latest_checkpoint.pth` after every epoch (including the last). Removed the redundant save.

---

## 4. Phase 3 — Reliable Checkpointing

### New: `save_checkpoint_atomic()` (`src/protoids/dnn_edgeiiot/checkpoint.py`)

Writes checkpoints atomically via temp-file + `os.replace`:

1. Builds the full checkpoint dict (model, optimizer, scheduler, RNG, epoch, best_val_loss, config, training_history, artifact_provenance).
2. Writes to a `.tmp_checkpoint_*.part` temp file in the same directory as the target (same filesystem).
3. Optionally re-loads the temp file to verify it is a valid checkpoint.
4. `os.replace(tmp, target)` — atomic on the same filesystem. The previous valid checkpoint remains intact until the new one is fully written and verified.
5. On any failure, the temp file is cleaned up and the original target is left untouched (never a half-written or corrupt checkpoint in place of a good one).

### Per-epoch latest checkpoint (`src/protoids/dnn_edgeiiot/train.py` `fit()`)

`fit()` now saves `latest_checkpoint.pth` after **every completed epoch** using `save_checkpoint_atomic`. Best checkpoint (`best_model.pth`) continues to be saved independently whenever validation loss improves, also using `save_checkpoint_atomic`.

### Checkpoint compatibility before resume

`load_checkpoint()` (pre-existing) validates config compatibility, required keys, RNG state, provenance (scaler `n_samples_seen_`), and prototype shape **before** restoring any model/optimizer/scheduler state. Incompatible checkpoints raise `CheckpointCompatibilityError` and leave targets untouched. No change needed.

### Overwrite protection

`train_baseline.py` `main()` checks `os.path.isfile(best_model.pth)` and `os.path.isfile(latest_checkpoint.pth)` before starting `fit()` and aborts with return code 2 if either exists. This prevents silent overwrites of an existing experiment. The run 2 epoch-0 `best_model.pth` currently in place blocks any re-run — intentional forensic preservation.

---

## 5. Phase 4 — Synthetic Test Results

**Test file:** `experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/test_training_reliability.py`

All runs use synthetic in-memory models, optimizers, and histories. No real data, no training, no KMeans, no validation inference, no threshold calibration, no test evaluation.

| # | Test | Result |
|---|------|--------|
| 1 | Save and reload a checkpoint — all fields match (model, optimizer, scheduler, RNG, epoch, best_val_loss, config, history, provenance) | PASS |
| 2 | Resume from latest checkpoint — `start_epoch`, `best_val_loss`, config, training history correctly restored | PASS |
| 3 | Best and latest checkpoints preserved independently — can differ by epoch and val_loss | PASS |
| 4 | Simulated interruption during checkpoint writing — `torch.save` forced to fail; original file unchanged, no leftover temp files | PASS |
| 5 | Empty training history — summary computation returns `n_epochs=0`, `last_epoch=-1`, `best_val_loss=inf`, `best_epoch=-1` without crashing | PASS |
| 6 | Correct post-training summary generation — summary fields match synthetic history; JSON round-trip verified | PASS |
| 7 | Existing output directory protection — pre-existing `best_model.pth` detectable; overwrite would be blocked by caller guard | PASS |
| — | Bonus: incompatible checkpoint config (wrong `n_known`) rejected by `load_checkpoint` | PASS |

**Synthetic suite: 10/10 PASS.**

Existing test suite (unchanged source, regression check):
- `tests/dnn_edgeiiot/test_checkpoint.py` — 9/9 PASS
- `tests/dnn_edgeiiot/test_training.py` — 6/6 PASS
- `tests/dnn_edgeiiot/test_dataset.py` — 18/18 PASS
- `tests/dnn_edgeiiot/test_loss.py` — 11/11 PASS
- `tests/dnn_edgeiiot/test_model.py` — 21/21 PASS
- `tests/dnn_edgeiiot/test_prototype_init.py` — 14/14 PASS
- `src/protoids/test_open_set_metrics.py` — PASS

---

## 6. Checkpoint Safety Guarantees

| Guarantee | Mechanism |
|---|---|
| Atomic writes — target never half-written | Temp file + `os.replace()` in `save_checkpoint_atomic()` |
| Previous checkpoint preserved until new one verified | Temp file rebuilt entirely, verified by re-load, then atomically swapped |
| Optimizer + scheduler + RNG persisted | Full checkpoint schema (unchanged) includes all four |
| Epoch + best_val_loss persisted | `epoch` and `best_val_loss` in checkpoint dict |
| Training history persisted | `training_history` includes epochs, losses, accuracies, LRs, timings |
| Flush after each epoch | `train_baseline.log()` uses `print(flush=True)` and file write per line |
| Config compatibility validated before resume | `validate_checkpoint()` rejects incompatible checkpoints before restore |
| No silent overwrite of existing experiment | `train_baseline.py` aborts if `best_model.pth` or `latest_checkpoint.pth` exist |

---

## 7. Remaining Limitations

1. **Run 1's final model state is lost.** `best_model.pth` from the 100-epoch run was deleted and is unrecoverable (no recovery software permitted, do not write to the drive). The surviving `training_stdout.log` proves 100 epochs completed but does not contain model weights.
2. **Run 2's epoch-0 `best_model.pth` remains in place** and blocks any re-run of `train_baseline.py` via overwrite protection. Removing it or rerunning training requires explicit user authorization (the standing directive prohibits reruns and deletion).
3. **`training_run.json`, `latest_checkpoint.pth`, `final_prototypes.npy`, hash manifest, and post-training report were never created** for Run 1 (crashed before they could be written). These artifacts exist only for hypothetical future runs.
4. No real-data training was performed as part of this remediation — all validation is synthetic. A future authorized training run should exercise `fit()`'s per-epoch latest-checkpoint save under real data.

---

## 8. Files Changed

| File | Action | Summary |
|---|---|---|
| `src/protoids/dnn_edgeiiot/train.py` | Modified | History key `"epoch"` → `"epochs"`; per-epoch `latest_checkpoint.pth` save via `save_checkpoint_atomic`; best checkpoint save via `save_checkpoint_atomic`; added `tempfile`/`save_checkpoint_atomic` import |
| `src/protoids/dnn_edgeiiot/checkpoint.py` | Modified | Added `save_checkpoint_atomic()` (temp + `os.replace`, optional verify-before-replace); refactored `_build_checkpoint_dict()` shared by both save functions; added `import tempfile` |
| `experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/train_baseline.py` | Modified | Consolidated duplicate imports (added `save_checkpoint_atomic`); removed redundant post-training `latest_checkpoint.pth` save (handled by `fit()` every epoch); run summary computed and written defensively after `fit()`; empty-history guards retained |
| `experiments/dnn_edgeiiot_task6g_baseline_seed42/scripts/test_training_reliability.py` | Created | 10 synthetic tests covering save/reload, resume, best/latest independence, interrupted write, empty history, summary generation, overwrite protection, + incompatible-config rejection |
| `reports/task6g_reliability_remediation_report.md` | Created | This report |

---

## 9. Stopping Rule

**STOP** — No fresh training run, no deletion of `checkpoints/best_model.pth` (run 2 epoch-0 forensic evidence), no modification of any Task 6G artifact, and no Task 6H/6I or unknown-validation/threshold/test work without explicit user approval.

---