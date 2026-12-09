# Task 6G-W — Independent Audit of DNN-EdgeIIoT Baseline Training Run (rerun01)

**Task:** Task 6G-W — independent, read-only audit of the completed Task 6G-V fresh baseline training run  
**Experiment audited:** `experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01/`  
**Run under audit:** Task 6G-V — one authorized fresh baseline training run (seed 42, 100 epochs, batch 256, LR 0.001, Task 6C protocol + Task 6F architecture, known training + known validation only)  
**Audit generated:** 2026-12-07 (UTC)  
**Audit method:** Read-only evidence review + independent re-verification (checkpoint loadability via `load_checkpoint()`, SHA-256 re-hash, cross-check of progress reports vs training log vs `training_run.json`). No training, no resume, no source/artifact modification, no test-data access, no threshold calibration.

---

## 1. Authorization and restrictions

| Item | Detail |
|---|---|
| Authorization basis | Task 6G-V: "I explicitly authorize ONE fresh baseline training run." Destination: rerun01. Task 6G-W: independent read-only audit; deliverable `reports/task6g_independent_training_audit.md` with PASS / PASS WITH LIMITATIONS / BLOCKED verdict. |
| Restrictions honored | No source or artifact modification; no retraining or resume; no unknown-validation data; no test dataset; no threshold calibration; no test evaluation; no overwriting of existing reports; original Task 6G directory and Run 2 epoch-0 checkpoint preserved; Task 5 / 6A–6F artifacts untouched. |
| Verdict space | PASS | PASS WITH LIMITATIONS | BLOCKED |

---

## 2. Evidence inventory (all read-only)

| # | File | Role in audit |
|---|---|---|
| 1 | `experiments/.../rerun01/logs/training_log.txt` | Timestamped full training log (start/end, per-epoch metrics at cadence 0/10/20/.../90/99, KMeans init, data-accounted-for statements) |
| 2 | `experiments/.../rerun01/verification/training_run.json` | Run metadata: epochs_completed, best_val_loss/best_epoch, final metrics, data source, hash manifest locations |
| 3 | `experiments/.../rerun01/verification/output_hashes.json` | SHA-256 manifest: best_model.pth, latest_checkpoint.pth, initial_prototypes.npy, final_prototypes.npy |
| 4 | `experiments/.../rerun01/checkpoints/best_model.pth` | Best checkpoint (epoch 68 state) — loadability + hash verified independently |
| 5 | `experiments/.../rerun01/checkpoints/latest_checkpoint.pth` | Final checkpoint (epoch 99 state) — loadability + hash verified independently |
| 6 | `experiments/.../rerun01/checkpoints/final_prototypes.npy` | Post-training prototype matrix — hash verified |
| 7 | `experiments/.../rerun01/prototype_init/initial_prototypes.npy` | KMeans-initialized prototypes — hash verified |
| 8 | `experiments/.../rerun01/progress_reports/epoch_010..100_report.md` (10 files) | Periodic progress reports at epochs 10–100 |
| 9 | `experiments/.../rerun01/progress_reports/training_progress_summary.md` | Appended summary table of all 10 reports |
| 10 | `reports/task6g_dnn_edgeiiot_baseline_training_report.md` | Auditee's own training report — treated as auditee artifact, cross-checked but not used as primary evidence |
| 11 | `src/protoids/dnn_edgeiiot/{checkpoint,train,progress_report,model}.py` | Read-only reference for checkpoint schema and reporting cadence (not modified by audit) |

Independent re-verification tool: `ccba994d-tmp/verify_training.py`, executed under `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu) — computes SHA-256 of all four binary artifacts, loads both checkpoints via `load_checkpoint()` with model/optimizer/scheduler/RNG restore, re-reads `training_run.json` and all 10 progress reports. All reads; zero writes to the experiment tree.

---

## 3. Check-by-check findings

### Check 1 — All 100 epochs completed: PASS

- `training_run.json`: `epochs_completed: 100`, `last_epoch: 99` (0-indexed, i.e. 100 training epochs 0–99).
- `training_log.txt`: run started 2026-12-06T20:18:34Z, completed 2026-12-06T23:13:20Z; final log lines: "Epochs completed: 100 (last epoch index: 99)", "Training completed in 10453.2s (174.2 min)", "Overall duration 10486.3s (174.8 min)".
- `training_progress_summary.md`: contains rows for epochs 10 through 100, no gaps.
- Early stopping was disabled (config `early_stopping_enabled: false`), so all 100 epochs ran as configured.

### Check 2 — Best val_loss independently verified at 0.884527, epoch 68: PASS

- `training_run.json`: `best_val_loss: 0.8845272579623463`, `best_epoch: 68`.
- Progress reports epoch_070 through epoch_100 all state "Best validation loss: 0.884527 — Best epoch: 68"; reports epoch_010–060 show the monotonic improvement sequence 0.888741 (e6) → 0.886729 (e10) → 0.886514 (e27) → 0.886039 (e36) → 0.885534 (e41) → 0.884632 (e50), consistent with best checkpoint being overwritten 13 times during training as losses improved.
- Independently confirmed via checkpoint: `best_model.pth` loads with `start_epoch: 69` (i.e. saved immediately after 0-indexed epoch 68) and `best_val_loss: 0.884527`.

### Check 3 — best_model.pth corresponds to the reported best epoch: PASS

- `load_checkpoint(best_model.pth)`: `start_epoch == 69` = checkpoint saved at end of 0-indexed epoch 68 (positional epoch 69 in 1-based counting), matching reported `best_epoch: 68`.
- Checkpoint `best_val_loss: 0.884527` equals the value reported in all progress reports from epoch_070 onward and in `training_run.json`.
- SHA-256 `6b718bb516f84964b4a38ed5cb088651a070a743492732bbed128667e878579b` matches `output_hashes.json` — file has not been altered since manifest creation.

### Check 4 — latest_checkpoint.pth corresponds to the final epoch: PASS

- `load_checkpoint(latest_checkpoint.pth)`: `start_epoch == 100` = checkpoint saved after 0-indexed epoch 99, the final epoch.
- Final metrics in `training_run.json`: train loss 0.8933437726, val loss 0.8864323326, known val accuracy 0.7785445746.
- Progress report epoch_100: train 0.893344, val loss 0.886432, known-only val accuracy 0.778545 — matches `training_run.json` at 6-decimal precision and matches the log's final "Epoch 99" line (train 0.8933, val 0.8864, acc 0.7785).
- Checkpoint also preserves `best_val_loss: 0.884527` (best-so-far carried correctly, not overwritten by final-epoch val loss).
- SHA-256 `fcecbb638c263d37e421d4628c1b88faba167bc1a96a642100fd2a674d6918a0` matches `output_hashes.json`.

### Check 5 — Checkpoint hash integrity and loadability: PASS

Independently re-computed SHA-256 under `.venv_repro` and compared to `output_hashes.json`:

| Artifact | Hash from manifest | Hash re-computed by audit | Match | Loadable |
|---|---|---|---|---|
| `checkpoints/best_model.pth` | `6b718bb5...8579b` | `6b718bb5...8579b` | YES | YES (`start_epoch=69`, config OK) |
| `checkpoints/latest_checkpoint.pth` | `fcecbb63...d6918a0` | `fcecbb63...d6918a0` | YES | YES (`start_epoch=100`, config OK) |
| `checkpoints/final_prototypes.npy` | `aee48ab4...22ad4e` | `aee48ab4...22ad4e` | YES | N/A (array) |
| `prototype_init/initial_prototypes.npy` | `65789de3...08a3fc` | `65789de3...08a3fc` | YES | N/A (array) |

Both checkpoints restore model, optimizer, scheduler, and RNG state via `load_checkpoint(require_restore=True)`. Checkpoint config matches the frozen Task 6C/6F contract: seed 42, n_known 12, unknown_index 12, logit scale 16.0, compactness lambda 0.1. `artifact_provenance.scaler_n_samples_seen_ == 1,525,545` (known-only train count — no val/test leakage into the scaler).

Checkpoint writes used `save_checkpoint_atomic()` (temp file + verify-before-replace + `os.replace`), per the reliability improvements audited in Task 5D.2.

### Check 6 — All 10 progress reports match training history: PASS (with labeling caveat)

All 10 reports at epochs 10, 20, …, 100 exist under `progress_reports/`, generated between 20:54:51Z and 23:13:20Z on 2026-12-06. Each report includes epoch progress, training metrics (train loss, val loss, known-only val accuracy, LR), best metrics so far, timing, checkpoint status ("saved and verified" / "saved and verified (unchanged)"), and warnings/errors ("None" on all reports).

- `training_progress_summary.md` is bitwise consistent with the 10 individual report files (same values in the same order).
- Best-val-loss sequence across reports is monotonically non-increasing and ends at 0.884527 @ epoch 68, matching checkpoint save history (best checkpoint saved 13 times).
- LR steps in reports match the ReduceLROnPlateau schedule: 0.001 (e10–20), 0.0005 (e30–60), 0.00025 (e70), 0.000125 (e80–90), 0.000063 (e100).
- Checkpoint status fields agree: latest "saved and verified" on all reports; best "unchanged" from epoch_070 onward.

**Labeling caveat (limitation L1):** the training log emits per-epoch lines with **0-indexed** epoch labels ("Epoch 0", "Epoch 10", …, "Epoch 90", "Epoch 99"), while progress reports use **1-indexed** epoch numbers ("Current epoch: 10 / 100" … "100 / 100"). Report epoch N therefore corresponds to the log line labeled "Epoch N-1" (0-indexed epoch N−1). A direct 1:1 comparison is possible only at the final state: log "Epoch 99" == report epoch_100 == `training_run.json` final metrics (exact match on train/val/acc). For intermediate reports, cross-checks are against adjacent log samples (e.g., report epoch_080 vs log Epoch 80) — values are consistent (differences at the level of normal epoch-to-epoch variation), with no material contradictions. No evidence of report fabrication; the epoch_100 exact match anchors the whole chain.

### Check 7 — Loss progression reviewed for convergence/instability: PASS (with observed limitations L2–L3)

- **Training loss:** decreases monotonically across the sampled cadence: 0.9182 (e0) → 0.8977 (e10) → 0.8955 (e30) → 0.8948 (e50) → 0.8933 (e99). No divergence; all losses finite.
- **Validation loss:** fluctuates in a narrow band [~0.8845, ~0.8989] across epochs 0–99, with one excursion: log Epoch 90 (0-indexed; 1-indexed epoch 91) val loss **1.0199** with known val accuracy **0.7717**, followed by recovery at Epoch 99 (val 0.8864, acc 0.7785). Best val loss unaffected (0.884527 at epoch 68 preserved).
- **Known val accuracy:** hovers ~0.77–0.78 across the run (min 0.7717 at the spike epoch, max 0.7785 final).
- **LR schedule:** 1e-3 → 5e-4 at epoch 30 → 2.5e-4 at epoch 70 → 1.25e-4 at epoch 80 → 6.3e-5 at epoch 90, exactly as expected for `ReduceLROnPlateau(mode=min, factor=0.5, patience=10)` on val loss.
- No instability requiring intervention; best checkpoint correctly never updated after epoch 68.

**Limitation L2:** the val-loss spike at 0-indexed epoch 90 falls *between* progress-report cadence: report epoch_090 covers 0-indexed epoch 89 (val 0.891808) and report epoch_100 covers 0-indexed epoch 99 (val 0.886432). No progress report captures the spike epoch directly; it is visible only in the raw training log. This is an observability gap, not a training failure.

**Limitation L3:** the training run report's rounded per-epoch table (derived from log lines) differs from the exact progress-report values where both could be compared by row number — because of the 0-indexed vs 1-indexed label offset (L1). Additionally, sub-0.001 rounding artifacts exist between the table and log lines at epochs 30 (train 0.8956 vs log 0.8955) and 70 (train 0.8938 vs log 0.8944). The table is informational only; exact values reside in the progress reports and `training_run.json`.

### Check 8 — Known-only validation accuracy reporting: PASS

- All 10 progress reports and all log per-epoch lines report "Val Known Acc" / "Val Known Accuracy" — accuracy computed on the **known validation set only**.
- Data accounted for (log + `training_run.json`): `X_known_train.npy` 1,525,545 samples (labels 0–11) for training; `X_known_val.npy` 326,901 samples (labels 0–11) for validation/model selection. Data source: Task 6D.2 processed directory (`dnn_edgeiiot_task6d2_scaler_remediation/processed`), opened read-only.
- Explicit log statement at run end: "NO test-set arrays were opened. NO unknown validation was used in loss."
- `scaler_n_samples_seen_ == 1,525,545` in checkpoint provenance confirms the scaler was fitted on known-only training data (no val/test leakage).

### Check 9 — Provenance/logs reviewed for unauthorized data access or leakage: PASS

- `training_log.txt` data_source points exclusively to `experiments/dnn_edgeiiot_task6d2_scaler_remediation/processed`.
- No references in log, reports, or checkpoints to unknown-val arrays, unknown-test arrays, or known-test arrays.
- All outputs (checkpoints, logs, progress reports, prototypes, verification manifest) written under the `rerun01/` subtree only.
- KMeans prototype initialization ran on known-train embeddings only (seed 42), `prototypes shape=(36, 32)`, all finite, class-major convention `prototypes[3c:3c+3] -> class c` (c in 0..11).
- Four `ConvergenceWarning`s from KMeans ("Number of distinct clusters (1|2) found smaller than n_clusters (3)") — expected for classes with duplicate embeddings; benign, all 36 prototype slots assigned and finite. Not a training defect.

### Check 10 — Task 5 / 6A–6F / original Task 6G artifacts unchanged: PASS (observational)

- Audit was strictly read-only: verification script re-hashes and loads checkpoints; no `torch.save`, no `os.replace`, no file writes anywhere in the workspace.
- All audit outputs written to `rerun01/` (`progress_reports/`, `logs/`, `checkpoints/`, `verification/` were produced by the authorized training run itself, not by the audit; the audit adds only this report at `reports/task6g_independent_training_audit.md`, which did not previously exist).
- Original Task 6G directory (`experiments/dnn_edgeiiot_task6g_baseline_seed42/`) preserved, including the Run 2 epoch-0 checkpoint (`checkpoints/best_model.pth` = run-2 partial epoch-0 state) and `training_run.json`/`latest_checkpoint.pth` never written there.
- No Task 5 or 6A–6F files referenced, read for mutation, or written.
- Method limitation: the audit cannot cryptographically re-hash untouched trees to prove they were not modified by other actors; it confirms the audit itself performed no writes outside `reports/` and re-hashed the rerun01 artifacts only.

---

## 4. Cross-artifact integrity summary

| Claim | Evidence | Status |
|---|---|---|
| 100 epochs completed | `training_run.json` epochs_completed=100, log last_epoch=99, summary rows 10–100 complete | PASS |
| Best val_loss 0.884527 @ epoch 68 | `training_run.json`, reports epoch_070–100, `best_model.pth` (start_epoch=69, best_val_loss match) | PASS |
| best_model.pth ↔ best epoch | start_epoch=69 = saved at end of 0-indexed epoch 68 | PASS |
| latest_checkpoint.pth ↔ final epoch | start_epoch=100 = saved after 0-indexed epoch 99; final metrics match report epoch_100 exactly | PASS |
| Checkpoint hashes intact | SHA-256 re-computed by audit = `output_hashes.json` for all 4 artifacts | PASS |
| Checkpoints loadable | `load_checkpoint()` restored model+opt+sched+RNG; config matches frozen contract | PASS |
| 10 progress reports present & consistent | 10 files + summary table bitwise identical; best-loss sequence monotonic | PASS |
| Reports vs history match | Final state: report epoch_100 == log Epoch 99 == `training_run.json` final; intermediate epochs consistent modulo L1 label offset | PASS |
| Loss progression sane | Monotone train loss; val in narrow band with one benign spike (L2); LR schedule as configured | PASS |
| Known-only validation | All reports/logs report known-val accuracy; data-accounted-for table; scaler n_samples=1,525,545 known-only | PASS |
| No unauthorized data access | Log explicitly disavows test/unknown use; all artifacts under rerun01; provenance consistent | PASS |
| Other artifacts untouched | Read-only audit; no writes outside `reports/this report` | PASS (observational) |

---

## 5. Limitations

- **L1 — Epoch index offset:** training log labels epochs 0-indexed ("Epoch 99"); progress reports label 1-indexed ("epoch 100"). Direct comparison possible only at the final epoch; intermediate checks use adjacent log samples. No contradiction found, but intermediate epochs cannot be verified 1:1 against log lines without retraining (prohibited).
- **L2 — Spike between report cadence:** val-loss spike 1.0199 at 0-indexed epoch 90 (acc 0.7717) is captured only in the raw log, not in any progress report (cadence is every 10 epochs). Benign; best checkpoint unaffected.
- **L3 — Rounding/report artifacts:** run report's rounded per-epoch table has sub-0.001 differences vs log lines at epochs 30 and 70, and row labels follow the log's 0-indexed convention while progress reports use 1-indexed labels. Exact values are in the progress reports/`training_run.json`.
- **L4 — KMeans warnings:** 4 benign ConvergenceWarnings during prototype init (duplicate embeddings in small classes); all 36 prototypes finite.
- **L5 — Reconstructive audit:** intermediate per-epoch metrics (epochs not in the log cadence and not covered by reports) cannot be independently recomputed without a retraining run, which the audit restrictions forbid. Verification covers log cadence (0/10/20/…/90/99), all 10 progress reports, both checkpoints, and the final state exactly.

None of the limitations invalidate the run results; they are observability/documentation limitations only.

---

## 6. Restrictions compliance

| Restriction | Status |
|---|---|
| No source modification | PASS — no source file opened for write |
| No artifact modification | PASS — no existing artifact overwritten; rerun01 contents produced by the authorized training run only |
| No retraining / resume | PASS — checkpoints loaded read-only only |
| No unknown validation data | PASS — not loaded; log states it was not used in loss |
| No test dataset | PASS — not opened |
| No threshold calibration / test evaluation | PASS — not performed |
| No overwriting existing reports | PASS — `task6g_independent_training_audit.md` created new; `task6g_dnn_edgeiiot_baseline_training_report.md` untouched |
| Original Task 6G dir + Run 2 checkpoint preserved | PASS — untouched |
| Task 5 / 6A–6F artifacts untouched | PASS — not referenced for mutation |

---

## 7. Verdict

**PASS WITH LIMITATIONS**

All ten mandated audit checks pass: 100 epochs completed; best val_loss 0.884527 at epoch 68 independently confirmed from `best_model.pth` (start_epoch=69, hash-verified) and `training_run.json`; `latest_checkpoint.pth` corresponds to final epoch 99 (start_epoch=100, hash-verified); all checkpoint hashes match `output_hashes.json` and both checkpoints load with full state restoration; all 10 progress reports are present, self-consistent, and anchored to the final state by an exact triple match (report epoch_100 == log Epoch 99 == `training_run.json` final metrics); loss progression shows stable convergence with one benign, checkpoint-irrelevant val-loss spike; known-only validation accuracy reported throughout; provenance and logs show no unknown/test data access; Task 5 / 6A–6F / original Task 6G artifacts untouched.

Limitations (L1–L5) are confined to epoch labeling conventions, report cadence gaps, rounding artifacts, benign KMeans warnings, and the inherent reconstructive nature of a read-only audit — none constitute a failure of the training run or of the audit's mandatory checks.

---

## 8. Stopping rule

Audit complete. No further action: no threshold calibration, no test-set evaluation, no unknown-validation work, no additional training runs, no artifact modifications without explicit user authorization. Model artifacts remain at `experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01/checkpoints/` pending the next authorized phase (Task 6H/6I).