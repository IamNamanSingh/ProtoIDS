# Task 5E Phase 0 — Artifact Discovery and Safety Audit (READ-ONLY)

**Task:** 5E — False Positive and Threshold Forensic Analysis (ProtoIDS open-set IDS)  
**Phase:** 0 — Artifact discovery and safety audit (read-only, forensic — not model improvement, no retraining)  
**Status:** COMPLETE  
**Date:** 2026-12-06  
**Verified with:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)

---

## Scope and restrictions observed

- All artifact inspection read-only: no file created/modified/deleted inside experiment or Task 5B paths except this report.
- No retraining, no test-set reruns, no threshold changes, no model/source modifications, no historical-artifact changes.
- No missing metrics invented via additional test-set inference.
- Forensic objective: explain the high KRR (~10%, 117,365 known test samples rejected as unknown), identify responsible classes/prototype-distance patterns, assess threshold behavior using validation data.

---

## 1. Task 5B processed inputs (consumed by 5D.3 / 5D.4, untouched)

| Artifact | Path | Size | mtime | Role |
|---|---|---|---|---|
| Train features memmap | `experiments/reproducibility_2026_12_05/processed/train/features.dat` | 893,753,752 B | 2026-12-05 17:32 | 5,449,718 × 41 float32, known-only |
| Train labels memmap | `.../processed/train/labels.dat` | 43,597,744 B | 2026-12-05 17:32 | int64, 0 unknowns in train |
| Validation features memmap | `.../processed/validation/features.dat` | 193,003,564 B | 2026-12-05 17:33 | 1,176,851 × 41 float32 |
| Validation labels memmap | `.../processed/validation/labels.dat` | 9,414,808 B | 2026-12-05 17:33 | int64; 8,936 mapped to unknown class 31 |
| Test features memmap | `.../processed/test/features.dat` | 193,003,564 B | 2026-12-05 17:34 | 1,176,851 × 41 float32 |
| Test labels memmap | `.../processed/test/labels.dat` | 9,414,808 B | 2026-12-05 17:34 | int64; 9,072 mapped to unknown class 31 |
| Scaler (preprocessor) | `.../results/ciciot_preprocessor.joblib` | 1,551 B | 2026-12-05 17:32 | StandardScaler; `n_samples_seen_` = 5,449,718 (known-only train), `n_features_in_` = 41 |
| Label mapping | `.../results/ciciot_label_mapping.json` | 386 B | 2026-12-05 17:32 | original label → compact class index (see §2) |

**Safety:** all Task 5B input mtimes (Dec 5 17:32–17:34) predate training start (Dec 5 19:21) and evaluation (Dec 6 04:39). None were read into training except as documented inputs; none overwritten.

---

## 2. Label mapping (classes)

`experiments/reproducibility_2026_12_05/results/ciciot_label_mapping.json` maps original label → compact index. Removed (withheld) labels: **17 (DictionaryBruteForce), 22 (MITM-ArpSpoofing), 32 (VulnerabilityScan)**. Remaining 31 labels compact to 0–30; unknown class index = 31 (total 32 classes, 31 with prototypes).

| Set | Total | Known (compact 0–30) | Unknown (→31) |
|---|---|---|---|
| Train | 5,449,718 | 5,449,718 | 0 |
| Validation | 1,176,851 | 1,167,915 | 8,936 |
| Test | 1,176,851 | 1,167,779 | 9,072 |

Matches Task 5B verified counts exactly.

---

## 3. Task 5D.3 training artifacts (fresh run, seed 42, no historical checkpoint loaded)

| Artifact | Path | Size | mtime | Role |
|---|---|---|---|---|
| Best checkpoint | `.../task5d3_fresh_31class_seed42/model/best_model.pth` | 260,789 B | 2026-12-06 03:00 | Epoch 79, val_loss 0.028767704820127128; full resume state (model/optimizer/scheduler/RNG/epoch/best_val_loss/protoids_args/training_config/training_history) |
| Final checkpoint | `.../model/model.pth` | 88,987 B | 2026-12-06 04:28 | Final epoch-99 checkpoint (final val_loss 0.029553655035799452, known-only val accuracy 0.9908657670021057) |
| Prototypes | `.../model/prototypes.npy` | 12,032 B | 2026-12-06 04:28 | float32 (93, 32) = 31 known classes × 3 prototypes × 32 dims; no prototype for class 31 |
| Training history | `.../results/training_history.json` | 20,634 B | 2026-12-06 04:28 | 100 epochs of train/val loss, known-only val accuracy, macro F1, LR schedule |
| Experiment record | `.../experiment_record.json` | 4,949 B | 2026-12-06 04:28 | Provenance: seed 42, env/dependency versions, dataset counts, scaler path, preservation flags all false/clean |
| Training run log | `.../training_output.txt` | 6,563 B | 2026-12-06 04:28 | Per-epoch console log |

Preservation flags: `historical_checkpoint_loaded=false`, `task5b_artifacts_overwritten=false`, `source_modified_during_training=false`, `test_set_evaluated=false`.

---

## 4. Task 5D.4 open-set evaluation artifacts (frozen threshold, single test pass)

| Artifact | Path | Size | mtime | Role |
|---|---|---|---|---|
| Evaluation results | `.../results/open_set_evaluation.json` | 1,306 B | 2026-12-06 04:39 | Aggregate confusion matrix + FAR/KRR/known_accuracy (full contents audited in task5d4_metrics_audit) |
| Evaluation run log | `.../evaluation_output.txt` | 1,823 B | 2026-12-06 04:39 | Console log of the single val + test pass |

**open_set_evaluation.json contents (stored, independently reproduced in the 5D.4 metrics audit):**

- Threshold: `0.01360210180282595` (90th percentile of known-validation min distances, calibrated on validation only, frozen for test)
- Confusion matrix (positive = UNKNOWN): tn=1,050,414 | fp=117,365 | fn=137 | tp=8,935
- Totals: known 1,167,779 (tn+fp) | unknown 9,072 (fn+tp) | grand total 1,176,851 — matches Task 5B test counts exactly
- FAR = fn/(fn+tp) = 0.0151014109 | KRR = fp/(fp+tn) = 0.1005027492 | known_accuracy = tn/(tn+fp) = 0.8994972508
- Threshold semantics per `predict_unknown`: sample → UNKNOWN iff `min_distance > threshold` (strict); known accepted iff `min_distance < threshold`; equality lands on the known-accepted side
- Not stored: per-sample distances/predictions, per-class metrics, ROC/threshold sweep (AUROC absent)

---

## 5. Code paths inspected (read-only, unmodified)

- `src/protoids/run_task5d3_training.py` — driver; K-means prototype init on training embeddings only; saves model.pth/prototypes.npy/training_history.json/experiment_record.json; no per-sample outputs, no test-set forward pass.
- `src/protoids/run_task5d4_evaluation.py` — `collect_min_distances(): model(batch_X) → predict_class(normalized_embedding)` → min distance over the 31 known classes per sample; threshold = `np.percentile(val_known_dists, 90)`; test counts via `<` / `>=` threshold.
- `src/protoids/protoids_model.py` — `unknown_class_index=31`, `num_known_classes=31`; forward inserts a 1e6 unknown-distance column at position 31 (last column), so `predict_class` min-distance is over known classes only.
- `src/protoids/prototype_layer.py` — cosine distance `1 − z·p` with L2-normalized embedding and prototypes; returns per-prototype distances (batch, 93) and per-class minima (batch, 31).
- `src/protoids/dataset.py` — MemmapDataset; scaler fit on known-only train; withheld labels mapped to 31 for val/test.

---

## 6. Artifacts confirmed ABSENT (gaps for forensic analysis)

| Missing artifact | Impact |
|---|---|
| Per-sample min distances or predictions (validation or test) | Cannot attribute the 117,365 rejected known samples to classes or distance bands without recomputation |
| Per-class KRR / FAR / recall breakdown | Class-level responsibility for high KRR cannot be read from disk |
| Distance distributions / histograms around the threshold | Threshold behavior (how many known val/test samples sit just below/above 0.0136) not stored |
| ROC curve / threshold sweep; AUROC | Not stored; cannot be derived from the single operating point |

---

## 7. Existing related forensic work (untouched, historical)

`experiments/reproducibility_2026_12_05/task5c_phase1_forensics/phase1_forensics_report.md` (and `.log` files) — Phase 1 checkpoint forensics: historical protoids_v1 checkpoint prototype tensor shape (96, 32) incompatible with the documented open-set model (93, 32); encoder compatible; Phase 2 evaluation never performed. Read-only; no changes.

---

## 8. Safety confirmation

- Training process exited (epoch 99, Dec 6 04:28); no training or eval process running.
- No source files modified during or after training; no historical checkpoint loaded; no Task 5B artifacts overwritten.
- This Phase 0 audit wrote exactly one new file: this report (`reports/task5e_phase0_artifact_inventory.md`).
- All conclusions above derived from existing artifacts only; no model forward passes performed as part of Phase 0.

---

## 9. Phase 0 conclusion

All Task 5D artifacts inventoried read-only; counts, mtimes, and preservation flags consistent; no modifications detected anywhere. The evaluation record contains only aggregate confusion-matrix metrics — per-sample distances, per-class breakdowns, and threshold-behavior data are absent and would require recomputation.

**Phase 0 complete. Readiness for Phase 1 (forensic analysis):** Phase 1 can proceed using the frozen `best_model.pth` + Task 5B validation memmap with a validation-set forward pass only (read-only; test set untouched; no source/model/threshold changes; distances not persisted as per-sample artifacts). This is needed to assess threshold behavior (distance distribution around 0.0136 on known-validation data) and to identify distance patterns behind the 117,365 test-set known rejections.
