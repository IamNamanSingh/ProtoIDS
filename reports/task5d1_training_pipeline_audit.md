# Task 5D.1 — Fresh ProtoIDS Training Pipeline Audit

**Project:** ProtoIDS — Prototype-Based Open-Set IoT Intrusion Detection  
**Task:** Task 5D.1 — Fresh training pipeline audit (audit only: no training, no source modification)  
**Status:** COMPLETE — verdict **READY**  
**Date:** 2026-12-05  
**Environment:** `.venv_repro` (Python 3.12.4, PyTorch 2.15.0+cpu, NumPy 1.26.4, Pandas 2.3.3, Scikit-learn 1.9.1, Joblib 1.6.0)  
**Deliverable:** `reports/task5d1_training_pipeline_audit.md`

---

## 1. Files inspected

| File | Role in audit |
|---|---|
| `src/protoids/protoids_model.py` | `ProtoIDS` model (encoder + prototype layer, forward/predict_class/predict_unknown) |
| `src/protoids/encoder.py` | `ProtoIDSEncoder` (41→128→64→32, L2 norm) |
| `src/protoids/prototype_layer.py` | `PrototypeLayer` (learnable prototypes, KMeans init, cosine distance) |
| `src/protoids/training.py` | `compactness_loss`, `classification_loss`, `train_protoids` training loop |
| `src/protoids/train_protoids.py` | CLI: data loading, model construction, prototype init, training, closed/open-set eval, checkpointing |
| `src/protoids/dataset.py` | `create_data_loaders`, `MemmapDataset` (4-pass CSV→memmap, scaler fit/transform, withholding) |
| `src/protoids/test_open_set_metrics.py` | Existing unit test for FAR/KRR arithmetic and archived-JSON reproduction |
| `results/baselines/ciciot_feature_manifest.json` | 41 retained feature columns |
| `results/baselines/ciciot_label_mapping.json` | Original 34-class label mapping (DictionaryBruteForce=17, MITM-ArpSpoofing=22, VulnerabilityScan=32, BenignTraffic=1) |
| `experiments/reproducibility_2026_12_05/results/ciciot_preprocessor.joblib` | Task 5B fitted StandardScaler |
| `experiments/reproducibility_2026_12_05/results/ciciot_label_mapping.json` | Task 5B compressed mapping (31 known → indices 0–30) |
| `experiments/reproducibility_2026_12_05/processed/{train,validation,test}/` | Task 5B memmap features.dat + labels.dat |
| `experiments/models/protoids_v1/model.pth` | Historical checkpoint — confirmed INCOMPATIBLE (Task 5C Phase 1); NOT reused |

Historical checkpoints, result JSONs, manifests, and Task 5B artifacts were inspected read-only only. None were modified.

---

## 2. Verified architecture and configuration

Actual source (not assumed):

| Component | Verified implementation |
|---|---|
| Encoder | `encoder.py:33-37`: `Linear(41,128)` → `BatchNorm1d(128)` → `ReLU` → `Dropout(0.2)` → `Linear(128,64)` → `ReLU` → `Linear(64,32)` → `F.normalize(..., p=2, dim=1)` (L2) ✓ matches documented |
| Prototype layer | `prototype_layer.py:36-38`: `nn.Parameter(torch.Tensor(num_prototypes_total, embedding_dim))`; `forward` computes `1 - cos(z,p)` per prototype, reshapes `(batch, num_classes, num_prototypes_per_class)`, `min` over prototypes ✓ |
| Model build | `protoids_model.py:46-64`: with `unknown_class_index` set, `num_known_classes = num_classes - 1`; prototypes created only for known classes ✓ |
| Classification loss | `training.py:65`: `similarities = -16.0 * distances_per_class`; `CrossEntropyLoss(weight=weighting)` ✓ scaled by 16 |
| Compactness loss | `training.py:42`: mean min-distance to true class's nearest prototype ✓ |
| Total loss | `train_protoids.py:140`: `class_loss + lambda_compact * compact_loss` ✓ |
| Optimizer | `training.py:98`: `optim.Adam(model.parameters(), lr=learning_rate)` ✓ |
| Scheduler | `training.py:101-103`: `ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)` ✓ |
| Prototype init | `train_protoids.py:497-515`: KMeans on **training embeddings only** (all train batches concatenated), `n_clusters=3`, `random_state=42`, `n_init=10` ✓ |
| Threshold calibration | `train_protoids.py:167-168`: `threshold = np.percentile(known_distances, 90)` from known validation samples only ✓ |
| Frozen threshold test | `train_protoids.py:759`: test eval called with `threshold=open_set_metrics['threshold']` (validation threshold) ✓ |
| FAR/KRR | `train_protoids.py:274,277`: `far = fn/(fn+tp)`, `krr = fp/(fp+tn)` — corrected standard definitions ✓ (validated by `test_open_set_metrics.py`) |

Config values confirmed against both source defaults and Task 5B artifacts:
- input_dim = **41** (manifest `retained_columns` count)
- known classes = **31** (34 original − withheld {17, 22, 32})
- unknown_class_index = **31**
- model output classes = **31 known** (no prototype for unknown)
- prototypes per known class = **3** → prototype tensor **(93, 32)**
- embedding_dim = **32**
- lambda_compact = **0.1**, lr = **0.001**, batch_size = **256**, epochs = **100**, seed = **42**

---

## 3. Dataset compatibility (verified against actual Task 5B artifacts, not assumed)

Compressed label mapping (`.../results/ciciot_label_mapping.json`): 31 entries; original keys `{0..33}\{17,22,32}`; values `0..30` sorted; withheld `{17, 22, 32}` absent. ✓

Scaler (`.../results/ciciot_preprocessor.joblib`): `StandardScaler`, `n_samples_seen_ = 5,449,718` (known-only train), `mean_.shape = (41,)`, `scale_.shape = (41,)`. ✓ No val/test leakage into scaler.

Memmaps (actual shapes/dtypes/counts):

| Split | features shape | labels shape | unknown (31) | known |
|---|---|---|---|---|
| train | (5,449,718, 41) float32 | (5,449,718,) int64 | 0 | 5,449,718 |
| validation | (1,176,851, 41) float32 | (1,176,851,) int64 | 8,936 | 1,167,915 |
| test | (1,176,851, 41) float32 | (1,176,851,) int64 | 9,072 | 1,167,779 |

All features clipped to `[-5, 5]`; NaN/Inf cells = 0 (verified in Task 5B). Labels int64 within 0–30 for knowns. ✓ Fully compatible with a fresh 31-known-class open-set model.

---

## 4. Data leakage assessment

| Leakage point | Checking code | Status |
|---|---|---|
| Scaler fit on known-only train (withholding before fit) | `dataset.py:108-127` Pass 1 mask excludes `withheld_classes` before `partial_fit` | ✓ No leakage |
| Scaler transform-only on val/test | `dataset.py:212, 282, 358` val/test Passes 3–4 call `scaler.transform` only | ✓ No leakage |
| Unknowns excluded from prototype init | `train_protoids.py:505-515` trains on train_loader (train memmap has 0 unknowns) | ✓ No leakage |
| Unknowns excluded from training loss | training loop: train memmap contains only known labels 0–30; batch_y never 31 | ✓ (train side) |
| Unknown val samples excluded from val loss | `training.py:177`: `known_mask = batch_y != model.unknown_class_index` gates val loss | ✓ |
| Threshold from known val only | `train_protoids.py:152-164`: `known_loader` = val subset where `label != unknown_class_index`; percentile over known distances | ✓ |
| Test evaluated with frozen val threshold | `train_protoids.py:759`: `threshold=open_set_metrics['threshold']` | ✓ |

No data leakage detected across scaler, prototype initialization, training loss, threshold calibration, or test evaluation.

---

## 5. Loss and optimizer verification

- Classification loss: `training.py:63-69` — similarities = `-16.0 * distances`, CrossEntropy. Scale 16 documented in code comment as "critical fix" to avoid near-uniform softmax. ✓
- Compactness loss: `training.py:19-44` — mean min-distance to true-class nearest prototype. Weighted by `lambda_compact=0.1` in `train_protoids.py:140`. ✓
- Optimizer: Adam lr=0.001 (`training.py:98`). ✓
- Scheduler: ReduceLROnPlateau min/factor 0.5/patience 10 (`training.py:101-103`). ✓
- Class weights: optional (`--class_weights`); not used by default. `train_protoids.py:459-469` computes weights via `MemmapDataset.get_class_weights()` respecting withholding. ✓ (unused unless flag passed)

One latent observation (not a defect under current usage): `compactness_loss` (`training.py:37-39`) and `classification_loss` index `min_distances_per_class[arange, labels]`. `min_distances_per_class` has only `num_known_classes=31` columns. If either loss were ever called with a batch containing label `31` (unknown), it would raise an IndexError. Currently guarded: training data has no unknowns (`dataset.py` train pass excludes them) and validation applies `known_mask` before loss (`training.py:177-182`). Documented as an observation; no change required for the current pipeline.

---

## 6. Prototype initialization verification

- `train_protoids.py:497-515`: collects **all training embeddings** via encoder on train_loader, concatenates into `all_embeddings` (5,449,718 × 32 float32 ≈ 696 MB RAM), calls `model.prototype_layer.initialize_prototypes(all_embeddings, all_labels)`.
- `prototype_layer.py:48-83`: per-class KMeans (`n_clusters=3`, `random_state=42`, `n_init=10`) on class embeddings; skips classes with no samples; writes cluster centers into `self.prototypes.data[start:end]`.
- Only training embeddings/labels are used — no validation or test samples touch prototype init. ✓
- Resulting prototype tensor: `(31 classes × 3 prototypes, 32 dims) = (93, 32)`, 2,976 values. This is the shape a fresh model built with `unknown_class_index=31` expects (confirmed incompatible with the historical checkpoint's 96-prototype tensor in Task 5C Phase 1).

---

## 7. Threshold and metric verification

- Threshold: `train_protoids.py:167-168` — `np.percentile(known_distances, 90)` computed from **known validation** minimum distances only (`known_loader` built from val samples where `label != unknown_class_index`, `train_protoids.py:650-664`). ✓
- Frozen for test: `train_protoids.py:754-760` passes `threshold=open_set_metrics['threshold']` from validation into test eval; `evaluate_open_set` uses the provided `threshold` without recomputing (`train_protoids.py:169-170`). ✓
- FAR/KRR definitions (corrected): `train_protoids.py:274`: `far = unknown_accepted_as_known / total actual unknown = fn/(fn+tp)`; `train_protoids.py:277`: `krr = known_rejected_as_unknown / total actual known = fp/(fp+tn)`. ✓ Matches the unit test and reproduces all 5 archived open-set JSONs exactly.

Existing unit test `src/protoids/test_open_set_metrics.py`: **PASS** (exit 0). Verifies corrected FAR/KRR against hand-computed values and reproduces all 5 archived `open_set_results.json` far/krr/counts exactly (read-only).

Unknown precision/recall/F1 (`train_protoids.py:269-271`) and AUROC/AUPR (`train_protoids.py:300-308`) are present and unaffected. Known accuracy is computed only on samples predicted as known (`train_protoids.py:214-233`).

Minor observation: training-loop closed-set val accuracy (`training.py:213`) is computed over **all** val samples including unknowns (label 31), but `predict_class` never returns 31 (unknown-distance column set to 1e6, never the argmin), so every unknown val sample counts as incorrect and deflates reported val accuracy. This does **not** affect the ReduceLROnPlateau schedule (which uses val_loss, not accuracy) nor open-set metrics. Observation only; no change required.

---

## 8. Tests run and results

| Test | Scope | Result |
|---|---|---|
| `src/protoids/test_open_set_metrics.py` | FAR/KRR arithmetic + archived-JSON reproduction (read-only) | **PASS** (exit 0) |

No other project-level tests exist. `src/protoids/` has no test for model output dimensions, prototype tensor shape, label handling, unknown rejection, threshold calibration, or leakage. Recommend adding (Section 9).

I did **not** run training or any KMeans operation, per the restriction ("Do not start a large KMeans operation or training run during this audit").

---

## 9. CPU/RAM/disk recommendations (16 GB RAM, CPU-only)

Disk (already present from Task 5B, ~1.34 GB total): no additional disk needed for processed memmaps.

| Item | Estimate | Recommendation |
|---|---|---|
| Batch size | 256 (default) | Keep 256. Each batch ≈ 256×41×4 B = 42 KB features + embeddings; trivially small. |
| Memmap access | `mode='r'`, `num_workers=0` | Memory-efficient; batches streamed from disk, not fully loaded. Keep `num_workers=0` (Windows compatibility). |
| Prototype init RAM | `all_embeddings` ≈ 5,449,718 × 32 × 4 B ≈ **696 MB**, plus KMeans per-class (~175K×32 per class, n_init=10) | Peak ~1–2 GB during KMeans. Safe on 16 GB. Do not increase beyond available RAM. |
| Training RAM | model (~19K params, tiny) + batch activations + optimizer states | Negligible (<1 GB). |
| Estimated runtime | ~21,288 train batches/epoch × 100 epochs on CPU | Likely multiple hours on CPU (data load alone took 226 s for 4 CSV passes). User should expect a long run; consider reducing epochs for a smoke test. |
| Resume after interruption | `train_protoids.py:263-281` saves `best_model.pth` (containing `epoch`, `optimizer_state_dict`, `val_loss`, `protoids_args`) when val_loss improves, but `train_protoids()` has no loading/resume code path and no torch RNG state is saved | Not resumable mid-training from checkpoint in practice. Plan to run to completion or add resume logic before accepting interruption risk. |

Practical recommendation: batch_size=256, num_workers=0, pin_memory=False (already defaults), run on CPU; expect multi-hour runtime for 100 epochs; no resume support currently implemented.

---

## 10. Exact source changes required, if any

**None required for a correct fresh training run.** The implementation correctly supports all 10 protocol requirements (31 known prototype classes, 3 prototypes/class, 41-d input, 32-d embeddings, label-31 unknown with no learned prototype, known-only training, unknown excluded from threshold calibration, 90th-percentile rule, frozen test threshold, correct FAR/KRR).

Optional improvements (defect-observation level, not blockers):
1. `training.py:37-39` `compactness_loss` and `training.py:63-69` `classification_loss` would IndexError if passed a batch containing label 31. Currently guarded at call sites. Consider guarding inside the loss functions for robustness.
2. `training.py:213` closed-set val accuracy includes unknown val samples that can never be predicted as 31, deflating the metric. Consider restricting val accuracy to known samples for a cleaner signal.
3. `train_protoids.py:263-281` checkpoint saves `epoch`, `optimizer_state_dict`, `val_loss`, `protoids_args` but `train_protoids()` has no loading/resume code path and no torch RNG state is saved; training is not resumable after interruption. Add resume logic if desired.

None of these block fresh training. **No source changes are required before training.** Any of the above should be proposed and approved before implementation (per restriction: "If a source-code defect is discovered, describe the exact file, function, defect, and proposed correction. Do not silently modify code.") — no silent modifications were made in this audit.

---

## 11. Final verdict: READY

The fresh ProtoIDS training pipeline is **READY** to train a new model from scratch on the Task 5B reconstructed dataset under `.venv_repro`.

Evidence:
- Task 5B artifacts verified (scaler n_samples_seen_=5,449,718; 31-class compressed mapping; memmap counts 5,449,718/1,167,915/8,936 val / 1,167,779/9,072 test; no NaN/Inf; clipped [-5,5]).
- Architecture confirmed: 41→128(BN,ReLU,Drop0.2)→64(ReLU)→32(L2); PrototypeLayer (93,32)=31 known classes×3 prototypes×32 dims; no prototype for unknown class 31.
- Loss/optimizer/scheduler match documented settings (CrossEntropy on -16×distances, compactness λ=0.1, Adam lr=0.001, ReduceLROnPlateau).
- No data leakage in scaler, prototype init, training loss, threshold calibration, or test eval.
- Threshold = 90th percentile of known-val distances, frozen for test; FAR/KRR use corrected standard definitions (validated by unit test).
- Existing unit test passes; historical checkpoint (incompatible 96-prototype tensor) is not reused.

**Stop after the audit.** Per the restriction: do not run training or test evaluation yet; do not perform hyperparameter optimization; do not modify source code silently. Await approval before modifying source (if pursuing the optional improvements in Section 10) or starting training.

Preservation restrictions honored: no historical checkpoint loaded into the new model path; no historical result JSONs/checkpoints modified; no Task 5B artifacts overwritten; withheld-class list and feature manifest unchanged; no training run performed.
