# Task 5B — ProtoIDS Open-Set Dataset Reconstruction (Report)

**Project:** ProtoIDS — Prototype-Based Open-Set IoT Intrusion Detection  
**Task:** Task 5B — Reconstruct open-set processed dataset under a new experiment ID  
**Status:** **COMPLETE — all validations PASS**  
**Deliverable:** `reports/task5b_reconstruction_report.md`  
**Date:** 2026-12-05  
**Conducted:** Runtime execution under project-local `.venv_repro`; read-only on existing artifacts (CSVs, checkpoints, baselines, historical results untouched); nothing trained, no checkpoint loaded/evaluated, no threshold sweep, no source/manifest/withheld-list changes, no existing file overwritten.

---

## 1. Environment used

Executed from project root `C:\Users\LENOVO\Desktop\workspace\Capstone Project` using the verified project-local venv:

| Item | Measured value |
|---|---|
| Python | 3.12.4 (`.venv_repro/Scripts/python`) |
| PyTorch | 2.15.0+cpu |
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| `pip check` | clean (no broken requirements) |
| Free disk (C:) | 39 GiB |

`pip check` reports no broken requirements.

---

## 2. Exact invocation

`create_data_loaders` (`src/protoids/dataset.py:50`) called with:

| Argument | Value |
|---|---|
| `data_dir` | `CICIOT23` |
| `batch_size` | 256 |
| `artifact_dir` | `results/baselines` |
| `development_subset_path` | `None` (full dataset) |
| `withheld_classes` | `[22, 32, 17]` |
| `open_set` | `True` |
| `scaler_save_dir` | `experiments/reproducibility_2026_12_05/results` |

All source, manifest, label-mapping, and preprocessor artifacts are **read-only inputs**; nothing was modified.

Withheld classes (documented protocol, unchanged): `MITM-ArpSpoofing` (22), `VulnerabilityScan` (32), `DictionaryBruteForce` (17).

---

## 3. Protocol followed (per `src/protoids/dataset.py`)

1. **Pass 1 — scaler fit on known-only train:** withholding applied *before* `StandardScaler.partial_fit` on train chunks; `unknown_class_index = num_known_classes = 31`; `num_classes = 32`.
2. Saves `ciciot_preprocessor.joblib` (scaler) and compressed `ciciot_label_mapping.json` (known classes 0–30) to `scaler_save_dir`.
3. **Pass 2 — train memmap:** withheld rows excluded; known labels mapped to compressed indices; features scaled + clipped to `[-5, 5]`.
4. **Pass 3–4 — val/test memmaps:** all rows kept; withheld rows mapped to `unknown_class_index` (31); known rows mapped to compressed indices; scaler used `transform`-only (no refit).

No val/test leakage into the scaler; unknown samples excluded from prototype initialization and training loss (train memmap contains no unknowns).

---

## 4. Generated artifacts (new files only; nothing pre-existing overwritten)

All under `experiments/reproducibility_2026_12_05/`:

| Path | Size | Content |
|---|---|---|
| `results/ciciot_preprocessor.joblib` | 1,551 B | Fitted `StandardScaler` (known-only train) |
| `results/ciciot_label_mapping.json` | 4,300 B | Compressed mapping: 31 known classes → indices 0–30 |
| `processed/train/features.dat` | 893,753,752 B | float32 memmap `(5,449,718, 41)` |
| `processed/train/labels.dat` | 43,597,744 B | int64 memmap `(5,449,718,)` |
| `processed/validation/features.dat` | 193,003,564 B | float32 memmap `(1,176,851, 41)` |
| `processed/validation/labels.dat` | 9,414,808 B | int64 memmap `(1,176,851,)` |
| `processed/test/features.dat` | 193,003,564 B | float32 memmap `(1,176,851, 41)` |
| `processed/test/labels.dat` | 9,414,808 B | int64 memmap `(1,176,851,)` |
| `reconstruction_validation.log` | 4,300 B | Full runtime + validation output |

Total new data on disk: ≈ 1.34 GB (matches the Task 5B.1 disk estimate). CICIOT23 CSVs, checkpoints, baselines, and historical results were not touched.

> Path note: the loader derives the processed directory as `scaler_save_dir.replace('results','processed')`, so with `scaler_save_dir='experiments/reproducibility_2026_12_05/results'` all artifacts land under `experiments/reproducibility_2026_12_05/` as intended. The earlier-empty `experiments/reproducibility_2026_12_05/{train,validation,test}` dirs from the blocked attempt were removed (they are not used by the loader) and are not part of this report's artifact inventory.

---

## 5. Measured results (all from generated memmaps — no estimates)

### 5.1 Split counts

| Split | Total rows | Known (idx 0–30) | Unknown (idx 31) | Unknown share | Features | Label dtype |
|---|---:|---:|---:|---:|---:|---|
| Train | **5,449,718** | **5,449,718** | **0** | 0.000% | (5,449,718, 41) float32 | int64 |
| Validation | **1,176,851** | **1,167,915** | **8,936** | 0.759% | (1,176,851, 41) float32 | int64 |
| Test | **1,176,851** | **1,167,779** | **9,072** | 0.771% | (1,176,851, 41) float32 | int64 |

Train known count equals `5,491,971` CSV rows − `42,253` withheld (MITM 36,316 + VulnerabilityScan 4,396 + DictionaryBruteForce 1,541) = `5,449,718` ✓, matching HANDOVER.md.

Withheld rows mapped to unknown in val/test equal the verified per-class counts (val 7,741+905+290 = 8,936; test 7,840+913+319 = 9,072) ✓.

### 5.2 Label mapping

- Compressed mapping entries: **31** (original indices `{0..33}\{17,22,32}` → new indices `0..30`, sorted).
- Mapping values span `0..30`; withheld classes `{17, 22, 32}` are **absent** from the compressed mapping.
- `unknown_class_index = 31`; `num_classes = 32`.

### 5.3 Scaler statistics

| Stat | Measured value |
|---|---|
| `n_samples_seen_` | **5,449,718** (known-only train; confirms no val/test leakage) |
| `mean_.shape` / `scale_.shape` | `[41]` / `[41]` |
| `mean_` head | `[4.9756, 63924.6392, 9.0691, 66.1052, 9105.229]` |
| `scale_` head | `[255.5176, 390925.8522, 8.972, 13.0789, 100234.5685]` |

### 5.4 Data-quality checks (measured on memmaps)

| Check | Train | Validation | Test |
|---|---:|---:|---:|
| NaN cells | 0 | 0 | 0 |
| Inf cells | 0 | 0 | 0 |
| Feature min ≥ −5 | ✓ | ✓ | ✓ |
| Feature max ≤ 5 | ✓ | ✓ | ✓ |
| Known labels within 0–30 | ✓ (min 0, max 30) | ✓ | ✓ |
| Train distinct known classes | 31 | — | — |

Full per-class label distributions for all three splits are recorded in `experiments/reproducibility_2026_12_05/reconstruction_validation.log`.

---

## 6. Validation summary

All 21 programmatic checks passed:

| # | Check | Result |
|---|---|---|
| 1 | `num_classes == 32` | PASS |
| 2 | `input_dim == 41` | PASS |
| 3 | train total rows == 5,449,718 | PASS |
| 4 | train unknown count == 0 | PASS |
| 5 | train label set == {0..30} (31 distinct) | PASS |
| 6 | validation total rows == 1,176,851 | PASS |
| 7 | validation unknown count == 8,936 | PASS |
| 8 | validation known count == 1,167,915 | PASS |
| 9 | test total rows == 1,176,851 | PASS |
| 10 | test unknown count == 9,072 | PASS |
| 11 | test known count == 1,167,779 | PASS |
| 12 | scaler `n_samples_seen_` == 5,449,718 (no leakage) | PASS |
| 13 | compressed mapping has 31 entries | PASS |
| 14 | mapping values == 0..30 | PASS |
| 15 | withheld `{17,22,32}` absent from mapping | PASS |
| 16–21 | feature dtype/shape, label dtype, clip range, NaN/Inf = 0 (per split) | PASS |

**Measured counts match protocol-expected counts exactly:** train 5,449,718 known / 0 unknown; val 1,176,851 total / 8,936 unknown; test 1,176,851 total / 9,072 unknown.

---

## 7. Constraints honored (Task 5B restrictions)

- ✅ No model training.
- ✅ No historical checkpoint loaded or evaluated.
- ✅ No threshold sweep.
- ✅ No source code modified.
- ✅ No historical results modified.
- ✅ Feature manifest and withheld-class list unchanged.
- ✅ No existing file overwritten (all outputs are new files under a new experiment ID).
- ✅ Stopped immediately — no validation differed from expectations (all matched).

Runtime for `create_data_loaders` (4 passes over CSVs): ~226 s.

---

## 8. Stop — Task 5C

Per the standing instruction, **Task 5B ends here. Task 5C is NOT started and will not proceed without explicit user approval.** No checkpoint evaluation, threshold freezing, or threshold sensitivity analysis has been performed or is planned in this session.
