# Task 5A — ProtoIDS Reproducibility Readiness Audit (Final Report)

**Project:** ProtoIDS — Prototype-Based Open-Set IoT Intrusion Detection  
**Scope:** Read-only static inspection only. No training, no evaluation, no model loading, no processed-memmap generation, no source edits, no artifact overwrites, no downloads, no corrections to archived JSONs.  
**Environment inspected:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project` (not a git repository). Python 3.14.7 (msys/Win32 build); `python3 -m pip` → `No module named pip`; **torch, numpy, pandas, scikit-learn, joblib all absent** (`requirements.txt` lists exactly these five).  
**Date:** 2026-12-05.

---

## 1. Overall verdict

**Task 5B/5C execution is BLOCKED in this environment.** The pipeline cannot run, checkpoints cannot be tensor-loaded, and processed memmaps cannot be generated or evaluated because all five runtime dependencies are missing and `pip` is unavailable as a Python module.

Nothing in the archived result JSONs is incorrect arithmetically, but the archived protoids_v1 open-set unknown population (~124k unknowns/split, ~10.6%) **cannot** be produced by the documented protocol on the current CICIoT23 CSVs (~9k unknowns/split, ~0.76%). Archived and current-protocol results are **not comparable**, and the origin of the archived counts is indeterminable from read-only artifacts (see Task 4 forensic verdict).

The environment, dependency state, and checkpoint format were verified read-only; every archived count below was recomputed from the on-disk JSONs and cross-checked against `experiments/experiment_log.json`.

---

## 2. Environment readiness (blocker)

| Item | Status | Detail |
|---|---|---|
| Python | present | 3.14.7 (msys64/Win32 build; note: this build cannot resolve `/c/...` paths via `os.path` — bash-level reads of the same paths succeed) |
| pip | absent | `python3 -m pip` → `No module named pip` |
| torch | absent | checkpoints unloadable here |
| numpy | absent | memmaps unprocessable here |
| pandas | absent | CSV processing pipeline unrunnable here |
| scikit-learn | absent | scaler/metrics unavailable here |
| joblib | absent | preprocessor/scaler artifacts unloadable here |
| git | no repository | no history, no branches, no prior code state recoverable |

**Consequence:** Torch-dependent checkpoint inspection (`model.pth`, `prototypes.npy`, `threshold.npy`), pandas-driven preprocessing (`dataset.py`), and sklearn-based evaluation (`training.py`, `train_protoids.py`) are all impossible in this session. Dependency restoration is itself blocked by the missing pip module and must be resolved by the user outside this session before Task 5B/5C can proceed.

---

## 3. Checkpoint inventory and format (read-only, bash-level only)

Stored under `experiments/models/<experiment>/`: `model.pth`, `prototypes.npy`, `threshold.npy`, `label_mapping.json`. Bash-level magic-byte checks confirm valid containers (tensor shapes could not be verified because torch is absent):

| Experiment | model.pth | prototypes.npy | threshold.npy | label_mapping.json | Derived prototype shape* |
|---|---|---|---|---|---|
| protoids_v1 | 92,251 B, `PK\x03\x04` zip | 12,416 B, `\x93NUMPY` | 136 B, `\x93NUMPY` | 3,247 B | 3,072 float32 = 32×3×32 (matches log `num_classes 32`, K=3, emb 32) |
| protoids_open_set_ciciot | 83,035 B, zip | 13,184 B | 136 B | 3,247 B | 3,264 float32 = 34×3×32 (log: num_classes 34, K=3) |
| protoids_open_set_ciciot_k1 | 75,739 B, zip | 4,480 B | 136 B | 3,247 B | 1,088 float32 = 34×1×32 (log: K=1) |
| protoids_open_set_ciciot_k5 | 93,147 B, zip | 21,888 B | 136 B | 3,247 B | 5,440 float32 = 34×5×32 (log: K=5) |
| protoids_open_set_clean | 82,715 B, zip | 13,184 B | 136 B | 3,247 B | 34×3×32 |

\*Payload size = file − 128-byte NPY header, ÷ 4 (float32). Format-consistent only; tensors not loaded.

**Architecture-compatibility notes:**
- All checkpoints implement input_dim = 41, embedding_dim = 32 (encoder: 41→128→64→32, L2-normalized; prototype layer: cosine distance `1−z·p`, min per class).
- `protoids_v1` is the outlier: `num_classes = 32` in `experiment_log.json` (`protoids_v1_1789661486`, 100 epochs, seed 42), while every other run uses `num_classes = 34`. With the documented protocol, 31 known classes + unknown index 31 → 32, consistent with the v1 config and its compressed label mapping (skips original indices 17, 22, 32).
- Caveat: current `src/protoids/protoids_model.py` builds `PrototypeLayer(num_classes − 1)` = 31 classes for v1 → 2,976 floats, but the saved `prototypes.npy` payload holds 3,072 floats = 32 classes × 3 prototypes. The archived checkpoint may predate the current code path; loadability and key/shape match are **unverifiable without torch**.
- `threshold.npy` is a single float64 scalar in every case (8-byte payload).

---

## 4. Exact archived open-set counts (recomputed from on-disk JSONs)

### 4.1 protoids_v1 (the experiment in question)

| Metric | Validation | Test |
|---|---|---|
| known_samples_correctly_accepted (tn) | 1,051,123 | 1,050,552 |
| known_samples_rejected_as_unknown (fp) | 1,593 | 1,619 |
| **known total** | **1,052,716** | **1,052,171** |
| unknown_samples_correctly_rejected (tp) | 7,343 | 7,453 |
| unknown_samples_incorrectly_accepted (fn) | 116,792 | 117,227 |
| **unknown total** | **124,135** | **124,680** |
| **partition sum** | **1,176,851** | **1,176,851** |
| known_accuracy | 0.8182039590038463 | 0.8171646905626756 |
| far (archived) | 0.9408466588794457 | 0.9402229708052615 |
| krr (archived) | 0.0015132286390631472 | 0.0015387232683660736 |
| auc_roc | 0.9435306143548029 | 0.9422454011941567 |
| threshold | 0.07090398669242859 | 0.07090398669242859 |

**Partition sums equal the full split size (1,176,851 = val/test row count on disk, §5) in both splits.**

**FAR/KRR reproduction (standard definitions, Task 1):**
- val: far = 116,792 / (116,792 + 7,343) = 116,792 / 124,135 = 0.940846… ✓ matches archived 0.9408466588794457
- val: krr = 1,593 / (1,593 + 1,051,123) = 1,593 / 1,052,716 = 0.0015132… ✓ matches archived 0.0015132286390631472
- test equivalents likewise reproduce (0.94022…, 0.0015387…).

The archived JSONs are therefore **internally consistent and self-reproducing**; they are trustworthy as arithmetic on whatever unknown population protoids_v1 actually used.

### 4.2 Conflict resolution — protoids_v1 test unknown count

Archived test unknowns = 7,453 + 117,227 = **124,680**. This exact figure also appears verbatim in `experiment_log.json` entry `protoids_v1_1789661486` (same ka/kr/ucr/uia). The earlier figure of 114,680 was a **transcription/typo error**; 124,680 is correct.

### 4.3 All other archived K-variant and clean runs (on-disk JSONs)

| Experiment (dir) | num_classes | K | Threshold | Val unknown (ucr+uia) | Test unknown (ucr+uia) |
|---|---|---|---|---|---|
| protoids_open_set_ciciot (on-disk = epoch-5 run) | 34 | 3 | 0.053721919655799866 | 124,313 (7,521+116,792) | 124,700 (7,580+117,120) |
| prototype_open_set_ciciot_k1 | 34 | 1 | 0.047483667731285095 | 125,078 (8,286+116,792) | 124,931 (8,361+116,570) |
| protoids_open_set_ciciot_k5 (on-disk = 2nd run) | 34 | 5 | 0.049858108162879944 | 124,933 (8,141+116,792) | 125,443 (8,256+117,187) |
| protoids_open_set_clean | 34 | 3 | 0.3562679588794708 | 117,499 (707+116,792) | 117,696 (716+116,980) |

All partition sums also equal 1,176,851; all far/krr reproduce their archived values (verified in prior session).

### 4.4 Striking fingerprint (worth flagging for 5B/5C)

`unknown_samples_incorrectly_accepted = 116,792` is **identical in every archived validation open-set JSON** (protoids_v1, base, k1, both k5 runs, both clean runs) despite thresholds spanning 0.04748–0.35627 and different models/epochs. Test-side uia varies slightly (116,570–117,227). An unknown pool whose count below *every* threshold is invariant across independently trained runs implies either a shared unknown score distribution (a large sub-population below even the lowest threshold, a gap, then a small tail above the highest threshold) or a shared/copied value across result files. Under the documented protocol on current data (§7), the total unknown pool per split is only ~9k — so 116,792 accepted-unknowns is **impossible** under that protocol on current data, regardless of threshold.

### 4.5 File–log alignment observation

`experiments/results/protoids_open_set_ciciot/open_set_results.json` on disk matches experiment-log entry `protoids_open_set_ciciot_1789503384` (num_epochs 5), not the epoch-20 entry `protoids_open_set_ciciot_1789501011`; the epoch-20 run's open-set JSON (krr 872 known-rejected, threshold 0.0477104) has no matching on-disk results file — the directory appears to have been overwritten by a later run. Minor provenance note; does not affect protoids_v1 (its log entry and on-disk JSONs agree exactly).

---

## 5. Dataset integrity (current CICIoT23 CSVs)

Files at `CICIOT23/{train,validation,test}/{train,validation,test}.csv`:

| Split | File size | Lines (incl. header) | Data rows | Matches archived split total |
|---|---|---|---|---|
| train | 1,623,446,296 B | 5,491,972 | 5,491,971 | n/a (train not in archived open-set JSONs) |
| validation | 347,921,865 B | 1,176,852 | 1,176,851 | ✓ = archived partition sum |
| test | 347,958,926 B | 1,176,852 | 1,176,851 | ✓ = archived partition sum |

**Headers:** identical 47-column header in all three splits (46 features + `label`), matching `ciciot_feature_manifest.json` original column set. Manifest retains 41 features after removing `label`, `Telnet`, `SMTP`, `IRC`, `Srate`, `LLC` → `input_dim = 41` ✓ (47 − 6 = 41).

**Labels:** exactly 34 distinct class names per split, every name present in `results/baselines/ciciot_label_mapping.json` (original mapping, 34 entries): `DictionaryBruteForce=17`, `MITM-ArpSpoofing=22`, `VulnerabilityScan=32`, `XSS=33`, `BenignTraffic=1`. No unmapped/invalid labels in any split.

**Withheld-class counts (the 3 classes designated unknown under the documented protocol):**

| Split | MITM-ArpSpoofing (22) | VulnerabilityScan (32) | DictionaryBruteForce (17) | **Unknown total** | **Share** | Known total |
|---|---|---|---|---|---|---|
| train | 36,316 | 4,396 | 1,541 | **42,253** | 0.77% | 5,449,718 |
| validation | 7,741 | 905 | 290 | **8,936** | 0.759% | 1,167,915 |
| test | 7,840 | 913 | 319 | **9,072** | 0.771% | 1,167,779 |

Train figures match HANDOVER.md exactly ("Removal of 42,253 training samples… Retention of 5,449,718 training samples"). All splits are clean: 34 classes, no missing names, rows fully accounted.

---

## 6. Expected sample counts under the documented protocol (current data)

Protocol (all sources — `dataset.py`, `train_protoids.py`, `HANDOVER.md`, `experiment_log.json`, Task 4 verdict — agree):

1. Withhold `{MITM-ArpSpoofing (22), VulnerabilityScan (32), DictionaryBruteForce (17)}` **from training only** (before scaler fitting).
2. `StandardScaler.partial_fit` on known-only training chunks; `unknown_class_index = num_known = 31`; `num_classes = 32`.
3. Val/test keep **all** classes; withheld rows → `unknown_class_index`.
4. Threshold = 90th percentile of minimum prototype distance on **known validation samples only**, frozen for test.

Applied to current CSVs (§5):

| Split | Expected known | Expected unknown (withheld) | Unknown share |
|---|---|---|---|
| validation | 1,167,915 | **8,936** | 0.759% |
| test | 1,167,779 | **9,072** | 0.771% |

**Comparison with archived protoids_v1:**

| | Archived protoids_v1 | Documented protocol, current data | Ratio |
|---|---|---|---|
| Val unknowns | 124,135 (10.55%) | 8,936 (0.759%) | ≈ 13.9× |
| Test unknowns | 124,680 (10.59%) | 9,072 (0.771%) | ≈ 13.7% |

**Definitive contradiction:** archived val `unknown_samples_incorrectly_accepted` alone (116,792) exceeds the entire protocol-unknown pool per split (8,936 val / 9,072 test). The archived unknown bucket is therefore **not** the three withheld classes under the documented protocol on current data — no correct implementation of this protocol on these CSVs could produce it. Origin indeterminable (different historical data/state vs. metric-reporting bug; both possible, neither refutable statically — see Task 4 verdict). **Archived and current-protocol open-set results are not comparable.**

---

## 7. Source/protocol confirmation (`src/protoids/`)

Read in full; all consistent with the documented protocol:

- `dataset.py create_data_loaders`: Pass 1 fits `StandardScaler` via `partial_fit` on train chunks **after** withholding (`known_mask_func`); `known_labels_set` collected from known-only train rows; `unknown_class_index = num_known_classes`; `num_classes = num_known_classes + 1` (open_set=True). Passes 3–4 process val/test keeping **all** valid labels, mapping withheld rows to `unknown_class_index` (lines 288–298, 365–374). CSV paths `train/train.csv`, `validation/validation.csv`, `test/test.csv`; `feature_cols` from `results/baselines/ciciot_feature_manifest.json`; label map from `results/baselines/ciciot_label_mapping.json['multiclass']['label_to_int']`.
- `train_protoids.py evaluate_open_set`: threshold = 90th percentile of known-validation distances (`np.percentile(known_distances, 90)`), frozen for test; `predict_unknown` rejects when `min_distance > threshold`; confusion matrix semantics standard — `tn`=known→known, `fp`=known→unknown, `fn`=unknown→known, `tp`=unknown→unknown; `far = fn/(fn+tp)`, `krr = fp/(fp+tn)` (Task 1 verified these formulas reproduce every archived far/krr exactly).
- Closed-set `evaluate_closed_set` counts withheld/unknown samples as errors (relevant to closed-set 0.9781 provenance — Task 2 finding: not reproducible from current code under open-set protocol; treat as legacy).

Code forms a complete, self-consistent open-set pipeline; nothing in it explains the archived 124k unknown population.

---

## 8. Checkpoint vs. regenerated memmaps (Task 5C precondition)

`experiments/processed/` contains **only** `smoke_test*` memmaps (`smoke_test`, `smoke_test2`, `smoke_test_bg`, `smoke_test_dev`, `smoke_test_final`). **No protoids_v1 or K-variant processed memmaps exist.** Therefore:

- The protoids_v1 checkpoint **cannot** be evaluated against regenerated memmaps in this session (blocked by missing dependencies anyway).
- Even after dependency restoration, architecture match must be re-verified statically: v1 config `(input_dim 41, num_classes 32, emb 32, K=3)` vs prototype tensor size hinting 32×3×32 while current code constructs 31×3×32 for v1 — **unverifiable without torch**.

---

## 9. Blockers (ranked)

1. **Runtime dependencies absent; pip unavailable** (BLOCKER): pipeline cannot run, checkpoints unloadable, memmaps unprocessable. Must be resolved outside this session before any of 5B/5C.
2. **No processed memmaps** for any experiment (only smoke tests) — regeneration required before checkpoint evaluation.
3. **No git repository/history** — prior code/training state at protoids-v1 time unrecoverable.
4. **Checkpoint tensor state unverifiable** without torch (v1 num_classes=32 vs all others 34; prototype payload size inconsistent with current code's `num_known_classes` construction).
5. **Archived unknown population irreconcilable** with current data under the documented protocol — archived open-set metrics cannot be validated or reproduced on current data; origin unknown.

---

## 10. Safe execution plan for Task 5B/5C (after environment restoration)

1. Restore `torch, numpy, pandas, scikit-learn, joblib` (pip is unavailable in this environment — user must arrange installation by other means). Do not proceed until `python -c "import torch, numpy, pandas, sklearn, joblib"` succeeds.
2. Regenerate processed memmaps under the documented protocol via `src/protoids/dataset.create_data_loaders(data_dir='CICIOT23', artifact_dir='results/baselines', open_set=True, scaler_save_dir=experiments/results/<run>, withheld_classes=[22,32,17])` — verifies withholding-before-scaling, known-only scaler fit, val/test unknown mapping. **This generates memmaps under a new experiment name; it does not overwrite any existing artifact.**
3. Verify regenerated unknown counts equal 8,936 (val) / 9,072 (test).
4. Compare against archived protoids_v1 (124,135 / 124,680): mismatch confirms archived results stem from a different historical state → record provenance caveat, **do not correct archived JSONs**.
5. Load `experiments/models/protoids_v1/model.pth` and reconstruct `ProtoIDS(input_dim=41, num_classes=32, embedding_dim=32, num_prototypes_per_class=3)`; evaluate against regenerated memmaps **only if** load succeeds and shapes/keys match. Use frozen 90th-percentile known-val threshold for test per protocol; do not recalibrate on unknowns.
6. Record regenerated counts, checkpoint check pass/fail, and all metrics; then stop — **threshold sensitivity analysis is explicitly deferred by the user and must not begin without confirmation.**

---

## 11. What was deliberately NOT done (per Task 5A restrictions)

No training or evaluation; no source-file modifications; no processed-memmap generation; no overwrites of experiment artifacts (`results/`, `experiments/`, `models/` untouched); no downloads; no corrections to archived JSONs; no threshold sensitivity analysis.

---

## 12. Evidence inventory (files consulted, read-only)

`experiments/results/protoids_v1/{open_set_results.json, open_set_test_results.json, open_set_closed_set_results.json, ciciot_label_mapping.json, ciciot_feature_manifest.json, training_history.json}`; `experiments/experiment_log.json`; `experiments/results/baselines/ciciot_label_mapping.json` (original 34-class mapping) and `ciciot_feature_manifest.json`; `src/protoids/{dataset.py, train_protoids.py, training.py, protoids_model.py, encoder.py, prototype_layer.py}`; `experiments/models/{protoids_v1, protoids_open_set_ciciot, _k1, _k5, protoids_open_set_clean}/{model.pth, prototypes.npy, threshold.npy, label_mapping.json}` (magic-byte/format checks only); `experiments/processed/` (smoke tests only); `experiments/data/ciciot_dev.parquet`, `ciciot_dev_metadata.json`; `CICIOT23/{train,validation,test}/*.csv` (headers, row counts, per-class label counts); `reports/task4_unknown_count_forensic_report.md`; `HANDOVER.md`.

---

**Bottom line:** All archived counts verify exactly and the conflict is resolved (protoids_v1 test unknowns = 124,680, not 114,680), but the environment is not runnable, no experiment memmaps exist, checkpoints are format-valid yet tensor-uninspectable here, and the archived ~124k-unknown population is irreconcilable with the documented protocol on current data (~9k unknowns/split). Task 5B/5C can proceed only after dependency restoration, and archived results must be treated as legacy with a provenance caveat — never silently corrected or directly compared against regenerated numbers.