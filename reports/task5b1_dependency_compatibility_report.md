# Task 5B.1 — Python 3.12 Dependency Compatibility Audit (Read-Only)

**Project:** ProtoIDS — Prototype-Based Open-Set IoT Intrusion Detection  
**Task:** Task 5B.1 — Dependency compatibility audit for a new `.venv_repro` (Python 3.12)  
**Target environment:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project\.venv_repro`  
**Status:** Read-only audit only. **Nothing installed, nothing modified, nothing executed.**  
**Date:** 2026-12-05  
**Deliverable:** `reports/task5b1_dependency_compatibility_report.md`

---

## 1. Dependency declarations inspected

| File | Present? | Content |
|---|---|---|
| `requirements.txt` | Yes | `torch`, `numpy`, `pandas`, `scikit-learn`, `joblib` — all **unpinned** (no version specifiers) |
| `pyproject.toml` | No | Not present in project |
| `setup.py` | No | Not present in project |
| `setup.cfg` | No | Not present in project |
| `environment.yml` / `tox.ini` | No | Not present |

`requirements.txt` is the sole dependency declaration. It contains no version pins and no index URLs.

---

## 2. Required packages (declared + actual imports)

### Declared in `requirements.txt`
PyTorch, NumPy, pandas, scikit-learn, joblib.

### Additional third-party imports found in `src/` (not in `requirements.txt`)
| Module | File | Dependency | Notes |
|---|---|---|---|
| `xgboost` | `src/baselines/run_baselines.py:28` | `from xgboost import XGBClassifier` | Conditional import inside a function; only used by the baseline ablation path. **Not required** for the ProtoIDS reconstruction/training path (Task 5B/5C uses `src/protoids/` only). |
| Everything else | `src/protoids/`, `src/baselines/`, `src/preprocessing/` | `torch`, `numpy`, `pandas`, `sklearn`, `joblib` + stdlib (`os`, `sys`, `json`, `time`, `argparse`, `typing`, `warnings`, `traceback`) | All declared. |
| Internal modules | `protoids.*`, `baselines.*`, `preprocessing.*` | Project-local; no external deps beyond the above. | |

So the **effective** external dependency set for ProtoIDS open-set work is exactly the five in `requirements.txt`; `xgboost` is optional and only for the baselines script.

---

## 3. Python 3.12 support per package

| Package | Python 3.12 support | Source / basis |
|---|---|---|
| **PyTorch** | Supported — Python 3.9–3.12 (Windows + Linux) | PyTorch "Start Locally" docs list Python 3.9–3.12; CUDA optional (CPU path available) |
| **NumPy** | Supported — NumPy 1.26.0+ supports Python 3.12; NumPy 2.x also supports 3.12 | NEP 29 / numpy release policy; pyreadiness.org/3.12 |
| **pandas** | Supported — pandas 2.1+ supports Python 3.12; recommend 2.2.x line | pandas install docs point to version policy; pyreadiness.org/3.12 |
| **scikit-learn** | Supported — from scikit-learn 1.1 (1.1–1.3: Python 3.8–3.12; 1.4/1.5: 3.9–3.12) | scikit-learn install docs version table |
| **joblib** | Supported — broad Python 3.x coverage including 3.12 | joblib PyPI / pyreadiness.org/3.12 |

**Verdict:** All five declared packages have wheels supporting Python 3.12. The currently installed interpreter (Python 3.14.7) is the actual blocker: `pip install --dry-run torch` returned `from versions: none`, i.e. no torch distribution exists for cp314. Python 3.12 is a sound target.

---

## 4. Deprecated APIs and likely compatibility problems

### Verified no-break items (code is 3.12-compatible as written)
- **`sklearn.cluster.KMeans(n_init=10)`** in `src/protoids/prototype_layer.py:71` — explicitly set, so it is immune to the scikit-learn 1.4 default change (`n_init='auto'`).
- **`zero_division=0`** in `f1_score`/`precision_score`/`recall_score` calls (`training.py`, `train_protoids.py`) — supported in current scikit-learn.
- **`np.float32`, `np.int64`** in `dataset.py` — concrete scalar types, not the removed `np.float`/`np.int` aliases deprecated since NumPy 1.20 and removed in 1.24.
- **`pandas.read_csv(..., chunksize=..., usecols=...)`** in `dataset.py` — stable API.
- **Python 3.12 removals** (`distutils` as standalone, `collections.MutableMapping` alias, `np.bool`, `np.int`) — none are used by the source.

### Likely compatibility problems (operational notes, no source change proposed here)
1. **`torch.load(..., map_location=device)` without `weights_only`** (`train_protoids.py:566`, also `training.py` checkpoint save/load patterns). PyTorch ≥ 2.6 defaults `weights_only=True`; loading a checkpoint dict containing non-tensor Python objects (`protoids_args`, `training_history`, `experiment_id`) will fail unless `weights_only=False` is passed. This affects **Task 5C checkpoint loading**, not the reconstruction itself. Flag only; source modification is out of scope for this audit.
2. **NumPy 2.x vs. older PyTorch:** PyTorch < 2.2 does not support NumPy 2.x. Mitigation: either pin `numpy<2` (safest with any PyTorch 2.x) or require `torch>=2.2`. Recommended pin below uses `numpy>=1.26.0,<2.0`.
3. **`xgboost` import in `run_baselines.py`** would fail if `xgboost` is not installed, but only when that baselines path is exercised — not on the ProtoIDS path.

**Conclusion on item 8:** No source-code changes are required for Python 3.12 itself. The code is 3.12-compatible as written. The only foreseeable friction is the `torch.load` `weights_only` default under torch ≥ 2.6 at checkpoint-load time (Task 5C), which is an operational consideration, a code-change item deferred per the read-only restriction.

---

## 5. Ordered installation plan for `.venv_repro` (project-local)

Install order matters: PyTorch first (it is the largest package and may pull its own wheel index), then the rest. All commands are **PowerShell**, to be run from the project root. **Do not execute now.**

1. Create the venv (project-local; does not touch the global Python 3.14 interpreter):
   ```powershell
   python -m venv .venv_repro
   ```

2. Activate it:
   ```powershell
   .venv_repro\Scripts\Activate.ps1
   ```

3. Upgrade pip inside the venv (optional but keeps the venv self-contained):
   ```powershell
   python -m pip install --upgrade pip
   ```

4. Install CPU-only PyTorch first (Windows + Python 3.12; CUDA not required):
   ```powershell
   python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
   ```

5. Install the remainder of the scientific stack, mutually compatible and all supporting Python 3.12:
   ```powershell
   python -m pip install "numpy>=1.26.0,<2.0" "pandas>=2.2.0,<3.0" "scikit-learn>=1.4.0" "joblib>=1.3.0"
   ```

6. Verify all imports (and that no existing environment was touched):
   ```powershell
   python -c "import torch, numpy, pandas, sklearn, joblib; print('torch', torch.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('sklearn', sklearn.__version__); print('joblib', joblib.__version__)"
   ```

**Rationale for pins:** `numpy<2.0` guarantees compatibility with every PyTorch 2.x release (torch < 2.2 rejects NumPy 2.x); `pandas<3.0` stays on the 2.x line consistent with the existing `ciciot_dev.parquet`; `scikit-learn>=1.4.0` covers Python 3.12 (3.9–3.12) while remaining compatible with NumPy 1.x; `joblib>=1.3.0` is current and 3.12-compatible. `torchvision`, `torchaudio`, and `xgboost` are **not** required by `src/protoids/` and are intentionally omitted (torchvision/torchaudio are not imported anywhere; xgboost only in the baselines path).

---

## 6. Is CPU-only PyTorch sufficient?

**Yes.** The ProtoIDS pipeline is CPU-sufficient:

- Device selection defaults to CPU: `torch.device(args.device if torch.cuda.is_available() else 'cpu')` with `--device cpu` default (`train_protoids.py:351,375`).
- `StandardScaler.partial_fit`/`transform` (sklearn) and `KMeans` prototype initialization run on CPU.
- Data loading via `torch.utils.data.DataLoader` produces CPU tensors; the encoder and prototype layer are pure `torch.nn` CPU modules.
- The documented HANDOVER.md memory failure was a **RAM** limitation (full float64 array ~1.78 GB), not a GPU limitation; CPU runs were the intended path (dev subset and full-data both documented on CPU).

GPU/CUDA would only speed up training; it is optional ("recommended, but not required" per PyTorch docs). **CPU-only PyTorch from the `download.pytorch.org/whl/cpu` index is sufficient for the current pipeline**, including the Task 5B memmap generation and Task 5D evaluation.

---

## 7. Memory and disk estimates (5.5-million-row dataset)

Based on verified row counts (train 5,491,971 rows → 5,449,718 known after withholding 42,253; val/test 1,176,851 each) and 41 float32 features:

### Disk (processed memmaps under `.venv_repro` experiment dir)
Memmaps are disk-backed (no RAM allocation at creation):

| Split | Known rows | Features (float32) | Labels (int64) | Total |
|---|---:|---:|---:|---:|
| Train | 5,449,718 | ≈ 893 MB | ≈ 44 MB | ≈ 937 MB |
| Validation | 1,176,851 | ≈ 193 MB | ≈ 9 MB | ≈ 202 MB |
| Test | 1,176,851 | ≈ 193 MB | ≈ 9 MB | ≈ 202 MB |
| **Total** | | | | **≈ 1.34 GB** |

Plus the existing CSVs already on disk (~2.3 GB) and the dev Parquet (~14 MB). Working disk for this task: roughly **4–5 GB** total including the environment and packages.

### RAM (peak, during processing)
- Chunked CSV processing (`chunk_size=100,000` in `dataset.py`): per-chunk float64 array ≈ 100,000 × 41 × 8 ≈ **33 MB**; scaling transform similar. Peak during Passes 2–4 well under 2 GB.
- Prototype initialization (`train_protoids.py:505–515`) materializes all training embeddings at once: 5,449,718 × 32 × 4 (float32) ≈ **696 MB** plus labels — a one-time peak.
- Training batches of 256: negligible.

**Recommendation:** ≥ **8 GB RAM** (16 GB comfortable) and **~5 GB free disk**. The historical full-array failure (1.78 GB float64) is avoided by the chunked design, so the current code should run within 8 GB; 16 GB gives margin for KMeans + OS overhead.

---

## 8. Source-code changes required for Python 3.12

**None required for Python 3.12 itself.** Audit of `src/protoids/{dataset,train_protoids,training,protoids_model,encoder,prototype_layer}.py` plus `src/baselines/*` and `src/preprocessing/*` found no use of APIs removed in Python 3.12 or NumPy 2.x (no `distutils`, `collections.MutableMapping`, `np.bool`/`np.int`, etc.).

The only foreseeable friction is operational, not syntactic: under PyTorch ≥ 2.6, `torch.load()` defaults `weights_only=True`, which will reject the legacy checkpoint dict at **Task 5C** load time unless `weights_only=False` is passed. Per the Task 5B.1 restrictions (no source modification), this is flagged here as a note rather than fixed.

---

## Conclusion

All five declared dependencies (and the optional `xgboost` only for baselines) support Python 3.12. The blocker is solely that the installed interpreter is Python 3.14.7, for which no torch distribution exists. Creating the project-local `.venv_repro` on Python 3.12 and installing in the order above (CPU-only PyTorch from `https://download.pytorch.org/whl/cpu`, then numpy/pandas/scikit-learn/joblib with the suggested pins) will unblock Task 5B reconstruction and Task 5C evaluation. No source change is required; CPU-only PyTorch is sufficient.

### Exact PowerShell installation commands (do not execute)

```powershell
# Run from: C:\Users\LENOVO\Desktop\workspace\Capstone Project
# 1. Create project-local venv (leaves global Python 3.14 untouched)
python -m venv .venv_repro

# 2. Activate (PowerShell)
.venv_repro\Scripts\Activate.ps1

# 3. Upgrade pip inside the venv (optional, self-contained)
python -m pip install --upgrade pip

# 4. CPU-only PyTorch first — Windows + Python 3.12, no CUDA required
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch

# 5. Remaining scientific stack — all support Python 3.12; mutually compatible pins
python -m pip install "numpy>=1.26.0,<2.0" "pandas>=2.2.0,<3.0" "scikit-learn>=1.4.0" "joblib>=1.3.0"

# 6. Verify all imports resolve
python -c "import torch, numpy, pandas, sklearn, joblib; print('torch', torch.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('sklearn', sklearn.__version__); print('joblib', joblib.__version__)"
```

---

## Sources

- PyTorch "Start Locally" (supported Python versions 3.9–3.12; CPU path, CUDA optional): https://docs.pytorch.org/get-started/locally/ and https://pytorch.org/get-started/locally/
- PyTorch CPU wheel index: https://download.pytorch.org/whl/cpu/
- scikit-learn installation version table (Python 3.12 from 1.1–1.3, also 1.4/1.5): https://scikit-learn.org/stable/install.html
- pandas installation / version policy: https://pandas.pydata.org/docs/getting_started/install.html
- NumPy NEP 29 version support policy: https://numpy.org/neps/nep-0029-deprecation_policy.html
- Python 3.12 package readiness overview: https://pyreadiness.org/3.12/
