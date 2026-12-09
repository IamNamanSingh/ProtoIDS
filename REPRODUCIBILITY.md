# Reproducibility — ProtoIDS

**Environment, dependencies, and safe execution instructions.** Authoritative setup reference for continuing development on `protoids-x24-handoff` (Task 6G-X24 handoff publication branch).

---

## 1. Canonical environment

| Item | Value |
|---|---|
| Python | 3.12.x (validated: Python 3.12.4 under `.venv_repro`) |
| torch | 2.15.0+cpu |
| numpy | 1.26.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| `pip check` | clean |

This environment was validated under `.venv_repro` for Tasks 5B, 6F, and all synthetic test suites. Do not use the system `python3` (msys64) — it lacks pandas and other dependencies; use `.venv_repro/Scripts/python.exe` on Windows (Git Bash) or `.venv_repro/bin/python` on Linux/macOS.

## 2. Install instructions

```bash
# in the repository root
python -m venv .venv_repro
. .venv_repro/Scripts/activate      # Windows / Git Bash
# source .venv_repro/bin/activate   # Linux / macOS
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check                            # should report "No broken requirements"
```

`requirements.txt` pins `torch==2.15.0+cpu`, `numpy==1.26.4`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `joblib==1.6.0` (CPU-only torch to keep the environment small; ~0.6 GB headroom above a 30 GB disk floor on this machine — large downloads are not feasible without cleanup).

## 3. Safe test commands (CPU-safe, no real datasets)

Run these first after environment setup. None touch raw datasets, training checkpoints, or network:

```bash
# ProtoIDS open-set metric correctness
python -m pytest src/protoids/test_open_set_metrics.py -q

# ProtoIDS training reliability (checkpoint resume, label validation, val metrics)
python -m pytest src/protoids/test_training_reliability.py -q

# DNN-EdgeIIoT synthetic suite (contract + synthetic data)
python -m pytest tests/dnn_edgeiiot/ -q   # 79 tests
```

Expected: all green (~96 tests total across suites). Execute training reliability tests before modifying `src/protoids/training.py` or `src/protoids/train_protoids.py` — they guard the checkpoint contract introduced in Task 5D.2.

If any suite fails, stop and investigate before changing code or datasets.

## 4. What each suite covers

| Suite | File(s) | Guarantee |
|---|---|---|
| Open-set metrics | `src/protoids/test_open_set_metrics.py` | KRR/FAR computation correctness; still PASS after Task 5D.2 changes |
| Training reliability | `src/protoids/test_training_reliability.py` | ValueError on unknown label 31; known-only val metrics; checkpoint save/resume round-trip (model + optimizer + scheduler + RNG + epoch + best_val_loss + config); protoids_v1 rejection; config compatibility check; overwrite protection |

Task 5D.2 audit: existing unit test PASS before changes, still PASS after; new test file 11/11 PASS; no training run performed during Task 5D.2.

## 5. Full-regression note

A full local regression (all ProtoIDS + DNN-EdgeIIoT synthetic suites) reported 96/96 PASS under `.venv_repro` (Task 6G progress-reporting workstream). Re-run after any source change touching `src/protoids/` or `tests/dnn_edgeiiot/`.

## 6. What NOT to reproduce here

- **Real-dataset training:** Task 6G ran one authorized 100-epoch baseline (best val_loss 0.884527 @ epoch 68, final val known accuracy 0.778545, 174.8 min). Reruns require explicit user approval.
- **Threshold calibration / prototype init / test evaluation:** gated behind explicit approval per Tasks 5G/5O/6G-V/X21–X23 stop conditions.
- **Large artifact regeneration:** `experiments/reproducibility_2026_12_05/` processed memmaps (~3.2 GB) are intentionally NOT in git; regenerating requires disk headroom this machine does not have (~0.6 GB above 30 GB floor).

## 7. Verification anchors (expected numbers from completed tasks)

These are reference points, not acceptance bars for new runs:

- Task 5B counts: train 5,449,718 known/0 unknown; val 1,176,851 total/8,936 unknown; test 1,176,851 total/9,072 unknown; scaler n_samples_seen_ = 5,449,718
- Task 5E validation: KRR 10.00% / FAR 1.40%
- Task 5O locked test: KRR 0.0861430116 (baseline 0.1005027492 → −14.29%), FAR unchanged 0.0151014109 (137 unknown FAs both passes); val gate PASS: KRR 0.0856980174 < 0.100000, FAR 0.0139883617 ≤ 0.0139884
- Task 6G fresh baseline: best val_loss 0.884527 @ epoch 68; final val known accuracy 0.778545; all 10 progress reports generated; checkpoints loadable via `load_checkpoint()`
- Task 6F: 79/79 synthetic tests PASS

## 8. Addendum (Ashvin, Dec 2026)

The pinned environment above describes Naman's Windows box, not this repo's
working environment. The repo `.venv` (Python 3.12.11, torch 2.14.0+cu130,
numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1) is what all X-IIoTID/ablation
numbers were produced with — see `docs/STATUS.md`. `requirements.txt` in the
merged tree is unpinned (`torch`, `numpy`, …) plus `pyproject.toml`/`uv.lock`;
prefer `uv sync --python 3.12 --link-mode=copy`. Two suites named above do not
exist in git: `src/protoids/test_open_set_metrics.py` and `tests/dnn_edgeiiot/`
(both only ever existed on Naman's machine). `test_training_reliability.py`
was rewritten by Ashvin (10/10 pass) after his original was never uploaded.

## 9. Version pinning discipline

If you add a dependency, add it to `requirements.txt` with an exact pin (`==`) and re-run `pip check`. Never commit `.venv_repro/`, `site-packages/`, `__pycache__/`, or `*.pyc`.
