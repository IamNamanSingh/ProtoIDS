# Collaborator Handoff — ProtoIDS Project

**Purpose:** This document captures everything a new developer (or a future me) needs to safely continue the ProtoIDS project. It accompanies `README.md`, `EXPERIMENT_STATUS.md`, `NEXT_STEPS_FOR_COLLABORATOR.md`, `DATASET_PROVENANCE_AND_LICENSE_STATUS.md`, `REPRODUCIBILITY.md`, and `DNN_EDGEIIOT_DEBUGGING_GUIDE.md`. It is deliberately factual, not marketing.

**Where you are:** All work through Task 6G-X24 (collaborator handoff publication) is complete and documented. The handoff was published as a **new dedicated branch `protoids-x24-handoff`** at `https://github.com/IamNamanSingh/ProtoIDS.git` — commits logically grouped and pushed without force-push. Do NOT publish to `protoids-next`/`protoids-handoff-docs`: the remote was force-updated after preflight to commit `1b2c62e` containing unreviewed X-IIoTID experiment artifacts (license BLOCKED), and those changes were not merged, overwritten, or silenced. See Section 6.

**Addendum (Ashvin, Dec 2026):** handoff completed and merged — `main`, `protoids-next` and `protoids-handoff-docs` are one line. X23 was then executed at Ashvin's direction: X-IIoTID ran extensively (his BLOCKED verdict was explicitly rejected — public Kaggle release treated as usable), UNSW-NB15 was downloaded and given a first run (AUROC 0.52 on withheld DoS, fails the Task 5 gate), and DNN-EdgeIIoT was dropped. His referenced code (`src/protoids/dnn_edgeiiot/`, `tests/dnn_edgeiiot/`, `test_open_set_metrics.py`, X-series artifacts) was never uploaded and remains outstanding — see the addendum in `EXPERIMENT_STATUS.md`. Numbers: `docs/RESULTS.md`.

## 1. What ProtoIDS does (one paragraph)

ProtoIDS is an **open-set intrusion detection** system: an encoder (MLP, 32-D L2-normalized embedding) plus per-class L2-normalized prototypes, cosine-distance scoring, frozen thresholding, and an "unknown" class reject. It says "I don't know this attack" instead of forcing zero-day attacks into known classes. See `README.md` "Reference ProtoIDS method" for exact architecture and loss.

## 2. Complete task-by-task inventory

Check `EXPERIMENT_STATUS.md` for the full status ledger. Key milestones:

| Area | Status | Key detail |
|---|---|---|
| Tasks 5B–5P (CICIoT2023 open-set baseline) | COMPLETE | frozen baseline; prototype-movement candidate; locked test evaluation |
| Task 5D.2 training reliability | COMPLETE | checkpoint save/resume (+RNG/scheduler/config check), --resume CLI, protoids_v1 rejection, overwrite protection, ValueError on unknown label 31 |
| Tasks 6A–6F (DNN-EdgeIIoT) | COMPLETE | dedicated implementation, 79/79 synthetic tests pass |
| Task 6G (baseline training) | COMPLETE | 100-epoch run finished (best val_loss 0.884527 @ epoch 68, val known accuracy 0.778545); artifacts + reports recorded |
| Progress reporting | COMPLETE | progress_report.py integrated into fit(); 7/7 tests pass; full regression 96/96 pass |
| Fresh baseline preflight | COMPLETE | train.py configurable via --experiment-dir; preflight 35/35; rerun01 dir created empty |
| X17–X22 (additional datasets) | COMPLETE | X-IIoTID **BLOCKED** (license unresolved); UNSW-NB15 **CLEARED WITH LIMITATIONS** (Kaggle-mirror byte-identity unverified); full provenance + protocols documented |
| X23 publication docs | COMPLETE (local, not pushed) | 8 docs + audit/manifest committed on local `protoids-handoff-docs @ a1711f9`; NOT pushed because remote was force-updated to `1b2c62e` with unreviewed X-IIoTID artifacts |
| Task 6G-X24 collaborator handoff publication | COMPLETE | DNN-EdgeIIoT implementation + tests + X-series records + docs published on new dedicated branch `protoids-x24-handoff`; pushed without force; X-IIoTID remote changes not accepted |

## 3. Environment setup (canonical instructions)

`REPRODUCIBILITY.md` is authoritative. Short version:

```bash
# in the repo root
python -m venv .venv_repro
. .venv_repro/Scripts/activate      # Git Bash on Windows
# source .venv_repro/bin/activate   # Linux/macOS
pip install -r requirements.txt
pip check   # expect "No broken requirements"
```

Python 3.12.x is used on this machine; system `python3` (msys64) lacks pandas — use `.venv_repro/Scripts/python.exe` on Git Bash instead. Do not create huge environment files in `C:` root: the disk headroom is tiny (~0.6 GB above a 30 GB floor after environment install).

Safe synthetic tests (CPU-safe, quick):
```bash
python -m pytest src/protoids/test_open_set_metrics.py -q
python -m pytest src/protoids/test_training_reliability.py -q
python -m pytest tests/dnn_edgeiiot/ -q   # 79 tests
```
The DNN-EdgeIIoT suite is 79 tests; the others are small. Full real-dataset training is NOT a casual operation — see section 7 below and `NEXT_STEPS_FOR_COLLABORATOR.md`.

## 4. Source code map

`src/protoids/`:
- `encoder.py`, `protoids_model.py`, `prototype_layer.py` — model definition
- `training.py` — train loop, metrics, checkpoint save/load, resume state (Task 5D.2)
- `train_protoids.py` — CLI incl. `--resume`; open-set evaluation metrics (KRR/FAR)
- `dataset.py`, `autoencoder.py`, `pretrain_ae.py`, `cross_evaluate.py` — data previews, AE pretrain, cross-eval
- `dnn_edgeiiot/` — Tasks 6A–6F implementation (separate namespace; frozen Task 6E contract)
- `test_open_set_metrics.py`, `test_training_reliability.py` — synthetic test suites

`src/baselines/`, `src/preprocessing/` — closed-set baselines and CICIoT2023/Edge-IIoTset preprocessing pipelines (legacy reference).

`experiments/`: X-series clearance/protocol dirs (`..._x17_`, `..._x19_`, `..._x20_`, `..._x21_`, `..._x22_`), DNN-EdgeIIoT task artifacts (`dnn_edgeiiot_*`) plus the collaborator handoff package (`dnn_edgeiiot_collaborator_handoff/`), small tracked dev subsets under `experiments/data/`. Large artifacts under `experiments/reproducibility_2026_12_05/` and `experiments/processed/` are deliberately NOT tracked (see `.gitignore`, section 5 below).

## 5. What must NOT be tracked / committed (security & size rules)

Do **not** commit:
- `.venv*`, any `*/site-packages`, `__pycache__`, `*.pyc`
- Raw datasets / Kaggle archives / ZIP files / any `*.csv` large data dumps
- `experiments/reproducibility_2026_12_05/` (~3.2 GB), `experiments/processed/`, large memmaps/parquet training artifacts
- Model checkpoints (`*.pth`, `*.pt`, `final_prototypes.npy`, `training_run.json`)
- Credentials, tokens, keys, personal access tokens, SAML cookies
- Temp/scratch logs and anything under `scratch/` or `tmp/`

Current `.gitignore` covers `.venv*/`, `datasets/`, `experiments/reproducibility_2026_12_05/`, `experiments/processed/`, `*.zip`, `*.csv`. Existing tracked `experiments/data/` development subsets and `results/` baselines are small and intentional — keep them.

See `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` for the explicit exclusion rationale per dataset (X-IIoTID BLOCKED, UNSW-NB15 Kaggle-mirror unverified, do not redistribute either).

## 6. Git workflow for this project

- Handoff publication branch: `protoids-x24-handoff` on `origin` = https://github.com/IamNamanSingh/ProtoIDS.git (created from clean handoff commit `a1711f9`, pushed fast-forward without force).
- Local `protoids-next` (`a1711f9`) was NOT pushed: remote `origin/protoids-next` was force-updated after preflight to commit `1b2c62e` containing unreviewed X-IIoTID experiment artifacts under a BLOCKED license — those changes were not merged, overwritten, deleted, or silently accepted.
- **Never:** force-push, rewrite remote history, commit secrets/datasets/large artifacts, delete historical artifacts.
- Commit in small logical units; inspect `git diff --cached` before each commit.
- X23 (dataset experiments on X-IIoTID/UNSW-NB15) requires **explicit user approval** before any training/inference/calibration. We are explicitly STOPPED before X23.
- X-IIoTID remote presence is NOT clearance: experiment outputs existing in Git do not change the BLOCKED verdict (see `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` Section 8).

## 7. Approval boundary — never cross silently

The following require explicit user direction in this project (standing instruction across Tasks 5G, 5O, 6G-V, X21–X23):

1. Any real-dataset training run
2. Any threshold calibration / prototype initialization / test-set evaluation
3. Starting X23 (X-IIoTID/UNSW-NB15 experiments)
4. Any source/config change affecting the experimental contract
5. Any deletion or modification of historical artifacts or datasets

When in doubt, ask. Do not auto-approve long CPU runs given the disk headroom constraint.

## 8. Known open issues / risks

- **DNN-EdgeIIoT (Edge-IIoTset) class collapse:** one recorded validation diagnostic showed four of twelve known classes at zero F1. Treat as a diagnostic secondary study, not a second benchmark. No threshold calibration or test evaluation performed; do **not** present as successful second benchmark.
- **X-IIoTID:** license unresolved → BLOCKED. Cannot be cleared merely because files are readable. Unblock path: explicit license confirmation from author repo or publisher.
- **UNSW-NB15:** academic use permitted by UNSW publisher, but local Kaggle-mirror copy byte-identity to the authoritative release is unconfirmed (authoritative SharePoint returned HTTP 403). Re-download from authoritative source + confirm match before non-read-only use.
- **Disk headroom:** ~0.6 GB above a 30 GB floor after venv install — no large downloads feasible without cleanup elsewhere.
- **DNN-EdgeIIoT debugging:** full inspection/repair guidance, known weaknesses, required evidence, standing stop rules — `DNN_EDGEIIOT_DEBUGGING_GUIDE.md`.
- CICIoT2023 primary experiment artifacts are frozen; Task 5 results are locked.

## 9. Where evidence lives

- Reports: `reports/` (Tasks 5B–5P, 6A–6G, X17–X22); figures under `reports/figures/`
- X22 clearance artifacts + SHA-256 manifest: `experiments/protoids_task6g_x22_final_dataset_clearance/`
- X-series protocol specs: `experiments/protoids_task6g_x{17,19,20,21,22}_*/`
- Training reports: `reports/task6g_*_report.md`, `reports/task5b_reconstruction_report.md`, `reports/task5d2-training-reliability.md`, etc.
- Consolidation deliverables from Task 5O: consolidated report + ledger CSV + provenance JSON + figs + exec summary (see `EXPERIMENT_STATUS.md`)
- Debugging guide: `DNN_EDGEIIOT_DEBUGGING_GUIDE.md` — DNN-EdgeIIoT inspection/repair roadmap and stop rules.

## 10. Handoff timeline summary

Onboarding: sections 1–6 → environment → synthetic tests → read `EXPERIMENT_STATUS.md` and `NEXT_STEPS_FOR_COLLABORATOR.md`. Phase 2 (`NEXT_STEPS_FOR_COLLABORATOR.md`) resolves dataset permissions — X23 remains gated behind explicit approval. Once cleared, Phases 3–5 are experiments (with guardrails from Task 5G) and final capstone reporting.
