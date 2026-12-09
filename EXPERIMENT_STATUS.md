# Experiment Status — ProtoIDS

**Status inventory** of every completed task, its scope, stopping point, and what remains gated. Single source of truth alongside `COLLABORATOR_HANDOFF.md` and `NEXT_STEPS_FOR_COLLABORATOR.md`.

**Current state (updated Dec 2026 by Ashvin):** All work through Task 6G-X22 is COMPLETE and documented. Branch `protoids-next` is prepared for X23 publication handoff. **X23 has since been executed by the collaborator (Ashvin) under his direction, overriding the stop rule below:** X-IIoTID experiments were run (multiseed + cumulative ablation, see `docs/RESULTS.md`), UNSW-NB15 was downloaded from Kaggle and given a first run, and DNN-EdgeIIoT was dropped. The rows below are Naman's original record; a status-addendum table at the end records what changed and what remains undone. Where this document and `docs/STATUS.md` disagree, `docs/STATUS.md` wins.

---

## Tasks 5B–5P — CICIoT2023 open-set experiments (PRIMARY)

All task reports exist under `reports/`; consolidated deliverables under Task 5O.

| Task | Status | Result / stopping point |
|---|---|---|
| 5B preprocessing reconstruction | COMPLETE | `.venv_repro` env valid; all 21 validations PASS; counts match protocol exactly (train 5,449,718 known/0 unknown; val 1,176,851/8,936 unknown; test 1,176,851/9,072 unknown); scaler fitted known-only |
| 5C checkpoint forensics | COMPLETE (Phase 1) | Phase 1 done: checkpoint prototype shape (96,32) incompatible w/ open-set model (93,32, idx=31); encoder fully compatible; Phase 2 evaluation NOT performed; STOPPED awaiting approval |
| 5D.1 training pipeline audit | COMPLETE | verdict READY; full source+artifact audit; existing unit test PASS |
| 5D.2 training reliability | COMPLETE | ValueError on unknown label 31; known-only val metrics + val_unknown_count; checkpoint resume (model+opt+sched+RNG+epoch+best_val_loss/config), `--resume` CLI, protoids_v1 rejection, config compatibility, overwrite protection; new test file 11/11 PASS; existing test_open_set_metrics.py still PASS; NO training run performed |
| 5E false-positive & threshold forensics | COMPLETE | read-only; val KRR 10.00% / FAR 1.40%; 90.9% of known rejections distance-magnitude driven; 10 classes at 100% rejection; BenignTraffic largest absolute contributor (22,385 rejections, 81.3% class KRR) |
| 5F prototype utilization & class coverage | COMPLETE | read-only over Task 5E diagnostics; 18 of 93 slots unused; correlations train_count vs KRR -0.72; four ranked proposals not implemented |
| 5G experimental design | COMPLETE | design-only; Candidates A–D specified (A recommended first); acceptance bar val KRR < 0.100000 & FAR ≤ frozen 0.0139884; guardrails pre-registered; stop-before-test rule |
| 5I Candidate A forensic | COMPLETE | KRR improved 0.1000004→0.0971766 but FAR inflated 0.0139884→0.0943375 — fails gate; NOT viable as executed |
| 5J global prototype attribution | COMPLETE | two frozen inference passes; all 4,016 flips won by modified-class prototypes; 718 new unknown FAs; medians of gap ~0.0034 vs baseline ~0.028 → threshold retuning cannot separate; verdict: prototype-selective movement control needed |
| 5O final consolidation | COMPLETE | 5 deliverables written; test KRR 0.1005027492→0.0861430116 (-14.29%), FAR unchanged 0.0151014109 (137 unknown FAs both passes); val gate PASS (KRR 0.0856980174 < 0.100000, FAR 0.0139883617 ≤ 0.0139884); checkpoint+hash verified immutable; test set consumed/closed; read-only per 5N/5O stopping rules |
| 5P (protocol synergy report) | COMPLETE | prototype-movement synergies documented; final CICIoT2023 status frozen |

## Tasks 6A–6F — DNN-EdgeIIoT (Edge-IIoTset diagnostic)

Separate namespace `src/protoids/dnn_edgeiiot/` (8 files) + `tests/dnn_edgeiiot/` (6 files). Frozen Task 6E contract: 3 features, 12 known classes 0–11, unknown Uploading index 12, 36 prototypes, dim 32, CE + 0.1×compactness, logits −16×D_c, seed 42.

| Task | Status | Result |
|---|---|---|
| 6F implementation | COMPLETE | synthetic suite 79/79 PASS under `.venv_repro`; Phase 10 deliverables under `experiments/dnn_edgeiiot_task6f_implementation/`; FINAL VERDICT IMPLEMENTATION PASS; STOPPED awaiting explicit approval before real training/evaluation/Task 6G |

## Task 6G — DNN-EdgeIIoT baseline training

| Workstream | Status | Result |
|---|---|---|
| Baseline training (orig authorized run + Run 2 partial) | COMPLETE (authorized single run) | all 100 epochs (15:11:48–18:04:53 UTC proven by logs/training_stdout.log); best_model.pth accidentally deleted; unauthorized restart (19:17:36–≥19:21:54 UTC) killed mid-run leaving run-2 epoch-0 partial state tripping overwrite protection; `training_run.json`/`latest_checkpoint.pth`/`final_prototypes.npy` never written |
| Fresh baseline preflight (rerun01) | COMPLETE | train.py configurable (`--experiment-dir` / `TASK6G_EXPERIMENT_DIR`); preflight 35/35; report written |
| Fresh baseline training run | COMPLETE | 100 epochs (2026-12-06 20:18–23:13 UTC); best val_loss 0.884527 @ epoch 68; final val known accuracy 0.778545; duration 174.8 min; all 10 progress reports generated; both checkpoints loadable via `load_checkpoint()`; NO unknown/test data used; original Task 6G dir + Run 2 checkpoint preserved |
| Progress reporting | COMPLETE | `progress_report.py` + `fit()` integration + `train_baseline.py` wiring; `test_progress_reports.py` 7/7 PASS; full regression 96/96 PASS |

Task 6G STOPPED awaiting further instructions: no threshold calibration, no test evaluation, no unknown-validation work without explicit approval.

## Tasks X17–X22 — Additional datasets (X-IIoTID / UNSW-NB15)

| Task | Status | Verdict / result |
|---|---|---|
| X17 scientific readiness audit | COMPLETE | readiness audit artifacts |
| X19 additional dataset discovery & acquisition | COMPLETE | X-IIoTID + UNSW-NB15 acquired locally (X19) |
| X20 dataset protocol design | COMPLETE | 17 deliverables + SHA-256 manifest; both datasets READY WITH LIMITATIONS; cross-dataset direct transfer NOT defensible |
| X21 readiness blocker resolution | COMPLETE | 11 JSON/CSV + SHA-256 manifest verified hash-match; both READY WITH EXPLICIT LIMITATIONS |
| X22 final dataset clearance & authorization audit | COMPLETE | 12 JSON/CSV + manifest under `experiments/protoids_task6g_x22_final_dataset_clearance/` + report final |

**X22 clearance matrix (one row per dataset):**

| Dataset | Verdict | Conditions |
|---|---|---|
| X-IIoTID | **BLOCKED** | usage license unresolved (Kaggle unknown; author repo no LICENSE; CloudStor unreachable; no publisher-hosted release). Explicit license required before any non-read-only use. |
| UNSW-NB15 | CLEARED WITH DOCUMENTED LIMITATIONS | academic use verified by authoritative publisher (in perpetuity); but local Kaggle-mirror byte-identity unconfirmable (SharePoint 403); condition: re-download authoritative + capture URL/license + confirm match before non-read-only use |
| CICIoT2023 reference | READY FOR EXPERIMENT (Task 5 baseline, frozen) | not part of X22 execution; frozen and untouched |

No partitions/training/inference/calibration/prototype-init/test-eval/dataset-cleanup/source-config/CICIoT2023-access/artifact-deletion occurred in X22. STOP after X22 — explicit approval required before X23.

---

## X23 — Publication & collaborator handoff (CURRENT TASK IN PROGRESS)

Scope (per spec): prepare local repo for a friend to take over; audit repo; identify all completed work through X22; safely commit & push appropriate files to existing remote `origin` = https://github.com/IamNamanSingh/ProtoIDS.git; preserve experiment history/results; create 8 documentation files:

1. `README.md` — DONE (rewritten: repo structure, method summary, install, safe tests, dataset restrictions)
2. `COLLABORATOR_HANDOFF.md` — DONE (this project's complete handoff state)
3. `EXPERIMENT_STATUS.md` — DONE (this file)
4. `NEXT_STEPS_FOR_COLLABORATOR.md` — IN PROGRESS
5. `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` — TODO
6. `REPRODUCIBILITY.md` — TODO
7. `reports/github_collaborator_handoff_publication_audit.md` — TODO
8. `reports/github_publication_manifest.json` — TODO

Security restrictions: never commit credentials/datasets/raw PCAP/large artifacts; use `protoids-next` branch; never force-push; STOP after publication awaiting explicit approval before X23.

Branch preflight complete: `protoids-next @ 78a6dac`, remote origin matches `origin/protoids-next`, two modified tracked files (`src/protoids/train_protoids.py`, `src/protoids/training.py`, Task 5D.2 changes) verified legitimate and preserved, secret scan clean, publishable file set identified (exclude `.venv*/`, `datasets/`, `experiments/reproducibility_2026_12_05/`, `experiments/processed/`, `*.zip`, `*.csv` large dumps — see `.gitignore`). No commits or pushes yet.

---

## Immutable / frozen artifacts (do not modify)

- Task 5 O-prototypes / CICIoT2023 locked test results — frozen per Task 5O stopping rules; checkpoint+hash verified immutable.
- Original Task 6G directory and Run 2 partial checkpoint — preserved.
- X-series protocol JSON/CSV deliverables — read-only policy specifications.

## Gating summary (what happens next, in order)

1. Finish X23 documentation files + publish `protoids-next` to remote + verify remote → STOP awaiting explicit approval.
2. (Only after explicit approval) X23 experiment execution on UNSW-NB15 (license-conditioned) only; X-IIoTID remains BLOCKED until license resolved.
3. Decide additional experiments vs. final capstone reporting (Tasks 5G Candidates A–D, acceptance bar val KRR < 0.100000, FAR ≤ frozen 0.0139884, guardrails).

---

## Addendum (Ashvin, Dec 2026) — what actually happened after X22

| Item | Naman's record above | Reality now |
|---|---|---|
| X23 docs (8 files) | items 4–8 TODO/IN PROGRESS | All 8 exist and are pushed. His audit/manifest status lines still say "pre-push" — stale, harmless. |
| Branch | `protoids-next @ 78a6dac`, no commits yet | Merged. `main`, `protoids-next`, `protoids-handoff-docs` all at the same tip. |
| Task 5D.2 tests | "new test file 11/11 PASS" | Test file was never uploaded. Rewritten by Ashvin (`src/protoids/test_training_reliability.py`, 10/10 pass) plus a bugfix he missed (checkpoint dir not created). |
| `test_open_set_metrics.py` | "still PASS" | Missing at merge time; **rewritten by Ashvin** (2 tests: counts/rates + empty-unknown-loader edge case). 12/12 with the reliability suite. |
| DNN-EdgeIIoT 6A–6F | COMPLETE, 79/79 tests | **Since uploaded by Naman** on `protoids-x24-handoff` and merged: `src/protoids/dnn_edgeiiot/` + `tests/dnn_edgeiiot/` present, **79/79 pass locally**. Dataset itself remains dropped by Ashvin (~70%, class collapse/hallucination) — code kept for the record, not pursued as a benchmark. |
| X17–X22 deliverables | COMPLETE, 12 JSON/CSV + manifest | **Never uploaded.** Only on Naman's machine. Ashvin to request. |
| X-IIoTID | BLOCKED | **Ran anyway at Ashvin's direction.** Public Kaggle release treated as usable; BLOCKED verdict explicitly rejected by Ashvin. Full multiseed + ablation in `docs/RESULTS.md`. |
| UNSW-NB15 | CLEARED WITH LIMITATIONS, byte-identity unconfirmed | Downloaded from Kaggle (`mrwellsdavid/unsw-nb15`). All 4 part files **md5-identical to Zenodo's published values** — byte-identity now confirmed by hash, though not by authoritative SharePoint re-download. First run: AUROC 0.5195 on DoS — **fails his gate** (KRR 0.1495 > 0.10, FAR 0.809 ≫ 0.01399). |
| Kaggle partition filenames | "train 175,341 / test 82,332" | **Swapped in the archive:** `UNSW_NB15_training-set.csv` holds 82,332 rows, `..._testing-set.csv` holds 175,341. Loader uses files by content. |
| `.venv_repro` pinned env | canonical | Not used. Repo `.venv` (torch 2.14+cu130) instead; CPU-only pin was for his disk-starved Windows box. |

**Still genuinely open:** (1) X-series artifacts arrived with the merge (X15/X16 records, protocol specs, provenance JSONs, `PUBLICATION_MANIFEST.json`) — nothing outstanding there now; (2) UNSW protocol as designed (34 features, dedupe, 118,473 known-only rows) was not followed — ours is 194 one-hot features, no dedupe, and it fails his gate (AUROC 0.5195); (3) his X-IIoTID protocol (54 predictors, Weaponization withheld, group-weighted split) was not used — ours differs, documented. Post-merge, branches consolidated: `main` = `protoids-next` = `protoids-handoff-docs` = `protoids-x24-handoff` content merged into one line.
