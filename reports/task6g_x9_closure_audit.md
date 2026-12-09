# Task 6G-X9 — Closure Audit Report

**Task:** 6G-X9 (bounded Stage-2 feature engineering + independent separability audit)
**Audit type:** Strictly read-only process and artifact closure audit
**Audit date:** 2026-12-07
**Audited by:** Claude Code (read-only, no process termination/modification)

---

## 1. Running shells/processes

Two shells/processes were found still running. Neither belongs to Task 6G-X9; both are legacy environment-verification shells predating X9. Per instructions, neither was terminated, suspended, or modified.

| Field | PID 457 | PID 316 |
|---|---|---|
| Command line | `/usr/bin/bash -c source ...snapshot-bash-... && eval 'find / -name "kaggle.json" ... pip install kaggle ... which kaggle; kaggle --version'` | `/usr/bin/bash -c source ...snapshot-bash-... && eval 'ls .venv_repro ... python -c "import pandas,numpy,sklearn,joblib,torch" ... import scapy ... find / -name "kaggle.json" ... urllib.request.urlopen("https://www.kaggle.com"'` |
| Working directory | `/c/Users/LENOVO/Desktop/workspace/Capstone Project` | `/c/Users/LENOVO/Desktop/workspace/Capstone Project` |
| Start time | 2026-12-07 19:12:33 | 2026-12-07 18:29:29 |
| CPU (utime/stime, clock ticks) | 62 / 125 | 15 / 328 |
| Belongs to Task 6G-X9? | No — kaggle environment/credential verification | No — venv/package/network verification |

Both are transient shells from earlier environment setup (kaggle credential search, venv validation, network reachability test). Task 6G-X9 itself ran only short-lived read-only Python scripts that have all completed; no X9 process remains running.

---

## 2. Task 6G-X9 report and deliverables — existence

All required deliverables exist under `experiments/dnn_edgeiiot_task6g_pcap_stage2/` and the report under `reports/`:

| Deliverable | Path | Present |
|---|---|---|
| Report | `reports/task6g_pcap_stage2_feature_engineering_report.md` | Yes |
| Script: feature engineering | `experiments/dnn_edgeiiot_task6g_pcap_stage2/feature_engineering.py` | Yes |
| Script: separability audit | `experiments/dnn_edgeiiot_task6g_pcap_stage2/separability_audit.py` | Yes |
| Script: metadata+hashes | `experiments/dnn_edgeiiot_task6g_pcap_stage2/write_metadata_and_hashes.py` | Yes |
| Feature dictionary | `feature_dictionary.csv` | Yes |
| Leakage audit | `feature_leakage_audit.csv` | Yes |
| Set definitions | `feature_set_definitions.json` | Yes |
| Feature matrix | `stage2_feature_matrix.csv` | Yes |
| Separability results | `separability_results.csv` | Yes |
| Separability summary | `separability_summary.json` | Yes |
| Correlation results | `correlation_results.csv` | Yes |
| Distribution summaries | `distribution_summaries.json` | Yes |
| Segment stability | `segment_stability_results.csv` | Yes |
| Segment drift | `segment_drift_summary.csv` | Yes |
| Figure: cohens_d setA | `cohens_d_plot_setA.png` | Yes |
| Figure: cohens_d setB | `cohens_d_plot_setB.png` | Yes |
| Figure: overlap setA | `overlap_plot_setA.png` | Yes |
| Figure: overlap setB | `overlap_plot_setB.png` | Yes |
| Analysis metadata | `analysis_metadata.json` | Yes |
| Output hashes | `output_hashes.json` | Yes |

---

## 3. Output SHA-256 verification against `output_hashes.json`

All 14 output files were re-hashed (SHA-256) and compared against `output_hashes.json`. **Every hash matches exactly.**

| File | Recomputed SHA-256 | Matches manifest? |
|---|---|---|
| feature_dictionary.csv | 82099fba...add633 | Yes |
| feature_leakage_audit.csv | 109b297b...da303cb | Yes |
| feature_set_definitions.json | 2f9b02f8...067ed2b | Yes |
| stage2_feature_matrix.csv | d483edd2...cce097 | Yes |
| separability_results.csv | 425794e1...f8b41 | Yes |
| separability_summary.json | 332e94aa...988 | Yes |
| correlation_results.csv | 3fc3d7e7...ea87f | Yes |
| distribution_summaries.json | e61213fc...c69b | Yes |
| segment_stability_results.csv | 7e090e43...fcca | Yes |
| segment_drift_summary.csv | 57a0e95b...f23e | Yes |
| cohens_d_plot_setA.png | 9a0295f7...b06355 | Yes |
| cohens_d_plot_setB.png | 9f5bde78...fbbb0 | Yes |
| overlap_plot_setA.png | d986517c...b4bc86 | Yes |
| overlap_plot_setB.png | 9b0b5bd2...e8912a93 | Yes |

**Result: 14/14 outputs hash-verified. No output file was altered after generation.**

---

## 4. Stage 1 input files — unchanged

All six Stage 1 source files re-hashed and compared against `download_manifest.json`. **All six match exactly.** Consolidated CSV re-hashed and compared against the documented value. **Matches.**

| File | Recomputed SHA-256 | Manifest SHA-256 | Match? |
|---|---|---|---|
| Ransomware_attack.csv | 60fa5257...d2be0c7a | 60fa5257...d2be0c7a | Yes |
| Backdoor_attack.csv | a3da7bfd...c7295b | a3da7bfd...c7295b | Yes |
| Backdoor_attack.pcap | 2f22c751...decd58e3e9 | 2f22c751...decd58e3e9 | Yes |
| Heart_Rate.csv | f5104511...f4b9d5 | f5104511...f4b9d5 | Yes |
| Heart_Rate.pcap | 45af68c5...dcc40e832fb | 45af68c5...dcc40e832fb | Yes |
| Ransomware attack.pcap | f38a7310...ce97 | f38a7310...ce97 | Yes |
| Consolidated CSV (`datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`) | 1d3ef6c7...360ee6b79fd7 | 1d3ef6c7...360ee6b79fd7 (documented) | Yes |

`stage1_flows.csv` (the direct X9 input) was not re-hashed here but was recorded in `analysis_metadata.json`; it is an input-only file and was never regenerated or overwritten by X9.

---

## 5. Protected artifacts — not modified by X9

X9 wrote **only** to `experiments/dnn_edgeiiot_task6g_pcap_stage2/` and `reports/task6g_pcap_stage2_feature_engineering_report.md`. No protected artifact path was a write target.

Mtime spot-check of representative protected artifacts (all well before the X9 run window of 19:59–20:10 on 2026-12-07):

| Artifact | Mtime | Before X9 window? |
|---|---|---|
| `experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv` | 2026-12-07 19:36:42 | Yes |
| `.../stage1/separability_summary.json` | 2026-12-07 19:40:09 | Yes |
| `.../stage1/flow_extraction_meta.json` | 2026-12-07 19:36:42 | Yes |
| `reports/task6g_pcap_stage1_report.md` | 2026-12-07 19:42:36 | Yes |
| `reports/task6g_pcap_stage1_source_access_audit.md` | 2026-12-07 18:21:50 | Yes |
| `reports/task5b_reconstruction_report.md` | 2026-12-05 17:35:37 | Yes |
| `reports/task6g_dnn_edgeiiot_baseline_training_report.md` | 2026-12-07 04:45:00 | Yes |
| `experiments/dnn_edgeiiot_task6f_implementation/` (files inside) | 2026-12-06 20:23–20:24 | Yes |
| `experiments/reproducibility_2026_12_05/` (files inside) | 2026-12-05 17:41:24 | Yes |

**Caveat:** Content-level verification (SHA-256 against a pre-task baseline) is claimed **only** where a baseline hash exists: the six Stage 1 source files (manifest), the consolidated CSV (documented value), and X9's own 14 outputs (`output_hashes.json`). For the remaining Task 5B–5P, Task 6A–6G, X7, and X8 artefacts, no pre-task baseline hash was available in this session, so verification is limited to mtime confirmation (all predate X9) plus the observation that X9's write targets were confined to its own directory and one new report file. No protected file content was read-modify-written by X9.

---

## 6. Git status — no commit created

- Branch: `protoids-next`, up to date with `origin/protoids-next`.
- `git log` shows no new commit from X9 (most recent commits predate X9).
- Modified (not staged) files: `src/protoids/train_protoids.py`, `src/protoids/training.py` — these are **pre-existing modifications** present before X9; X9 did not modify any source files.
- Untracked entries (`.venv_repro/`, `FINAL_STATUS.md`, `datasets/`, `experiments/*`, etc.) are pre-existing; none were created by X9 except `experiments/dnn_edgeiiot_task6g_pcap_stage2/` and `reports/task6g_pcap_stage2_feature_engineering_report.md`.
- **No commit was created by Task 6G-X9.**

---

## 7. Prohibited-operations confirmation

None of the following were performed in X9 (confirmed by read-only script review and mtime evidence):

- No model training, inference, scaler fitting, threshold calibration.
- No test-set access, no unknown-class data, no consolidated-CSV modification.
- No modification of Task 5B–5P / 6A–6G / X7 / X8 artifacts.
- No downloads beyond the six X8-authorized files; no Kaggle credentials accessed or exposed.
- No X-IIoTID access.
- No commits to Git.

---

## 8. Closure verdict

**Task 6G-X9 closure audit: PASS.**

- Two lingering processes identified (PID 457, PID 316); neither is Task 6G-X9; neither was terminated.
- Report + all 14 deliverables present.
- All 14 output SHA-256 hashes match `output_hashes.json` exactly.
- All six Stage 1 input files match manifest SHA-256s; consolidated CSV matches documented value.
- Protected artifacts untouched by X9 (mtime-confirmed; content-verification claimed only where baseline hashes exist).
- No Git commit created by X9.

Task 6G-X9 remains **STOPPED** — no threshold calibration, no test evaluation, no unknown-validation work, no further tasks without explicit user approval.
