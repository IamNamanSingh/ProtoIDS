# Task 6D.2 — DNN-EdgeIIoT Scaler Root-Cause Investigation and Controlled Remediation

**Final verdict: REMEDIATION PASS** — all six verification phases green; report only, no model work performed.

---

## 1. Scope and stopping rule

Task 6D.2 is a preprocessing/artifact remediation task. Per the task rules:

- No model construction, training, inference, prototype initialization, threshold calibration, or evaluation was performed.
- All original Task 6D artifacts under `experiments/dnn_edgeiiot_task6d/` are preserved unchanged as forensic evidence (verified byte-identical against a pre-remediation baseline of 37 files).
- All corrected artifacts were created under a NEW directory: `experiments/dnn_edgeiiot_task6d2_scaler_remediation/`.
- **STOP**: remediation and independent verification are complete. Task 6E is NOT started. Awaiting explicit user approval before any further work.

---

## 2. Findings summary

| Phase | Check | Result |
|---|---|---|
| Phase 1 — Root cause | Original scaler-fit data path reproduces saved scaler bitwise (max dMean/dScale = 0.0) | CONFIRMED |
| Phase 2 — Training input | 1,525,545 known-train rows, all classes 0–11, 0 Uploading/excluded, values match CSV exactly | PASS |
| Phase 3 — Corrected scaler | Fit on known-train only; full fit vs chunked partial_fit agree (rel ≤ 2.6e-11) | PASS |
| Phase 4 — Corrected artifacts | New directory; scaler.joblib + metadata + 5 X/y arrays + row manifests + artifact hashes | PASS |
| Phase 5 — Independent verification | Chan statistics vs saved scaler (rel ≤ 2.60e-11); re-transform max\|diff\| ≤ 1.927e-06; leakage clean; baseline unchanged; reproducibility byte-for-byte | PASS |
| Phase 6 — Original vs corrected | Corrected train arrays zero-mean/unit-std (float64); row counts and label distributions identical to originals | PASS |
| **Phase 7 — Final verdict** | **REMEDIATION PASS** | **PASS** |

---

## 3. Evidence

### Correct inputs (verified independently)

Dataset: `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`
SHA-256: `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` (matches frozen expected).

Known-train set (partition code 0): exactly 1,525,545 rows, labels 0–11 all present, 0 Uploading / 0 MITM / 0 Fingerprinting. Feature columns in frozen order: `tcp.len`, `http.content_length`, `mqtt.hdrflags`. Values verified cell-for-cell against the CSV. See `verification/training_input_verification.json`.

### Phase 1 — Root cause (CONFIRMED)

The saved Task 6D scaler was fit with this (buggy) assembly in `experiments/dnn_edgeiiot_task6d/run_task6d_preprocessing.py` Phase 4:

```python
fit_chunks.append(column_array)            # one feature COLUMN per (chunk, feature)
X_fit = np.concatenate(fit_chunks, axis=0).reshape(-1, 3)
```

Concatenating `[tcp.len block, http block, mqtt block, …]` along axis 0 and then reshaping to `(-1, 3)` transposes the data: every output column becomes a strided ~1/3 mix of all three source features.

Reproducing that exact path yields statistics matching the saved scaler to `max|diff| = 0.0` (see `verification/root_cause_reproduction.json`). Theory check: mean of the three correct per-feature means = (120.1516 + 4.9173 + 12.1941)/3 = 45.7544 ≈ mean of saved means (~45.75); mean of saved scales matches the pooled std of the three correct features. Consequence: `n_samples_seen_` was correct (1,525,545), so Task 6D's own count-based leakage guard passed, but none of the three features was zero-centered / unit-variance as intended.

### Phase 3 — Corrected scaler statistics

`sklearn.preprocessing.StandardScaler(with_mean=True, with_std=True, ddof=0)` fit on the verified known-train rows only:

| Statistic | tcp.len | http.content_length | mqtt.hdrflags |
|---|---|---|---|
| n_samples_seen_ | \multicolumn{3}{c}{1,525,545} |
| mean_ | 120.1516 | 4.9173 | 12.1941 |
| scale_ | 365.9926 | 110.4842 | 43.5789 |
| var_ | 133,950.58 | 12,206.77 | 1,899.12 |

Cross-checks: independent Chan parallel-statistics pass over the CSV (float64) agrees with saved `mean_`/`var_`/`scale_` at relative ≤ 7.39e-18 (mean), 5.21e-11 (var/scale). Chunked `partial_fit` over the same rows, each exactly once, agrees with the full-matrix fit at relative ≤ 2.60e-11.

Saved at `experiments/dnn_edgeiiot_task6d2_scaler_remediation/scaler/standard_scaler.joblib` + `scaler/scaler_metadata.json` (root-cause narrative, leakage guard, missing-value convention).

### Phase 4 — Corrected artifacts (new directory only)

Five active partitions transformed with the corrected saved scaler, float32 X / int64 y, ascending global row order:

| Partition | Rows | Labels |
|---|---|---|
| known_train | 1,525,545 | 0–11 (all twelve) |
| known_val | 326,901 | 0–11 |
| known_test | 326,906 | 0–11 |
| unknown_val | 5,645 | 12 (Uploading) |
| unknown_test | 5,645 | 12 (Uploading) |

Also written: `manifests/row_manifests/rows_{partition}.csv` (source rows per partition), `manifests/experiment_metadata.json`, `manifests/artifact_hashes.json` (SHA-256 of every written file). Original Task 6D artifacts untouched — baseline check: all 37 files byte-identical to pre-remediation hashes.

### Phase 5 — Independent verification (this script does not call remediate_scaler)

- Scaler: Chan statistics vs saved corrected scaler — relative max diff mean 7.39e-18, var 5.21e-11, scale 2.60e-11 (all < 1e-9).
- Arrays: re-transformed from source CSV with the saved corrected scaler vs saved arrays — max\|diff\| ≤ 1.927e-06 (tolerance 5e-4); dtypes float32/int64; all finite; label order matches manifests; row counts match.
- Leakage: 0 label-12 rows in known_train; 0 label -1 (excluded) in any active partition; all 12 known classes present in training; held-out unknown disjoint from active rows; `n_samples_seen_` == known-train count only (val/test/excluded never in fit).
- Reproducibility: `remediate_scaler.py` re-run into a scratch directory produced byte-identical (SHA-256) core artifacts: scaler.joblib, scaler_metadata.json, experiment_metadata.json, 5 X/y `.npy`, 5 row-manifest CSVs. Scratch directory deleted after comparison.

Full results: `verification/corrected_artifact_verification.json`, `verification/independent_scaler_statistics.json`, `verification/data_leakage_checks.json`.

### Phase 6 — Original vs corrected comparison

See `verification/original_vs_corrected_comparison.json`. The original (suspect) scaler statistics were mean=[45.7451, 45.7048, 45.8132], scale=[221.5577, 231.5629, 231.6812] — relative differences vs the corrected scaler of up to 4.32× (scale, mqtt.hdrflags), confirming the corruption was substantial, not a rounding artifact. Corrected known-train arrays are zero-mean / unit-std (float64: mean ≈ 1e-4, std = 1.0 ± 2e-8). Row counts and per-class label distributions are identical between original and corrected arrays (same source rows, same order) — only the feature scaling changed.

---

## 4. Final verdict

**REMEDIATION PASS.** A corrected `StandardScaler`, fitted exclusively on the verified 1,525,545 known-training rows, has been independently reproduced three ways (full fit, chunked partial_fit, Chan parallel statistics) and used to regenerate all five processed arrays under a new directory with full provenance metadata. All verification phases PASS; original Task 6D artifacts are preserved byte-identical as forensic evidence; no model work was performed.

**STOP.** Per the task stopping rule: do not start Task 6E. Await explicit user approval before any further work (training, inference, threshold calibration, or downstream artifact changes).