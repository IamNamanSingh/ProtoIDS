# Task 4 Forensic Report — ProtoIDS v1 Unknown-Count Discrepancy

**Project:** ProtoIDS — Prototype-Based Open-Set IoT Intrusion Detection  
**Subject:** Archived protoids_v1 open-set unknown counts vs. actual withheld-class counts in current CICIoT23 data  
**Method:** Read-only static artifact inspection only. No training, no evaluation, no model loading, no dataset modification, no downloads, no fabrication. Environment lacks torch/numpy/pandas/sklearn, there is no git history, no protoids_v1 processed memmaps exist, and experiments/models/protoids_v1/model.pth is unloadable here. Every origin claim below that cannot be verified statically is explicitly marked indeterminable.

---

## 1. Documented protocol (all sources agree)

Across `src/protoids/dataset.py`, `src/protoids/train_protoids.py`, `experiments/experiment_log.json`, `HANDOVER.md`, `FINAL_STATUS.md`, `SOLUTION_SUMMARY.md`, `analyze_threshold.py`, and `cross_evaluate.py`, the open-set protocol is identical:

- **Withheld from training (→ unknown at test time):** MITM-ArpSpoofing (orig. index 22), VulnerabilityScan (32), DictionaryBruteForce (17). Exactly 3 of 34 classes.
- **`unknown_class_index = num_known = 31`**; `num_classes = 32` (31 known + 1 unknown).
- **Withholding happens before scaler fitting**; StandardScaler fitted on known-only training data; validation/test keep all classes with withheld samples mapped to `unknown_class_index`; threshold = 90th percentile of minimum prototype distance on known validation samples only, frozen for test.

## 2. Finding 1 — Actual unknown population under the documented protocol

Direct CSV label counting (stdlib only) on the current CICIoT23 validation/test splits gives:

| Split | Total rows | Withheld-class samples (unknown) | Known-class samples | Unknown share |
|-------|-----------|----------------------------------|---------------------|---------------|
| validation | 1,176,851 | **8,936** | 1,167,915 | 0.759% |
| test       | 1,176,851 | **9,072** | 1,167,779 | 0.771% |

This is consistent with training (42,253 withheld samples removed from 5,491,971 = 0.77%) and with the stratified, class-proportion-consistent splits described in `reports/dataset_forensic_report.md` §2.10 (§5: proportions identical within ±0.3%).

Under any label mapping (original→compressed known-only or otherwise), exactly the three classes {17, 22, 32} map to `unknown_class_index = 31`; the compressed known indices occupy 0–30 and can never collide with 31, and no fallback/remap can inflate the unknown bucket beyond the literal class counts. So **the documented protocol on current data yields ~8.9k/9.1k unknowns, period.**

## 3. Finding 2 — Archived protoids_v1 open-set counts

From `experiments/results/protoids_v1/open_set_results.json` (validation) and `open_set_test_results.json` (test):

| Metric | Validation | Test |
|--------|-----------|------|
| known_samples_correctly_accepted | 1,051,123 | 1,050,552 |
| known_samples_rejected_as_unknown | 1,593 | 1,619 |
| **known total (implied)** | **1,052,716** | **1,052,171** |
| unknown_samples_correctly_rejected | 7,343 | 7,453 |
| unknown_samples_incorrectly_accepted | 116,792 | 117,227 |
| **unknown total (implied)** | **124,135** | **124,680** |
| **partition sum** | **1,176,851** | **1,176,851** |

Internal arithmetic checks out exactly:
- Partition sums equal the full split size in both splits (1,176,851).
- FAR = 116,792 / 124,135 = 0.94084 ✓ matches archived `far` 0.94084.
- KRR = 1,593 / 1,052,716 = 0.001513 ✓ matches archived `krr` 0.001513.
- Test-side equivalents likewise reproduce (0.9402× and 0.00154×).

So the archived JSONs are **internally consistent**, but they encode an unknown population of:

- **124,135 val unknowns (10.548% of validation)**
- **124,680 test unknowns (10.595% of test)**

## 4. Finding 3 — The discrepancy

| | Actual (documented protocol, current data) | Archived protoids_v1 | Ratio |
|---|---|---|---|
| Val unknowns | 8,936 (0.759%) | 124,135 (10.548%) | ≈ 13.9× |
| Test unknowns | 9,072 (0.771%) | 124,680 (10.595%) | ≈ 13.7× |

The archived unknown counts are roughly **14× larger** than what the documented 3-class withholding produces on the same splits, and the archived unknown share (~10.6%) is ~14× the actual withheld-class share (~0.76%).

## 5. Why the archived counts cannot be reconstructed from current artifacts

1. **No class-subset explanation on current data.** Earlier subset-sum style checks (stdlib CSV, no pandas) found no count-threshold grouping (e.g., count < 30k ≈ 144k–145k; count < 8k ≈ 40k) and no exclude-top-K grouping equal to 124,135 or 124,680 on the current class distribution. So the archived unknowns are not "all classes below a count cutoff" or "everything except the top-K classes" of this dataset.
2. **No mapping/collision explanation.** With 31 known classes compressed to indices 0–30 and `unknown_class_index = 31`, no known-class sample can be bucketed as unknown by index collision, and the three withheld classes contribute exactly their literal counts (~8.9k/9.1k). The math caps unknowns at ~9k under the documented protocol.
3. **`experiments/experiment_log.json` entry `protoids_v1_1789661486` cites the same three withheld classes and `num_classes: 32`.** Yet its own open-set JSONs encode a ~10.6% unknown population. On current data, 3-class withholding and a ~10.6% unknown population are mutually contradictory — the experiment's own log and its own result JSONs do not agree.
4. **No preserving artifact exists.** `experiments/processed/` holds only `smoke_test*` memmaps (no protoids_v1 data); there is no git history; `model.pth`/`prototypes.npy`/`threshold.npy` exist but torch is not installed so the checkpoint cannot be inspected for its `num_classes`/`unknown_class_index`; no evaluation log records which samples were assigned to `unknown_class_index`.

**Origin of the archived 124,135 / 124,680 unknown counts: not recoverable from static artifacts.**

## 6. Verdict — metric-reporting bug vs. genuine evaluation-data difference

**Indeterminable.** Both candidate explanations remain possible and neither can be confirmed or refuted without re-running the pipeline (blocked: torch/numpy/pandas/sklearn missing) or historical state (blocked: no git history, no processed memmaps, unloadable checkpoint):

- **Genuine different data/state:** protoids_v1 may have run with a broader/withheld class set, a minority-count threshold, a different label mapping, or a different data version such that ~10.6% of val/test landed in `unknown_class_index`. Consistent with the log/JSON contradiction above.
- **Metric-reporting bug:** `tp + fn` equals the true-unknown count only if the unknown population was built from `label == unknown_class_index` (as in current `evaluate_open_set`); a historical variant that bucketed by predicted-unknown, by a mis-assigned `unknown_class_index`, or by a different population could inflate tp+fn to ~124k while still summing cleanly to the split total.

The archives prove internal arithmetic consistency only; they do not prove the unknown population meaning.

## 7. Comparability verdict

**Archived protoids_v1 open-set results and current-protocol results are not directly comparable.**

- Archived unknown population: ~124k/split (~10.6%) — a much harder open-set problem.
- Current documented-protocol unknown population: ~9k/split (~0.76%).
- Any comparison of archived FAR (0.94084), KRR (0.001513), AUC-ROC (0.94353), or known_accuracy (0.8182) against a regenerated current-protocol number would compare different detection tasks. Do not do it without first reconciling the unknown population.

## 8. Additional provenance caveat — `known_accuracy` definition

Archived `known_accuracy` is 0.8182039590038463 (val) and 0.8171646905626756 (test), but it is **not derivable from the archived count fields**: `known_accepted / known_total` = 1,051,123 / 1,052,716 = 0.99849 (val) and 1,050,552 / 1,052,171 = 0.99846 (test). The archived field therefore uses a non-standard definition (most plausibly per-class correctness among known samples). It is documented here as a definitional caveat, not as evidence about the unknown-count origin.

## 9. Defensible historical results

- Archived open-set count/FAR/KRR/AUC-ROC values are internally consistent and exactly self-reproducing from the archived counts; they are trustworthy as **self-consistent arithmetic on whatever unknown population protoids_v1 actually used**.
- That population is unverifiable; its size (~124k/split) conflicts with the documented protocol (~9k/split) on current data.
- **Do not** silently correct the archived JSONs. **Do not** report them as current-protocol results. **Do not** compare them to regenerated current-protocol numbers without reconciling the unknown population first.
- `closed_set` accuracy 0.9781 (Task 2 provenance finding): already adjudicated — not open-set-valid, not reproducible from current code/artifacts, incompatible with this experiment's own open-set results. Unaffected by this report.

## 10. Minimum steps to reproducibility (read-only-safe; execute only after environment restoration)

1. Restore runtime dependencies: torch, numpy, pandas, sklearn (currently absent — pipeline cannot run or checkpoints be loaded in this environment).
2. Regenerate processed memmaps with the current CICIoT23 CSVs under the documented protocol: withhold {MITM-ArpSpoofing, VulnerabilityScan, DictionaryBruteForce} first → fit StandardScaler on known-only training data → 90th-percentile threshold on known validation samples → freeze for test.
3. Re-run a protoids_v1-equivalent open-set training/evaluation preserving the protocol; record regenerated unknown counts (expected: 8,936 val / 9,072 test).
4. Compare regenerated counts against archived (124,135 / 124,680): match ⇒ archived results reproducible under the current protocol; mismatch ⇒ archived results stem from a different historical state — document origin unknown, do not correct.
5. Threshold sensitivity analysis is explicitly deferred by the user — do not begin it without confirmation.

## 11. Evidence inventory (files consulted, read-only)

- `experiments/results/protoids_v1/open_set_results.json`
- `experiments/results/protoids_v1/open_set_test_results.json`
- `experiments/results/protoids_v1/ciciot_label_mapping.json` (overwritten compressed mapping; original not recoverable here)
- `experiments/results/protoids_v1/training_history.json`
- `experiments/experiment_log.json` (protoids_v1_1789661486 entry)
- `experiments/results/baselines/ciciot_label_mapping.json` (original 34-class mapping)
- `experiments/results/protoids_v1/ciciot_feature_manifest.json`
- `src/protoids/dataset.py` (create_data_loaders; Pass 3 maps withheld val/test rows to unknown_class_index)
- `src/protoids/train_protoids.py` (evaluate_open_set; tp+fn = true-unknown count)
- `src/protoids/training.py`, `src/protoids/protoids_model.py`
- `experiments/processed/` (only smoke_test* memmaps; no protoids_v1 data)
- `experiments/models/protoids_v1/model.pth, prototypes.npy, threshold.npy` (unloadable — no torch)
- `reports/dataset_forensic_report.md` (§2.10 cross-split consistency; §5 class tiers)
- `HANDOVER.md`, `FINAL_STATUS.md`, `SOLUTION_SUMMARY.md`, `analyze_threshold.py` (all document identical 3-class withholding)
- `CICIOT23/{train,validation,test}/*.csv` (read-only label counts)

---

**Bottom line:** The archived protoids_v1 open-set unknown counts (~124k/split) cannot be produced by the documented 3-class withholding protocol on the current CICIO23 data (~9k/split). Their origin — different historical data/state vs. a metric-reporting bug — is indeterminable from read-only static evidence. The archived and current-protocol unknown populations (~14× apart) are not comparable; archived results should be treated as historical/legacy with a provenance caveat, and reproducibility requires restoring dependencies, regenerating memmaps, re-running under the documented protocol, and comparing counts before any correction or comparison.
