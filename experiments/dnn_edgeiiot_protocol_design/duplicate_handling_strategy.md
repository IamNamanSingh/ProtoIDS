# Task 6B Phase 3 — Duplicate Analysis & Handling Strategy (DNN-EdgeIIoT)

**Status:** Design only — read-only. No records deleted or rewritten.
**Source of truth:** Task 6A audit (`experiments/dnn_edgeiiot_initial_audit/verification_manifest.json`, `feature_statistics.csv`).

## 1. Verified duplicate findings

| Metric | Value | Notes |
|---|---|---|
| Exact within-chunk duplicates | 819 rows | Detected with `pd.DataFrame.duplicated(keep=False)` on chunks of 100,000 rows (Task 6A chunksize). |
| Cross-chunk duplicates detected | ≥807 rows | Lower bound only: Task 6A bounded the cross-chunk hash set at 2,000,000 unique rows; the cap was hit (`dup_cross_cap_hit = true`), so additional cross-chunk duplicates exist but were not counted. |
| Total duplicate rows | Unknown (lower bound 1,626) | The true cross-chunk count exceeds 807. A full exact count requires either a second bounded pass with a larger hash budget or a full-hash sort/merge — both memory-intensive on a 2.2M-row, ~1.13 GB file. |

## 2. What the duplicates may represent

| Hypothesis | Evidence | Implication |
|---|---|---|
| Legitimate repeated benign flows (e.g. periodic NTP/MQTT telemetry) | `Attack_label=0` dominates (72.8%); MQTT `Temperature_and_Humidity` telemetry repeats | Keeping one representative is reasonable; duplicates are not errors. |
| Attack traffic repeated across captures (e.g. repeated SQL-injection probes) | 14 attack families present; scanners/brute-force tools repeat payloads | Duplicates may be intrinsic to attack behavior; deduplication could remove attack signal. |
| Same feature vector, conflicting labels | Not yet verified | Must be checked: identical features with different `Attack_type` would indicate label noise or mislabeled rows. |

## 3. Duplicate-handling options considered

### Option 1: Remove all exact duplicate rows (keep first)
- Destroys the natural frequency of repeated flows; changes class priors (Normal is 72.8% partly due to telemetry repetition).
- Risk: silently alters the class distribution that the encoder and prototypes must model.
- **Not recommended** as a default for an IDS where flow frequency is signal.

### Option 2: Keep one representative per duplicate group (dedup)
- Same distributional impact as Option 1 but deterministic.
- Still discards legitimate repeated-traffic signal.
- **Not recommended** as a default without evidence that duplicates are artifacts.

### Option 3: Group duplicates during splitting (recommended)
- Assign all rows sharing an identical feature vector to the **same** partition (train/validation/test never split a duplicate group).
- Prevents near-identical rows from appearing across partitions, which would otherwise inflate generalization estimates (a form of near-duplicate leakage).
- Preserves the original row counts and class distribution in the full dataset.
- Requires computing a group ID per row (e.g. hash of selected feature columns) before splitting; group ID is a splitting aid, not a model feature.

### Option 4: Retain duplicates and document their effect
- Simplest; no data alteration.
- Risk: if duplicates are concentrated in one partition, cross-partition leakage is unmeasured.
- Acceptable only when combined with Option 3 (group-aware split) plus post-split duplicate-overlap reporting.

### Option 5: Remove only exact full-row duplicates with identical labels (keep duplicates with conflicting labels)
- Requires verifying the conflicting-label case first.
- More conservative than full dedup; still alters distribution.
- **Not recommended** as a default.

## 4. Recommended duplicate policy (not implemented here)

**Adopt a hybrid of Option 3 + Option 4:**

1. **Do not delete or rewrite any records.** The isolated CSV remains byte-for-byte unchanged.
2. **Compute a duplicate-group ID** for every row using a stable hash of the selected feature columns (after the feature set is fixed, e.g. the 8 Strategy A features). Rows with identical feature vectors share a group ID.
3. **During splitting (future Phase 5), enforce group-aware partitioning:** all members of a duplicate group go into the same partition. No duplicate group may straddle train/validation/test.
4. **Report duplicate statistics per partition:** number of groups, number of rows, group size distribution, and the fraction of each partition involved in any duplicate group. Report this in the experiment record — do not hide it.
5. **Investigate conflicting-label duplicates** as a separate data-quality audit (read-only): check whether any identical feature vector maps to more than one `Attack_type`. If found, flag those rows in documentation rather than silently relabeling or dropping them.

## 5. Memory-efficient method for exact duplicate counting (future implementation)

A full exact cross-chunk count on 2.2M rows is feasible but should avoid loading the whole file:

1. **First pass (chunked):** stream the CSV in 100k-row chunks; for each row compute a 64-bit hash of the selected feature columns; write `(hash, row_index)` to an on-disk table (e.g. Parquet or SQLite), not to RAM.
2. **Second pass:** sort/group by hash on disk; groups with count > 1 are duplicate groups; report group count, total duplicate rows, max group size, and cross-partition potential.
3. **Limitation:** hashing selected columns (not the full row) catches feature-vector duplicates, not full-row duplicates including labels — sufficient for the leakage concern (identical features across partitions), but full-row identity would require hashing all 63 columns.

If disk space or time constrains this, retain the bounded hash-set approach from Task 6A but raise the cap (e.g. 8M entries) and report the cap-hit status explicitly.

## 6. Why this matters for ProtoIDS

Prototype-based models learn class centroids in embedding space. If a near-identical flow appears in both training and validation/test:
- The encoder can "memorize" that flow rather than generalize the class.
- KRR/FAR measured on validation/test become over-optimistic because the model has effectively seen the test point.
- In open-set evaluation, withheld-unknown flows duplicated into known partitions would leak unknown-class information into training, invalidating the open-set premise.

Group-aware splitting directly mitigates this. This policy is a **design input** for the future split implementation; no splitting occurs in this task.
