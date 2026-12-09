# Task 6C Phase 3 — Duplicate Grouping Specification (DNN-EdgeIIoT ProtoIDS)

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C — Frozen open-set experimental protocol for DNN-EdgeIIoT (DESIGN AND VERIFICATION ONLY)
**Phase:** 3 of 8 — Duplicate grouping specification
**Status:** FROZEN — design-only specification. No implementation, no deletion, no splitting performed.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` (2,219,201 rows × 63 columns, SHA-256 `1d3ef6c7…46cb5`)
**Source of truth:** `experiments/dnn_edgeiiot_protocol_design/duplicate_handling_strategy.md` (Task 6B Phase 3)

---

## 1. Verified findings (from Task 6B audit, read-only)

| Finding | Value | Source |
|---|---|---|
| Exact within-chunk duplicates | 819 rows (chunksize 100,000) | Task 6B Phase 3 audit |
| Cross-chunk duplicates | ≥807 rows (lower bound; 2M-entry hash cap hit; true count higher) | Task 6B Phase 3 audit |
| Total duplicate count | Unknown without a second full pass | Task 6B Phase 3 audit |
| Conflicting-label duplicates | Not yet audited (read-only data-quality check pending) | Task 6B open question |

> These duplicates are exact or near-exact repeated flow records. Random splitting could place members of the same duplicate group into different partitions, letting the encoder memorize flows that appear in both training and test — inflating KRR/FAR. Group-aware splitting (all members of a duplicate group to one partition, zero cross-partition overlap) directly mitigates this.

---

## 2. Decision: grouping key

A duplicate-group ID is computed per row as a **deterministic hash of the selected feature columns only** (`tcp.len`, `http.content_length`, `mqtt.hdrflags` — the three retained features from Phase 1), using a stable, seed-independent hash function (e.g. SHA-256 of the concatenated, canonicalized float32 string representations).

### Rationale
- **Feature columns only**: never include `Attack_type`, `Attack_label`, row index, timestamp, or any identifier column in the grouping key. Including labels would leak supervision into the grouping and bias stratification; including identifiers/indexes would make every row its own group and defeat dedup-awareness.
- **Deterministic & seed-independent**: the same CSV always yields the same group IDs across runs and machines; no randomness in grouping.
- **Based on retained features only**: if the feature set is ever revised, the grouping key is recomputed over the new retained set and recorded in the manifest.

### Handling of missing / non-finite values in grouping columns
All three retained features are numeric flow measurements with 0 missing / 0 inf (verified in Task 6A canonical form). Before hashing, each value is canonicalized to a fixed-precision float32 string so that `-0.0` and `0.0` hash identically and NaN (should not occur) maps to a fixed sentinel. This is documented but not executed here.

---

## 3. Duplicate policy (FROZEN)

| Rule | Specification |
|---|---|
| **No deletion or rewriting** | No record is ever deleted, dropped, or rewritten. The source CSV remains bitwise identical. |
| **Group-aware assignment** | Every row receives a duplicate-group ID; all members of a group are assigned to the same partition (train / validation / test / unknown-excluded). |
| **Zero cross-partition overlap** | No duplicate-group ID may appear in more than one partition. Enforced and reported as a hard post-split check. |
| **Report per-partition statistics** | Group count, row count, max group size, and number of groups spanning each partition — reported for train, validation, test. |
| **Conflicting-label duplicates** | Identical features but different `Attack_type` are flagged as a read-only data-quality audit; they are **not** silently relabeled, dropped, or used to alter labels. |
| **Unknown samples excluded from grouping-driven train** | Withheld-unknown samples never enter training regardless of group membership; they appear only in validation/test. |

---

## 4. Relationship to splitting (Phase 4)

The split specification freezes group-aware stratified splitting keyed on this duplicate-group ID. This Phase-3 specification defines **only** how groups are formed and the invariants they must satisfy; Phase 4 defines how groups are allocated to partitions. The two must be read together:

- Phase 3: group ID computation, no deletion, zero cross-partition overlap as an invariant.
- Phase 4: stratified allocation of whole groups to train/validation/test at 70/15/15 with seed 42.

---

## 5. Verification checklist (design-only)

| Check | Status |
|---|---|
| Grouping key uses retained features only (no labels/identifiers/indexes) | FROZEN |
| Hash function deterministic and seed-independent | FROZEN |
| No record deletion or rewriting | FROZEN |
| Zero cross-partition duplicate-group overlap (enforced + reported) | FROZEN |
| Missing/non-finite canonicalization documented | FROZEN |
| Conflicting-label duplicates flagged, not silently relabeled | FROZEN |
| Source CSV bitwise-identical; no modification | FROZEN |
| No grouping actually computed on data in this phase | FROZEN |

**Stopping rule:** This phase produces documentation only. No duplicate grouping is computed, no file is written or rewritten, and no data is partitioned. The next phase (Phase 4 split specification) builds on this grouping design and also remains design-only.
