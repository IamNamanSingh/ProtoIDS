# Task 6B Phase 5 — Split Design & Leakage Prevention (DNN-EdgeIIoT)

**Status:** Design only — read-only. No splits generated.
**Source of truth:** Task 6A audit (2,219,201 rows × 63 columns; `frame.time` present; duplicates 819 within-chunk + ≥807 cross-chunk lower bound).

## 1. Why split design matters here

The dataset is fully labeled and contains no pre-existing train/validation/test split. A naive stratified random split risks overestimating generalization because:

- **Duplicate/near-duplicate flows:** 819 exact within-chunk duplicates and ≥807 cross-chunk duplicates (lower bound) exist; if the same flow lands in both training and test, the model is effectively tested on training data.
- **Campaign/time correlation:** `frame.time` is a per-packet timestamp. Attack campaigns (e.g. a scanning wave, a brute-force burst) occupy contiguous time windows; a random split scatters one campaign across partitions, letting the model learn campaign timing rather than attack semantics.
- **Host/identity correlation:** Source/destination IPs, ports, MQTT topics, and Modbus IDs are identifiers (to be dropped as features) but their *presence* still means some rows are more "similar" to each other than random sampling respects — host-specific behavior could leak across partitions even after feature dropping if splits ignore grouping.

## 2. Split methodologies evaluated

### 2.1 Stratified random splitting (baseline option)

- **Mechanism:** sample rows so each partition preserves the `Attack_type` class distribution (strata = 15 classes; known-class strata for training after withholding).
- **Random seed:** fixed (e.g. 42, matching the CICIoT2023 ProtoIDS seed) and recorded in the manifest.
- **Ratios (suggested):** train 70% / validation 15% / test 15% of known-class samples, applied within each known-class stratum; unknown (withheld) samples go only to validation and test.
- **Advantages:** simple, preserves class proportions, easy to reproduce with a recorded seed.
- **Disadvantages:** does **not** separate duplicate groups, campaigns, or hosts; high risk of near-identical flows across partitions → inflated KRR/FAR.
- **Verdict:** acceptable only as a sensitivity baseline, **not** as the primary split, and only if combined with duplicate-group separation (see 2.3).

### 2.2 Group-aware splitting (recommended primary)

- **Grouping key:** duplicate-group ID (stable hash of the selected feature columns; see Phase 3) — all rows sharing an identical feature vector assigned to the same partition.
- **Secondary grouping (optional, if verified reliable):** campaign/session identifier derived from `frame.time` windows (e.g. 5-minute tumbling windows) or 5-tuple flow identity — all rows in a window/flow to the same partition. Requires verification that `frame.time` is parseable and monotonic enough to define windows (content verified only as timestamp-like samples; domain confirmation needed).
- **Ratios (suggested):** train 70% / validation 15% / test 15% at group level, stratified by the majority class within each group.
- **Advantages:** prevents duplicate-flow and campaign leakage across partitions; more honest generalization estimate.
- **Disadvantages:** groups are imbalanced in size (large Normal telemetry groups vs small attack groups); stratum counts at group level may be too small for rare families → may need minimum-group-size filter.
- **Verdict:** recommended as the primary methodology, paired with duplicate reporting.

### 2.3 Time-aware splitting (conditional)

- **Mechanism:** sort by `frame.time`; train on earliest window, validation on middle, test on latest (no future data in training).
- **Applicability:** conditional on verifying that `frame.time` is complete, parseable, and sufficiently spaced (Task 6A showed timestamp-like values but did not verify continuity or parseability across all rows).
- **Advantages:** realistic deployment scenario (train on past, detect on future); eliminates campaign leakage entirely if campaigns are time-localized.
- **Disadvantages:** class distribution drifts across time (Normal/attack mix may change); rare families may appear in only one window → empty strata; reduces effective sample sizes.
- **Verdict:** candidate for a secondary robustness experiment; requires `frame-time` verification first. Not selected as primary without verification.

## 3. Recommended split specification (design, not implemented)

| Item | Specification |
|---|---|
| Primary method | Group-aware stratified splitting (duplicate-group ID as group key) |
| Stratification | By `Attack_type` within known classes for training; class proportions preserved per partition |
| Suggested ratios | Train 70% / Validation 15% / Test 15% of known-class samples (group-level) |
| Random seed | Fixed (e.g. 42), recorded in `design_manifest.json`; used for group-to-partition assignment |
| Unknown (withheld) samples | Excluded from training; distributed to validation and test only (per chosen open-set protocol) |
| Minimum group size | Groups smaller than N rows (e.g. N=1) assigned deterministically; record how singleton groups handled |
| Cross-partition duplicate check | After splitting, verify zero duplicate-group IDs shared between any two partitions (report count if violated) |
| Identifier/scaler fit | `StandardScaler` fitted **only** on known-class training samples; never on validation/test/unknown |
| Categorical encoder fit | Any encoder (one-hot/label) fitted **only** on known-class training samples; transform applied identically to validation/test |
| Unknown-label handling | Unknown-class label = N_known (e.g. index 9 for Protocol A); excluded from supervised loss via known-mask (consistent with `src/protoids/training.py`); counted separately for KRR/FAR |

## 4. Leakage-prevention checklist (for the future implementation)

| Check | Rule |
|---|---|
| Feature selection | No selection statistic (variance, correlation, mutual information) computed on validation/test data — training partition only |
| Scaler fitting | Fitted on known training data only (after withholding); validation/test transformed with the fitted scaler; unknown samples transformed the same way but never influence fit |
| Categorical encoding | Encoder fitted on known training data only; unknown categories in validation/test mapped to a reserved "unknown" code or dropped consistently |
| Threshold calibration | Threshold τ calibrated on **known-validation min distances** (90th percentile, per ProtoIDS convention) — unknown-validation distances never used to set τ |
| Duplicate groups | No duplicate-group ID shared across train/validation/test; verify post-split |
| Campaign/time | If time-aware variant used, no timestamp overlap between partitions; `frame.time` parseability verified first |
| Unknown in training loss | Unknown-class samples excluded from `compactness_loss` and `classification_loss` via known-mask (as in `src/protoids/training.py`) |
| Test-set closure | Test set consumed once and locked (per existing capstone convention); no threshold or prototype changes after test exposure |

## 5. Records to keep (experiment manifest)

- Split ratios and seed
- Grouping key definition (feature columns hashed for duplicate-group ID)
- Per-partition class counts (known + unknown)
- Per-partition duplicate-group counts and overlap check (must be zero)
- Scaler fit partition (known train only) + encoder fit partition
- Threshold calibration partition (known validation only)

None of the above is implemented in this task — it is a specification for a future, user-approved implementation phase.
