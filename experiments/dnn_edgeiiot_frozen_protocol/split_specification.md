# Task 6C Phase 4 — Split Specification (DNN-EdgeIIoT ProtoIDS)

**Project:** ProtoIDS — Prototype-Based Open-Set Intrusion Detection for IoT Networks (B.Tech capstone)
**Task:** Task 6C — Frozen open-set experimental protocol for DNN-EdgeIIoT (DESIGN AND VERIFICATION ONLY)
**Phase:** 4 of 8 — Split specification
**Status:** FROZEN — design-only specification. No splitting performed, no partition files generated.
**Date:** 2026-12-06
**Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` (SHA-256 `1d3ef6c7…46cb5`)
**Depends on:** Phase 3 duplicate grouping (group ID keyed on retained features only, deterministic, seed-independent)

---

## 1. Primary split methodology (FROZEN)

| Element | Specification |
|---|---|
| **Method** | Group-aware stratified split keyed on the duplicate-group ID (Phase 3). All members of a duplicate group go to the same partition; zero duplicate-group IDs shared across partitions. |
| **Ratios** | train 70% / validation 15% / test 15% of **known-class** samples (group-level), stratified by class |
| **Seed** | Fixed seed 42, recorded in manifest; no re-seeding |
| **Stratification key** | `Attack_type` class (15 categories) |
| **Known-class samples** | Split 70/15/15 group-level stratified by class |
| **Unknown (withheld) samples** | Excluded from training entirely; 15% validation / 15% test of withheld-class samples (group-level stratified within each withheld family) |
| **Cross-partition duplicate overlap** | Zero (hard invariant, enforced and reported) |

### What "70/15/15 of known-class samples" means concretely (Protocol A example)

For each known class c with `n_c` total samples (after assigning full duplicate groups):
- train_c ≈ 0.70 · n_c, val_c ≈ 0.15 · n_c, test_c ≈ 0.15 · n_c (group-aware, so exact integers follow from whole-group allocation)
- Unknown class Uploading: train = 0 samples; val ≈ 0.15 · 37,634 ≈ 5,645; test ≈ 5,645

Approximate known-class split (Protocol A), illustrative only (to be recomputed exactly at implementation):

| Known class | Total | Train (~70%) | Val (~15%) | Test (~15%) |
|---|---|---|---|---|
| Normal | 1,615,643 | ~1,130,950 | ~242,346 | ~242,346 |
| DDoS_UDP | 121,568 | ~85,098 | ~18,235 | ~18,235 |
| DDoS_ICMP | 116,436 | ~81,505 | ~17,465 | ~17,465 |
| SQL_injection | 51,203 | ~35,842 | ~7,680 | ~7,680 |
| Password | 50,153 | ~35,107 | ~7,523 | ~7,523 |
| Vulnerability_scanner | 50,110 | ~35,077 | ~7,516 | ~7,516 |
| DDoS_TCP | 50,062 | ~35,043 | ~7,509 | ~7,509 |
| DDoS_HTTP | 49,911 | ~34,938 | ~7,487 | ~7,487 |
| Backdoor | 24,862 | ~17,403 | ~3,729 | ~3,729 |
| Port_Scanning | 22,564 | ~15,795 | ~3,385 | ~3,385 |
| XSS | 15,915 | ~11,141 | ~2,387 | ~2,387 |
| Ransomware | 10,925 | ~7,648 | ~1,639 | ~1,639 |
| Uploading (unknown) | 37,634 | **0** (train-excluded) | ~5,645 (val) | ~5,645 (test) |

Protocol B known-class split (Normal + DDoS_UDP + DDoS_ICMP + SQL_injection + Password + Vulnerability_scanner + DDoS_TCP + DDoS_HTTP) follows the same 70/15/15 rule; its five withheld families (Uploading, Backdoor, Port_Scanning, XSS, Ransomware) contribute ~16,785 aggregate unknown validation/test samples.

---

## 2. Why group-aware stratified (design rationale)

- **Duplicate flows** (819 within-chunk + ≥807 cross-chunk lower bound, Task 6B) and time-correlated attack campaigns mean a naive random split can place near-identical flows across partitions, letting the model memorize rather than generalize — inflating KRR/FAR. Group-aware splitting directly mitigates this.
- **Stratification by class** preserves the severe class imbalance (Normal 72.8%) within each partition, so validation/test KRR and FAR are computed over representative known/unknown populations.
- **Fixed seed 42** makes the split reproducible; recorded in the manifest and logged at implementation time.

---

## 3. What is explicitly NOT done in this phase

- No partition files are generated.
- No rows are assigned to train/validation/test.
- No scaler or encoder is fitted.
- No threshold is calibrated.
- No model is trained or evaluated.
- No data is modified, deleted, or rewritten.

---

## 4. Guardrails (pre-registered, frozen)

1. Duplicate-group ID computed only over retained features (`tcp.len`, `http.content_length`, `mqtt.hdrflags`) — never over labels, identifiers, or timestamps.
2. All members of a duplicate group assigned to the same partition.
3. Zero duplicate-group IDs shared across train/validation/test (post-split check; report violation as a hard failure).
4. Unknown (withheld) samples never enter training; validation/test only.
5. Stratification by `Attack_type`; seed 42 fixed and recorded.
6. Ratios 70/15/15 of known-class samples applied group-level.
7. Split specification recorded before any metrics are seen (no data-driven re-splitting).

---

## 5. Alternatives evaluated (documented, not adopted)

- **Simple stratified random:** simpler but does not separate duplicates/campaigns — rejected as primary; acceptable only as a sensitivity baseline if duplicate-group separation is added.
- **Time-aware split:** conditional on `frame.time` parseability/continuity verification (not yet done); explicitly a **secondary candidate** for a future robustness experiment, not part of this frozen protocol.

---

## 6. Verification checklist (design-only)

| Check | Status |
|---|---|
| Method = group-aware stratified keyed on Phase-3 duplicate-group ID | FROZEN |
| Ratios train/val/test = 70/15/15 of known-class samples | FROZEN |
| Seed = 42, fixed and recorded | FROZEN |
| Stratification by Attack_type class | FROZEN |
| Unknown samples train-excluded; val/test only | FROZEN |
| Zero cross-partition duplicate-group overlap (enforced + reported) | FROZEN |
| No partition files generated in this phase | FROZEN |
| No scaler/encoder fitted, no threshold calibrated in this phase | FROZEN |
| Source CSV bitwise-identical; no modification | FROZEN |

**Stopping rule:** Design-only. No splitting is performed and no data file is created or modified. Proceed to Phase 5 (preprocessing specification).
