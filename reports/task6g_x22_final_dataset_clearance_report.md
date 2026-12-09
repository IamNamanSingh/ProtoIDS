# Task 6G-X22 — Final Dataset Clearance and Experiment Authorization Audit

**Task:** 6G-X22 (final dataset clearance and experiment authorization audit for X-IIoTID and UNSW-NB15)  
**Status:** COMPLETE — read-only investigation and specification; STOPPED after X22 awaiting explicit user approval  
**Date:** 2026-12-08  
**Deliverables dir:** `experiments/protoids_task6g_x22_final_dataset_clearance/` (12 files incl. `output_hashes.json`)  
**Report:** this file

---

## 1. Scope, constraints, and what was NOT done

Read-only investigation and specification only, plus one authorized-acquisition attempt that was blocked by authentication. **None of the following was performed:** partition creation, model training, inference, threshold calibration, test-set evaluation, prototype initialization, dataset modification/cleanup, ProtoIDS source/config changes, CICIoT2023 access, existing-artifact deletion, git commits/pushes. No imputer/scaler/encoder was fitted or persisted. No records removed or modified. No dataset partition exists as a result of this task.

CICIoT2023 remains frozen and untouched.

Authorized acquisition was attempted for the verified public UNSW-NB15 release but the authoritative UNSW SharePoint URL returned **HTTP 403 (auth/SAML required)**; no files were downloaded. No download was attempted for X-IIoTID (already acquired in X19).

Disk headroom: C: free ≈ 30.6 GB vs. 30 GB floor (~0.6 GB headroom), so no large download was feasible in any case.

---

## 2. X-IIoTID provenance and license — UNRESOLVED

| Question | Finding |
|---|---|
| Authoritative publisher-hosted release? | None located. Sources are Kaggle mirror, GitHub author repo, and an AARNet CloudStor author link. |
| Original publication / source | Kaggle `https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset`; authors Muna Al-Hawawreh, Elena Sitnikova, Neda Aboutorab; paper "X-IIoTID: A Connectivity-Agnostic and Device-Agnostic Intrusion Data Set for Industrial Internet of Things"; author repo `github.com/Alhawawreh/X-IIoTID`. |
| Applicable license / academic permission | **Unknown.** Kaggle license unknown; GitHub author repo has no LICENSE file, no releases/assets, no institution named; AARNet CloudStor author link unreachable (HTTP 000). |
| Can the Kaggle copy be used for academic research? | Cannot be confirmed from available sources. |
| Authoritative version available for download? | No publisher-hosted release located; the only author-hosted link (CloudStor) is unreachable. |

**Licensing is unresolved.** Per X22 instruction ("if licensing remains unresolved, mark the dataset BLOCKED pending clarification") and Section 7 ("a dataset with unresolved usage permissions must not be cleared merely because its data files are technically readable"), X-IIoTID cannot be cleared.

Local files preserved unmodified (archive `x-iiotid.zip` integrity PASS; 820,834 rows × 59 predictors).

---

## 3. X-IIoTID duplicate-group analysis (read-only over parquet)

| Measure | Value |
|---|---|
| Total rows | 820,834 |
| Predictor columns | 59 |
| Unique predictor vectors | 701,145 |
| Repeated groups (size > 1) | 25,992 |
| Repeated rows beyond first | 119,689 (14.58%) |
| Rows contained in repeated groups | 145,681 |
| Largest duplicate group | 2,759 rows (0.336% of rows) |
| Groups exceeding 0.1% of rows (820 rows) | 53 |
| Conflicting-label groups | 4 groups = 8 observations (all three label levels) |

Class2 distribution within repeated groups: RDOS 64,201; Reconnaissance 42,159; Normal 27,441; Weaponization 6,377; Lateral _movement 5,439; Tampering 35; C&C 17; Exploitation 10; Exfiltration 2.

- Identical predictor vectors with conflicting labels: **yes** (4 groups / 8 observations); preserved as irreducible label noise, not repaired.
- Grouping by predictor-vector hash creating excessively large groups: largest group is 2,759 (0.336%) — notable concentration but does not dominate; no single group controls the split.
- Defensible alternative grouping strategy: **none** — no native semantic group key exists; predictor-vector co-location remains the strongest available leak-control control, paired with stratified group-weighted splitting.

---

## 4. X-IIoTID preprocessing finalization (policy only, no fitting)

| Item | Treatment |
|---|---|
| Class-dependent missingness | MNAR-ish from sentinel null conversion (empty, ?, -, #DIV/0!); preserved as nulls (primary policy); not dropna |
| Missing-value indicators | Optional sensitivity experiment only; fit-on-known-train discipline |
| Feature exclusion / imputation | Exclude 2 constant + 3 detector-output + metadata → 54 leakage-safe predictors; imputer (if needed) fit on known-train only |
| 25 negative cells | Retained as-is; not declared valid; not silently repaired; chosen handling fit on known-train only |
| Duplicate vectors | Retained in release; co-located in splits; 8 conflicts preserved |
| 54 selected predictors | Locked as leakage-safe set |
| Weaponization | Withheld unknown, test-only; excluded from train/scaler/prototype/val/threshold |

Risks documented: missingness carries class information (crypto-ransomware/Fake_notification lack metrics → excluded); repeated vectors can shortcut detection if split across partitions (co-location mitigates); distribution shift possible between preserved-null train and complete test inputs.

---

## 5. UNSW-NB15 authoritative reacquisition (attempted, blocked by auth)

- **Authoritative source located:** UNSW Sydney / UNSW Research (Nour Moustafa, UNSW Canberra; Jill Slay), `research.unsw.edu.au/projects/unsw-nb15-dataset` (HTTP 200).
- **Official release terms:** "Free use of the UNSW-NB15 dataset for academic research purposes is hereby granted in perpetuity." Academic use **PERMITTED**; cite five specified papers; commercial use needs author agreement.
- **Authoritative download:** UNSW SharePoint URL recorded; `curl` returned **HTTP 403 Forbidden** (auth/SAML required). **Download NOT performed; no files added.**
- **Local files:** Kaggle mirror (uploader dhoogla), mirror license/download URL not captured, mirror license **unverified**. Row counts match authoritative release (175,341 / 82,332) — strong but not conclusive evidence of byte-identity.
- **Comparison:** cannot determine whether differences are formatting-only or substantive without the authoritative download; byte-identity **unconfirmed**.

Per instruction, the Kaggle mirror is **not** silently treated as verified.

---

## 6. UNSW-NB15 final overlap policy (reconfirmed)

- **Shared hashes:** 1,571 unique; 48,549 train rows (27.69%) / 18,596 test rows (22.59%); **0 label mismatches** — near-duplicate leakage, not label noise.
- **Within-train duplicates beyond first:** 78,519 (44.78%); **within-test:** 32,361 (39.30%); deduped-unique test = 49,971.
- **Training-side duplicates:** excluded at experiment time — remove cross-split-overlap rows, then remove ALL remaining DoS (8,319 → **118,473 known-only train rows**), then dedupe within train. Zero DoS in train/scaler/prototype/val/threshold.
- **Official test split:** locked and closed (82,332); consumed exactly once; raw (82,332) AND deduped-unique-test (49,971) metrics reported.
- **Worms:** excluded (130 train / 44 test; n<500 floor).
- **Validation:** stratified val carved from cleaned known-only train (fixed seed); test never contaminated; threshold never fit on test.

Policy specified only — no cleaned dataset created.

---

## 7. Final experiment specifications

Both datasets use the ProtoIDS reference method (encoder → L2-normalized 32-D embedding, 3 L2 prototypes/known class, cosine distance, min-over-prototypes class distance, logits = −16×D_c, CE + 0.1·compactness, unknown class index 31 withheld, frozen threshold from known-val 90th-percentile min-distance, KRR/FAR metrics, val gate KRR < 0.100000 and FAR ≤ frozen 0.0139884, stop-before-test rule).

- **X-IIoTID:** 54 features; class2; known = Normal/RDOS/Reconnaissance/Lateral_movement/Exfiltration/Tampering/C&C/Exploitation; unknown = Weaponization (test-only); predictor-vector co-location + fixed seed + 70/15/15 group-weighted split; fit on known-train only; locked test once.
- **UNSW-NB15:** 34 features; known = Normal/Generic/Exploits/Fuzzers/Reconnaissance/Analysis/Backdoor/Shellcode; unknown = DoS; overlap + all-DoS removed + dedupe → 118,473 known-only train; predefined test closed; stratified val; same threshold/gate/metrics; license-conditioned re-download before non-read-only use.

---

## 8. Final clearance verdicts (one per dataset)

| Dataset | Verdict | Basis |
|---|---|---|
| **X-IIoTID** | **BLOCKED** | Usage license unresolved (Kaggle unknown; author repo no LICENSE; CloudStor unreachable; no publisher-hosted release). Files readable but not clearable without license confirmation. |
| **UNSW-NB15** | **CLEARED WITH DOCUMENTED LIMITATIONS** | Academic usage permission verified by authoritative publisher (in perpetuity). Limitations: local files from unverified Kaggle mirror; byte-identity to authoritative release unconfirmable (SharePoint 403); mirror license unverified. Condition: re-download from authoritative SharePoint, capture URL+license, confirm match before non-read-only use. |
| **CICIoT2023 reference** | READY FOR EXPERIMENT (Task 5 baseline, frozen) | Not part of X22 execution; frozen and untouched. |

**X-IIoTID cannot be cleared merely because its files are technically readable — its usage permissions are unresolved.**

---

## 9. Deliverables and hash verification

All 11 deliverables plus this report are listed with SHA-256 hashes in `experiments/protoids_task6g_x22_final_dataset_clearance/output_hashes.json` (the manifest excludes itself). Every JSON deliverable was validated to parse, and every stored hash was recomputed and matched.

Deliverables:
1. `xiiotid_provenance_and_license.json`
2. `xiiotid_duplicate_group_distribution.csv`
3. `xiiotid_duplicate_label_conflicts.json`
4. `xiiotid_final_preprocessing_protocol.json`
5. `unsw_authoritative_source_verification.json`
6. `unsw_authoritative_download_inventory.csv`
7. `unsw_authoritative_vs_mirror_comparison.json`
8. `unsw_final_overlap_policy.json`
9. `xiiotid_final_experiment_protocol.json`
10. `unsw_final_experiment_protocol.json`
11. `final_dataset_clearance_matrix.csv`
12. `output_hashes.json` (SHA-256 manifest)

Report: `reports/task6g_x22_final_dataset_clearance_report.md` (this file)

---

## 10. Stop condition

**STOP after X22.** Await explicit user approval before any X23 experiment execution (no partition creation, training, inference, calibration, prototype initialization, or source/config modification).

Hashes: see `experiments/protoids_task6g_x22_final_dataset_clearance/output_hashes.json`.
