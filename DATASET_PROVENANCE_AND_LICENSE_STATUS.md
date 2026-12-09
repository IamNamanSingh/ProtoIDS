# Dataset Provenance and License Status — ProtoIDS

**Authoritative status table for all datasets referenced by the project.** Single source of truth; consult before any dataset acquisition, cleaning, or experiment. `EXPERIMENT_STATUS.md` carries the per-task clearance matrix; this document carries the per-dataset provenance and license detail.

---

## 1. CICIoT2023 — Primary experiment (frozen reference)

| Field | Status |
|---|---|
| Role | Primary open-set experiment dataset |
| Classes | 31 known + 3 withheld unknown |
| License / permission | Resolved through Task 5 baseline (treated as internal capstone reference dataset) |
| Current state | READY FOR EXPERIMENT, FROZEN — untouched after Task 5; test set locked and consumed exactly once |
| Local artifacts | Frozen preprocessing reconstruction outputs under `experiments/reproducibility_2026_12_05/` (NOT tracked in git, ~3.2 GB) |
| Restrictions | Do not modify source/manifest/withheld splits; do not re-run training without explicit approval; do not delete historical artifacts |

Notes: Task 5B reconstructed preprocessing with all 21 validations PASS; counts match protocol exactly (train 5,449,718 known/0 unknown; val 1,176,851/8,936 unknown; test 1,176,851/9,072 unknown); scaler fitted known-only train (n_samples_seen_ = 5,449,718), no val/test leakage.

---

## 2. DNN-EdgeIIoT (Edge-IIoTset) — Secondary diagnostic

| Field | Status |
|---|---|
| Role | Secondary diagnostic exploration (NOT a second benchmark) |
| Classes | 12 known + unknown Uploading index 12 |
| License / permission | Resolved through Task 6F synthetic testing only |
| Current state | Implementation COMPLETE; 79/79 synthetic tests pass under `.venv_repro`; NO real training/evaluation performed |
| Restrictions | Do not run real training or test evaluation without explicit approval; do not present class-collapse diagnostics as a successful benchmark (four of 12 known classes showed zero F1 in one recorded validation diagnostic) |

Notes: Frozen Task 6E contract (3 features, 12 known classes 0–11, unknown Uploading index 12, 36 prototypes, dim 32, CE + 0.1×compactness, logits −16×D_c, seed 42). Implementation lives under `src/protoids/dnn_edgeiiot/` with tests under `tests/dnn_edgeiiot/`.

---

## 3. X-IIoTID — BLOCKED per X22; used anyway per Ashvin's decision (Dec 2026)

**Addendum (Ashvin):** the verdict below is Naman's X22 audit and is retained for the record. Ashvin rejected it: the dataset is treated as a normal public Kaggle release (train + publish, cite authors), no permission sought. It has since been downloaded (sha256 `7b9290057ee42e784da3c0d84b781815502c9205c74175c96374e71a5ffd98a0`), preprocessed (52 features) and run through multiseed + ablation — see `docs/RESULTS.md`. Note also that the authors' IEEE DataPort record lists the licence as Creative Commons Attribution (subscription-gated download), which the X22 audit did not credit.

| Field | Status |
|---|---|
| X22 verdict | **BLOCKED** — do not use for non-read-only work |
| Classes | 8 known (class2) + Weaponization withheld unknown |
| Source (locally acquired X19) | Kaggle `https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset` |
| Authors | Muna Al-Hawawreh, Elena Sitnikova, Neda Aboutorab |
| Paper | "X-IIoTID: A Connectivity-Agnostic and Device-Agnostic Intrusion Data Set for Industrial Internet of Things" |
| Author GitHub repo | `https://github.com/Alhawawreh/X-IIoTID` — public (README.md + paper PDF + dataset_file.txt), **NO LICENSE file, no releases/assets, no institution named** |
| Author CloudStor link | `https://cloudstor.aarnet.edu.au/plus/s/uCa6M7IDI1S8VrE` — unreachable (HTTP 000) |
| Publisher-hosted authoritative release | None located |
| Kaggle README / cleaning report | State the release is an "independent cleaned release, not an official author release"; Kaggle license unknown |
| Local files | Archive `x-iiotid.zip` integrity PASS; 820,834 rows × 59 predictors; version-1 source CSV SHA-256 pinned in `xiiotid_provenance_and_license.json` |
| Duplicate-group analysis | 701,145 unique predictor vectors / 820,834 rows; 119,689 repeated rows beyond first (14.58%); largest group 2,759 (0.336%); 4 conflicting-label groups = 8 observations preserved as label noise |
| Preprocessing policy | 54 leakage-safe predictors; predictor-vector co-location + fixed seed + 70/15/15 group-weighted split; Weaponization test-only withheld unknown |
| Unblock path | Obtain and record an explicit license from the author repository or publisher, or confirm the Kaggle mirror license terms |

**Finding:** usage license UNRESOLVED. Per X22 instruction ("if licensing remains unresolved, mark the dataset BLOCKED pending clarification") and Section 7 of the X22 report ("a dataset with unresolved usage permissions must not be cleared merely because its data files are technically readable"), X-IIoTID cannot be cleared. Files may be readable locally but that is not clearance.

---

## 4. UNSW-NB15 — CLEARED WITH DOCUMENTED LIMITATIONS

| Field | Status |
|---|---|
| X22 verdict | **CLEARED WITH DOCUMENTED LIMITATIONS** — conditional on re-acquisition + identity confirmation |
| Classes | 8 known + DoS withheld unknown |
| Authoritative publisher | UNSW Sydney (research.unsw.edu.au / UNSW Canberra; Nour Moustafa, Jill Slay) |
| Authoritative page | `https://research.unsw.edu.au/projects/unsw-nb15-dataset` (HTTP 200 verified) |
| Official release terms | "Free use of the UNSW-NB15 dataset for academic research purposes is hereby granted in perpetuity." Commercial use requires author agreement. Citation: five specified papers must be cited. |
| Academic use | **PERMITTED** by authoritative publisher |
| Authoritative download | UNSW SharePoint URL recorded; `curl` returned **HTTP 403 Forbidden** (auth/SAML required) — download NOT performed, no files added |
| Local files | Kaggle mirror (uploader dhoogla); mirror license / download URL NOT captured; mirror license **unverified** |
| Row counts | Local mirror matches authoritative stated counts (train 175,341 / test 82,332) — strong but NOT conclusive evidence of byte-identity |
| Byte-identity to authoritative release | **UNCONFIRMED** (SharePoint 403 prevents re-download/comparison) |
| Withheld classes | DoS unknown (train 12,264 / test 4,089); Worms excluded (n < 500 floor; train 130 / test 44) |
| Overlap | 1,571 shared hashes (48,549 train rows 27.69% / 18,596 test rows 22.59%); 0 label mismatches; near-duplicate leakage, not label noise |
| Within-train duplicates beyond first | 78,519 (44.78%); within-test 32,361 (39.30%); deduped-unique test = 49,971 |
| Cleaned known-only train | Overlap removal + ALL remaining DoS removal + within-train dedupe → 118,473 rows |
| Validation | stratified val carved from cleaned known-only train (fixed seed); test never contaminated; threshold never fit on test |
| Preprocessing | 34 predictors (release parquet clean: 0 missing, 0 negatives, no constants); scaler/encoder fit known-only train |
| Split | official test locked and closed, consumed exactly once; report raw-test (82,332) and deduped-unique-test (49,971) metrics |
| Frozen metrics | KRR = FP/(FP+TN) on known test; FAR = FN/(FN+TP) on DoS unknown; unknown class index 31; val gate KRR < 0.100000 AND FAR ≤ frozen 0.0139884 (CICIoT23 Task 5 reference gate) |
| Unblock path / condition | (1) re-download from authoritative UNSW SharePoint; (2) capture source URL + license; (3) confirm mirror/authoritative files match before non-read-only use |

**Limitation:** the local Kaggle-mirror copy cannot be treated as verified against the authoritative release. Per instruction, it is **not** silently treated as verified.

---

## 5. What must NOT be tracked / redistributed

- Raw datasets, Kaggle archives, ZIP files, PCAP captures
- X-IIoTID archive `x-iiotid.zip` and UNSW-NB15 Kaggle-mirror files (do not redistribute; license/identity unresolved)
- Large processed training artifacts (`experiments/reproducibility_2026_12_05/`, `experiments/processed/`, memmaps/parquet)
- Model checkpoints (`*.pth`, `*.pt`, `final_prototypes.npy`, `training_run.json`)
- Credentials, tokens, SAML cookies

`.gitignore` covers `.venv*/`, `datasets/`, `experiments/reproducibility_2026_12_05/`, `experiments/processed/`, `*.zip`, `*.csv` large dumps. Small tracked development subsets under `experiments/data/` and baselines under `results/` are intentional and intentional-exception.

---

## 6. Disk constraint

C: free ≈ 30.6 GB vs. 30 GB working floor (~0.6 GB headroom after `.venv_repro` install). No large re-downloads feasible in this environment regardless of license status. Factor this into any Phase 2/Phase 3 planning (`NEXT_STEPS_FOR_COLLABORATOR.md`).

---

## 7. Summary matrix

| Dataset | License status | Clearance verdict | Primary limitation |
|---|---|---|---|
| CICIoT2023 | resolved (Task 5) | READY / frozen | task-frozen reference only |
| DNN-EdgeIIoT (Edge-IIoTset) | resolved (Task 6F synthetic) | cleared / synthetic only | diagnostic, not benchmark |
| X-IIoTID | UNRESOLVED | **BLOCKED** | Kaggle license unknown; author repo no LICENSE; CloudStor unreachable; no publisher-hosted release |
| UNSW-NB15 | resolved academically (UNSW publisher) | CLEARED WITH LIMITATIONS | Kaggle-mirror byte-identity unconfirmed (SharePoint 403); mirror license unverified |

## 8. Remote-force-update caution (Task 6G-X24 finding)

Remote branch `origin/protoids-next` was force-updated after preflight to commit `1b2c62e`, which adds X-IIoTID experiment artifacts (multiseed/ablation results, pipeline + loader, downloader, training scripts, `results/documented/X-IIoTID/*`) not present in the cleared local record. Remote presence of experiment outputs is NOT license clearance: the X-IIoTID BLOCKED verdict stands ("a dataset with unresolved usage permissions must not be cleared merely because its data files are technically readable"). No X-IIoTID remote changes were merged, overwritten, deleted, or silently accepted in this publication; the handoff was published on a new dedicated branch (`protoids-x24-handoff`) containing only the vetted file set. Do not re-baseline or sync against `1b2c62e` without explicit approval and license resolution.
