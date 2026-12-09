# Task 6G-X14 — Independent Dataset Alternatives and Experiment Viability Report

**Project:** ProtoIDS (DNN-EdgeIIoT stream) — Task 6G series  
**Task:** 6G-X14 Independent Dataset Alternatives and Experiment Viability Review  
**Task type:** Investigation and reporting only — read-only, validation-only  
**Computed at:** 2026-12-07T23:20:00+00:00  
**Deliverable directory:** `experiments/dnn_edgeiiot_task6g_task_x14_dataset_viability/`  
**Related prior tasks:** 6G-X12 (external source verification — complete), 6G-X13 (Navarra acquisition feasibility — complete)

---

## 1. Executive Summary

Task 6G-X14 evaluated 12 publicly accessible network-traffic dataset candidates as independent alternatives for validating ProtoIDS X9 Set A features (31 PCAP-only conservative behavioral features), prioritizing ransomware and backdoor traffic captures with multiple independent sessions, reliable labels, reproducible flow reconstruction, and X9 Set A compatibility. All work was read-only: no downloads, no logins, no malware execution, no feature extraction, no ProtoIDS training/inference/calibration, no validation/test access, and no dataset modification.

**Final determination: STRONG CANDIDATE FOUND.** Two candidates meet the bar:

| Rank | Candidate | Category | Weighted score | Verdict |
|------|-----------|----------|----------------|---------|
| 1 | CAN-02 Stratosphere MCF Ransomware Captures (Cerber, Cryptowall, Locky, NotPetya, WannaCry; capture IDs 176-299) | Ransomware | 93.75 / 100 | STRONG CANDIDATE FOUND |
| 1 | CAN-03 Stratosphere MCF Backdoor/RAT Captures (Gh0st RAT, LuminosityLink, NanoCore, NjRAT, RemoteAdmin Ammyy) | Backdoor | 93.75 / 100 | STRONG CANDIDATE FOUND |
| 3 | CAN-04 Android Mischief Dataset (8 Android RATs) | Backdoor | 75.25 / 100 | CONDITIONAL CANDIDATE FOUND |

CAN-02 and CAN-03 offer confirmed raw PCAP per capture, bidirectional flow files (biargus/binetflow), direct HTTP download without login, MD5/SHA256 checksums per capture, per-capture independence across 2013–2017, and Stratosphere Laboratory / CTU Prague provenance. Blocking condition: per-capture flow labels are documented for the CTU-13 subset (captures 42–54) but must be verified per capture for the ransomware subset (IDs 176–299) and backdoor subset before X9 validation use.

All other candidates are rejected: no target classes (CAN-05 CTU-13 botnet-only, CAN-06 IoT-23, CAN-07 CIC-IDS2017, CAN-08 UNSW-NB15), required login or unconfirmed raw PCAP (CAN-01 Navarra, CAN-09 913 Malicious PCAPs), or no network packet data whatsoever (CAN-10 RansomSet, CAN-11 Ransomware Dataset 2024, CAN-12 Akira/Lockbit 2025).

**STOP condition:** Task 6G-X14 is complete. Await explicit user approval before any acquisition or subsequent experiment. No download, login, or training activity may follow without that approval.

---

## 2. Task Scope and Authorization

Task 6G-X14 is an independent dataset alternatives and experiment viability review. Its purpose is to identify publicly accessible network-traffic datasets that could independently validate ProtoIDS X9 Set A features outside the Navarra repository (CAN-01, assessed under X12/X13 as conditional acquisition but not presently defensible).

**Strict prohibitions observed for this task:**
- No downloads, even small samples
- No login, registration, or Kaggle/private credentials
- No bypassing of access restrictions
- No malware execution
- No feature extraction
- No ProtoIDS training, inference, or calibration
- No validation or test set access
- No X-IIoTID access
- No dataset or artifact modification

All observations in this report derive from read-only inspection of public dataset pages (Stratosphere MCF page, IEEE DataPort listings, Zenodo records, UNB/CIC page, Mendeley Data, GitHub READMEs), with no interaction beyond viewing published metadata. No file from any candidate dataset was downloaded, opened, or modified.

---

## 3. Methodology and Scoring Model

Twelve candidates (CAN-01 through CAN-12) were assessed across ten deliverable assessments covering inventory, ransomware, backdoor, general intrusion, packet format, label reliability, session independence, collection provenance, license and access, storage feasibility, and X9 Set A compatibility.

**Weighted scoring model (0–100 per dimension):**

| Dimension | Weight |
|-----------|--------|
| Raw packet availability | 20% |
| Label reliability | 20% |
| Session independence | 20% |
| Collection provenance | 15% |
| X9 Set A compatibility | 15% |
| Access/storage feasibility | 10% |

**Decision gates:**
- ≥ 80: STRONG CANDIDATE FOUND
- 60–79: CONDITIONAL CANDIDATE FOUND
- 40–59: Weak / not defensible without remediation
- < 40: No defensible candidate
- Any INCOMPATIBLE dimension (no packet data, no target classes, prohibited access): rejected regardless of score

**Independence scales applied:** session (S1 distinct … S4 same session), environment (E1 independent … E4 unknown), compatibility (HIGH / MEDIUM / LOW / INCOMPATIBLE / UNKNOWN), confidence (HIGH / MEDIUM / LOW).

**Anti-miscounting rules observed:** file count was not equated with independent captures; sample count was not equated with independent environments; flow CSVs were not treated as raw PCAPs; sample-level labels were not treated as flow-level labels.

---

## 4. X9 Set A Feature Requirements (Frozen Reference)

Per `reports/task6g_pcap_stage2_feature_engineering_report.md` (frozen, not modified):

- X9 Set A: 31 PCAP-only conservative behavioral features; 15 pass all three gates (|Cohen's d| > 0.5, MI > 0.01 bits, exact-vector overlap < 90% vs Heart_Rate_Normal); max |d| = 4.5308 (syn_rate), overlap 0.2558.
- Required packet-level info: packet lengths, timestamps/IAT, source/destination direction, TCP flags, bidirectional flow construction (canonical 5-tuple key, 30s idle timeout, 0.5s burst gap).
- A candidate is X9-compatible only if its raw packet data supports this flow construction and its labels support per-flow family assignment.

---

## 5. Candidate Dataset Inventory

| ID | Candidate | Category | Raw PCAP | Labels | Independent sessions | Login required | License | Size estimate | Prelim. X9 compat |
|----|-----------|----------|----------|--------|----------------------|----------------|---------|---------------|-------------------|
| CAN-01 | Universidad Pública de Navarra Ransomware Repository | Ransomware | UNKNOWN | Sample/directory level | NO (one machine) | YES (IEEE) | CC BY 4.0 | >650 GB | LOW/UNKNOWN |
| CAN-02 | Stratosphere MCF Ransomware Captures | Ransomware | YES per capture | Flow files per capture | YES (many, 2015-2017) | NO | CC-BY (CTU-13) | Per-capture MBs | HIGH |
| CAN-03 | Stratosphere MCF Backdoor/RAT Captures | Backdoor | YES per capture | Flow files per capture | YES (many, 2013-2017) | NO | CC-BY (CTU-13) | Per-capture MBs | HIGH |
| CAN-04 | Android Mischief Dataset | Backdoor | YES (8 pcaps) | Per-action logs | YES (8 RAT executions) | NO | CC BY 4.0 | Per-capture MBs | MEDIUM |
| CAN-05 | CTU-13 | General (botnet) | PARTIAL (botnet-only) | Flow labels documented | YES (13 captures) | NO | CC-BY | 1.9 GB bundle | LOW/MEDIUM |
| CAN-06 | IoT-23 | General (IoT botnets) | YES (full 21 GB pkg) | Zeek conn.log.labeled | YES (23 sessions) | NO | Not stated | ~21 GB full | MEDIUM |
| CAN-07 | CIC-IDS2017 | General | YES (pcaps/day) | CICFlowMeter labels | Not specified (5 days) | Not mentioned | Public for researchers | ~55 GB | LOW/MEDIUM |
| CAN-08 | UNSW-NB15 | General | YES (raw pcap) | Flow-feature CSVs | Not documented | Not specified | CC BY-NC-SA | ~100 GB | LOW/UNKNOWN |
| CAN-09 | 913 Malicious PCAPs (IEEE) | General (IoT) | UNKNOWN (described) | Not specified | Not specified | YES (IEEE) | CC BY 4.0 | ~125 MB (3 ZIPs) | UNKNOWN |
| CAN-10 | RansomSet | Ransomware | NO (system-call CSV) | Class labels only | NO (single VM) | N/A (GitHub) | Not published | Not published | INCOMPATIBLE |
| CAN-11 | Ransomware Dataset 2024 | Ransomware | NO (CSV only) | Binary only | Not specified | NO | CC BY 4.0 | 20.7 MB | INCOMPATIBLE |
| CAN-12 | Ransomware Dataset (Akira/Lockbit) 2025 | Ransomware | NO (Excel only) | Not specified | Not specified | NO | CC BY 4.0 | 23.9 kB | INCOMPATIBLE |

Full details: `candidate_dataset_inventory.csv`. Ransomware detail: `ransomware_dataset_assessment.csv`. Backdoor detail: `backdoor_dataset_assessment.csv`. General-intrusion detail: `general_intrusion_dataset_assessment.csv`.

---

## 6. Ransomware Candidate Assessments

**CAN-02 Stratosphere MCF Ransomware Captures — STRONG CANDIDATE.**
- Families documented: Cerber (184-1), Cryptowall (134-1), Locky (183-1, 214-1, 221-1, 221-2, 236-1), NotPetya (288-1, 289-1, 298-1, 299-1), Ransomware (224-1), WannaCry (252-1 through 297-1 — many captures).
- Dozens of independent captures (ransomware subset capture IDs 176–299, ~25 captures across 2015–2017).
- Complete `.pcap` per capture confirmed (e.g. WannaCry 254-1 `capture_win13.pcap` 3.6M).
- `biargus`/`binetflow` bidirectional flow files per capture; `.mitm` labels referenced.
- Direct HTTP download from `mcfp.felk.cvut.cz`, no login, MD5/SHA256 per row on `datasets.html`.
- Provenance: Stratosphere Laboratory / CTU Prague; Computers & Security 2014 (CTU-13 paper); MCF ongoing.
- **Condition:** per-capture flow labels must be verified for the ransomware subset (flow labels documented for CTU-13 subset captures 42–54 only).

**CAN-10 RansomSet — REJECTED (INCOMPATIBLE).** Cuckoo Sandbox Windows API/system-call counts only; no network packets, no flow labels, single Windows 7 VM. X9 Set A features (packet lengths, timestamps, TCP flags, bidirectional flows) cannot be computed.

**CAN-11 Ransomware Dataset 2024 — REJECTED (INCOMPATIBLE).** 20.7 MB CSV feature table (26 families incl. 11 ransomware strains) with binary malicious/benign labels; no network packet data.

**CAN-12 Ransomware Dataset (Akira and Lockbit) 2025 — REJECTED (INCOMPATIBLE).** 23.9 kB Excel spreadsheet only; no network packet data.

**CAN-01 Navarra Ransomware Repository — NOT DEFENSIBLE.** Raw PCAP unconfirmed (format field claims `.pcap` but no `.pcap`/`.pcapng`/`.cap` filename among 19 enumerated units; only `.txt` summaries and `.zip` archives), labels at sample/directory level (not per-flow), all collection on one machine in one environment (single common environment E3 / same session S4), IEEE DataPort login required (prohibited), total >650 GB with largest unit 412.79 GB exceeding 477 GB laptop disk. See X13 report for full audit.

---

## 7. Backdoor Candidate Assessments

**CAN-03 Stratosphere MCF Backdoor/RAT Captures — STRONG CANDIDATE.**
- Families documented: Gh0st RAT (151-1), LuminosityLink (187-1, 187-2), NanoCore (229-1), NjRAT (117-1, 120-1, 120-2, 161-1, 230-1), RemoteAdmin Ammyy (186-1, 190-1, 190-2, 192-1 through 192-5), plus trojan variants.
- Dozens of independent captures (backdoor/RAT subset ~20+ captures across 2013–2017).
- Complete `.pcap` per capture confirmed (e.g. Gh0st RAT 151-1 `2016-01-12-capture_win7.pcap` 6.4M).
- `biargus`/`binetflow` bidirectional flow files per capture.
- Direct HTTP download, no login, checksums published.
- **Condition:** per-capture flow-label verification recommended for the backdoor/RAT subset.

**CAN-04 Android Mischief Dataset — CONDITIONAL CANDIDATE.**
- Eight Android RAT families: Android Tester v6.4.6, DroidJack v4.4, HawkShaw, SpyMAX v2.0, AndroRAT, Saefko Attack Systems v4.9, AhMyth, command-line AndroRAT.
- One `.pcap` per RAT = 8 PCAPs total ("network traffic of the whole infection"); zip password "infected".
- Raw PCAP confirmed; 8 independent RAT executions; CC BY 4.0 (Mendeley Data DOI 10.17632/xbx2j63xfd.2 V2, 2021); public download, no login.
- **Conditions:** labels are per-action (timestamped logs + screenshots), not explicitly flow-level — flow labels must be derived via packet-to-action traceability; shared collection environment (one phone/emulator + attacker VM reused across RATs) reduces environment independence to E3-like.

Other backdoor-relevant candidates (CAN-05 CTU-13, CAN-06 IoT-23 one Trojan only) lack backdoor/RAT focus and were rejected under general intrusion.

---

## 8. General Intrusion Candidate Assessments

**CAN-05 CTU-13 — REJECTED.** Botnet/C&C/Normal/Background flow labels documented via `biargus`/`binetflow`; 13 independent captures (2011); strong CTU provenance; open access (1.9 GB bundle). **However:** classes are botnet/C&C only — no ransomware or backdoor class — and the complete PCAP (all traffic) is explicitly withheld for privacy (botnet-only pcap distributed only). Not usable for X9 ransomware/backdoor validation.

**CAN-06 IoT-23 — REJECTED.** IoT botnets (Mirai, Okiru, Torii, Kenjiro, Hajime, Hide and Seek, etc.) plus one Trojan (scenario 42-1); no ransomware class. Raw PCAP only in the ~21 GB full package; small package excludes pcaps. One Trojan scenario is insufficient for backdoor class validation.

**CAN-07 CIC-IDS2017 — REJECTED.** PCAPs with full packet payloads (one per day, Mon–Fri; ~55 GB) plus CICFlowMeter flow labels; attack taxonomy is Brute Force, DoS, Heartbleed, Web Attack, Infiltration, Botnet ARES, Port Scan, DDoS — no ransomware, no backdoor. Not usable for target-class validation.

**CAN-08 UNSW-NB15 — REJECTED.** IXIA-generated benign + attack traffic; raw PCAP ~100 GB (per Suricata listing); attack types not documented as ransomware/backdoor; CC BY-NC-SA restricts reuse; session independence and provenance not documented in public summary.

**CAN-09 913 Malicious Network Traffic PCAPs — REJECTED.** IoT malicious traffic, 5 attack scenarios, malware families not specified; binary classification referenced only; IEEE DataPort login required (prohibited); raw PCAP status not explicitly confirmed in file inventory; ~125 MB total.

---

## 9. Packet Format Assessment

Packet-level formats confirmed per candidate: see `packet_format_assessment.csv`.

Key confirmations:
- **CAN-02 / CAN-03:** complete `.pcap` per capture, plus `.biargus` (bidirectional Argus binary flows), `.binetflow` (text flows), `.capinfos`, `.dnstop`, `.passivedns`, `.tcpdstat`, `.weblogng`, `.html`, `.rrd`, `.zip` malware binary per capture, plus `README`, bro/Zeek directory. Packet-level explicitly documented.
- **CAN-04:** one `.pcap` per RAT documented as full infection traffic; plus `.apk`, timestamped `.log`, screenshots, Zeek logs, `README.md` per RAT.
- **CAN-01:** format field states `.TXT .pcap` but enumerated units are `.txt` summaries (`dnsInfo.txt`, `TCPconnInfo.txt`, `IOops.txt`) and undocumented `.zip` archives — no `.pcap`/`.pcapng`/`.cap` filename enumerated. Raw PCAP availability UNKNOWN; must not be assumed.
- **CAN-05:** botnet-only `.pcap` distributed; complete PCAP withheld for privacy.
- **CAN-06:** `.pcap` only in ~21 GB full package; small package excludes pcaps.
- **CAN-07:** `.pcap` full packet payloads per day (Mon–Fri).
- **CAN-08:** raw pcap captures documented (~100 GB).
- **CAN-09:** PCAP described but raw packet-level status not explicitly confirmed.
- **CAN-10/11/12:** no packet data at all (CSV/Excel only).

---

## 10. Label Reliability Assessment

See `label_reliability_assessment.csv`.

- **CAN-02 / CAN-03:** capture-level malware family identity known per capture; flow-level labels documented for CTU-13 subset (captures 42–54); per-capture verification needed for ransomware subset (176–299) and backdoor subset. Labels derive from capture setup/infection ground truth, not independently re-validated in public docs. Confidence: HIGH provenance, CONDITIONAL per-capture flow labels.
- **CAN-04:** per-action timestamped logs + screenshots enable packet-to-action matching; NOT explicitly flow-labeled — flow labels would need derivation.
- **CAN-05:** flow labels documented (Botnet, C&C, Normal, Background) but classes are not target classes.
- **CAN-06:** Zeek `conn.log.labeled` flow labels (Benign, Attack, C&C, DDoS, FileDownload, HeartBeat, Mirai, Okiru, Torii) — but no ransomware/backdoor class.
- **CAN-07:** CICFlowMeter flow labels (>80 features) — but no ransomware/backdoor classes.
- **CAN-08:** attack taxonomy not documented as ransomware/backdoor — label reliability for target classes UNKNOWN.
- **CAN-09:** binary classification referenced only; families unspecified.
- **CAN-10/11/12:** no network flow labels of any kind.

---

## 11. Session Independence Assessment

See `session_independence_assessment.csv`.

- **CAN-02 / CAN-03:** each `CTU-Malware-Capture-Botnet-XXX` capture is a separate independent session (S1), varied dates across 2013–2017. Strong.
- **CAN-04:** 8 independent RAT executions (S1), but shared collection environment (one phone/emulator + attacker VM) → E3-like; moderated independence.
- **CAN-01:** all samples on one machine, one environment → S4 / E3; NOT independent.
- **CAN-05:** 13 independent captures but single CTU University network → moderated.
- **CAN-06:** 23 independent sessions within one controlled network → moderated.
- **CAN-07:** 5 daily captures, likely distinct but not explicitly confirmed as separate sessions.
- **CAN-08 / CAN-09:** session independence not documented.
- **CAN-10:** single Windows 7 VM (S4) — not independent.
- **CAN-11 / CAN-12:** not traffic captures; session independence N/A.

---

## 12. Collection Provenance Assessment

See `collection_provenance_assessment.csv`.

- Strongest provenance: CAN-02 / CAN-03 (Stratosphere Laboratory / CTU Prague; Computers & Security 2014; MCF ongoing; capture ground truth known per capture).
- CAN-05 (CTU-13, Computers & Security 2014), CAN-06 (IoT-23, Zenodo 10.5281/zenodo.4743746), CAN-07 (UNB/CIC, ICISSP 2018) also peer-referenced but lack target classes.
- CAN-04 (Mendeley Data DOI 10.17632/xbx2j63xfd.2; dataset paper) documented but benign-traffic source and per-flow label derivation not fully documented.
- CAN-01 provenance incomplete: collection dates, host types, family breakdown, and malware acquisition not documented in public listing.
- CAN-10/11/12: no network traffic collection; provenance not applicable to flow features.

---

## 13. License and Access Assessment

See `license_and_access_assessment.csv`.

- Compliant access (no login, direct download): CAN-02, CAN-03, CAN-04, CAN-05, CAN-06, CAN-07, CAN-08 (research access), CAN-11, CAN-12.
- Non-compliant (login required, prohibited): CAN-01 (IEEE DataPort), CAN-09 (IEEE DataPort).
- License restrictions: CAN-08 CC BY-NC-SA restricts commercial reuse.
- CAN-10/11/12: no network data regardless of license.

Access verdict summary: CAN-02/CAN-03 strongest (direct HTTP, no login, checksums, per-capture MBs). CAN-04 defensible (CC BY 4.0, public, zip password "infected" — not a login barrier).

---

## 14. Storage Feasibility Assessment (477 GB Laptop Constraint)

See `storage_feasibility_assessment.csv`.

- Feasible and small: CAN-02/CAN-03 (per-capture MBs; selective ransomware/backdoor subset = tens of MBs), CAN-04 (8 pcaps, MBs each), CAN-05 (1.9 GB bundle), CAN-09 (~125 MB).
- Fits but large: CAN-06 (~21 GB full package), CAN-07 (~55 GB), CAN-08 (~100 GB raw PCAP, thin headroom).
- Infeasible: CAN-01 (>650 GB total; 412.79 GB largest unit nearly saturates the 477 GB disk).
- N/A (no network data): CAN-10, CAN-11, CAN-12.

Only CAN-02/CAN-03 combine storage feasibility with target classes, raw PCAP, and compliant access.

---

## 15. X9 Set A Feature Compatibility Assessment

See `x9_feature_compatibility_assessment.csv`.

X9 Set A requires packet lengths, timestamps/IAT, src/dst direction, TCP flags, and bidirectional 5-tuple flows with 30s idle timeout + 0.5s burst gap.

- **Compatible / computable:** CAN-02, CAN-03 (complete PCAP per capture), CAN-04 (whole-infection pcap per RAT), CAN-05 (partial — botnet pcap only), CAN-06 (full package only), CAN-07 (per-day pcaps), CAN-08 (raw pcaps documented).
- **Not confirmable:** CAN-01 (raw PCAP unconfirmed), CAN-09 (raw status not explicitly confirmed).
- **Incompatible:** CAN-10, CAN-11, CAN-12 (no packet data at all).

Compatibility alone is insufficient — target classes and labels are also required. CAN-02/CAN-03 satisfy both. CAN-04 satisfies packet compatibility but labels are per-action, requiring flow derivation.

---

## 16. Weighted Scores and Ranking

Computed scores (dimension weights: packet 20%, label 20%, session 20%, provenance 15%, X9 compat 15%, access/storage 10%):

| Rank | ID | Candidate | Score | Verdict |
|------|-----|-----------|-------|---------|
| 1 | CAN-02 | Stratosphere MCF Ransomware Captures | 93.75 | STRONG CANDIDATE FOUND |
| 1 | CAN-03 | Stratosphere MCF Backdoor/RAT Captures | 93.75 | STRONG CANDIDATE FOUND |
| 3 | CAN-04 | Android Mischief Dataset | 75.25 | CONDITIONAL CANDIDATE FOUND |
| 4 | CAN-05 | CTU-13 | 63.50 | REJECTED — class mismatch (botnet only) |
| 5 | CAN-06 | IoT-23 | 67.25 | REJECTED — class mismatch |
| 6 | CAN-07 | CIC-IDS2017 | 63.00 | REJECTED — class mismatch |
| 7 | CAN-08 | UNSW-NB15 | 37.00 | REJECTED |
| 8 | CAN-01 | Navarra Ransomware Repository | 24.50 | NO DEFENSIBLE CANDIDATE |
| 9 | CAN-09 | 913 Malicious PCAPs | 24.75 | REJECTED |
| 10 | CAN-11 | Ransomware Dataset 2024 | 21.50 | REJECTED — INCOMPATIBLE |
| 11 | CAN-12 | Ransomware (Akira/Lockbit) 2025 | 16.50 | REJECTED — INCOMPATIBLE |
| 12 | CAN-10 | RansomSet | 10.00 | REJECTED — INCOMPATIBLE |

Note: raw score ordering reflects dimension performance; class-mismatch candidates (CAN-05/06/07) are rejected regardless of moderate scores because they lack ransomware/backdoor classes — the primary purpose of this review.

Full scoring model and per-dimension scores: `candidate_weighted_scores.json`. Per-fact evidence: `evidence_register.csv`.

---

## 17. Decision Gate Determination

**Gate: STRONG CANDIDATE FOUND.**

Primary candidates: CAN-02 (ransomware) and CAN-03 (backdoor), Stratosphere MCF captures, both scored 93.75/100 with HIGH confidence.

Conditions before any acquisition or use for X9 validation:
1. Per-capture flow-label verification for CAN-02 ransomware subset (capture IDs 176–299) and CAN-03 backdoor/RAT subset (flow labels documented for CTU-13 subset 42–54 only).
2. Selective per-capture download only — do not download any unquantified full bundle.

Conditional candidate: CAN-04 Android Mischief (75.25) — viable if per-action labels can be derived into flow labels and the shared collection environment (E3-like) is acceptable.

All other candidates: rejected (see Sections 6–8). CAN-01 Navarra remains conditional from X12/X13 but scored 24.50 here — not presently defensible for X9 validation.

---

## 18. Deliverables Inventory

All 16 deliverables (15 assessment files + this report) under `experiments/dnn_edgeiiot_task6g_task_x14_dataset_viability/` except the report under `reports/`:

1. `candidate_dataset_inventory.csv` — 12-candidate inventory
2. `ransomware_dataset_assessment.csv` — ransomware-focused assessment
3. `backdoor_dataset_assessment.csv` — backdoor/RAT-focused assessment
4. `general_intrusion_dataset_assessment.csv` — botnet/IDS/general candidates
5. `packet_format_assessment.csv` — raw PCAP / flow-format evidence per candidate
6. `label_reliability_assessment.csv` — per-flow family-label evidence per candidate
7. `session_independence_assessment.csv` — S1–S4 session/environment independence
8. `collection_provenance_assessment.csv` — institutional and publication provenance
9. `license_and_access_assessment.csv` — license, login gates, download terms
10. `storage_feasibility_assessment.csv` — fit within 477 GB laptop disk
11. `x9_feature_compatibility_assessment.csv` — X9 Set A 31-feature computability
12. `candidate_weighted_scores.json` — weighted scores, ranking, final determination
13. `evidence_register.csv` — per-fact evidence with source, confidence, compliance
14. `research_metadata.json` — task metadata, constraints, stop condition
15. `output_hashes.json` — SHA-256 integrity hashes (computed after all writes)
16. `reports/task6g_x14_independent_dataset_viability_report.md` — this report

Integrity hashes for all deliverables (excluding `output_hashes.json` itself) are recorded in `output_hashes.json`. No deliverable was modified after hashing.

---

## 19. Prohibited-Operation Confirmation

Confirming compliance with every Task 6G-X14 restriction. None of the following was performed:

- [x] No downloads — even small samples — from any candidate dataset (Stratosphere MCF, IEEE DataPort, Zenodo, UNB/CIC, Mendeley, GitHub, Suricata). All observations are read-only views of published metadata pages.
- [x] No login or registration — IEEE DataPort (CAN-01, CAN-09) and Kaggle/private credentials were not used; no account was created.
- [x] No bypassing of access restrictions — no attempt to circumvent login gates, paywalls, or credential walls.
- [x] No malware execution — no ransomware, backdoor RAT, or any malware sample was executed or handled.
- [x] No feature extraction — no X9 Set A features or any other features were computed from any dataset.
- [x] No ProtoIDS training, inference, or calibration — no model training, checkpoint load/eval, threshold sweep, or threshold retuning.
- [x] No validation/test set access — no ProtoIDS validation or test data was accessed.
- [x] No X-IIoTID access — no interaction with X-IIoTID.
- [x] No dataset or artifact modification — no candidate dataset, ProtoIDS source, manifest, checkpoint, or historical artifact was modified, deleted, or overwritten.

No files were downloaded to the workspace. All new files are limited to the assessment CSVs, JSONs, and this report listed in Section 18.

---

## 20. Conclusion and Stop Condition

**Conclusion:** Two strong independent candidates exist for validating ProtoIDS X9 Set A features on ransomware and backdoor traffic: Stratosphere MCF Ransomware Captures (CAN-02) and Stratosphere MCF Backdoor/RAT Captures (CAN-03), both scoring 93.75/100. The Android Mischief Dataset (CAN-04) is a conditional fallback at 75.25/100, pending per-action-to-flow label derivation and acceptance of a shared collection environment. The previously audited Navarra repository (CAN-01) scored 24.50/100 and remains not presently defensible. All other candidates (CAN-05 through CAN-12) are rejected for class mismatch, lack of packet data, or prohibited access terms.

**Stop condition:** Task 6G-X14 is complete — report and all 15 supporting deliverables written, SHA-256 hashes computed. No further work (acquisition, download, flow-label verification, feature computation, training, or evaluation) may proceed without explicit user approval.

**Next contingent step (requires explicit user approval):** acquisition of CAN-02 ransomware captures and/or CAN-03 backdoor captures via selective per-capture download (direct HTTP, no login), followed by per-capture flow-label verification before any X9 validation experiment.

---

**End of report. No acknowledgements beyond this section; no further action without explicit user approval.**
