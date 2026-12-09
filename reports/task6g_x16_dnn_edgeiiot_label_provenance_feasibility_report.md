# Task 6G-X16 — DNN-EdgeIIoT Label Reconstruction and Capture Provenance Feasibility Audit

**Task:** 6G-X16 — Label Reconstruction and Capture Provenance Feasibility Audit  
**Task type:** Read-only feasibility study — NO data processing, NO model training, NO downloads  
**Directory:** `experiments/dnn_edgeiiot_task6g_x16_label_provenance_feasibility/`  
**Report:** `reports/task6g_x16_dnn_edgeiiot_label_provenance_feasibility_report.md`  
**Date generated:** 2026-12-07  
**Status:** COMPLETE — STOP after this report; await explicit user approval before any next task  
**Git branch:** `protoids-next` (working tree dirty with expected Task 5D.2 changes only; preserved)

---

## 1. Executive verdict

**Overall decision gate: DESCRIPTIVE PCAP STUDY ONLY.**

The six X8 original-capture files (Ransomware + Backdoor + Heart_Rate CSV/PCAP pairs) are verified present and hash-intact, and their capture-/file-level labels are directly recorded (L1). However:

- **No per-packet or per-flow labels exist** in any X8 artifact — PCAPs have no label column; consolidated-CSV rows are per-packet with no flow key; CSV `frame.time` is time-of-day only and cannot bind to PCAP capture windows. Packet/flow label assignment would require heuristic inference (L4) or pure guessing (L5), both prohibited under X16 restrictions.
- **Capture/session independence cannot be established**: Ransomware exists as exactly one capture session (1 capture, 0 independent replicates documented); Backdoor likewise one session. Normal exists as one locally available sensor capture (Heart_Rate) with 9 further sensors documented but not locally available/verified. No leave-one-capture-out validation is possible for Ransomware or Backdoor.
- **X9 Set A (31 PCAP-only features)** is reproducible *on record* for the X8 captures via existing X8/X9 artifacts (15 of 31 features gate-passing vs Heart_Rate Normal, max \|d\| = 4.5308), but X16 performs no new extraction, and X9 Set A is **incompatible with Stratosphere MCF CAN-02/CAN-03** (per-flow labels NOT verified; pcap absent/not acquired; ~21 of 31 features require packet capture — X15 verdict FAIL for both).

**Per-family decision gates:**

| Family | Gate | Basis |
|---|---|---|
| Ransomware | NO_DEFENSIBLE_LABEL_PATH | One capture only; labels capture-level L1 at best; no independent replicate; no packet/flow labels |
| Backdoor | NO_DEFENSIBLE_LABEL_PATH | One capture only; labels capture-level L1 at best; no independent replicate; no packet/flow labels |
| Normal baseline | DESCRIPTIVE_PCAP_STUDY_ONLY | One locally available sensor capture (Heart_Rate); 9 others documented but not locally available/verified; capture-level confounding not disentangleable |
| X9 Set A compatibility | X9_ON_RECORD_FOR_X8 / INCOMPATIBLE_ELSEWHERE | Reproducible on record for X8 captures via X8/X9 artifacts; incompatible with Stratosphere MCF CAN-02/CAN-03 (X15); Set C (PCAP + eligible CSV) unavailable |

**Bottom line:** The X8 originals support a *descriptive* PCAP study (capture windows, packet counts, flow aggregates already extracted in X8/X9, leakage-safe features, capture-level labels) but do **not** support a defensible label path for independent ProtoIDS validation, and no candidate source (Stratosphere MCF CAN-02/CAN-03 verified under X15) remediates the gap. No data processing, training, or evaluation is indicated at this stage.

---

## 2. Scope and restrictions

Strictly read-only, as authorized in Task 6G-X16 Section 1:

- No downloads; no login to IEEE DataPort / Kaggle; no credentials used.
- No packet/flow feature extraction (existing X8/X9 results cited read-only only).
- No flow dataset reconstruction.
- No mapping of packets/flows to CSV rows beyond documented file-level equivalence.
- No modifications to original CSVs/PCAPs/consolidated CSV.
- No training / fine-tuning / inference; no prototype initialization; no threshold calibration; no validation/test evaluation.
- No X-IIoTID access.
- No file or cache deletion; no source/report/config/checkpoint modifications.
- No access to unknown validation/test data.
- PIDs 457 and 316 neither present nor touched.
- Pre-existing working-tree changes (Task 5D.2: `src/protoids/train_protoids.py`, `src/protoids/training.py`) preserved untouched.
- Uncertainty is recorded as UNKNOWN/NOT_FEASIBLE rather than assumed.

Six scope questions assessed (Section 9 maps each to evidence).

---

## 3. Preflight verification (completed before any deliverable)

| Check | Result |
|---|---|
| Git branch | `protoids-next` |
| Working tree | Dirty with expected Task 5D.2 changes only (`train_protoids.py`, `training.py` modified) — preserved |
| PIDs 457 / 316 | Not found; not touched |
| Consolidated CSV hash | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — matches expected; 1,217,413,981 bytes; never modified |
| X8 six files | 6/6 SHA-256 + sizes match `datasets/DNN-EdgeIIoT-original-pcap-stage1/download_manifest.json` |
| X9 artifacts present | `stage1_flows.csv` (`eb153134...`), `stage2_feature_matrix.csv` (`d483edd2...`), `analysis_metadata.json` — present, unmodified |
| Task 5B–5P preserved | `experiments/reproducibility_2026_12_05/` + `reports/task5*_*` + `reports/ProtoIDS_Final_*` — present, unmodified |
| Task 6A–X15 preserved | All reports and experiment directories present, unmodified |
| Task 6F frozen contract preserved | `experiments/dnn_edgeiiot_task6f_implementation/` deliverables present, unmodified |
| Disk usage | datasets/ 1.3G; experiments/ 11G; reports/ 1.2M; src/ 501K |
| File counts | datasets: 8; experiments: 607; reports: 70; src: 38; x8 dir: 7 (6 data + manifest); x9 stage2: 21; x1 stage1: 7 |
| No deletions | No file deleted, overwritten, or cache cleared by X16 |
| Write targets | `experiments/dnn_edgeiiot_task6g_x16_label_provenance_feasibility/` (12 deliverables) + this report only |

---

## 4. M1–M4 mapping classification

X16 mapping classes applied to every PCAP/CSV relationship assessed:

| Class | Meaning | X16 assignments |
|---|---|---|
| **M1** | Direct, verifiable mapping (shared key or identical row count + constant class column) | PMAP-04: X8 CSVs duplicate consolidated-CSV class rows exactly (Ransomware 10,925 == 10,925; Backdoor 24,862 == 24,862) |
| **M2** | Plausible but unverifiable without prohibited inference (order/count-based join) | PMAP-03: Heart_Rate subset of consolidated Normal rows (no sensor key); any PMAP-01/PMAP-02 per-row PCAP↔CSV join |
| **M3** | No defensible mapping; would require guessing | PMAP-01/PMAP-02 packet-level PCAP↔CSV association; PMAP-05 flow↔CSV join (Set C) |
| **M4** | Not applicable (no label / no data) | PCAP label columns (absent in all three PCAPs) |

**Finding:** Every X16 mapping assessment resolves to M1 at file level or M3 at packet/flow level — no M2 mapping is defensible without prohibited order-based inference.

---

## 5. L1–L5 label confidence scale (applied in ASL-01…06)

| Level | Definition | X16 use |
|---|---|---|
| **L1** | Label directly recorded at file/capture granularity (CSV `Attack_type` constant per file). No inference. | ASL-01/03/05: Ransomware_attack.csv / Backdoor_attack.csv / Heart_Rate.csv — **DEFENSIBLE_AT_FILE_LEVEL_ONLY** |
| **L2** | Label inferred from filename/directory pairing without independent label column | ASL-02/04/06: the three PCAPs — **NOT_DEFENSIBLE_WITHOUT_CSV_CORROBORATION** |
| **L3** | Label requires reconciling conflicting evidence between sources | Not triggered (CSV `frame.time` vs PCAP windows disagree structurally, not per-record; recorded as M3/NOT_FEASIBLE rather than reconciled) |
| **L4** | Label requires heuristic/time-window inference | Packet/flow pseudo-labeling by capture inheritance — prohibited, not performed |
| **L5** | Pure guess, no evidentiary basis | Any per-packet/per-flow label claimed as verified truth — prohibited |

**Label finding:** Capture/file-level labels L1/L2 are available for all three X8 captures; **no packet-level or flow-level label can be assigned without guessing** — labels are capture-granularity only, and are not independently verifiable against a second source.

---

## 6. I1–I4 capture/session independence (applied in CSI-01…06)

| Class | Definition | X16 use |
|---|---|---|
| **I1** | Distinct capture session | All six X8 files belong to three sessions: Ransomware (CSI-01/02), Backdoor (CSI-03/04), Heart_Rate Normal (CSI-05/06). CSV and PCAP of the same attack are I4 (same session — separate files ≠ separate captures). |
| **I2** | Distinct device/sensor type | Heart_Rate is one Normal sensor of 10 documented; Ransomware/Backdoor each one device. |
| **I3** | Distinct collection environment | Not documented read-only for any capture; marked UNKNOWN rather than assumed. |
| **I4** | Same session / replicate | Ransomware_attack.csv + Ransomware attack.pcap; Backdoor_attack.csv + Backdoor attack.pcap; Heart_Rate.csv + Heart_Rate.pcap — each pair is ONE session. |

**Independence finding:** Ransomware = 1 session, 0 independent replicates documented; Backdoor = 1 session, 0 independent replicates; Normal = 1 locally available session (Heart_Rate), 9 documented but not locally available/verified. **Leave-one-capture-out validation is impossible for Ransomware and Backdoor.**

The Ransomware PCAP additionally shows a capture discontinuity (~30.1 h max inter-packet gap within a ~32.4 h span), so even its intra-capture flow population is not continuously representative.

---

## 7. Per-deliverable summary

| # | Deliverable | Content | Key figures |
|---|---|---|---|
| 1 | `original_dataset_provenance_audit.json` | Provenance of Edge-IIoTset2023 / DNN-EdgeIIoT: IEEE DataPort DOI 10.21227/mbc1-1h68 vs Kaggle mirror CC BY-NC-SA 4.0; 51-file collection; consolidated CSV schema and Attack_type distribution; X8 subset inventory; capture windows; timestamp binding | CSV 2,219,201 rows × 63 cols; Ransomware 10,925 / Backdoor 24,862 / Normal 1,615,643 rows |
| 2 | `x8_six_file_integrity_audit.csv` | Per-file hash/size audit of the six X8 files vs `download_manifest.json` | 6/6 verified; e.g. Ransomware_attack.csv `60fa5257…` 7,592,169 B |
| 3 | `pcap_csv_mapping_feasibility.csv` | M1–M4 classification of PCAP↔CSV mapping | PMAP-04 M1 (file level); PMAP-01/02/03/05 M3 or subset (no defensible packet/flow join) |
| 4 | `attack_scenario_label_assessment.csv` | L1–L5 confidence per X8 file/capture; independent verification possible? | ASL-01/03/05 L1; ASL-02/04/06 L2; no independent verification for any |
| 5 | `capture_session_independence.csv` | I1–I4 per session; additional captures documented/available; leave-one-out feasible? | CSI-01…06; Ransomware/Backdoor single-session; Normal partial (9 documented, 0 local) |
| 6 | `normal_background_traffic_assessment.csv` | Heart_Rate Normal baseline suitability; single-capture confounding | 170,435 packets / 10,472 flows; ~30.6 min; DESCRIPTIVE_ONLY |
| 7 | `flow_label_reconstruction_feasibility.json` | Can per-packet/per-flow labels be reconstructed without guessing? | CAPTURE_LEVEL_FEASIBLE_L1; PACKET/FLOW_LEVEL_NOT_DEFENSIBLE_WITHOUT_GUESSING |
| 8 | `x9_set_a_reproducibility_assessment.csv` | X9 Set A/B/C reproducibility assessment | Set A reproducible on record for X8 (15/31 gate-passing); Set C unavailable; Set A incompatible with Stratosphere MCF (X15 FAIL) |
| 9 | `validation_design_feasibility.csv` | Designs A–E feasibility | VD-01 conditional partial (Normal side only); VD-02/03 not feasible (no replicates); VD-04 not feasible (X15 FAIL); VD-05 descriptive only |
| 10 | `evidence_register.csv` | E-001…E-015 evidence chain with hashes, methods, access modes | All read-only |
| 11 | `research_metadata.json` | Task metadata, scope, restrictions, preflight record, deliverables, stop condition | Full preflight audit |
| 12 | `output_hashes.json` | SHA-256 of deliverables 1–11 (report hash pending final write below) | Computed 2026-12-07T23:08:00Z |

---

## 8. Validation design feasibility (designs A–E)

| Design | Description | Feasible under X16? | Ransomware | Backdoor | Normal | Independence established? | Verdict |
|---|---|---|---|---|---|---|---|
| A | Leave-one-capture-out on Normal side (k−1 Normal captures reference, held-out Normal capture validation) | PARTIAL — needs ≥2 verified local Normal captures | 0 | 0 | 9 documented / 1 local | No — Normal side only | CONDITIONAL_PARTIAL |
| B | Independent Ransomware validation capture | NOT_FEASIBLE — no second Ransomware capture documented | 1 session only | — | — | No | NOT_FEASIBLE |
| C | Independent Backdoor validation capture | NOT_FEASIBLE — no second Backdoor capture documented | — | 1 session only | — | No | NOT_FEASIBLE |
| D | Cross-dataset validation vs Stratosphere MCF CAN-02/CAN-03 | NOT_FEASIBLE per X15 (labels unverified, pcap absent, X9 incompatible) | Labels NOT verified | Labels NOT verified | — | No | NOT_FEASIBLE (X15 verdict FAIL) |
| E | Within-capture internal consistency (X8 flows, existing X9 segment-stability artifacts) | FEASIBLE_DESCRIPTIVELY using existing artifacts only | 1 session | 1 session | 1 session | No — single-session confounding inseparable | DESCRIPTIVE_PCAP_STUDY_ONLY |

---

## 9. Scope question mapping (M1–M4 / L1–L5 / I1–I4)

| # | Scope question | Answer |
|---|---|---|
| Q1 | Can original PCAP captures be mapped to the consolidated DNN-EdgeIIoT CSV? | File-level only (M1, verified row-count equality). Packet-level mapping: NOT feasible (M3) — no shared key; `frame.time` is time-of-day only. |
| Q2 | Do packets/flows map to attack scenarios? | At capture granularity only (L1/L2): whole file = one class. No packet-level or flow-level scenario mapping exists. |
| Q3 | Can labels be assigned without guessing? | File/capture-level labels: yes (L1 for CSVs, L2 for PCAPs). Packet/flow labels: NO — would require L4 inference or L5 guessing, both prohibited. |
| Q4 | Can capture/session independence be established? | Partially: three distinct sessions (I1) identified; each CSV/PCAP pair is I4 (same session). No independent replicates for Ransomware/Backdoor; I3 environment unknown. |
| Q5 | Do the six X8 files suffice for a limited feasibility study? | Yes for a **descriptive** PCAP study (capture windows, packet counts, leakage-safe flow features already extracted in X8/X9, capture-level labels). No for label-defensible validation. |
| Q6 | Can X9 Set A be evaluated without capture/scenario leakage? | Set A is reproducible **on record** for X8 captures via existing artifacts (leakage-safe, 15/31 gate-passing vs Heart_Rate Normal). X16 performs no new evaluation. X9 is **incompatible** with Stratosphere MCF CAN-02/CAN-03 (X15); Set C (PCAP + eligible CSV) unavailable. |

---

## 10. Final decision gates

| Gate | Verdict | Basis |
|---|---|---|
| Overall | **DESCRIPTIVE_PCAP_STUDY_ONLY** | X8 originals support descriptive analysis only; no defensible label path for independent validation |
| Ransomware family | **NO_DEFENSIBLE_LABEL_PATH** | Single capture (11,030 packets / 825 flows); label L1 capture-level only; 0 independent replicates documented; no packet/flow labels |
| Backdoor family | **NO_DEFENSIBLE_LABEL_PATH** | Single capture (24,914 packets / 1,050 flows); label L1 capture-level only; 0 independent replicates documented; no packet/flow labels |
| Normal baseline | **DESCRIPTIVE_PCAP_STUDY_ONLY** | Single locally available sensor capture (Heart_Rate, 170,435 packets / 10,472 flows, ~30.6 min); capture-level confounding not disentangleable; 9 other sensors documented but not locally available/verified |
| X9 Set A compatibility | **ON_RECORD_FOR_X8 / INCOMPATIBLE_ELSEWHERE** | Reproducible on record for X8 (15 of 31 features gate-passing; independent reproduction AGREED X9 Step 3); incompatible with Stratosphere MCF CAN-02/CAN-03 per X15 verdict FAIL; Set C unavailable |

**Consequence:** No data processing, feature extraction, training, threshold calibration, or evaluation is defensible at this stage. Any future path requires (a) at least one additional independently documented and verified Ransomware capture and one Backdoor capture, and/or (b) per-flow label provenance for an external source — neither exists in the current evidence base. Stratosphere MCF CAN-02/CAN-03 (X14 strong candidates, 93.75/100) were examined under X15 and found unsuitable: per-flow labels NOT verified and X9 Set A incompatible without packet capture.

---

## 11. Deliverables inventory and integrity hashes

All 12 deliverables + 1 report under `experiments/dnn_edgeiiot_task6g_x16_label_provenance_feasibility/` (new files only; nothing existing modified). SHA-256 recorded in `experiments/dnn_edgeiiot_task6g_x16_label_provenance_feasibility/output_hashes.json` (computed 2026-12-07T23:08:00Z; report hash added below).

1. `original_dataset_provenance_audit.json` — `4116a645…c2ba`
2. `x8_six_file_integrity_audit.csv` — `ff323734…e81e9`
3. `pcap_csv_mapping_feasibility.csv` — `fbe107e7…00555`
4. `attack_scenario_label_assessment.csv` — `5b0e6a48…2b333`
5. `capture_session_independence.csv` — `4a6334f5…810f`
6. `normal_background_traffic_assessment.csv` — `634adfd5…38d9c`
7. `flow_label_reconstruction_feasibility.json` — `2a761b4e…03c6`
8. `x9_set_a_reproducibility_assessment.csv` — `786650d5…1d76`
9. `validation_design_feasibility.csv` — `da3e0c13…5284`
10. `evidence_register.csv` — `be1e2521…98d7b`
11. `research_metadata.json` — `e9a92634…0658`
12. `output_hashes.json` — self-manifest (excluded from its own hash list)
13. `reports/task6g_x16_dnn_edgeiiot_label_provenance_feasibility_report.md` — this report

Hash verification: all 10 assessment-file hashes recomputed and match `output_hashes.json` (excluding `output_hashes.json` itself, which is self-referential; report hash pending this report's final write).

---

## 12. Prohibited-operation confirmation

Confirmed that **none** of the following was performed in Task 6G-X16:

- No download from IEEE DataPort, Kaggle mirror, Stratosphere MCF, or any source.
- No login or credential use.
- No packet/flow feature extraction or flow dataset reconstruction.
- No per-packet or per-flow label assignment by inference.
- No model training, prototype initialization, inference, scaler fitting, or threshold calibration.
- No validation or test-set access; no unknown-class data accessed.
- No modification, deletion, or overwrite of any existing artifact (consolidated CSV, X8 files, Task 5B–5P / 6A–X15 reports, Task 6F deliverables, source files).
- Pre-existing uncommitted changes (`src/protoids/train_protoids.py`, `src/protoids/training.py`, Task 5D.2) preserved untouched.
- PIDs 457 and 316 not terminated, suspended, or modified.
- No commits to Git.
- No X-IIoTID access.

---

## 13. Stop condition

**STOP after Task 6G-X16.** All 12 deliverables + output_hashes.json written; this report written. Per the Task 6G-X16 stopping rules, no further task (download, acquisition, feature extraction, threshold calibration, source change, training, test evaluation, repository deletion, or follow-up task) may proceed without explicit user approval.

The working tree remains dirty only with the pre-existing Task 5D.2 source modifications; X16 added only its own new deliverable directory and this report.

---

**End of report. No further action without explicit user approval.**
