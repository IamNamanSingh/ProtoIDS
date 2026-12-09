# Task 6G-X15 — Stratosphere MCF Ransomware + Backdoor Verification

**Status:** COMPLETE — STOPPED per Task 6G-X15 stop condition; awaiting explicit user approval for any further action.
**Task date:** 2026-12-07
**Mode:** Strictly read-only — no downloads, no login, no malware execution, no feature extraction, no ProtoIDS training/inference/calibration, no validation/test-set access, no X-IIoTID, no deletion of scientific artifacts.
**Work directory:** `experiments/dnn_edgeiiot_task6g_x15_stratosphere_verification/` + `reports/`

---

## 1. Executive summary

Task 6G-X15 verified flow-label reliability for Task 6G-X14's top candidates — CAN-02 (ransomware captures, claimed IDs 176–299) and CAN-03 (backdoor/RAT captures) — against the Stratosphere Malware Capture Facility (MCF, mcfp.felk.cvut.cz/publicDatasets/), prepared a bounded acquisition proposal (≤500 MB), and audited disposable temp files for repository cleanup.

**Principal finding: no Stratosphere MCF ransomware or backdoor capture is suitable for X14-candidate verification.**

| Decision gate | CAN-02 Ransomware | CAN-03 Backdoor/RAT |
|---|---|---|
| Flow labels verified | FAIL — NOT VERIFIED | FAIL — NOT VERIFIED |
| PCAP present for feature extraction | FAIL (only fetched capture lacks pcap) | FAIL (pcap cataloged but not acquired; read-only) |
| X9 Set A (31 features) compatible | FAIL — INCOMPATIBLE without pcap | FAIL — INCOMPATIBLE without pcap |
| Independent from X14 lineage | PARTIAL (254-1) / NO (Idem binary captures) | PARTIAL (151-1) |
| Recommended action | Retain Edge-IIoTset as verified source | Retain Edge-IIoTset as verified source |

**Verdict: FAIL for both CAN-02 and CAN-03.** MCF capture-level malware identity is documented; per-flow labels are not. X9 SetA cannot be computed/validated from Argus-only exports. Recommendation: retain the Edge-IIoTset (DNN-EdgeIIoT) pipeline as the verified source for CAN-02/CAN-03, and treat Stratosphere MCF as an unlabelled contextual reference only.

All 14 X15 deliverables are written and SHA-256 hashed (see `output_hashes.json`). Working tree status was noted: `src/protoids/train_protoids.py` and `src/protoids/training.py` carry uncommitted Task 5D.2 reliability changes; read-only rule respected — no source, artifact, dataset, or report modified.

---

## 2. Scope and constraints

Strictly read-only, as authorized in Task 6G-X15 Section 1:

- No downloads of PCAP, flow, or malware-binary artifacts from mcfp.felk.cvut.cz
- No login to any system
- No malware execution (binaries/zips are specimens: sandbox-only static inspection, never execute)
- No feature extraction (no X9 Set A computation from MCF artifacts)
- No ProtoIDS training, inference, calibration, or threshold work
- No validation/test-set access
- No X-IIoTID access
- No deletion of scientific artifacts
- No source or manifest changes

Permitted: fetching MCF capture/index pages via HTTP (done for 2 of 53 candidate captures), reading local X14/X8/DNN-EdgeIIoT/CTU-13 contrast references, writing new assessment files, and repository cleanup audit (documentation only; see Section 12).

---

## 3. MCF background relevant to label verification

- Capture naming: `CTU-Malware-Capture-Botnet-XXX[-N]`.
- Artifacts per capture: README (html/md), `.pcap`, `.biargus` (binary bidirectional Argus flows), `.binetflow` (text bidirectional Argus flows), `.capinfos`, `.dnstop`, `.passivedns`, `.tcpdstat`, `.weblogng`, `bro/`, malware-binary zip.
- **CTU-13 captures (e.g., 42 Neeris)** publish `.binetflow` **WITH a `label` column** (Background / Botnet / C&C / Normal; values From-Botnet / To-Botnet / From-Normal) — per-flow labels VERIFIED there (fetched contrast reference).
- **Later MCF ransomware/backdoor captures use standard Argus `binetflow` WITHOUT a label column** — no per-flow labels published. The only labelling artefact is `.mitm.weblog`, which is web/HTTP-specific and not consistently released (absent from 254-1 file table; not released for 151-1).
- Independence classes I1–I4 as defined in X9/X14 work: same-malware-binary captures sharing infrastructure are correlated (I1); distinct capture scenarios are I2/I3.

---

## 4. CAN-02 — Ransomware capture inventory (35 IDs)

Source: `ransomware_capture_inventory.csv` (35 rows). Enumerated exact ransomware IDs rather than trusting X14's range claim:

| Family | IDs |
|---|---|
| Cryptowall | 134-1 |
| Locky | 183-1, 184-1, 214-1, 221-1, 221-2, 236-1 |
| Ransomware (generic) | 224-1 |
| WannaCry | 252-1, 253-1, 254-1 (fetched), 256-1, 258-1, 270-1, 283-1 … 287-1, 290-1 … 297-1 |
| NotPetya | 288-1, 289-1, 298-1, 299-1 |

**Critical correction of an X14 claim:** X14 asserted "ALL IDs 176–299 are ransomware". This is inaccurate — many IDs in 176–299 are non-ransomware (e.g., 176-1 = Necurs, 177-1 = PUA Yantai, 205-1 = website). The exact ransomware/backdoor IDs are enumerated in the inventory CSVs.

**Fetched capture:** CTU-Malware-Capture-Botnet-254-1 (WannaCry). Capture page shows: pcap listed as absent ("NO PCAP" at observation time; a 3.6M `capture_win13.pcap` is named in the table but the file is not present), `capture_win13.biargus` 101K, `capture_win13.binetflow` 22K, zip password documented as "infected", infected host 192.168.1.123, duration ~1 hour. Standard Argus binetflow — no label column. `.mitm.weblog` mentioned in prose but **not listed in the file table** — web-only labels in any case.

**34 remaining IDs:** index-only; per-capture pages never fetched under this task; nothing verifiable beyond the MCF index listing.

---

## 5. CAN-03 — Backdoor/RAT capture inventory (18 IDs)

Source: `backdoor_capture_inventory.csv` (18 rows):

| Family | IDs |
|---|---|
| NjRAT | 117-1, 120-1, 120-2, 161-1, 230-1 |
| Gh0st RAT | 151-1 (fetched) |
| LuminosityLink | 187-1, 187-2 |
| RemoteAdmin Ammyy | 186-1, 190-1, 190-2, 192-1 … 192-5 |
| NanoCore | 229-1 |

**Fetched capture:** CTU-Malware-Capture-Botnet-151-1 (Gh0st RAT). Full file listing obtained: `2016-01-12-capture_win7.pcap` 6.4M, `.biargus` 346K, `.binetflow` 128K (all Argus), malware binary `toor.exe` in a zip (password not published on the page). **No checksums published for PCAP/flow files; no labeling documentation on the capture page** — no `.mitm.weblog` either. Capture timeline spans 2016-01-25 → 2016-02-12.

17 remaining IDs: index-only.

---

## 6. Flow-label verification (Section 6 of X15 — the critical gap)

Sources: `ransomware_flow_label_verification.csv` (32 rows) + `backdoor_flow_label_verification.csv` (19 rows).

**Verdict for CAN-02: Flow labels NOT VERIFIED.** 254-1 is the only fetched ransomware capture; its binetflow has no label column; `.mitm.weblog` labels (web-only) are referenced in prose but absent from its file table; no flow-labeling procedure documented; per-flow labels would require external inference (e.g., flows to/from 192.168.1.123) — outside this read-only task.

**Verdict for CAN-03: Flow labels NOT VERIFIED.** 151-1 is the only fetched backdoor capture; standard Argus binetflow without label column; no `.mitm.weblog` released; no labeling documentation whatsoever on the capture page.

Contrast: CTU-13 capture 42 (Neeris) proves the MCF *can* publish per-flow labels (binetflow.2format WITH label column) — but that practice does not extend to the MCF ransomware/backdoor captures assessed here.

**Conclusion:** both candidate sets fail the most important X15 criterion (verified per-flow flow labels).

---

## 7. Capture independence

Source: `capture_independence_assessment.csv`.

- 254-1 (WannaCry): class I2-ish — capture-level independence plausible, distinct host/session from Edge-IIoTset X14 lineage → independent of X14. But pcap absent, so unavailable for validation.
- 252-1/253-1/256-1/258-1/270-1/283-1…287-1/290-1…297-1 (WannaCry): class I1 — share the identical WannaCry binary with 254-1 → correlated traffic, NOT independent; no added verification value.
- 151-1 (Gh0st RAT): class I2 — distinct capture, full listing fetched, independent of X14 lineage. But labels unverified.
- Remaining 49 IDs: class I3 — not independently assessed (index-only).

---

## 8. PCAP-flow pairing

Source: `pcap_flow_pairing_assessment.csv`.

- 254-1: PCAP absent at observation time ("NO PCAP"); biargus+binetflow present but decoupled from the missing pcap — flow timestamps unverifiable against packet capture; X9 packet-derived features unrecomputable. Pairing UNVERIFIED.
- 151-1: pcap 6.4M cataloged, biargus/binetflow present; pairing internally consistent but not downloaded (read-only), so pairing not physically verified.
- All others: index-only, pairing unknown.

---

## 9. X9 Set A compatibility

Source: `x9_set_a_compatibility.csv`.

X9 Set A = 31 PCAP-only features (flow duration; fwd/bwd packet and byte counts; packet-length mean/std/max/min; IAT mean/std/max/min; fwd/bwd IAT; flow packets/s and bytes/s; TCP flag FIN/SYN/RST/PSH/ACK/URG/CWR/ECE counts incl. directional; init fwd/bwd window bytes; active/data packets; segment size min; active/idle periods), requiring bidirectional 5-tuple flows with 30s idle timeout + 0.5s burst gap.

Result: fundamental incompatibility with Argus-only exports:

- Computable from Argus exports only: flow duration, packet counts, byte counts, derived rates (~8–10 of 31 features).
- **Requiring pcap (~21 of 31 features):** per-packet IAT statistics (any direction), per-packet length statistics, per-packet TCP flag counts (incl. directional FIN/SYN/...), initial window bytes, active data packets, segment-size min, active/idle periods.

**Verdict:** X9 Set A is INCOMPATIBLE with Stratosphere MCF Argus exports for both CAN-02 and CAN-03 — packet capture is mandatory for the majority of features, and pcap is absent (254-1) or unacquired under read-only (151-1).

---

## 10. Candidate capture selection

Source: `candidate_capture_selection.csv`.

No capture meets the X15 selection criteria (verified flow labels + pcap present + X9-compatible + independent from X14 lineage).

| Subset | Best candidate | Why not selectable |
|---|---|---|
| CAN-02 Ransomware | 254-1 (WannaCry) | pcap absent; flow labels NOT VERIFIED; only usable as contextual reference |
| CAN-03 Backdoor | 151-1 (Gh0st RAT) | labels NOT VERIFIED (no labeling docs, no weblog); pcat not acquired (read-only); X9 partially incomputable |

**FINAL X15 SELECTION: NONE.** All WannaCry IDs beyond 254-1 excluded (same binary lineage → I1-correlated). All NotPetya and all other families excluded (index-only, I3). Recommendation: retain Edge-IIoTset as verified source.

---

## 11. Bounded acquisition proposal (≤500 MB)

Source: `bounded_acquisition_manifest.csv` (10 rows).

No acquisition was performed (read-only). The proposal caps at ≈7 MB total if later authorized:

- MAN-001/MAN-002: capture pages already fetched (~0.1 MB).
- MAN-003/MAN-004: 254-1 biargus+binetflow ≈ 0.1 MB (corroboration only; labels remain unverified).
- MAN-005: 151-1 pcap ≈ 6.4 MB — conditional ONLY on explicit user authorization + acceptance of UNVERIFIED labels; malware pcap, sandbox review only, never execute.
- MAN-006/MAN-007: 151-1 biargus+binetflow ≈ 0.5 MB.
- MAN-008/MAN-009: malware binary zips (151-1 `toor.exe`; 254-1 zip, password "infected") — **DO NOT DOWNLOAD / DO NOT EXECUTE under current scope**; static sandbox inspection only.
- MAN-010: task finding — no capture meets selection criteria; no bounded acquisition recommended under current findings.

**Bound:** well under the ≤500 MB maximum. Full acquisition (if later authorized) ≈ 7 MB; malware-binary zips explicitly excluded from the bound.

---

## 12. License and provenance assessment

Source: `license_and_provenance_assessment.json`.

- License terms: **not stated** on fetched MCF capture pages — treat as academic/research use, attribution to Stratosphere/CTU-FELK required, redistribution and commercial use treated as prohibited without explicit clearance.
- Provenance: PARTIAL — capture identity and Argus collection method documented; **no checksums published for PCAP/biargus/binetflow files** (malware-binary checksums only where published); per-flow label provenance absent for CAN-02/CAN-03 captures.
- Malware-binary handling: zips present (254-1 password documented "infected"; 151-1 `toor.exe` zip password unknown) — never execute; static sandbox inspection only.

---

## 13. Section 11 — Repository cleanup audit

Source: `repository_cleanup_audit.json`.

Audit scope: root-level disposable-looking files; protected directories (src/, tests/, datasets/, experiments/, reports/, .claude/, .git, venvs) excluded from deletion.

Six deletion conditions (all must hold): not under src/, not under tests/, not under datasets/, not under reports/, not under experiments/, not referenced by any tracked/executed workflow or provenance record.

Assessed 16 root-level candidates (bg_test.txt, output.txt, smoke_test_bg.out, temp_output.txt, torch_test.txt, training_output.txt, `tatus --short`, memwise_report.txt, final_verification.py, final_verify.py, analyze_threshold.py, verify_open_set.py/2/3, test_label_mapping.json, test_manifest.json, test_scaler.joblib, `src/protoids/dataset.py.backup`, `src/protoids/training.py.bak2`, `.venv_repro/`).

**Result: 0 deleted, 16 preserved.** Every candidate fails at least one condition — most critically condition 6, since all are enumerated in historical task-5 experiment provenance records (e.g. `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/experiment_record.json` git-status listings; task-4/task-5 forensic/artifact inventories). Deleting them would make those audit records inconsistent with the filesystem. No deletion was performed, consistent with the X15 read-only mandate and the standing instruction not to delete scientific artifacts. Any future cleanup requires explicit user approval.

Working tree note: `src/protoids/train_protoids.py` and `src/protoids/training.py` carry uncommitted Task 5D.2 changes (loss-label validation, known-only val accuracy, checkpoint resume). Untracked root scripts/dataset backups exist. Left untouched per read-only rule.

---

## 14. Evidence register

Source: `evidence_register.csv` (E-001 … E-024). X15 evidence chain: captured MCF pages (E-001, E-002), CTU-13 contrast reference (E-003), X14 deliverables (E-004 … E-007), DNN-EdgeIIoT/X8 references (E-008, E-009), all 14 X15 deliverables (E-010 … E-023), and this report (E-024). All reads read-only.

---

## 15. Final decision gates

| Gate | Ransomware CAN-02 | Backdoor CAN-03 |
|---|---|---|
| Flow-label reliability verified | FAIL — NOT VERIFIED | FAIL — NOT VERIFIED |
| Suitable for X9 Set A validation | FAIL — INCOMPATIBLE (pcap absent) | FAIL — INCOMPATIBLE (pcap not acquired) |
| Independent, acquisition-bounded candidate | NONE selected | NONE selected |
| Recommendation | Retain Edge-IIoTset (DNN-EdgeIIoT) as verified source for CAN-02; MCF 254-1 only as contextual reference | Retain Edge-IIoTset (DNN-EdgeIIoT) as verified source for CAN-03; MCF 151-1 only if labels externally established |

**Overall X15 verdict:** No Stratosphere MCF ransomware or backdoor capture is verified-suitable for X14 top-candidate flow-label verification or X9 Set A validation under the read-only constraint.

---

## 16. Stop condition

Per Task 6G-X15 Section 14: **STOP after this X15 report.** Await explicit user approval before any: download, acquisition, feature extraction, threshold calibration, source change, training, test evaluation, repository deletion, or follow-up task.

All work performed under this task is read-only reporting and artifact auditing. All new files live under:
- `experiments/dnn_edgeiiot_task6g_x15_stratosphere_verification/` (14 deliverables)
- `reports/task6g_x15_stratosphere_capture_and_label_verification_report.md` (this report)

Integrity hashes for all deliverables are recorded in `output_hashes.json` (this report's hash will be added after final write). No existing file was modified or deleted.
