# Task 6G-X10 — Independent Capture Feasibility and Validation Audit

**Task:** 6G-X10 (read-only research and data-provenance audit; feasibility study only)
**Directory:** `experiments/dnn_edgeiiot_task6g_independent_capture_audit/`
**Report:** `reports/task6g_independent_capture_feasibility_report.md`
**Date:** 2026-12-07
**Status:** STOP after Task 6G-X10. No downloads, no Stage 3, no model training, no other task automatically.

---

## 1. Executive verdict

**Feasibility verdict: FEASIBLE WITH LIMITATIONS.**

The observed Ransomware-vs-Normal separation (max \|Cohen's d\| = 4.5308, exact-vector overlap 0.2558 vs Normal in Task 6G-X9) was established against exactly **one** Normal capture (`Heart_Rate.pcap`). Because flows from the same PCAP share capture conditions (device, sensor template, capture window, network position) and are not independent replicates, capture-level confounding cannot be ruled out.

This audit finds:

| Question | Answer |
|---|---|
| Independently documented Normal captures | **10** (10 distinct sensor/device pairs: Distance, Flame_Sensor, Heart_Rate, IR_Receiver, Modbus, Soil_Moisture, phValue, Sound_Sensor, Temperature_and_Humidity, Water_Level) |
| Normal captures independent of the currently-used Heart_Rate | **9** |
| Independently documented Ransomware captures | **1** (no independent validation capture) |
| Independently documented Backdoor captures | **1** (no independent validation capture) |
| Leave-one-capture-out validation | **PARTIAL** — feasible for Normal-only comparisons; not feasible for any validation involving Ransomware or Backdoor |
| Capture confounding addressable | **PARTIAL** — Normal-side device/session confounding addressable via the 9 other Normal sensors; Ransomware/Backdoor side unresolvable with single captures |
| Source access / provenance complete | **NO** — IEEE DataPort requires login; à-la-carte per-file download unconfirmed; no checksums published; Kaggle mirror parity to IEEE unproven; Kaggle license (CC BY-NC-SA 4.0) differs from IEEE (CC BY 4.0) |

**Conclusion:** Capture-level Normal validation is feasible (9 additional Normal sensor captures documented). Ransomware-side and Backdoor-side independent validation is **not possible** with currently documented captures — each exists as exactly one capture. The central research question ("genuine attack behaviour vs capture-specific conditions") remains **unresolved for Ransomware** until an independent Ransomware capture is obtained and verified.

---

## 2. Preflight and preservation verification

All preflight checks (read-only) completed; repository state and source integrity are consistent.

| Check | Result |
|---|---|
| Repository root | `C:\Users\LENOVO\Desktop\workspace\Capstone Project` |
| Git branch | `protoids-next` |
| Git status | No new commit; two pre-existing unstaged source modifications (`src/protoids/train_protoids.py`, `src/protoids/training.py`) — **pre-existing, not from X10**; X10 wrote only to its own audit directory + this report |
| `reports/task6g_pcap_stage1_report.md` | Present (verified) |
| `reports/task6g_pcap_stage2_feature_engineering_report.md` | Present (read; X9 results context) |
| `reports/task6g_x9_closure_audit.md` | Present (read; X9 closure context) |
| `reports/task6g_original_traffic_data_feasibility_report.md` | Present (read; X7 feasibility context) |
| `reports/task6g_pcap_stage1_source_access_audit.md` | Present (read; full X8 audit context) |
| Stage 1 & 2 manifests/metadata inspected | Verified (download_manifest.json, analysis_metadata.json, output_hashes.json) |
| Six X8 source files + hashes verified | 6/6 match `download_manifest.json` (SHA-256 + sizes) |
| Consolidated CSV hash | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — matches |
| Lingering processes 457 & 316 | Still present; neither terminated, suspended, or modified; neither belongs to X10 |
| Write targets confined | X10 wrote only to `experiments/dnn_edgeiiot_task6g_independent_capture_audit/` and `reports/task6g_independent_capture_feasibility_report.md` |
| Existing artifacts modified | None |

**State is consistent. Proceeding.**

---

## 3. Current X8/X9 experimental limitations

The limitation motivating this task, restated from Tasks 6G-X8/6G-X9:

- The Ransomware-vs-Normal separability evidence is based on **one Normal sensor capture** (`Heart_Rate.pcap`, 10,472 flows) and **one Ransomware capture** (`Ransomware attack.pcap`, 825 flows).
- Set A (31 features): 15 features pass all three gates vs Normal; max \|d\| = 4.5308 (`syn_rate`); overlap 0.2558. Independent reproduction (X9 Step 3) AGREED with X8 on all seven checks.
- Set B (37 features): 19 pass; adds 4 derived features but 41 redundant pairs (|r| > 0.90); rate-derived features show segment instability (mean segment drift 0.37; up to 2.27 for `packets_per_second`).
- Flows from the same PCAP are not independent replicates; capture-level confounding (device, capture window, template, network position) cannot be disentangled from attack behaviour.
- Backdoor (second PCAP) also separates from Normal (overlap 0.1467) — consistent with a real behavioural signal but insufficient to disentangle capture effects.
- **Downstream implication (X9):** any model must be validated against additional Normal captures before deployment; results establish within-dataset separability, not cross-capture generalization. The 15 gate-passing features are **not** a proven general Ransomware detector.

---

## 4. Capture inventory

Full inventory in `capture_inventory.csv` (31 documented captures across classes of interest and contextual references). Summary:

### Ransomware (target class) — 1 capture only
| File | Type | Verified? | Role |
|---|---|---|---|
| `Ransomware_attack.csv` | CSV | Mirror-inferred; filename corroborated | Target material (CSV pair) |
| `Ransomware attack.pcap` | PCAP | **Yes — locally hash-verified; X8 flow extraction produced 825 Ransomware flows** | Target material (primary) |

### Backdoor (reference class) — 1 capture only
| File | Type | Verified? | Role |
|---|---|---|---|
| `Backdoor_attack.csv` | CSV | Mirror-inferred; filename corroborated | Reference material (CSV pair) |
| `Backdoor_attack.pcap` | PCAP | **Yes — locally hash-verified; X8 flow extraction produced 1,050 Backdoor flows** | Reference material (secondary) |

### Normal (primary confounder) — 10 distinct sensor captures
| File(s) | Sensor | Distinct session? | Verified? |
|---|---|---|---|
| `Heart_Rate.csv` / `Heart_Rate.pcap` | Heart_Rate | Yes — distinct sensor/device | **Yes — locally hash-verified; currently used Normal capture (10,472 flows)** |
| `Distance.csv` / `Distance.pcap` | Distance | Yes — distinct sensor/device | Mirror-inferred only (not IEEE-confirmed; not locally verified) |
| `Flame_Sensor.csv` / `Flame_Sensor.pcap` | Flame_Sensor | Yes — distinct sensor/device | Mirror-inferred only |
| `IR_Receiver.csv` / `IR_Receiver.pcap` | IR_Receiver | Yes — distinct sensor/device | Mirror-inferred only |
| `Modbus.csv` / `Modbus.pcap` | Modbus | Yes — distinct sensor/device | Mirror-inferred only |
| `Soil_Moisture.csv` / `Soil_Moisture.pcap` | Soil_Moisture | Yes — distinct sensor/device | Mirror-inferred only |
| `phValue.csv` / `phValue.pcap` | phValue | Yes — distinct sensor/device (inferred) | Not enumerated read-only (size/PCAP name unknown) |
| `Sound_Sensor.csv` / `Sound_Sensor.pcap` | Sound_Sensor | Yes — distinct sensor/device (inferred) | Not enumerated read-only |
| `Temperature_and_Humidity.csv` / `Temperature_and_Humidity.pcap` | Temperature_and_Humidity | Yes — distinct sensor/device (inferred) | Not enumerated read-only |
| `Water_Level.csv` / `Water_Level.pcap` | Water_Level | Yes — distinct sensor/device (inferred) | Not enumerated read-only |

### Contextual references (not part of bounded scope)
DDoS (HTTP/ICMP/TCP SYN/UDP Flood), MITM (ARP spoofing + DNS), OS Fingerprinting, Password, Port Scanning, SQL injection, Uploading (withheld unknown class index 12 in ProtoIDS), Vulnerability scanner, XSS — one capture each, single session.

### Critical distinctions (per task requirements)
1. **Separate files ≠ separate captures:** e.g., `Ransomware_attack.csv` and `Ransomware attack.pcap` are two files from ONE capture session.
2. **Separate capture sessions:** Each Normal sensor is inferred to be a distinct session on a distinct device. Ransomware and Backdoor are each one session.
3. **Separate devices/sensors:** 10 distinct Normal sensor types documented.
4. **Independent collection environments:** NOT documented read-only — cannot confirm whether sensors were tapped simultaneously/on the same network segment (this is an unresolved question, marked UNKNOWN rather than assumed).
5. **PCAP filenames for phValue/Sound_Sensor/Temperature_and_Humidity/Water_Level:** NOT IEEE-documented; mirror-inferred only. Sizes for these four not enumerated read-only. Marked UNKNOWN rather than guessed.

---

## 5. Independence assessment

Full assessment in `capture_independence_assessment.csv`.

| Traffic class | Captures documented | Distinct sessions/devices | Currently used | Independent validation captures available | Leave-one-capture-out | Confounding addressable? |
|---|---|---|---|---|---|---|
| Normal | 10 | 10 (inferred distinct sensor/device sessions) | `Heart_Rate.pcap` | 9 (all sensors except Heart_Rate, assuming source access) | PARTIAL — Normal side only | PARTIAL — Normal-side yes; Ransomware-side no |
| Ransomware | 1 | 1 | `Ransomware attack.pcap` | 0 | No | No — single capture |
| Backdoor | 1 | 1 | `Backdoor_attack.pcap` | 0 | No | No — single capture |

**Interpretation:**

- **Normal-side confounding is addressable in principle:** 9 other Normal sensor captures are documented, each from a distinct device/sensor. A leave-one-Normal-capture-out design (train/reference on k−1 Normal captures, validate on the held-out Normal capture) is feasible if source access is obtained.
- **Ransomware-side confounding is NOT addressable today:** Ransomware exists as exactly one capture. Any Ransomware validation necessarily reuses the same capture/session, so capture-specific behaviour (e.g., how this particular Ransomware sample behaves in this particular network) cannot be disentangled from genuine Ransomware behaviour.
- **Backdoor-side confounding is NOT addressable today:** same single-capture limitation.
- **Full three-class leave-one-capture-out is not possible** until at least one additional independent Ransomware capture (and ideally Backdoor) is obtained and verified.

---

## 6. Source provenance and licensing

Full matrix in `source_provenance_matrix.csv`; detailed access assessment in `source_access_assessment.json`.

| Source | Role | Authentication | Per-file access | Checksums | License | Suitable? |
|---|---|---|---|---|---|---|
| **IEEE DataPort** (DOI 10.21227/mbc1-1h68) | Authoritative source | Yes (IEEE account login; "Subscription Required") | Unconfirmed — full zip 1.48 GB presented; à-la-carte unconfirmed read-only | None published | CC BY 4.0; cite IEEE Access paper | **Partially** — authoritative but access-gated, no checksums, à-la-carte unconfirmed |
| **Kaggle mirror** (mohamedamineferrag) | Third-party mirror (likely lead-author mirror — same surname) | Yes for CLI (Kaggle API token) | Yes (Kaggle CLI `-f` supported) | None published | CC BY-NC-SA 4.0 (more restrictive than IEEE CC BY 4.0) | **Partially** — technically per-file but parity to IEEE unproven; license differs |
| **GitHub nickjeffrey/ensemble_learning** | Documentation only — hosts NO data | No | N/A | N/A | MIT (code/docs only) | **No** — no data files; points to IEEE DataPort |

Key findings:

- **No checksums are published** by IEEE DataPort or Kaggle (per-file or whole-collection). Any downloaded original PCAP/CSV would be received without cryptographic integrity verification against a reference. The only verifiable local hash remains the existing consolidated CSV (`1d3ef6c7…`).
- **Kaggle mirror equivalence to IEEE is unproven:** total_size_bytes ~11.25 GB vs IEEE ~12 GB uncompressed (order-of-magnitude match only), same author surname, same folder structure — suggestive, not proof of byte-identical files.
- **Do not assume public availability implies permission to download or use data.** Kaggle's CC BY-NC-SA 4.0 is more restrictive than IEEE's CC BY 4.0 (Non-Commercial + ShareAlike). Commercial use of IEEE data requires lead-author permission.
- **No credentials accessed:** the pre-existing `~/.kaggle/kaggle.json` was never read or handled by this assistant. No download was performed.

---

## 7. Future validation protocol

Full design in `validation_protocol_design.json`. Summary by required dimension:

### A. Capture independence
- Training/reference captures and validation captures must be **distinct capture sessions**. Never randomly split flows from the same capture and call that independent validation.
- Capture identifiers kept exclusively for grouping/audit; never model features.
- Any design/tuning using `Heart_Rate.pcap` is invalidated for validation on `Heart_Rate.pcap` itself.

### B. Class coverage (minimum useful)
- Normal: ≥2 distinct captures (Heart_Rate + one other sensor).
- Ransomware: ≥2 distinct captures — **currently impossible** (1 documented).
- Backdoor: ≥2 distinct captures — **currently impossible** (1 documented).
- If only Normal has multiple captures, capture-level stability can be assessed for Normal only; no cross-capture generalization for Ransomware/Backdoor.

### C. Feature consistency
- Start from Task 6G-X9 **Set A** (31 PCAP-only conservative features).
- The 15 gate-passing features are a **candidate pool**, subject to capture-level validation — not automatically frozen.
- Do **not** freeze all 31 features automatically.
- Do **not** use Set B rate-derived features as primary candidates unless X9 segment instability (e.g., `packets_per_second` drift 2.27) is resolved across independent captures.

### D. Extraction consistency
Versioned, identical rules across captures: same bidirectional flow construction (5-tuple key, direction from first-seen packet), same 30 s idle timeout, same 0.5 s burst gap, same IP-only packet filtering, same feature definitions, same retransmission/malformed treatment, same missing-value policy, same identifier leakage screening. Extraction script and parameters version-controlled and recorded per capture.

### E. Confounding and robustness
Record/control: capture duration, device/sensor type, protocol composition, traffic volume, collection environment/network position, time discontinuities, background traffic, class-specific acquisition conditions. Stratify by capture/session and device/sensor type — never pool flows across captures as independent replicates.

### F. Statistical analysis
- Within-capture distribution summaries (n, mean, std, min, p25, median, p75, max).
- Between-capture variation per feature across Normal sensors.
- Capture-level effect sizes (Cohen's d, MI per capture-pair), not pooled-flow.
- Leave-one-capture-out feasible for Normal only (10 captures); not for Ransomware/Backdoor.
- Feature stability across sessions; CIs via capture-level (not flow-level) resampling where sufficient captures exist.
- **Do not claim statistical independence from flow counts alone.**

---

## 8. Risks and unresolved questions

| Risk / question | Status |
|---|---|
| Independent Ransomware capture does not exist in documented collection | **RESOLVED (negative)** — 1 capture only |
| Independent Backdoor capture does not exist | **RESOLVED (negative)** — 1 capture only |
| IEEE DataPort à-la-carte per-file download | **UNKNOWN** — read-only research insufficient; authenticated UI access would be needed |
| IEEE DataPort range-request support for partial ZIP inspection | **UNKNOWN** |
| Byte-equivalence of Kaggle mirror to IEEE DataPort originals | **UNKNOWN** — not proven |
| Normal PCAP exact filenames for phValue/Sound_Sensor/Temperature_and_Humidity/Water_Level | **UNKNOWN** — mirror-inferred only, not IEEE-confirmed |
| Per-file sizes for phValue/Sound_Sensor/Temperature_and_Humidity/Water_Level | **UNKNOWN** — not enumerated read-only |
| Whether Normal sensors were tapped in independent collection environments vs same segment/time | **UNKNOWN** — not documented read-only |
| Usability of TCP/flow traffic in Non-Heart_Rate Normal PCAPs | **UNKNOWN** — those PCAPs not inspected read-only (only Heart_Rate.pcap was flow-extracted in X8) |
| Whether `Ransomware_attack.csv` duplicates rows in `DNN-EdgeIIoT-dataset.csv` | **UNKNOWN** — requires row-level comparison after download |
| Downloaded file integrity without published checksums | **UNVERIFIABLE** locally — a documented limitation, not a blocker |

Per task rules, uncertainty is **not resolved by assumption**; each is marked UNKNOWN.

---

## 9. Recommended next step

1. **Confirm source access path:** obtain explicit user approval for a bounded, authenticated download via **IEEE DataPort** (authoritative), confirming à-la-carte per-file support before any transfer; if the IEEE UI forces the full 1.48 GB zip, reassess before extracting (bounded intent would be exceeded).
2. **If download approved (bounded):** acquire `Ransomware attack.pcap` (already have), `Heart_Rate.pcap` (already have), plus **one additional independent Normal sensor capture** (recommend `Heart_Rate` is already held; choose the smallest additional Normal pair to keep footprint minimal, e.g. `Modbus` ≈21 MB PCAP per mirror-sourced size, subject to IEEE verification).
3. **Then** execute the validation protocol design (Section 7 / `validation_protocol_design.json`): leave-one-Normal-capture-out comparison, capture-level effect sizes, feature stability across Normal sensors — to determine whether the X8/X9 Ransomware-vs-Normal separation holds across independent Normal captures or is capture-conditioned.
4. **Do not** proceed to Ransomware-side leave-one-capture-out until an independent Ransomware capture is sourced.

**STOP after Task 6G-X10:** no downloads, no Stage 3, no model training, no automatic next task without explicit user approval.

---

## 10. Deliverable inventory and hashes

Artifacts under `experiments/dnn_edgeiiot_task6g_independent_capture_audit/` (new files only; nothing existing modified). SHA-256 verified against `output_hashes.json` (all matched on re-computation):

| File | Role | SHA-256 |
|---|---|---|
| `capture_inventory.csv` | Documented capture inventory (31 captures) | `be199dd71093bf34aa25b29335d2a49248e70c68d255e38b3f0d8f684284e35c` |
| `source_provenance_matrix.csv` | Source assessment (IEEE DataPort, Kaggle mirror, GitHub) | `2b168b85f09b9931b98878d55d4151733d80abb47396b748d415c612edf026e5` |
| `capture_independence_assessment.csv` | Per-class independence / LOOCV assessment | `e030159c52710b53127017eddf1f060debd67907d7646b38b8df8ba463831c14` |
| `validation_protocol_design.json` | Future validation protocol (sections A–F) | `7f6471b9b1c4897a6b5c6095cb0ad34fb13f86040039acc1293c418adb75e741` |
| `source_access_assessment.json` | Source access, licensing, provenance detail | `141be0db8766f555216010f6cc5e3a510ad53e9106da1780e23304eed3913f7c` |
| `analysis_metadata.json` | Inputs, decisions, limitations, provenance | `7b1f9d4d7925791e3cba8c8e423475d5f393c22c9f788e1d15dbf9df25f6f89d` |
| `output_hashes.json` | SHA-256 manifest of the above 6 deliverables | (self-referential manifest) |

See `analysis_metadata.json` for full input hashes (consolidated CSV `1d3ef6c7…`, six X8 source files verified against manifest), the seven checks performed, and the explicit prohibited-operations list.

Input integrity re-verified during this audit: consolidated CSV `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` matches; download manifest present; six X8 source file hashes verified in prior X9 closure audit; no existing artifact modified by X10.

---

## 11. Explicit confirmation — no prohibited operations

Confirmed that **none** of the following occurred in Task 6G-X10:

- No download of any dataset, archive, PCAP, CSV, or other external file (IEEE DataPort, Kaggle mirror, or otherwise).
- No access to X-IIoTID.
- No modification of existing source files, datasets, or previous experiment artifacts (Task 5B–5P, 6A–6G, X7, X8, X9 all untouched).
- No feature extraction or new flow-matrix generation.
- No model training, prototype initialization, inference, or threshold calibration.
- No access to test or unknown-validation partitions.
- No change to existing feature sets or experiment configurations.
- No commits to Git.
- No credentials, tokens, cookies, or private configuration exposed or accessed (the pre-existing `~/.kaggle/kaggle.json` was never read).
- No assumption that public availability implies permission to download or use data.

This task was strictly read-only research and data-provenance auditing. All uncertain facts are marked UNKNOWN rather than guessed.

**Task 6G-X10 complete. STOP — no further tasks without explicit user approval.**
