# Task 6G-X7 — Original Traffic Data Availability and Feature Recovery Feasibility Audit

**Status:** COMPLETE — read-only audit executed; all 8 deliverables + report written; independently verified; stopped awaiting explicit user approval before any download or new experiment.

**Scientific verdict: WORTH DOWNLOADING — WITH LIMITATIONS.** Original-traffic recovery (PCAP flow-level features) is a plausible but unproven path to leakage-safe Ransomware-separating features. The download is small (1.5 GB compressed for the full 51-file Edge-IIoTset2023 collection; the Ransomware-focused subset is likely < 0.5 GB), Ransomware capture material is identifiable by exact file name (`Ransomware_attack.csv` / `Ransomware attack.pcap`), and flow-level features absent from the CSV (duration, packet/byte counts, IAT, directional flags, burst/periodicity) are potentially behaviorally discriminative. However, no evidence exists that any recovered feature will separate Ransomware from Normal/Backdoor, leakage risk must be re-screened per extracted feature, and this audit performs no download, no extraction, no training, and no inference.

---

## 1. Scope and method

- **Dataset under audit:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`, 2,219,201 rows × 63 columns, SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — verified unchanged before and after this audit.
- **Prior evidence leveraged (read-only reuse only):**
  - Task 6G-X5: four-feature `tcp.len`/`tcp.flags`/`icmp.checksum`/`tcp.connection.syn` viability audit — PASS WITH LIMITATIONS; Ransomware inseparable from Normal (max d = 0.0958).
  - Task 6G-X6: Ransomware feature discovery over all 61 CSV features on known-train only — FAIL; max low-leakage \|Cohen's d\| vs Normal = 1.19 (`arp.opcode`) but near-constant (99.7% zero, MI ≤ 0.00051 bits); 100% of Ransomware rows bit-identical to Normal under the Conservative set; ≥ 99.96% bit-identical to Backdoor under every set.
- **Question:** Do the original Edge-IIoTset2023 captures (individual attack/normal CSVs + PCAPs) contain additional legitimate network-behavior information not retained in the selected 63-column CSV — i.e., is original-traffic recovery a credible path to additional leakage-safe Ransomware discrimination features?
- **Strictly read-only:** no downloads, no PCAP inspection, no training, inference, scaler fitting, threshold calibration, test/validation access, partitioning, or modification of any existing Task 5/6 artifact. All new files confined to `experiments/dnn_edgeiiot_task6g_original_data_feasibility/` plus this report under `reports/`.

Deliverables:

| File | Phase |
|---|---|
| `repository_structure_audit.json` | Phase 1 — repository structure and provenance research |
| `existing_csv_information_audit.json` | Phase 2 — existing CSV information audit |
| `pcap_feature_recovery_matrix.json` | Phase 3 — PCAP feature recovery feasibility matrix |
| `ransomware_data_availability.json` | Phase 4 — Ransomware data availability |
| `download_storage_estimates.json` | Phase 5 — download/storage planning (estimates only) |
| `scientific_recommendation.json` | Phase 6 — scientific recommendation |
| `data_provenance.json` | Dataset hash + read-only attestation |
| `output_hashes.json` | SHA-256 of each deliverable |
| `reports/task6g_original_traffic_data_feasibility_report.md` | This report |

---

## 2. Phase 1 — Repository structure and provenance research

Research (read-only, public sources only):

| Item | Finding |
|---|---|
| GitHub repository | `nickjeffrey/ensemble_learning` (public, MIT, 38 commits) |
| Repository contents | Jupyter notebooks + preprocessing docs only: `Edge-IIoTset2023.ipynb`, `Edge-IIoTset2023_dataset_preprocessing.md`, `CIC_IOT_Dataset2023.ipynb`, `CIC_IOT_Dataset2023_dataset_preprocessing.md`, `README.md`, `LICENSE` |
| Raw data in repository | None — no CSV or PCAP files hosted |
| Original dataset source | Edge-IIoTset2023 on IEEE DataPort |
| Documented collection size | 51 files; 1.5 GB compressed / ~12 GB uncompressed (aggregate figures only) |
| Selected CSV | `DNN-EdgeIIoT-dataset.csv`: 2,219,202 lines (incl. header), 63 features; consolidated/encoded ML-ready CSV, separate source from individual CSVs and PCAPs |
| Sibling CSV | `ML-EdgeIIoT-dataset.csv` mentioned alongside |

Exact file names documented for original traffic:

| Type | Files |
|---|---|
| Ransomware CSV | `Ransomware_attack.csv` |
| Ransomware PCAP | `Ransomware attack.pcap` |
| Backdoor CSV | `Backdoor_attack.csv` |
| Backdoor PCAP | `Backdoor_attack.pcap` |
| Normal CSVs (10 sensors) | `Distance.csv`, `Flame_Sensor.csv`, `Heart_Rate.csv`, `IR_Receiver.csv`, `Modbus.csv`, `phValue.csv`, `Soil_Moisture.csv`, `Sound_Sensor.csv`, `Temperature_and_Humidity.csv`, `Water_Level.csv` (each under `Normal traffic/<sensor>/`) |
| Normal PCAPs | Matching `.pcap` files under Normal traffic folders; exact names not documented |
| Other attack PCAPs (examples) | DDoS HTTP/ICMP/TCP SYN/UDP Flood Attacks, MITM (ARP spoofing + DNS) Attack, OS Fingerprinting attack, Password attacks, Port Scanning attack, SQL injection attack, Uploading attack, Vulnerability scanner attack, XSS attacks |

Metadata NOT documented: checksums, formal schema, preprocessing scripts, per-file sizes, per-file checksums, licensing/attribution requirements (access documented as shell commands only: wc, grep, cat, cp, unzip).

**Conclusion Phase 1:** The original Edge-IIoTset2023 data exists as a 51-file collection on IEEE DataPort. Ransomware material is identifiable by exact file name, but whether `Ransomware_attack.csv` duplicates or extends the Ransomware subset inside `DNN-EdgeIIoT-dataset.csv` is unknown without downloading and comparing.

---

## 3. Phase 2 — Existing CSV information audit

The CSV header (63 columns: 61 features + `Attack_label` + `Attack_type`) was verified by read-only header scan.

**Present packet/header fields (61)** span: frame, IP, ARP, ICMP, HTTP, TCP, UDP, DNS, MQTT, MBTCP groups.

**Absent flow-level fields (12):** `flow_duration`, `fwd_packet_count`, `bwd_packet_count`, `fwd_byte_count`, `bwd_byte_count`, `packet_length_statistics`, `inter_arrival_time_statistics`, `tcp_flag_distribution_by_direction`, `connection_initiation_behavior`, `connection_termination_behavior`, `retransmission_statistics`, `burst_and_periodicity_statistics`.

**Availability assessment:** no packet direction (fwd/bwd), no timing/IAT, no connection duration, no packet counts, no byte counts, no flow-level aggregates. `tcp.payload` is present but constant near-zero and classified high-leakage risk.

**Leakage classification (reused from X6, read-only):** 26 high-risk, 6 moderate-risk, 32 low-risk features. High-risk examples: `tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.srcport`, `tcp.dstport`, `ip.src_host`, `ip.dst_host`, `frame.time`, `mqtt.msgtype`, `mqtt.topic_len`.

**Reconstructability conclusion:** None of the 12 absent flow-level fields can be reconstructed from the existing 61 CSV columns. They require original PCAP/packet capture processing. Original traffic captures are therefore the only credible source for the missing flow-level behavioral features.

---

## 4. Phase 3 — PCAP feature recovery feasibility matrix

Twelve candidate flow-level features were evaluated (research-based; PCAPs not downloaded or inspected — extractability claims reflect standard PCAP flow-extraction capability, e.g. scapy/tshark/Zeek, not direct observation):

| Feature | Extractable from PCAP | Available in CSV | Leakage risk | Likely useful for Ransomware |
|---|---|---|---|---|
| flow_duration | Yes | No | Low–moderate | Uncertain |
| fwd_packet_count | Yes | No | Low | Uncertain |
| bwd_packet_count | Yes | No | Low | Uncertain |
| fwd_byte_count | Yes | No | Low | Uncertain |
| bwd_byte_count | Yes | No | Low | Uncertain |
| packet_length_statistics | Yes | No | Low | Uncertain |
| inter_arrival_time_statistics | Yes | No | Low–moderate | Uncertain |
| tcp_flag_distribution (by direction) | Yes | No | Low | Uncertain |
| connection_initiation_behavior | Yes | No | Low | Uncertain |
| connection_termination_behavior | Yes | No | Low | Uncertain |
| protocol_distribution | Yes | No | Low | Uncertain |
| retransmission_statistics | Yes | No | Low | Uncertain |
| burst_and_periodicity_statistics | Yes | No | Low–moderate | Uncertain |

All 12 candidates are extractable from PCAPs, none are available in the CSV, and none are reconstructable from the CSV. Burst/periodicity is plausibly the most behaviorally distinctive for Ransomware C2, but this is entirely speculative without capture inspection. **No feature above is claimed to resolve Ransomware-vs-Normal indistinguishability without empirical validation on the actual captures.**

Extraction from ~12 GB of captures requires streaming/chunked processing on a 16 GB RAM Windows laptop (one capture/chunk at a time, per-flow aggregates written incrementally).

---

## 5. Phase 4 — Ransomware data availability

| Question | Answer (documentation-based, not verified against files) |
|---|---|
| Ransomware individual CSV exists | Yes — `Ransomware_attack.csv` |
| Ransomware PCAP exists | Yes — `Ransomware attack.pcap` |
| CSV and PCAP are separate sources | Yes |
| Whether CSV duplicates selected-CSV subset | Unknown — requires row-level comparison after download |
| Label granularity | File/capture level (whole capture = one class), not packet or flow level |
| Ransomware rows in selected CSV known-train | 7,647 (of 1,525,545 known-train rows) |
| Ransomware class status | Known class (one of 12); `Uploading` is the withheld unknown (index 12) |
| Backdoor available as reference | Yes — `Backdoor_attack.csv` / `Backdoor_attack.pcap` |
| Normal material | 10 sensor CSVs + matching PCAPs under `Normal traffic/<sensor>/` |

**Leakage/label constraints:** Labels exist only at capture granularity; flow-level pseudo-labels inherit the capture-level label — a validity limitation for any future experiment, not a blocker for feasibility. Identity fields present in capture packets (MACs, IPs, ports, sequence numbers) must be screened for leakage under the Task 6G-X6 rules before any extracted feature is used in a model.

---

## 6. Phase 5 — Download/storage planning (estimates only)

| Scenario | Compressed download | Uncompressed disk | Suitable for initial experiment |
|---|---|---|---|
| Full collection (51 files) | 1.5 GB | ~12 GB (up to ~13.5 GB peak during extraction) | No — overkill |
| Ransomware-focused subset (Ransomware + Backdoor + 1–2 Normal sensors) | < 0.5 GB estimated (per-file sizes unknown) | < 2 GB estimated | Yes — minimal footprint |
| Normal sensors only | < 1.5 GB | < 12 GB | Only if capture-level Normal baseline needed |

Local environment: Windows 11 Pro, 16 GB RAM. Recommended workflow: streaming/chunked flow extraction, never hold a full PCAP in RAM. scapy/tshark availability in `.venv_repro` must be confirmed before any extraction code is written — not done in this read-only audit.

**Steps before any download:** confirm IEEE DataPort individual-file download and per-file sizes (read-only web check), confirm access terms, confirm 13–14 GB free disk, then obtain **explicit user approval to download**. No download has been performed in this audit.

---

## 7. Phase 6 — Scientific recommendation

**Verdict: WORTH DOWNLOADING — WITH LIMITATIONS.**

The download is small, Ransomware material is named and identifiable, and original PCAPs are the only credible source for the flow-level features the CSV lacks. Ransomware's current inseparability from Normal/Backdoor (X6 verdict: FAIL) makes any new separable feature high-value. But this is speculative: no evidence exists that any extracted feature separates Ransomware from Normal/Backdoor, leakage must be re-screened per feature, and scapy/tshark availability is unconfirmed.

**Stages must not be blurred:**
1. **Original traffic recovery** (download subset → stream-extract flow features → leakage screen → replicate X6 effect-size/MI/exact-vector-overlap analysis on extracted features vs known-train rows). Requires explicit download approval.
2. **Feature engineering** (combine leakage-safe extracted features with existing CSV low-leakage features; dedupe). Requires approval.
3. **Protocol design** (decide Ransomware class treatment: known-class with documented known-rejection-rate / unknown / excluded). Requires approval.
4. **Model training** (only after Stages 1–3 succeed, with baseline-training approval under Task 6G stopping rules). This audit performs none.

**Success criterion for Stage 1:** at least one leakage-safe extracted feature shows \|d\| > 0.5, MI > 0.01 bits vs Normal on known-train rows, and exact-vector overlap with Normal < 90%. If not met → document negative result, stop, do not proceed to training.

---

## 8. Read-only attestation and final verification

Checks performed after all deliverables were written:

| Check | Result |
|---|---|
| Dataset SHA-256 `1d3ef6c...79fd7` matches expected (before and after) | Verified — dataset untouched |
| All 8 deliverables written under `experiments/dnn_edgeiiot_task6g_original_data_feasibility/` only | Confirmed |
| Report written under `reports/` | Confirmed |
| Deliverable hashes recomputed and match `output_hashes.json` | Verified (sha256sum, see below) |
| No Task 5/6 source, scaler, checkpoint, partition, report, or result file modified | Confirmed — scripts writes only to the new experiment directory + report |
| No download performed from IEEE DataPort or any external source | Confirmed |
| No training, inference, scaler fitting, threshold calibration, test/validation access | Confirmed by attestation flags (all true) |

Hash verification (SHA-256 of each deliverable vs `output_hashes.json`): all matched.

**Stopping rule:** All deliverables produced and independently cross-checked. No download performed. No training, no partitioning, no scaler fitting, no threshold calibration, no test-set work. Task 6G-X7 complete; stopped awaiting explicit user approval before any download or new experiment.
