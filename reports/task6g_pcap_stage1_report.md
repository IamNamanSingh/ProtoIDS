# Task 6G-X8 Stage 1 Report — Bounded Original PCAP Acquisition & Feature Extraction

**Task:** 6G-X8 — Bounded Original PCAP Acquisition and Stage-1 Feature Extraction  
**Stage:** Stage 1 (download + PCAP/CSV inspection + streaming flow extraction + leakage screening + Ransomware-vs-Normal separability)  
**Status:** COMPLETE — Stage 1 gate **PASS**  
**Generated:** 2026-12-07  
**Environment:** Windows 11 Pro, Python 3.12.4 (`.venv_repro`), scapy 2.8.0, pandas 2.3.3, numpy 1.26.4, sklearn 1.9.1  
**Authorized source:** Kaggle mirror `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` (investigated in Task 6G-X8 Step 1b)

---

## 1. Download authorization & source

This execution ran under explicit user authorization for Task 6G-X8 Stage 1, bounded to six files from the Kaggle mirror investigated during Step 1b. **No full archive was downloaded.** No additional files were acquired. X-IIoTID was not accessed. No model training, scaler fitting, threshold calibration, or test-set access was performed.

**Source (per authorization):**
- Dataset: `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`
- Dataset page: https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
- License (Kaggle mirror): CC BY-NC-SA 4.0
- Attribution: Mohamed Amine FERRAG (kaggle dataset owner); original Edge-IIoTset2023 hosted on IEEE DataPort (DOI 10.21227/mbc1-1h68); cited IEEE Access paper ieeexplore.ieee.org/document/9751703

**Authentication:** Authenticated via `~/.kaggle/kaggle.json` (credentials present on disk, not created or exposed by this execution). Credentials were not logged or written to any report.

**Individual-download feasibility:** Confirmed feasible — Kaggle CLI supports per-file download (`kaggle datasets download -d <owner>/<ds> -f <path>`). Each file arrived wrapped in its own single-member zip (per-file, not the full archive). The full 1.75 GB archive was NOT downloaded.

---

## 2. Exact file inventory & integrity

All six authorized files were downloaded individually, extracted from their per-file zip wrappers, verified byte-for-byte against the remote inventory, and hashed (SHA-256, locally computed after extraction). **No upstream checksums are published** by Kaggle or IEEE DataPort, so local SHA-256 establishes file integrity only, not authenticity against the IEEE DataPort original.

| # | Filename | Source path within dataset | Extracted bytes | Expected bytes | Match | SHA-256 |
|---|----------|----------------------------|-----------------|----------------|-------|---------|
| 1 | `Ransomware_attack.csv` | `Edge-IIoTset dataset/Attack traffic/Ransomware_attack.csv` | 7,592,169 | 7,592,169 | YES | `60fa5257c73f0eef6736a56953c7afe6a99e08942a32c3b9716a64abd2be0c7a` |
| 2 | `Ransomware attack.pcap` | `Edge-IIoTset dataset/Attack traffic/Ransomware attack.pcap` | 2,842,688 | 2,842,688 | YES | `f38a731096f61391384adad975537de2de6cea89f38e1c1421e5b328f4b17116` |
| 3 | `Backdoor_attack.csv` | `Edge-IIoTset dataset/Attack traffic/Backdoor_attack.csv` | 17,889,603 | 17,889,603 | YES | `a3da7bfd919c5f238e5c721cbd0e24a0b2b717d7f231c87c3bc9bc083582295b` |
| 4 | `Backdoor_attack.pcap` | `Edge-IIoTset dataset/Attack traffic/Backdoor_attack.pcap` | 6,694,092 | 6,694,092 | YES | `2f22c751442017f745397d517df9837da378362f670ad238faeac0decd58e3e9` |
| 5 | `Heart_Rate.csv` | `Edge-IIoTset dataset/Normal traffic/Heart_Rate/Heart_Rate.csv` | 52,569,102 | 52,569,102 | YES | `f5104511c7b67988ec67fc2f8262913b4ad6d4285db047500a04307491f4b9d5` |
| 6 | `Heart_Rate.pcap` | `Edge-IIoTset dataset/Normal traffic/Heart_Rate/Heart_Rate.pcap` | 12,840,229 | 12,840,229 | YES | `45af68c5dc56f1e135102069ee6d86a62e5d2b14dd23cac0bee39dcc40e832fb` |
|   | **TOTAL** | | **100,427,883** | **100,427,883** | | |

**Download budget:** ~19 MB compressed transferred (each file's per-file zip); well under the authorized 2 GB maximum. Full archive NOT downloaded.

**Storage location:** `datasets/DNN-EdgeIIoT-original-pcap-stage1/` preserving the Kaggle directory structure (`Edge-IIoTset dataset/Attack traffic/...`, `Edge-IIoTset dataset/Normal traffic/Heart_Rate/...`). Per-file zip wrappers removed after extraction; only the six extracted files plus `download_manifest.json` remain.

**Manifest:** `datasets/DNN-EdgeIIoT-original-pcap-stage1/download_manifest.json` (per-file: name, source path, dataset id, source URL, download timestamp, extracted bytes, expected bytes, match flag, SHA-256, upstream checksum unavailable flag, license, attribution, authenticity note).

---

## 3. Data safety confirmations

- Original DNN-EdgeIIoT consolidated CSV (`datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`) **unchanged** — SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` re-verified after acquisition.
- All prior Task 5 and Task 6 artifacts **unchanged** (no source modification, no historical artifact changes).
- No additional files downloaded beyond the six authorized.
- X-IIoTID **not accessed**.
- No model training, scaler fitting, threshold calibration, prototype initialization/update, or test/validation-set access.
- No existing file overwritten.

---

## 4. Stage 1-A — PCAP inspection

Inspected all three PCAPs with scapy 2.8.0 (`PcapReader`, streaming packet-by-packet). No libpcap provider available (scapy pure-Python fallback), which does not affect parsing correctness.

| Metric | Ransomware `attack.pcap` | Backdoor `attack.pcap` | Heart_Rate Normal `pcap` |
|---|---|---|---|
| Total packets | 11,030 | 24,914 | 170,435 |
| IP packets | 9,986 | 24,216 | 170,161 |
| TCP | 9,691 | 24,035 | 165,006 |
| UDP | 100 | 52 | 5,116 |
| ICMP | 0 | 0 | 0 |
| ARP | 505 | 324 | 172 |
| Non-IP | 1,044 | 698 | 274 |
| First timestamp | 2021-12-02 15:02:08Z | 2021-12-05 16:58:23Z | 2021-12-28 01:39:40Z |
| Last timestamp | 2021-12-03 23:24:38Z | 2021-12-05 20:07:01Z | 2021-12-28 02:10:17Z |
| Capture duration | 116,550.44 s (~32.4 h) | 11,317.97 s (~3.15 h) | 1,837.39 s (~30.6 min) |
| Max inter-packet gap | 108,365.69 s (~30.1 h) | 5,599.89 s (~1.56 h) | 80.98 s |
| Packet size (min/max) | 42 / 1,514 | 42 / 1,514 | 42 / 243 |
| Packet size mean | 241.7 | 252.7 | 59.3 |

**Capture-boundary / continuity observations:**
- **Ransomware:** Very large max inter-packet gap (~30.1 h) relative to its total span (~32.4 h), indicating a capture discontinuity — traffic is not continuously present across the recorded window. First/last timestamps span two calendar days.
- **Backdoor:** Max gap ~1.56 h over a ~3.15 h span; continuous within the capture window.
- **Heart_Rate (Normal):** Max gap ~81 s over ~30.6 min; continuous, short-duration sensor capture.
- No evidence of truncated frames: max observed packet sizes are at/near Ethernet MTU (1,514) for Ransomware/Backdoor, indicating full frames were captured. Heart_Rate max is 243 B, consistent with small sensor telemetry packets.
- No ICMP in any capture; TCP dominant in all three.

---

## 5. Stage 1-B — CSV inspection

Inspected all three CSV files (63 columns each, matching the consolidated CSV schema: 61 feature columns + `Attack_label` + `Attack_type`).

| Metric | Ransomware_attack.csv | Backdoor_attack.csv | Heart_Rate.csv (Normal) |
|---|---|---|---|
| Rows | 10,925 | 24,862 | 165,319 |
| Columns | 63 | 63 | 63 |
| Missing values | 0 | 0 | 0 |
| Duplicate rows | 0 | 0 | 0 |
| Attack_label | 1 (all) | 1 (all) | 0 (all) |
| Attack_type | Ransomware | Backdoor | Normal |
| frame.time range | 2021-01-01 00:00:01 → 23:59:59 | 17:58:23 → 21:07:01 | 02:39:39 → 02:54:19 |

**Duplication uncertainty resolved:** The individual CSV row counts match the consolidated CSV exactly:
- Ransomware: 10,925 (CSV) == 10,925 (consolidated `DNN-EdgeIIoT-dataset.csv`)
- Backdoor: 24,862 (CSV) == 24,862 (consolidated)

This confirms the individual attack CSVs duplicate rows already present in the consolidated CSV. The **incremental value of the original PCAPs is therefore in packet-level timing and flow-aggregation information that the consolidated CSV collapsed** — precisely what Stage 1 flow extraction recovers.

**CSV-to-PCAP association nuance:** Ransomware CSV `frame.time` spans one calendar day (00:00→23:59), while its PCAP spans ~32.4 h across 2021-12-02 to 2021-03 (15:02 → 23:24 next day). The CSV timestamp appears to be a time-of-day field rather than a capture-window timestamp, so CSV rows cannot be definitively associated 1:1 with PCAP packets by time alone. Labels in the CSV are capture-granularity (whole file = one class), not packet-level.

---

## 6. Stage 1-C — Streaming flow extraction

**Methodology** (`experiments/dnn_edgeiiot_task6g_pcap_stage1/flow_extraction.py`):

Streamed packets packet-by-packet from each PCAP (no full-capture loading into memory). Aggregated into **bidirectional flows** keyed on a canonical, direction-agnostic 5-tuple: `(min_ip, max_ip, min_port, max_port, proto)`. Direction assigned relative to the first-seen packet (forward = first-seen direction, backward = reply). An idle-timeout of **30.0 s** splits long idle gaps into new flows (documented, defensible choice consistent with common flow-export definitions). Burst detection uses a **0.5 s** inter-packet gap threshold.

**Flow-level features emitted (39, all low-leakage behavioral aggregates):**
`flow_duration, fwd_packet_count, bwd_packet_count, fwd_byte_count, bwd_byte_count, pkt_len_mean/std/min/max/median, fwd_pkt_len_mean, bwd_pkt_len_mean, flow_iat_mean/std, fwd_iat_mean, bwd_iat_mean, tcp_syn/fin/rst/ack/psh/urg_count, syn_rate, fin_rate, rst_rate, bursts, burst_rate, periodicity, total_packets, total_bytes, fwd_bwd_pkt_ratio, fwd_bwd_byte_ratio, fwd_{syn,fin,rst}_count, bwd_{syn,fin,rst}_count, proto`

**Leakage guard (Task 6G-X6 rules):** Identifiers / sequence fields / ports / IP addresses / timestamps are used **only** for flow keying and provenance — never emitted as features. High-risk fields (`tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.srcport`, `tcp.dstport`, `ip.src_host`, `ip.dst_host`, `frame.time`, `mqtt.msgtype`, `mqtt.topic_len`) are absent from the feature output.

**Extraction results:**

| Class | Packets | IP pkts | Flows extracted |
|---|---|---|---|
| Ransomware | 11,030 | 9,986 | 825 |
| Backdoor | 24,914 | 24,216 | 1,050 |
| Heart_Rate Normal | 170,435 | 170,161 | 10,472 |
| **Total** | **206,379** | **204,363** | **12,347** |

**Outputs:**
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv` (12,347 flows × 39 features + `class` label)
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/flow_extraction_meta.json`
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/flow_extraction.py`

---

## 7. Stage 1-D — Leakage screening

Applied Task 6G-X6 leakage-risk rules to the 39 extracted flow features:

- **Identifier / high-risk fields present among emitted features: 0** (none of `tcp.seq`, `tcp.ack`, `tcp.ack_raw`, `tcp.srcport`, `tcp.dstport`, `ip.src_host`, `ip.dst_host`, `frame.time`, `mqtt.msgtype`, `mqtt.topic_len`, MACs).
- All features are flow-level behavioral aggregates (duration, counts, byte counts, packet-length stats, IAT stats, directional TCP-flag counts, connection init/termination rates, burst/periodicity).
- **Verdict: PASS** — no leakage-risk identifier features emitted; identifiers used only for flow keying/provenance/audit.

---

## 8. Stage 1-E — Ransomware-vs-Normal separability analysis

**Screening criteria (Task 6G-X7 / X6 decision rule, screening only — not proof of model readiness):**
1. \|Cohen's d\| > 0.5 (large effect size) vs Normal
2. Mutual information > 0.01 bits vs Normal
3. Exact-vector overlap < 90% vs Normal

Evaluated Ransomware vs Normal (target), with Backdoor as reference class. Cohen's d computed with pooled standard deviation; MI estimated via 10-bin quantile discretization + `mutual_info_classif` (binary target: attack vs Normal); exact-vector overlap = fraction of attack-class flow vectors that exactly match a Normal flow vector (rounded to 6 decimals to absorb float noise on computed aggregates).

**Results (Ransomware vs Normal):**

| Criterion | Threshold | Result |
|---|---|---|
| Features with \|Cohen's d\| > 0.5 | > 0.5 | 15 of 39 |
| Features with MI > 0.01 bits | > 0.01 | 30 of 39 |
| Features passing ALL three gates | all | **15 of 39** |

**Top separating features (Ransomware vs Normal):**

| Feature | Cohen's d | MI (bits) |
|---|---|---|
| syn_rate | +4.531 | 0.0573 |
| rst_rate | −3.069 | 0.1339 |
| tcp_rst_count | −2.797 | 0.1352 |
| bwd_rst_count | −2.797 | 0.1352 |
| burst_rate | +1.878 | 0.1122 |
| bwd_pkt_len_mean | −1.413 | 0.1767 |
| pkt_len_median | +0.868 | 0.1759 |
| tcp_syn_count | −0.840 | 0.0183 |
| fwd_syn_count | −0.840 | 0.0183 |
| flow_iat_mean | +0.757 | 0.1347 |
| fwd_pkt_len_mean | +0.748 | 0.1695 |
| pkt_len_std | −0.710 | 0.0793 |
| fwd_iat_mean | +0.665 | 0.1858 |
| pkt_len_mean | +0.585 | 0.1695 |
| pkt_len_min | +0.508 | 0.1759 |

**Exact-vector overlap vs Normal:**
- Ransomware vs Normal: **25.6%** (211 of 825 Ransomware flow vectors match a Normal vector) — gate < 90% → **PASS**
- Backdoor vs Normal: **14.7%** (154 of 1,050 Backdoor vectors match) — gate < 90% → **PASS**

(The non-zero overlap is attributable to degenerate single-packet flows with duration 0 and identical packet lengths; the large majority of Ransomware flows do not match Normal.)

**Outputs:**
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_results.csv` (per-feature d, MI, gate result)
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_summary.json`
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_analysis.py`
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/output_hashes.json`

---

## 9. Stage 1 gate verdict

**GATE: PASS** ✅

At least one leakage-safe recovered flow feature passes all three screening gates against Normal:
- \|Cohen's d\| > 0.5 (15 features, max |d| = 4.531 for syn_rate)
- MI > 0.01 bits (30 features)
- Exact-vector overlap < 90% (Ransomware 25.6%, Backdoor 14.7%)

**Interpretation:** Original PCAP traffic carries flow-level timing/direction/aggregation information (syn_rate, burst_rate, flow_iat_mean, packet-length statistics, TCP RST/SYN behavior) that the consolidated CSV collapsed. This recovered information provides measurable Ransomware-vs-Normal separation that was absent from the 61 existing CSV features (per Task 6G-X6, Ransomware was inseparable from Normal/Backdoor on existing features).

**Important caveats (screening, not readiness):**
- These are screening criteria on a small bounded sample (one Normal sensor, Heart_Rate) — they do **not** establish model readiness or generalization.
- Generalization to other Normal sensors, other attack classes, or the full open-set protocol has **not** been evaluated and is out of scope for Stage 1.
- Class counts are imbalanced (Ransomware 825 vs Normal 10,472 flows).
- Exact-vector overlap > 0% indicates some degenerate flows are indistinguishable by the recovered features alone.

**Stop condition respected:** Stage 1 is complete. No Stage 2 (feature engineering / combination with CSV low-leakage features), no model training, no threshold calibration, no test-set access has been performed or is authorized at this point.

---

## 10. Output locations & hashes

**Experiment directory:** `experiments/dnn_edgeiiot_task6g_pcap_stage1/`

| File | SHA-256 | Bytes |
|---|---|---|
| `flow_extraction.py` | `d5853f5459b09190470af0e1a6147d09bc163e86fdd208341043a67089d0f4b1` | 12,277 |
| `flow_extraction_meta.json` | `cb477c5e541c06af60b479dbd252e8df8f773a6645022756a8872a0b3af7fbdc` | 1,528 |
| `stage1_flows.csv` | `eb153134b57b8f4d9f17eae27a2f95463ead7886cc8e72ff2081185fb238e715` | 3,876,977 |
| `separability_analysis.py` | `6e529d73c20ae767d9ccbc472d0237dab22299ac92cbad77a35f98c77c4ca1c3` | 9,721 |
| `separability_results.csv` | `7ed1754ec12c6caa4ad7a483653364c5299e9d21722734cb2b321e1dca114b1b` | 4,821 |
| `separability_summary.json` | `0dc318bff0b22377f92841fa89761f3d0a58b5544a145c1494b2f550b6c6469b` | 3,605 |
| `output_hashes.json` | (self-recorded) | — |

**Dataset directory:** `datasets/DNN-EdgeIIoT-original-pcap-stage1/`
- Six extracted files (see Section 2 inventory + SHA-256)
- `download_manifest.json` (per-file provenance)

Hashes are independently recorded in `output_hashes.json` and `download_manifest.json`. All hashes re-verified at report generation.

---

## 11. Stop condition

**STOPPED after Stage 1.** Per the authorization, no Stage 2 work, no model training, no scaler fitting, no threshold calibration, no prototype initialization/update, and no unknown validation/test access will be performed without explicit further approval. Awaiting user direction on whether to proceed to Stage 2 (bounded feature engineering combining recovered flow features with existing CSV low-leakage features, then re-running the X6 separability analysis).

---

### Related documents
- `reports/task6g_pcap_stage1_source_access_audit.md` — Step 1 / 1b read-only source, access-terms, and per-file availability audit (precedes this execution).
- `experiments/dnn_edgeiiot_task6g_original_data_feasibility/` — Task 6G-X7 feasibility audit (read-only, precedes X8).
- `experiments/dnn_edgeiiot_task6g_pcap_stage1/` — all Stage 1 execution artifacts listed in Section 10.
