# Task 6G-X9 — Stage 2 Feature Engineering + Separability Audit Report

**Task:** 6G-X9 (bounded Stage-2 feature engineering + independent separability audit)
**Directory:** `experiments/dnn_edgeiiot_task6g_pcap_stage2/`
**Report:** `reports/task6g_pcap_stage2_feature_engineering_report.md`
**Date generated:** 2026-12-07
**Status:** STOP after Task 6G-X9 (no auto next task). No training, no calibration, no test access, no threshold sweep.

---

## 1. Executive verdict

**Gate verdict: PASS WITH LIMITATIONS.**

The six Stage-1 PCAP sources (verified against manifest in Task 6G-X8) yield defensible, leakage-safe behavioural flow features. Ransomware vs Heart_Rate_Normal separation is strong and reproducible:

| Metric | Set A (PCAP-only conservative) | Set B (PCAP expanded) |
|---|---|---|
| Features | 31 | 37 |
| Features passing all 3 gates vs Normal | 15 (48.4%) | 19 (51.4%) |
| Max \|Cohen's d\| vs Normal | 4.5308 | 4.5308 |
| Exact-vector overlap vs Normal (all features) | 0.2558 | 0.2558 |
| Features with MI > 0.01 bits vs Normal | 30 | 34 |

Gates: \|Cohen's d\| > 0.5, MI > 0.01 bits, exact-vector overlap < 90% vs Normal. Set A reproduces the X8 baseline exactly (15 passing features, max |d| = 4.5308, overlap 0.2558 — independent reproduction decision **AGREE** on all checks). Set B adds 4 passing derived features (`ack_rate`, `packets_per_second`, `fwd_bwd_iat_ratio`, `bytes_per_packet`) but also 41 redundant feature pairs (|r| > 0.90), i.e. diminishing returns.

**Limitation:** separation is demonstrated against exactly one Normal sensor capture (`Heart_Rate.pcap`). Flows from the same PCAP are not independent replicates, so capture-level confounding (device, capture window, template) cannot be ruled out; cross-capture generalization is unproven. See Section 7.

**Recommended candidate set:** **Set A** — 31 leakage-safe behavioural features, 15 of which pass all three screening gates. Use the 15 gate-passing features as the primary candidate pool for any downstream model design; treat the window-sensitive timing features (`flow_duration`, `flow_iat_*`, `fwd/bwd_iat_mean`, `bursts`, `burst_rate`, `periodicity`) as conditional pending capture-confounding analysis. Set B is not recommended as the primary set: its extra signal is almost entirely redundant with Set A (`bytes_per_packet` r = 1.000 with `pkt_len_mean`).

**Set C (PCAP + eligible CSV): UNAVAILABLE** — no defensible flow-to-consolidated-CSV row association exists (per-packet vs per-flow, no shared flow key; any join would be inferred from file order / row counts, which is prohibited). Recorded unavailable rather than guessed.

No model training, inference, calibration, threshold sweep, or test/unknown-set access was performed.

---

## 2. Preflight audit

Preflight (read-only, executed before any analysis):

1. Six Stage-1 source files re-verified against `datasets/DNN-EdgeIIoT-original-pcap-stage1/download_manifest.json` — 6/6 OK, 0 stray zip wrappers, SHA-256 + sizes match.
2. Consolidated CSV hash re-verified unchanged: `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` (never modified).
3. `experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv` treated as immutable input; never regenerated or overwritten. SHA-256 recorded in `analysis_metadata.json`.
4. No writes outside `experiments/dnn_edgeiiot_task6g_pcap_stage2/`; no modification of Task 5*/6A-6F artifacts, consolidated CSV, or six Stage-1 source files.
5. No downloads beyond the six authorized X8 files; no Kaggle access in this task.
6. No model training/inference/calibration; no unknown data; no test-set access.
7. Working directory: `experiments/dnn_edgeiiot_task6g_pcap_stage2/` (created fresh, previously empty).
8. Independent reproduction (Section 3) executed and agreed with X8 before any set definitions or audit.

---

## 3. Provenance & independent reproduction (Step 3)

`experiments/dnn_edgeiiot_task6g_pcap_stage2/independent_reproduction.py` recomputed all X8 Stage-1 metrics from `stage1_flows.csv` and compared against `experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_summary.json`.

**Result: REPRODUCTION AGREE** — all seven checks True (class counts, n features, Cohen's d max, MI max, exact-vector overlap, gate-pass match, n passing all gates):

- Flows: 12,347 (Ransomware 825, Backdoor 1,050, Heart_Rate_Normal 10,472) — matches X8 exactly.
- Features: 39, none identifier/seq/port/IP/timestamp fields present (leakage screening re-confirmed).
- Missing values: 0; infinite values: 0.
- Constant features (8, excluded from candidate sets): `tcp_fin_count`, `tcp_psh_count`, `tcp_urg_count`, `fin_rate`, `fwd_fin_count`, `fwd_rst_count`, `bwd_syn_count`, `bwd_fin_count` — zero variance, carry no information.
- Max \|Cohen's d\| vs Normal: 4.5308 (`syn_rate`) — matches X8.
- Max MI vs Normal: 0.2421 bits — matches X8.
- Exact-vector overlap Ransomware vs Normal: 0.2558 — matches X8 (gate < 0.90 PASS).
- Features passing all three gates: 15 — matches X8.
- X8 Stage-1 gate: PASS — independently confirmed PASS.

Outputs: `independent_stage1_reproduction.json` (+ this conclusion feeds `analysis_metadata.json`).

---

## 4. Feature definitions & leakage decisions (Step 4)

`feature_engineering.py` classified all 39 Stage-1 features:

**Dictionary** (`feature_dictionary.csv`): one row per feature with definition, units, source (`PCAP-derived (Stage 1 flow extraction)`), timing/direction/count-dependence flags, capture-identity risk, missingness, constancy, leakage decision, rationale.

**Leakage audit** (`feature_leakage_audit.csv`):
- **39/39 features passed leakage screening** — all are behavioural flow aggregates; no identifiers, sequence numbers, ports, IP addresses, MACs, timestamps, capture IDs, or filenames. No feature was excluded as an identifier.
- **8 features rejected as uninformative** (constant zero variance; not leakage): `tcp_fin_count`, `tcp_psh_count`, `tcp_urg_count`, `fin_rate`, `fwd_fin_count`, `fwd_rst_count`, `bwd_syn_count`, `bwd_fin_count`.
- **8 features flagged conditional** (behavioural and leakage-safe, but values can be distorted by capture time-windowing / capture-boundary truncation — a capture that starts/stops mid-flow truncates durations, bursts, IATs): `flow_duration`, `flow_iat_mean`, `flow_iat_std`, `fwd_iat_mean`, `bwd_iat_mean`, `bursts`, `burst_rate`, `periodicity`. Retained, flagged for the capture-confounding discussion (Section 7).
- **23 features safe** (unconditional).
- Missing values: 0 for all features.

---

## 5. Feature set definitions (Step 5)

Definitions in `feature_set_definitions.json`; materialized matrix in `stage2_feature_matrix.csv` (12,347 rows × 38 cols: `class` + 37 features).

### Set A — PCAP-only conservative (RECOMMENDED)
- **31 features:** all 39 Stage-1 features minus the 8 constant (uninformative) ones. All leakage-safe behavioural aggregates; every feature carries variance.
- Rationale: conservative usable set for downstream design; 15 of 31 pass all screening gates.

### Set B — PCAP expanded
- **37 features materialized** (31 Set A + 6 derived): `bytes_per_packet`, `packets_per_second`, `fwd_bwd_iat_ratio`, `psh_rate`, `ack_rate`, `urg_rate` — all derived from safe base quantities only.
- **6 derived NOT materialized**: `pkt_len_iqr`, `pkt_len_p25`, `pkt_len_p75`, `flow_iat_iqr`, `flow_iat_p25`, `flow_iat_p75` — require raw packet lengths/inter-arrival times not retained in the Stage-1 per-flow summary (only mean/std/min/max/median); not fabricated, excluded honestly.
- Adds 4 passing features vs Set A (`ack_rate` d=-3.902, `packets_per_second` d=+1.911, `fwd_bwd_iat_ratio` d=+0.658, `bytes_per_packet` d=+0.585) but 41 redundant pairs (|r| > 0.90), e.g. `bytes_per_packet` r = 1.000 with `pkt_len_mean`, `fwd_syn_count` r = 1.000 with `tcp_syn_count`.

### Set C — PCAP + eligible CSV
- **Available: FALSE.** No defensible flow-to-consolidated-CSV association: CSV rows are per-packet with no flow ID / flow key; PCAP rows are per-flow aggregates; no shared join key exists, and inferring association from file order or similar row counts is prohibited. CSV high-risk fields (IPs, ports, `frame.time`) are excluded as features anyway.
- Recorded as unavailable rather than guessed; PCAP-only Sets A/B used for the audit.

---

## 6. Separability results (Step 6)

`separability_audit.py` computed per-feature, per-set: Cohen's d vs Normal (pooled SD), MI in bits (KBinsDiscretizer n_bins=10 quantile + mutual_info_classif, random_state=42), exact-vector overlap (vectors rounded to 6 decimals), all-three-gates pass/fail; plus redundancy (|Pearson r| > 0.90), distribution summaries, and segment stability.

### Screening results vs Heart_Rate_Normal

**Set A (31 features)** — 15 pass all gates (48.4%), max \|d\| = 4.5308, overlap range [0.2558, 0.2558] (uniform because of duplicated flow vectors across classes at this resolution):

| Feature | d (Ransom vs Normal) | MI (bits) | Overlap | Gate |
|---|---|---|---|---|
| syn_rate | +4.531 | 0.0573 | 0.2558 | PASS |
| rst_rate | -3.069 | 0.1339 | 0.2558 | PASS |
| bwd_rst_count | -2.797 | 0.1352 | 0.2558 | PASS |
| tcp_rst_count | -2.797 | 0.1352 | 0.2558 | PASS |
| burst_rate | +1.878 | 0.1122 | 0.2558 | PASS |
| bwd_pkt_len_mean | -1.413 | 0.1767 | 0.2558 | PASS |
| pkt_len_median | +0.868 | 0.1759 | 0.2558 | PASS |
| tcp_syn_count | -0.840 | 0.0183 | 0.2558 | PASS |
| fwd_syn_count | -0.840 | 0.0183 | 0.2558 | PASS |
| flow_iat_mean | +0.757 | 0.1347 | 0.2558 | PASS (conditional) |
| fwd_pkt_len_mean | +0.748 | 0.1695 | 0.2558 | PASS |
| pkt_len_std | -0.710 | 0.0793 | 0.2558 | PASS |
| fwd_iat_mean | +0.665 | 0.1858 | 0.2558 | PASS (conditional) |
| pkt_len_mean | +0.585 | 0.1695 | 0.2558 | PASS |
| pkt_len_min | +0.508 | 0.1759 | 0.2558 | PASS |

**Set B (37 features)** — 19 pass all gates (51.4%), max \|d\| = 4.5308. Adds `ack_rate` (d=-3.902), `packets_per_second` (d=+1.911), `fwd_bwd_iat_ratio` (d=+0.658), `bytes_per_packet` (d=+0.585); redundant with Set A for the remaining 15.

### Backdoor (secondary reference)
Backdoor vs Normal also separates (overlap 0.1467 per X8 baseline, reproduced); Ransomware remains the primary target class.

### Correlation / redundancy
75 redundant pairs (|r| > 0.90): 34 in Set A, 41 in Set B. Top: `bytes_per_packet`~`pkt_len_mean` (1.000), `fwd_syn_count`~`tcp_syn_count` (1.000), `fwd_byte_count`~`total_bytes` (0.99997), `bwd_byte_count`~`bwd_packet_count` (0.99996). Downstream models should drop one side of each redundant pair.

### Distribution summaries & segment stability
`distribution_summaries.json` — per-feature per-class n/mean/std/min/p25/median/p75/max.

`segment_stability_results.csv` + `segment_drift_summary.csv` — flows split into 4 segments by PCAP row order within each class (proxy for capture-time segments; true timestamps excluded as leakage). Mean segment drift = 0.37; highest-drift features (Ransomware): `packets_per_second` 2.27, `syn_rate` 2.12, `bwd_pkt_len_mean` 2.12, `fwd_syn_count`/`tcp_syn_count` 2.02, `burst_rate` 1.94 — driven partly by extreme per-segment means (e.g. a ~1e9 `packets_per_second` spike in one segment vs ~104 in others), indicating rate-derived features are unstable across capture segments and should be treated with caution. Per-segment Cohen's d remains positive in all segments for the top features, so direction of separation holds, but magnitude varies.

Figures: `cohens_d_plot_set{A,B}.png`, `overlap_plot_set{A,B}.png`.

---

## 7. Capture-level confounding

Only one Normal sensor capture exists (`Heart_Rate.pcap`, 10,472 flows). Flows from the same PCAP share capture conditions (device, sensor template, capture window, network position) and are not independent replicates. Consequently:

- The strong Ransomware-vs-Normal separation (max |d| 4.53, overlap 0.26) may partly reflect capture/device differences rather than purely attack-vs-normal behaviour.
- Conditional timing features are additionally sensitive to capture boundary truncation (Section 4).
- Backdoor (second PCAP) also separates from Normal (overlap 0.1467), consistent with a real behavioural signal but not sufficient to disentangle capture effects.
- **Downstream implication:** any model trained on these flows must be validated against additional Normal captures before deployment; results here establish *within-dataset* behavioural separability, not cross-capture generalization. Do not treat the 15 gate-passing features as a proven general Ransomware detector.

---

## 8. Recommended candidate set

**Set A** (31 features), with the 15 gate-passing features as the primary pool; prefer non-window-sensitive features first (`syn_rate`, `rst_rate`, `bwd_rst_count`, `tcp_rst_count`, `burst_rate`, `bwd_pkt_len_mean`, `pkt_len_median`, `tcp_syn_count`, `fwd_syn_count`, `pkt_len_std`, `pkt_len_mean`, `pkt_len_min`), and promote window-sensitive ones (`flow_iat_mean`, `fwd_iat_mean`) only after capture-confounding analysis. Collapse redundant pairs (e.g. keep `tcp_syn_count`, drop `fwd_syn_count`; keep `pkt_len_mean`, drop `bytes_per_packet`).

Set B is a secondary experimental set only; Set C is unavailable.

---

## 9. Protocol-design decision

The separability evidence (15/31 features passing all three gates vs the single Normal capture, max |d| 4.53, overlap 0.26) is sufficient to proceed to protocol-design-level decisions (e.g. which feature subset to feed a prototype-based detector) **but not** to threshold calibration, model training, or test-set evaluation. Any threshold must be calibrated on independent Normal captures with capture-confounding controlled (e.g. stratified by capture/session), and validated withheld from design. STOP after Task 6G-X9: no threshold calibration, no test evaluation, no unknown-validation work without explicit user approval.

---

## 10. Deliverable + hash list

All files under `experiments/dnn_edgeiiot_task6g_pcap_stage2/` (new files only; Stage 1 inputs untouched; hashes in `output_hashes.json`):

| File | Role |
|---|---|
| `feature_engineering.py` | Steps 4-5 script (reproducible) |
| `separability_audit.py` | Step 6 script (reproducible) |
| `write_metadata_and_hashes.py` | Step 7 manifest script (reproducible) |
| `feature_dictionary.csv` | 39-feature definitions + audit fields |
| `feature_leakage_audit.csv` | Per-feature leakage decision |
| `feature_set_definitions.json` | Set A / B / C definitions + members |
| `stage2_feature_matrix.csv` | class + Set A + Set B derived (12,347 × 38) |
| `separability_results.csv` | Per-feature per-set d / MI / overlap / gate |
| `separability_summary.json` | Aggregate gate counts + verdicts + figures |
| `correlation_results.csv` | Redundant pairs (|r| > 0.90) |
| `distribution_summaries.json` | Per-feature per-class distributions |
| `segment_stability_results.csv` | 4-segment per-class statistics |
| `segment_drift_summary.csv` | Segment-drift summary |
| `cohens_d_plot_setA.png` / `setB.png` | |d| bar charts |
| `overlap_plot_setA.png` / `setB.png` | Overlap bar charts |
| `analysis_metadata.json` | Input hashes, versions, decisions, prohibited ops |
| `output_hashes.json` | SHA-256 of all 14 output files |

See `analysis_metadata.json` for input SHA-256s (stage1_flows.csv, X8 summary, manifest) and full version/platform metadata.

---

## 11. No-prohibited-operations statement

None of the following were performed in Task 6G-X9 Stage 2:

- No model training, no model inference, no scaler fitting, no threshold calibration.
- No test-set access, no unknown-class data, no consolidation, no consolidated-CSV modification.
- No modification of Task 5B-5P / 6A-6F artifacts, Stage 1 scripts, six Stage-1 source files, or the consolidated CSV.
- No downloads beyond the six X8-authorized files; no Kaggle credentials accessed or exposed (credentials remain at `~/.kaggle/kaggle.json`, pre-existing, never handled by this assistant).
- No X-IIoTID access.
- No commits to Git.
- Identifiers (IPs, ports, timestamps) used only for flow keying/provenance in Stage 1 (already completed); excluded from the candidate feature matrix entirely.

---

## 12. Stop

Task 6G-X9 is complete. **STOP:** no threshold calibration, no test evaluation, no unknown-validation work, no further tasks without explicit user approval. Next step (if authorized by user): protocol design / candidate feature subset selection using Set A's 15 gate-passing features, with capture-confounding controlled validation.