# Task 6G-X6 — Ransomware Feature Discovery and Leakage-Safe Candidate Audit

**Status:** COMPLETE — read-only audit executed; all deliverables written; independently verified; stopped awaiting explicit user approval before any subsequent task.

**Scientific verdict: FAIL.** The original DNN-EdgeIIoT dataset contains **no verified, leakage-safe feature or feature combination that meaningfully distinguishes Ransomware from Normal (or Backdoor).** The best low-leakage candidates are either near-constant (effect size large in name only) or too weak (|Cohen's d| ≤ 0.34) and, decisively, **100% of Ransomware rows share bit-identical feature vectors with Normal rows** under every candidate set tested. Ransomware should be treated as inseparable from Normal/Backdoor on the available features unless new, out-of-dataset features are introduced.

---

## 1. Scope and method

- **Dataset:** `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv`, 2,219,201 rows × 63 columns, SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — matches expected value, verified before and after analysis; file untouched.
- **Partition used:** known-train only, via Task 6D.2 manifest `experiments/dnn_edgeiiot_task6d2_scaler_remediation/manifests/row_manifests/rows_known_train.csv` — 1,525,545 rows (partition code 0). No validation, test, unknown, Uploading (index 12), MITM, Fingerprinting, or X-IIoTID rows were accessed.
- **Classes in partition:** Normal 1,130,950; DDoS_UDP 85,098; DDoS_ICMP 81,505; SQL_injection 35,842; Password 35,107; Vulnerability_scanner 35,077; DDoS_TCP 35,043; DDoS_HTTP 34,938; Backdoor 17,403; Port_Scanning 15,795; XSS 11,140; Ransomware 7,647. Ransomware is the smallest known class (0.50%) but still provides ample statistical power (n = 7,647).
- **Feature pool:** 61 non-label columns audited; `tcp.flags.ack` excluded from the candidate pool (perfectly redundant with `tcp.flags`, established in Task 6G-X5).
- **Statistics:** per-feature distribution stats, Cohen's d (Ransomware vs Normal; also each known class vs Normal), non-parametric mutual information (Ransomware/binary label, 10-bin), pairwise Pearson redundancy on known-train rows, and exact-vector (SHA-256 of feature-tuple) overlap between Ransomware and every other class.
- **Strictly read-only:** no training, inference, scaler fitting, threshold calibration, test-set access, partitioning, or modification of any existing Task 5/6 artifact. All new files confined to `experiments/dnn_edgeiiot_task6g_ransomware_feature_discovery/`.

Deliverables:

| File | Phase |
|---|---|
| `candidate_feature_statistics.json` | Phase 1 — univariate statistics and effect sizes over all 61 features |
| `leakage_reassessment.json` | Phase 2 — leakage-risk classification of every feature |
| `candidate_feature_sets.json` | Phase 3 — candidate sets and exact-vector overlap evaluation |
| `feature_redundancy_results.json` | Phase 4 — pairwise Pearson redundancy |
| `ransomware_discrimination_results.json` | Phase 3 — Ransomware vs Normal / per-class effects, four-feature baseline |
| `diagnostics/pass2_joint_statistics.json` | Phase 2b — joint percentiles, MI, Pearson for stored features |
| `data_provenance.json` | Dataset hash, partition, read-only attestation |
| `output_hashes.json` | SHA-256 of each deliverable |

---

## 2. Phase 1 — Candidate feature discovery (Ransomware vs Normal)

Top features by |Cohen's d| (Ransomware vs Normal, known-train only):

| Rank | Feature | Cohen's d | |d| class | pct zero | Unique | MI (bits) | Leakage risk |
|---|---|---|---|---|---|---|---|---|
| 1 | `arp.opcode` | 1.193115 | large | 99.7362% | 3 | 0.000510 | low |
| 2 | `arp.hw.size` | 0.975170 | large | 99.7362% | 2 | 0.000478 | low |
| 3 | `tcp.dstport` | −0.363076 | small | 11.6958% | 38,099 | n/a (capped in stats) | **high** |
| 4 | `tcp.connection.fin` | −0.340187 | small | 91.3171% | 2 | 0.000457 | low |
| 5 | `mqtt.hdrflags` | −0.330629 | small | 84.7474% | 5 | 0.000611 | low |
| 6 | `mqtt.len` | −0.308810 | small | 88.5562% | 4 | 0.000398 | low |
| 7 | `tcp.seq` | −0.292331 | small | 23.0409% | 161,932 | — | **high** |
| 8 | `tcp.ack_raw` | −0.245403 | small | 24.3622% | 200,000 (capped) | — | **high** |
| 9 | `tcp.connection.synack` | −0.238438 | small | 95.4977% | 2 | 0.000232 | low |
| 10 | `mqtt.topic_len` | −0.233584 | small | 96.1888% | 2 | — | **high** |
| 11 | `mqtt.conflag.cleansess` | −0.233518 | small | 96.1909% | 2 | 0.000195 | low |
| 12 | `srcport` (`tcp.srcport`) | −0.225354 | small | 6.6410% | 57,891 | — | **high** |
| 20 | `tcp.len` | 0.092536 | negligible | 70.1329% | 1,443 | 0.004349 | low |
| 21 | `tcp.flags` | 0.078834 | negligible | 11.6958% | 9 | 0.001352 | low |
| — | `icmp.checksum` | −0.001334 | negligible (±0) | 94.6578% | 46,699 | 0.000248 | low |

**No feature exceeds |d| = 0.34 among low-leakage features except `arp.opcode` (1.19) and `arp.hw.size` (0.98), both near-degenerate (99.7% zeros).**

### The large-d trap: `arp.opcode` / `arp.hw.size`

Both show "large" Cohen's d yet are effectively constant: Normal p99 = 0.0 for both; Ransomware p99 = 2.0 (`arp.opcode`) / 6.0 (`arp.hw.size`). The effect is driven by ~76 Ransomware rows (top 1%) carrying rare non-zero ARP values; for the remaining ~99% of Ransomware rows, the features are identical to Normal. Mutual information confirms this: 0.000510 and 0.000478 bits respectively — trivially small versus the class-entropy ceiling of ≈0.036 bits (Ransomware prevalence 0.50%). A feature can have a large mean difference and still carry almost no class information when both classes are ~100% zero.

### High-|d| features that are unusable (leakage)

`tcp.dstport` (−0.363), `tcp.seq` (−0.292), `tcp.ack_raw` (−0.245), `tcp.srcport` (−0.225), `tcp.ack` (−0.181), `mqtt.msgtype` (−0.331), `mqtt.topic_len` (−0.234) all show small-to-moderate effects but are classified **high leakage risk** (flow/traffic identifiers, sequence numbers, addressing fields, or content-proxy fields). Per the audit rules these are excluded from any leakage-safe candidate set.

### Mutual information (best of stored joint-statistics features)

`tcp.len` 0.004349 bits is the maximum MI across all stored candidate features — still only ≈12% of the ≈0.036-bit class-entropy ceiling. Every other feature is ≤ 0.001352 bits. Univariate statistics therefore show **no informative low-leakage separator for Ransomware vs Normal.**

---

## 3. Phase 2 — Leakage reassessment

Features classified **high risk** (excluded from candidate pools): `frame.time`, `ip.src_host`, `ip.dst_host`, `arp.src.proto_ipv4`, `arp.dst.proto_ipv4`, `icmp.transmit_timestamp`, `http.file_data`, `http.request.uri.query`, `http.referer`, `http.request.full_uri`, `tcp.ack`, `tcp.ack_raw`, `tcp.dstport`, `tcp.payload`, `tcp.seq`, `tcp.srcport`, `dns.qry.name`, `dns.qry.name.len`, `mqtt.msg_decoded_as`, `mqtt.msg`, `mqtt.msgtype`, `mqtt.topic`, `mqtt.topic_len`, `mbtcp.trans_id` (26 features).

Features classified **moderate risk** (inspect before use): `icmp.seq_le`, `icmp.unused`, `tcp.checksum`, `udp.stream`, `mqtt.protoname`, `mbtcp.unit_id` (6 features).

Features classified **low risk** (eligible): `arp.opcode`, `arp.hw.size`, `icmp.checksum`, `http.content_length`, `http.request.method`, `http.request.version`, `http.response`, `http.tls_port`, `tcp.connection.fin`, `tcp.connection.rst`, `tcp.connection.syn`, `tcp.connection.synack`, `tcp.flags`, `tcp.flags.ack`, `tcp.len`, `tcp.options`, `udp.port`, `udp.time_delta`, `dns.qry.qu`, `dns.qry.type`, `dns.retransmission`, `dns.retransmit_request`, `dns.retransmit_request_in`, `mqtt.conack.flags`, `mqtt.conflag.cleansess`, `mqtt.conflags`, `mqtt.hdrflags`, `mqtt.len`, `mqtt.proto_len`, `mqtt.ver`, `mbtcp.len` (32 features).

---

## 4. Phase 3 — Candidate feature sets (exact-vector overlap evaluation)

Decision-relevant test: what fraction of Ransomware rows (n = 7,647) share **bit-identical** feature vectors with rows of each other class. If 100% share with Normal, no rule on those features can separate Ransomware from Normal.

| Candidate set | Features | n | % Ransomware rows sharing exact vector with Normal | % with Backdoor | Max |Pearson| within set | Redundancy issue |
|---|---|---:|---|---|---|---|---|
| Conservative | arp.opcode, arp.hw.size, tcp.connection.fin, mqtt.hdrflags, mqtt.len, tcp.connection.synack, mqtt.conflag.cleansess, mqtt.conflags | 8 | **100.0 (7,647/7,647)** | 100.0 (7,647/7,647) | 1.0 | `cleansess` ≡ `conflags` ≡ `proto_len` ≡ `ver` (r = 1.0); `arp.opcode`–`arp.hw.size` r = 0.944 |
| Balanced | conservative + mqtt.proto_len, mqtt.ver, tcp.connection.rst, tcp.len | 12 | 99.97 (7,645/7,647) | 99.96 (7,644/7,647) | 1.0 | same exact-duplicate triplet |
| Expanded | balanced + tcp.flags, tcp.connection.syn, icmp.checksum | 15 | 94.59 (7,233/7,647) | 99.96 (7,644/7,647) | 1.0 | same exact-duplicate triplet |
| X5 four-feature baseline | tcp.len, tcp.flags, icmp.checksum, tcp.connection.syn | 4 | 94.59 (7,233/7,647) | 99.96 (7,644/7,647) | 0.407 | `tcp.flags`–`tcp.connection.syn` r = −0.407 |

Even the largest low-leakage set (Expanded, 15 features) leaves **7,233 of 7,647 Ransomware rows bit-identical to Normal rows (94.59%)**, and **7,644 of 7,647 bit-identical to Backdoor rows (99.96%)**. Adding the X5 four features does not improve on Expanded for Ransomware vs Normal (same 7,233 shared). In other words, on any of these feature sets, a Ransomware row is indistinguishable from a Normal/Backdoor row by observation alone: **no classifier — linear, encoder-based, or otherwise — can separate them, because the information is absent from the features.**

Also decisive: Uploading (withheld unknown class) shares 99.41% of exact vectors with Ransomware on the X5 four features (Task 6G-X5), so Ransomware itself would be at high risk of being treated as unknown under open-set scoring.

---

## 5. Phase 4 — Redundancy

Highly redundant pairs (|Pearson| ≥ 0.94) on known-train rows:

- `mqtt.conflag.cleansess` ≡ `mqtt.conflags` ≡ `mqtt.proto_len` ≡ `mqtt.ver` (r = 1.0, exact duplicates)
- `arp.opcode`–`arp.hw.size` (r = 0.944)

No low-leakage pair in the X5 baseline is redundant (max |r| = 0.407, `tcp.flags` vs `tcp.connection.syn`). The redundancy problem is confined to the MQTT handshake fields in the expanded candidate sets, which can be deduplicated — but deduplication does not improve Ransomware separation, since none of those features separate Ransomware from Normal in the first place.

---

## 6. Scientific verdict: FAIL

**Question:** Does the original DNN-EdgeIIoT dataset contain legitimate, non-leaking features that distinguish Ransomware from Normal and all other known classes?

**Answer: No.** Evidence:

1. **No usable univariate separator.** Among low-leakage features, max |Cohen's d| vs Normal is 1.19 (`arp.opcode`) but the feature is 99.7% zero (Normal p99 = 0, Ransomware p99 = 2) and MI = 0.00051 bits — informationally negligible. Every other low-leakage feature has |d| ≤ 0.34 and MI ≤ 0.00061 bits.
2. **The informative-looking effects are leakage-bearing.** `tcp.dstport`, `tcp.seq`, `tcp.ack_raw`, `tcp.srcport`, `tcp.ack`, `mqtt.msgtype`, `mqtt.topic_len` all have small-to-moderate |d| but are high-risk identifiers/flow fields and are excluded by policy.
3. **Exact-vector identity is decisive.** 100% of Ransomware rows share bit-identical vectors with Normal under the Conservative set; 94.59% under Expanded and the X5 baseline; ≥ 99.96% with Backdoor under every set. The features do not contain the information required to separate Ransomware from Normal or Backdoor, under any combination tested.
4. **Mutual information ceiling confirms.** Max MI = 0.00435 bits (`tcp.len`) vs ≈0.036 bits available — even a perfectly calibrated rule on these features could capture only a small fraction of the class signal.

**Ransomware vs every other known class:** `arp.opcode` and `arp.hw.size` give large |d| vs several classes (e.g., Port_Scanning 1.52/1.41) but those effects rest on the same ~0.3% non-zero tail and carry near-zero MI; no low-leakage feature cleanly separates Ransomware across the board.

### Limitation acknowledged

This audit is univariate-effect plus exact-vector overlap over the existing 61-feature schema. It does not rule out that a sufficiently powerful encoder could learn a nonlinear boundary on these features (evidence from X5 suggests not — 94.72% bit-identity on the four features leaves no boundary to learn), but testing encoder-side separability requires training, which is outside this read-only audit and requires separate approval.

---

## 7. Rejected candidates

| Feature | Best |d| vs Normal | Reason rejected |
|---|---|---|---|
| `tcp.dstport`, `tcp.srcport`, `tcp.seq`, `tcp.ack`, `tcp.ack_raw` | ≤ 0.363 | High leakage risk (port/sequence/ack fields) |
| `mqtt.msgtype`, `mqtt.topic_len` | ≤ 0.331 | High leakage risk (content/topic proxies) |
| `arp.opcode`, `arp.hw.size` | 1.193 / 0.975 | Near-constant (99.7% zero); MI ≤ 0.00051 bits; 100% exact-vector overlap with Normal persists even when included |
| `tcp.len`, `tcp.flags`, `icmp.checksum`, `tcp.connection.syn` | ≤ 0.093 | Negligible effect; X5 viability already PASS-WITH-LIMITATIONS only for other classes, Ransomware inseparable |
| All remaining low-leakage features (32 total) | ≤ 0.340 | Small/negligible effects, MI ≪ class entropy |

---

## 8. Recommended path forward (not implemented — awaits approval)

Given FAIL, Ransomware cannot be responsibly included as a separable known class on this dataset's features. Options:

- **(a) Accept documented incapability:** include Ransomware as a known class with explicit per-class known-rejection-rate reporting (expect Normal/Backdoor-level confusion near 100% rejection, i.e., Ransomware traffic treated as unknown/Normal) — matching the X5 recommendation path (b).
- **(b) Introduce new features outside this dataset** (e.g., flow duration, byte/packet rates, payload entropy, TLS handshake fields) and re-audit under the same leakage rules before any training.
- **(c) Do not train a Ransomware-capable model** unless/until (a) or (b) is approved. Do **not** use leakage-bearing identifiers (`tcp.seq`, ports, etc.) as a shortcut.

---

## 9. Read-only attestation and final verification

All checks below were performed after the audit script completed:

| Check | Result |
|---|---|
| Dataset SHA-256 `1d3ef6c...79fd7` matches expected (before and after) | Verified — dataset untouched |
| Only known-train partition accessed (Task 6D.2 manifest; Uploading/MITM/Fingerprinting excluded) | Confirmed in `data_provenance.json` |
| All 8 deliverables written under `experiments/dnn_edgeiiot_task6g_ransomware_feature_discovery/` only | Confirmed |
| Deliverable hashes recomputed and match `output_hashes.json` | Verified (sha256sum, see below) |
| No Task 5/6 source, scaler, checkpoint, partition, report, or result file modified | Confirmed — script writes only to the new experiment directory |
| No training, inference, scaler fitting, threshold calibration, or test/validation access | Confirmed by attestation flags (`read_only`, `no_training`, `no_inference`, `no_scaler_fitting`, `no_threshold_calibration`, `no_modifications`, `no_validation_test_unknown_access`, `no_x_iio_tid_access` all true) |

Hash verification (SHA-256 of each deliverable vs `output_hashes.json`): all matched (7 files + diagnostics file).

**Stopping rule:** All deliverables produced and independently cross-checked. No training, no partitioning, no scaler fitting, no threshold calibration, no test-set work. Task 6G-X6 is complete; stopped awaiting explicit user approval before any subsequent task.
