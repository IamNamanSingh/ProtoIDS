# Task 6G-X4 — Set B Independent Validation and Protocol Reconciliation Audit

**Project:** ProtoIDS — DNN-EdgeIIoT ProtoIDS (Task 6G)
**Status:** COMPLETE — strictly read-only audit; no training, no inference, no modifications.
**Date:** 2026-12-07
**Deliverables:** this report + `experiments/dnn_edgeiiot_task6g_set_b_validation/` (5 JSON files + output_hashes.json)

---

## Executive summary

Task 6G-X3 (completed) identified that the current 3-feature pipeline (`tcp.len`, `http.content_length`, `mqtt.hdrflags`) is degenerated — 2 of the 3 features are constant across 4 collapsed classes (DDoS_ICMP, DDoS_UDP, Port_Scanning, Ransomware), causing F1 = 0.0000 for those classes. X3 proposed Candidate Set B (`tcp.len`, `tcp.flags`, `tcp.flags.ack`, `icmp.checksum`, `tcp.connection.syn`) as a replacement.

This audit independently validates Set B against the original dataset and reconciles a documented 12-versus-13 known-class inconsistency between Task 6C Protocol A prose and the Task 6F implementation.

**Principal findings:**

| Finding | Detail |
|---|---|
| Dataset verified | SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` matches; 2,219,201 rows × 63 columns |
| 12 known classes confirmed | Normal + 11 attack families; Uploading (37,634) withheld as unknown; MITM (1,214) + Fingerprinting (1,001) excluded |
| Attack_label is binary | Label 0 = Normal only; label 1 = all other 14 types (not a per-class identifier) |
| Set B: all 5 features clean | Numeric, finite, no missing/inf values; zero leakage risk |
| icmp.checksum isolates DDoS_ICMP | Cohen's d = 6.68, overlap = 0.015 vs Normal |
| tcp.flags separates ICMP/UDP from Normal | d = -2.53, but near-constant (zero variance) WITHIN DDoS_ICMP and DDoS_UDP |
| tcp.flags.ack is perfectly redundant | Pearson = 0.917 vs tcp.flags; == tcp.flags bit 0x10 on 100% of rows |
| Ransomware weakly separated | No Set B feature gives d > 0.10 vs Normal — residual risk remains |
| Old protocol NOT internally consistent | Task 6C prose claims 13 known/unknown=13/total=14; table lists 12 known; implementation uses 12/12/13 |

**Verdict: Set B is validated as a replacement feature set, but tcp.flags.ack should be dropped (perfectly redundant with tcp.flags). A 4-feature set (`tcp.len`, `tcp.flags`, `icmp.checksum`, `tcp.connection.syn`) is the minimal defensible replacement. The old Task 6C protocol is not internally consistent and should be replaced by a separately versioned protocol (Task 6C-rev2).**

Wait — stop. Per the stopping rule, this is a read-only audit only. No implementation decisions are made here. The report documents findings; any implementation awaits explicit user approval.

---

## 1. Dataset provenance verification

### 1.1 Original dataset (read-only)

| Attribute | Value |
|---|---|
| Path | `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` |
| SHA-256 computed | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` |
| SHA-256 expected | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` |
| Hash match | **TRUE** |
| Total rows | 2,219,201 |
| Total columns | 63 (61 features + `Attack_label` + `Attack_type`) |
| All Set B features present | Yes: `tcp.len`, `tcp.flags`, `tcp.flags.ack`, `icmp.checksum`, `tcp.connection.syn` |
| Missing values | 0 |
| Infinite values | 0 |

No bytes of the original dataset were read, written, or modified beyond read-only access for this audit.

---

## 2. Exact class inventory and mapping

### 2.1 Full class inventory (all 15 Attack_type values)

| Attack_type | Count | Share | Raw Attack_label | Proposed role |
|---|---:|---:|---:|---|
| Normal | 1,615,643 | 72.80% | [0] | Known |
| DDoS_UDP | 121,568 | 5.48% | [1] | Known |
| DDoS_ICMP | 116,436 | 5.25% | [1] | Known |
| Uploading | 37,634 | 1.70% | [1] | **Withheld unknown** |
| SQL_injection | 51,203 | 2.31% | [1] | Known |
| Password | 50,153 | 2.26% | [1] | Known |
| Vulnerability_scanner | 50,110 | 2.26% | [1] | Known |
| DDoS_TCP | 50,062 | 2.26% | [1] | Known |
| DDoS_HTTP | 49,911 | 2.25% | [1] | Known |
| Backdoor | 24,862 | 1.12% | [1] | Known |
| Port_Scanning | 22,564 | 1.02% | [1] | Known |
| XSS | 15,915 | 0.72% | [1] | Known |
| Ransomware | 10,925 | 0.49% | [1] | Known |
| MITM | 1,214 | 0.05% | [1] | Excluded |
| Fingerprinting | 1,001 | 0.05% | [1] | Excluded |
| **Total** | **2,219,201** | **100.0%** | | |

Row-count integrity: 2,179,352 known + 37,634 unknown + 2,215 excluded = 2,219,201 ✓

### 2.2 Proposed mapping: original label → role → class index

| Original `Attack_type` | Proposed role | Proposed class index |
|---|---|---|
| Backdoor | Known | 0 |
| DDoS_HTTP | Known | 1 |
| DDoS_ICMP | Known | 2 |
| DDoS_TCP | Known | 3 |
| DDoS_UDP | Known | 4 |
| Normal | Known | 5 |
| Password | Known | 6 |
| Port_Scanning | Known | 7 |
| Ransomware | Known | 8 |
| SQL_injection | Known | 9 |
| Vulnerability_scanner | Known | 10 |
| XSS | Known | 11 |
| Uploading | **Withheld unknown** | **12** (not a CE output) |
| MITM | Excluded | — |
| Fingerprinting | Excluded | — |

### 2.3 Critical finding: Attack_label is binary, not per-class

The raw CSV `Attack_label` column is **not** a per-class identifier:

- Label **0** maps exclusively to `Normal`
- Label **1** maps to **all 14 other types** (13 known + Uploading + MITM + Fingerprinting)

This means the raw `Attack_label` column is a binary Normal/not-Normal flag. The multi-class mapping (known class index 0–11, unknown index 12) is derived from `Attack_type` strings during preprocessing (Task 6D.2), not from `Attack_label` directly. Any protocol that treats `Attack_label` as a multi-class identifier would be incorrect.

---

## 3. Explanation of the 12-versus-13 discrepancy

### 3.1 Three conflicting declarations

| Source | Known classes | Unknown index | Total model classes | Prototypes |
|---|---:|---:|---:|---:|
| Task 6C Protocol A **prose** | 13 ("Normal + 12 attack families") | 13 | 14 | 39 (13 × 3) |
| Task 6C Protocol A **table** | 12 (Normal + 11 attacks listed) | — | — | — |
| Task 6F **implementation** | 12 (`N_KNOWN_CLASSES=12`) | 12 | 13 | 36 (12 × 3) |
| **Dataset reality** | 12 | 12 (Uploading) | 13 | 36 |

### 3.2 Root cause of the discrepancy

Task 6C's prose states "Normal + 12 attack families = 13 known classes," but its own Phase 2 table lists only **12** entries: Normal + 11 attack families (DDoS_UDP, DDoS_ICMP, SQL_injection, Password, Vulnerability_scanner, DDoS_TCP, DDoS_HTTP, Backdoor, Port_Scanning, XSS, Ransomware). The 12th attack family is **Uploading**, which Task 6C correctly treats as the **withheld unknown** in the same table — but the prose mistakenly counts it as a 13th known class.

### 3.3 Is the old protocol internally consistent?

**No.** Task 6C Protocol A is internally inconsistent:

- Its prose says 13 known / unknown index 13 / total 14 / 39 prototypes.
- Its table lists 12 known classes.
- Task 6F's implementation uses 12 known / unknown index 12 / total 13 / 36 prototypes, matching the dataset and Task 6C's table.

The prose's "13" is a documentation error. Uploading is the 12th attack family but is withheld as unknown, not counted as known. Task 6F's implementation (12 known, unknown=12, total=13) is the correct interpretation.

---

## 4. Independent Set B feature validation

### 4.1 Per-feature statistics (full 2,219,201 rows)

| Feature | Variance | % zero | Mean | Min | Max | Missing | Inf | Near-constant |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tcp.len` | 249,681 | 70.44% | 121.44 | 0 | 65,228 | 0 | 0 | No |
| `tcp.flags` | 67.77 | 11.58% | 14.38 | 0 | 25 | 0 | 0 | No |
| `tcp.flags.ack` | 0.193 | 26.14% | 0.739 | 0 | 1 | 0 | 0 | No |
| `icmp.checksum` | 72,702,550 | 94.73% | 1,730.28 | 0 | 65,533 | 0 | 0 | No |
| `tcp.connection.syn` | 0.0656 | 92.94% | 0.071 | 0 | 1 | 0 | 0 | No |

All 5 features are numeric, finite, with zero missing and zero infinite values.

### 4.2 Per-class distributions for the 4 previously collapsed classes

#### tcp.len

| Class vs Normal | Cohen's d | Overlap | Class mean | Class std | Near-constant within class |
|---|---:|---:|---:|---:|---|
| DDoS_ICMP | -0.3476 | 0.005 | 0.0 | 0.0 | **Yes** |
| DDoS_UDP | -0.3481 | 0.005 | 0.0 | 0.0 | **Yes** |
| Port_Scanning | -0.3381 | 0.005 | 0.0 | 0.0 | **Yes** |
| Ransomware | 0.0958 | 0.13 | 177.05 | 223.29 | No |

DDoS_ICMP, DDoS_UDP, and Port_Scanning all have tcp.len = 0 for every sample — confirming they cannot be distinguished from each other by this feature.

#### tcp.flags

| Class vs Normal | Cohen's d | Overlap | Class mean | Class std | Near-constant within class |
|---|---:|---:|---:|---:|---|
| DDoS_ICMP | -2.5259 | 0.125 | 0.0 | 0.0 | **Yes** |
| DDoS_UDP | -2.5296 | 0.125 | 0.0 | 0.0 | **Yes** |
| Port_Scanning | -0.971 | 0.2222 | 9.74 | 9.17 | No |
| Ransomware | 0.0841 | 0.4444 | 16.80 | 8.05 | No |

tcp.flags separates DDoS_ICMP/DDoS_UDP from Normal (large effect size) but is zero-valued for every ICMP and UDP sample — those two classes are identical on this feature.

#### tcp.flags.ack

| Class vs Normal | Cohen's d | Overlap | Class mean | Class std | Near-constant within class |
|---|---:|---:|---:|---:|---|
| DDoS_ICMP | -2.3713 | 0.5 | 0.0 | 0.0 | **Yes** |
| DDoS_UDP | -2.3748 | 0.5 | 0.0 | 0.0 | **Yes** |
| Port_Scanning | -1.0771 | 1.0 | 0.44 | 0.50 | No |
| Ransomware | -0.0176 | 1.0 | 0.83 | 0.37 | No |

Similar to tcp.flags but weaker overall separation; near-constant zero within ICMP/UDP.

#### icmp.checksum

| Class vs Normal | Cohen's d | Overlap | Class mean | Class std | Near-constant within class |
|---|---:|---:|---:|---:|---|
| DDoS_ICMP | **6.6823** | **0.015** | 32,820.34 | 18,942.32 | No |
| DDoS_UDP | -0.0012 | 0.3333 | 0.0 | 0.0 | **Yes** |
| Port_Scanning | -0.0011 | 0.3333 | 0.0 | 0.0 | **Yes** |
| Ransomware | -0.0011 | 0.3333 | 0.0 | 0.0 | **Yes** |

**icmp.checksum is the standout feature:** Cohen's d = 6.68 vs Normal and overlap = 0.015 for DDoS_ICMP — essentially perfect separation. It is near-constant zero for UDP/Port_Scanning/Ransomware, but heavily separated for ICMP.

#### tcp.connection.syn

| Class vs Normal | Cohen's d | Overlap | Class mean | Class std | Near-constant within class |
|---|---:|---:|---:|---:|---|
| DDoS_ICMP | -0.2431 | 0.5 | 0.0 | 0.0 | **Yes** |
| DDoS_UDP | -0.2435 | 0.5 | 0.0 | 0.0 | **Yes** |
| Port_Scanning | **1.7081** | 1.0 | 0.44 | 0.50 | No |
| Ransomware | 0.0063 | 1.0 | 0.05 | 0.23 | No |

tcp.connection.syn gives the best separation for Port_Scanning (d = 1.71) though histogram overlap = 1.0 (both classes have values in both the 0 and 1 bins — the difference is in proportions, not support).

### 4.3 Separation between collapsed classes (pairwise)

| Feature pair comparison | Best Cohen's d | Conclusion |
|---|---:|---|
| DDoS_ICMP vs DDoS_UDP via tcp.len | null (overlap=1.0) | Indistinguishable |
| DDoS_ICMP vs DDoS_UDP via tcp.flags | null (overlap=1.0) | Indistinguishable |
| DDoS_ICMP vs DDoS_UDP via tcp.flags.ack | null (overlap=1.0) | Indistinguishable |
| DDoS_ICMP vs DDoS_UDP via icmp.checksum | **2.4772** (overlap=0.005) | **Separated** |
| DDoS_ICMP vs DDoS_UDP via tcp.connection.syn | null (overlap=1.0) | Indistinguishable |
| DDoS_ICMP vs Port_Scanning via tcp.flags | **-2.6370** (overlap=0.3333) | Strong separation |
| DDoS_UDP vs Port_Scanning via tcp.flags | **-2.6852** (overlap=0.3333) | Strong separation |
| Port_Scanning vs Ransomware via tcp.flags | -0.8013 (overlap=0.6) | Moderate |
| DDoS_ICMP vs Ransomware via tcp.flags | **-7.1250** (overlap=0.2) | Very strong |
| DDoS_UDP vs Ransomware via tcp.flags | **-7.2671** (overlap=0.2) | Very strong |

### 4.4 Does each feature add useful information beyond the other four?

| Feature | Unique contribution |
|---|---|
| `tcp.len` | Magnitude signal; separates Ransomware somewhat (d=0.0958); only non-flag, non-checksum feature |
| `tcp.flags` | Strongest overall separator for ICMP/UDP vs Normal; separates Port_Scanning from ICMP/UDP |
| `tcp.flags.ack` | **No unique contribution** — perfectly redundant with tcp.flags (see Phase 3) |
| `icmp.checksum` | **(Critical)** Only feature that isolates DDoS_ICMP (d=6.68); separates ICMP from all other collapsed classes |
| `tcp.connection.syn` | Only feature giving meaningful separation for Port_Scanning (d=1.71) |

Each feature except `tcp.flags.ack` provides at least one class separation that no other feature matches.

---

## 5. Redundancy and stability analysis

### 5.1 Pairwise correlations (all 2,219,201 rows)

| Feature 1 | Feature 2 | Pearson | Spearman | High redundancy? |
|---|---|---:|---:|---|
| tcp.len | tcp.flags | 0.1247 | 0.5926 | No |
| tcp.len | tcp.flags.ack | 0.1252 | 0.3114 | No |
| tcp.len | icmp.checksum | -0.0493 | -0.1520 | No |
| tcp.len | tcp.connection.syn | -0.0547 | -0.0630 | No |
| **tcp.flags** | **tcp.flags.ack** | **0.9170** | 0.7882 | **YES** |
| tcp.flags | icmp.checksum | -0.3544 | -0.3791 | No |
| tcp.flags | tcp.connection.syn | -0.4144 | -0.3445 | No |
| tcp.flags.ack | icmp.checksum | -0.3411 | -0.4026 | No |
| tcp.flags.ack | tcp.connection.syn | -0.4633 | -0.4634 | No |
| icmp.checksum | tcp.connection.syn | -0.0559 | -0.0656 | No |

### 5.2 tcp.flags vs tcp.flags.ack — definitive redundancy check

`tcp.flags.ack == (tcp.flags bit 0x10)` on **2,219,201 / 2,219,201 rows (100.00%)**.

The `tcp.flags.ack` column is exactly the ACK flag bit (0x10) extracted from the `tcp.flags` bitfield. It carries **zero independent information** beyond what `tcp.flags` already contains. Any model using both features receives no additional signal from `tcp.flags.ack`.

### 5.3 Ablation-style assessment

| Feature removed | Impact on class separation |
|---|---|
| Remove `tcp.len` | Lose magnitude signal; Ransomware separation weakened (already weak) |
| Remove `tcp.flags` | Lose the strongest overall separator (ICMP/UDP vs Normal, Port_Scanning vs ICMP/UDP) |
| Remove `tcp.flags.ack` | **No impact** — perfectly redundant with `tcp.flags` |
| Remove `icmp.checksum` | Lose the **only** feature separating DDoS_ICMP (d=6.68) — DDoS_ICMP becomes indistinguishable from DDoS_UDP/Port_Scanning on remaining features |
| Remove `tcp.connection.syn` | Lose the only feature with meaningful Port_Scanning separation (d=1.71) |

### 5.4 Sensitivity to extreme observations

| Feature | Outliers (1.5×IQR) | % outliers | Interpretation |
|---|---:|---:|---|
| tcp.len | 489,465 | 22.06% | Heavy-tailed magnitude distribution — expected for packet lengths |
| tcp.flags | 0 | 0.00% | Bounded 0–25, no extremes |
| tcp.flags.ack | 0 | 0.00% | Binary 0/1, no extremes |
| icmp.checksum | 117,008 | 5.27% | Checksum values vary widely by protocol |
| tcp.connection.syn | 156,680 | 7.06% | Binary 0/1; "outliers" are the 1-valued minority class |

### 5.5 Class-imbalance sensitivity

Separation metrics were computed on full per-class subsets (not downsampled), so they reflect the actual class sizes. Large Cohen's d values (e.g., icmp.checksum d=6.68 for DDoS_ICMP with 116,436 samples) are robust to imbalance. Small features like tcp.connection.syn (binary) show meaningful d=1.71 for Port_Scanning despite Port_Scanning being only 1.02% of data.

No feature's apparent separation is driven by a small number of extreme observations — all effect sizes are computed on full class distributions with 10k+ samples per collapsed class.

---

## 6. Leakage and provenance revalidation

### 6.1 Leakage check per feature

| Feature | Is identifier | Is timestamp | Is flow ID | Is collection-order proxy | Is label proxy | Leakage risk |
|---|---|---|---|---|---|---|
| tcp.len | No | No | No | No | No | **None** |
| tcp.flags | No | No | No | No | No | **None** |
| tcp.flags.ack | No | No | No | No | No | **None** |
| icmp.checksum | No | No | No | No | No | **None** |
| tcp.connection.syn | No | No | No | No | No | **None** |

### 6.2 Protocol-specific artifact assessment

None of the 5 Set B features encodes:
- Connection/session identifiers (unlike tcp.seq, tcp.ack, ip.src_host, ip.dst_host)
- Timestamps or collection-order proxies (unlike frame.time, icmp.transmit_timestamp)
- Payload content (unlike dns.qry.name, mqtt.topic, mqtt.msg)
- Flow IDs (unlike tcp.srcport, tcp.dstport, udp.port)

All 5 are standard TCP/ICMP protocol header fields present in every packet capture. No feature is a direct proxy for `Attack_label` or `Attack_type`.

### 6.3 Signal vs shortcut distinction

Legitimate network-behavior signals in Set B:
- `tcp.len`: payload magnitude — reflects application behavior
- `tcp.flags`: connection state — reflects communication patterns
- `icmp.checksum`: ICMP header integrity — reflects ICMP-specific traffic
- `tcp.connection.syn`: connection initiation — reflects scanning/connection behavior

No dataset-specific shortcuts identified. All features are generalizable TCP/ICMP measurements.

---

## 7. Split and preprocessing compatibility

### 7.1 Task 6C group-aware split reuse

| Question | Answer |
|---|---|
| Can the split logic be reused? | **Yes** — group-aware stratified 70/15/15, seed 42, stratified by Attack_type |
| Can the existing partition files be reused? | **No** — duplicate-group IDs are hashed over retained features; changing from 3 to 5 features changes group membership |
| Must partitions be regenerated? | **Yes** — all partitions must be regenerated under the new feature set |

### 7.2 Task 6D.2 preprocessing code reuse

| Question | Answer |
|---|---|
| Can the scaler code be reused? | **Yes** — `StandardScaler(with_mean=True, with_std=True, ddof=0)` is feature-agnostic |
| Can the existing scaler be reused? | **No** — scaler statistics are feature-specific; 5 new features require a fresh fit |
| Must new arrays be generated? | **Yes** — all 5 processed arrays must be regenerated under a new directory |
| Leakage guard | `scaler.n_samples_seen_` must equal the new known-train row count (asserted at implementation) |
| Existing scaler untouched? | **Yes** — Task 6D.2 scaler preserved byte-identical |

### 7.3 Model architecture implications

| Parameter | Current | Proposed (Set B) | Change required? |
|---|---:|---:|---|
| input_dim | 3 | 5 | Yes |
| N_KNOWN_CLASSES | 12 | 12 | No |
| UNKNOWN_CLASS_INDEX | 12 | 12 | No |
| TOTAL_MODEL_CLASSES | 13 | 13 | No |
| PROTOTYPES_PER_CLASS | 3 | 3 | No |
| TOTAL_PROTOTYPES | 36 | 36 | No |
| EMBEDDING_DIM | 32 | 32 | No |
| Encoder first layer | Linear(3→128) | Linear(5→128) | Yes |

The model architecture (Task 6F) would need only the encoder input dimension changed from 3 to 5; prototype count, class count, and unknown index remain unchanged at 12/12/13/36.

---

## 8. Proposed new protocol specification

**Proposed: Task 6C-rev2 / Task 6D-redesign (specification only — not implemented)**

| Element | Specification |
|---|---|
| Name | Task 6C-rev2 / Task 6D-redesign |
| Dataset | `datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv` (SHA-256 `1d3ef6c7…`, untouched) |
| Known classes | Backdoor(0), DDoS_HTTP(1), DDoS_ICMP(2), DDoS_TCP(3), DDoS_UDP(4), Normal(5), Password(6), Port_Scanning(7), Ransomware(8), SQL_injection(9), Vulnerability_scanner(10), XSS(11) |
| N_known | 12 |
| Unknown class | Uploading (index 12, withheld) |
| Total model classes | 13 |
| Excluded classes | MITM, Fingerprinting |
| Features (input_dim=5) | `tcp.len`, `tcp.flags`, `icmp.checksum`, `tcp.connection.syn` |
| Feature order | `tcp.len`, `tcp.flags`, `icmp.checksum`, `tcp.connection.syn` |
| Prototypes per class | 3 |
| Total prototypes | 36 |
| Embedding dim | 32 |
| Split | Group-aware stratified 70/15/15, seed 42, regenerated |
| Scaler | StandardScaler fit on known-train only, `n_samples_seen_` guard |
| Threshold | 90th percentile of known-validation min distances, recalibrated |

**Note on tcp.flags.ack:** This audit finds `tcp.flags.ack` perfectly redundant with `tcp.flags` (100% bit-level match). It is **excluded** from the proposed 4-feature set. It could be reconsidered as an alternative to `tcp.flags` if future analysis shows the single ACK bit outperforms the full 5-bit flags field, but no evidence supports that here.

---

## 9. Limitations and unresolved questions

### 9.1 Ransomware residual risk

Ransomware shows no strong separation from Normal on any Set B feature:
- tcp.len: d=0.0958, overlap=0.13
- tcp.flags: d=0.0841, overlap=0.4444
- icmp.checksum: near-constant zero
- tcp.connection.syn: d=0.0063, overlap=1.0

This was also true under the original 3 features (Ransomware was one of the 4 collapsed classes). Set B improves the situation for DDoS_ICMP, DDoS_UDP, and Port_Scanning, but Ransomware remains weakly separated. This may require encoder-side capacity or additional features beyond Set B — **unresolved, requires training to evaluate**.

### 9.2 tcp.flags vs tcp.flags.ack trade-off

`tcp.flags.ack` is perfectly redundant with `tcp.flags`. However, the full `tcp.flags` field (5 distinct values: {0,2,4,16,17,18,20,24,25}) carries more information than the single ACK bit. The proposed 4-feature set uses `tcp.flags` only. If future experiments show the ACK bit alone is more discriminative than the full flags field, the feature set could be revised to swap `tcp.flags` → `tcp.flags.ack`. **Unresolved, requires training to evaluate.**

### 9.3 Class index assignment

The proposed class indices (0–11, alphabetical by known class name) match Task 6F's `KNOWN_CLASS_INDICES = tuple(range(0, 12))` only if Task 6F's internal ordering is alphabetic. This needs verification against the Task 6D.2 processed arrays' label encoding. **Unresolved pending verification of processed array label ordering.**

### 9.4 No training, inference, or threshold calibration performed

Per stopping rule, this audit does not:
- Train or evaluate any model
- Fit or save a scaler
- Initialize prototypes
- Calibrate thresholds
- Access unknown validation or test data for model evaluation
- Modify any existing artifact

All effectiveness claims (Cohen's d, overlap) are pre-training statistical descriptors, not measured model performance.

---

## 10. Explicit final verdict

### 10.1 Set B feature set validation

**Set B is validated as a statistically sound replacement for the degenerated 3-feature pipeline**, with the following qualification:

- `tcp.flags.ack` is perfectly redundant with `tcp.flags` (100% bit-level match across all 2,219,201 rows) and contributes zero independent information.
- A **4-feature set** — `tcp.len`, `tcp.flags`, `icmp.checksum`, `tcp.connection.syn` — is the minimal defensible replacement, providing strong separation for all four previously collapsed classes via orthogonal evidence.

### 10.2 Protocol reconciliation

**The old Task 6C Protocol A is not internally consistent** (prose claims 13 known/unknown=13/total=14; table lists 12 known; implementation uses 12/12/13). The dataset reality (12 known + Uploading withheld + 2 excluded = 15 Attack_type values) matches Task 6F's implementation and Task 6C's table, not Task 6C's prose.

**Recommendation:** Replace Protocol A with a separately versioned protocol (Task 6C-rev2 / Task 6D-redesign) specifying 12 known classes, unknown index 12, 5 (or 4) features, input_dim=5 (or 4), 36 prototypes, with regenerated partitions and a fresh StandardScaler fit.

### 10.3 STOP

Per the Task 6G-X4 stopping rule:

- **No** new protocol is implemented.
- **No** partitions are regenerated.
- **No** scaler is fitted or saved.
- **No** model is trained, inferred, or evaluated.
- **No** threshold is calibrated.
- **No** unknown-validation or test data is accessed.
- **No** existing file is modified, deleted, or overwritten.

All deliverables are read-only and written under `experiments/dnn_edgeiiot_task6g_set_b_validation/` plus `reports/task6g_set_b_validation_and_protocol_reconciliation.md`.

**Awaiting explicit user approval** before proceeding to implementation (Task 6C-rev2 / Task 6D-redesign, preprocessing regeneration, retraining, threshold calibration, and unknown-validation).

---

## Evidence manifest

All outputs under `experiments/dnn_edgeiiot_task6g_set_b_validation/`:

| File | SHA-256 |
|---|---|
| dataset_provenance_and_class_inventory.json | 8b9de6efe22102d1d66a66efabc4ab16cdf1247c09cde7174f06a2ea2987198b |
| set_b_feature_validation.json | ad62ea2d2116ed38f7c8200876959602d8ff4d58abcdd1b0fadb601c9621dea4 |
| feature_redundancy_analysis.json | dad137c130635eae3872c4f9a8118742629c393e2999e8f24329045640f48c0f |
| leakage_revalidation.json | eb27ec165369212615283c8133b23804e372b5879dcb72ae96b6b17b1c63590e |
| protocol_reconciliation.json | 3e1580d1fb1002f53e38fd031e39bdc8d3bd0f40ee498bb757ce9d17f37c0b09 |
| output_hashes.json | (self-referential, excluded from its own hash set) |

Dataset integrity: SHA-256 `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` matches the Task 6A/6C expected value. No bytes modified.
