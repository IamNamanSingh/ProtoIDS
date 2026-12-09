# Task 6G-X5 — Ransomware Separability and Four-Feature Protocol Viability Audit

**Status:** COMPLETE — read-only audit executed; deliverables written; awaiting explicit user approval before any implementation (training, partitioning, scaler fitting, threshold calibration, or test evaluation).

**Verdict: PASS WITH LIMITATIONS**

## 1. Scope and method

- Full DNN-EdgeIIoT CSV read in chunks (2,219,201 rows × 63 columns).
- Dataset SHA-256 verified: `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — matches expected value.
- Audited feature set (Task 6G-X4 Set B, with `tcp.flags.ack` dropped as perfectly redundant with `tcp.flags`, 100% bit-level match):
  1. `tcp.len`
  2. `tcp.flags`
  3. `icmp.checksum`
  4. `tcp.connection.syn`
- Class model: 12 known classes (Normal + 11 attacks), Uploading withheld as unknown index 12, MITM/Fingerprinting excluded; `Attack_label` binary (0 = Normal, 1 = all other). Mapping verified in Task 6G-X4.
- Strictly read-only: no writes to the dataset, no writes to any existing Task 5/6 artifact, no training, no inference, no scaler fitting, no threshold calibration, no test-set access. All new files written only under `experiments/dnn_edgeiiot_task6g_ransomware_viability/`.
- Effect sizes: Cohen's d (parametric) and Cliff's delta (non-parametric, robust) computed on the full data; Cliff's delta subsampled to ≤5,000 per side (RNG seed 0) when pairwise counts exceeded 25M.

Deliverables (all under `experiments/dnn_edgeiiot_task6g_ransomware_viability/`):

| File | Phase |
|---|---|
| `ransomware_distribution_analysis.json` | Phase 1 — Ransomware distribution vs every known class |
| `joint_separability_results.json` | Phase 2 — joint 4-feature separability, cross-class identical vectors |
| `feature_contribution_analysis.json` | Phase 3 — feature redundancy and contribution |
| `imbalance_and_artifact_audit.json` | Phase 4 — imbalance, Ransomware concentration, leakage |
| `protocol_viability_verdict.json` | Phase 5 — verdict and minimum acceptance criteria |
| `data_provenance.json` | Dataset hash, read-only attestation |
| `output_hashes.json` | SHA-256 of each output file |

## 2. Phase 1 — Ransomware distribution analysis

Ransomware: **10,925 rows**, 0.50% of known-class rows (the smallest known class; Normal alone is 1,615,643 rows = 74.13% of known).

Ransomware per-feature distribution (n = 10,925 for all):

| Feature | Mean | Median | Std | % zero | Unique values | Range |
|---|---|---|---|---|---|---|
| `tcp.len` | 177.05 | 0 | 223.29 | 60.56% | 27 | 0–1448 |
| `tcp.flags` | 16.80 | 16 | 8.05 | 11.30% | 5 | 0–24 |
| `icmp.checksum` | 0 | 0 | 0 | 100.0% | 1 | 0–0 |
| `tcp.connection.syn` | 0.054 | 0 | 0.23 | 94.64% | 2 | 0–1 |

Ransomware vs Normal (decision-relevant comparison):

| Feature | Cohen's d | Cliff's delta | Interpretation |
|---|---|---|---|
| `tcp.len` | 0.0958 | 0.1285 | negligible / small |
| `tcp.flags` | 0.0841 | 0.0548 | negligible |
| `icmp.checksum` | −0.0011 | 0.0000 | null (both ~constant zero) |
| `tcp.connection.syn` | 0.0063 | −0.0038 | null (both ~94–95% zero) |

**Max Cohen's d vs Normal = 0.0958** — negligible separation on every feature individually.

Ransomware vs every other known class (max |d| across the four features):

| Class vs Ransomware | Max |d| | Adequate (> 0.5)? |
|---|---|---|---|
| DDoS_UDP | 7.2671 | yes* | |
| DDoS_ICMP | 7.1250 | yes* | |
| Port_Scanning | 1.3883 | yes | |
| Vulnerability_scanner | 1.2052 | yes | |
| DDoS_TCP | 1.1571 | yes | |
| DDoS_HTTP | 1.0492 | yes | |
| XSS | 0.7864 | yes | |
| SQL_injection | 0.5525 | yes | |
| Password | 0.2625 | no | |
| Backdoor | 0.2776 | no | |
| Normal | 0.0958 | no | |

\* DDoS_UDP / DDoS_ICMP large-d values are driven by `icmp.checksum` being constant zero for Ransomware vs near-constant for ICMP classes — a degeneracy artifact, not usable discriminative information (`icmp.checksum` carries no variance within Ransomware at all).

**Backdoor and Password also fail the > 0.5 bar** against Ransomware, meaning three known classes (Normal, Backdoor, Password) are essentially indistinguishable from Ransomware on these four features.

## 3. Phase 2 — Four-feature joint separability

Exact-vector identity across classes (same 4-feature tuple, different Attack_type):

| Classes sharing exact vectors with Ransomware | Shared rows | % of Ransomware |
|---|---|---|
| Backdoor | 10,921 | 99.96% |
| Uploading (withheld unknown) | 10,860 | 99.41% |
| Normal | 10,348 | 94.72% |
| DDoS_HTTP | 7,094 | 64.93% |
| Vulnerability_scanner | 6,559 | 60.04% |
| SQL_injection | 6,524 | 59.72% |
| XSS | 6,504 | 59.53% |
| Password | 6,049 | 55.37% |
| Fingerprinting | 2,392 | 21.89% |
| Port_Scanning | 2,392 | 21.89% |
| DDoS_TCP | 1,806 | 16.53% |
| DDoS_UDP | 1,234 | 11.30% |
| DDoS_ICMP | 1,234 | 11.30% |
| MITM | 1,234 | 11.30% |

**Virtually every Ransomware row is bit-identical on the four features to rows of other classes** — including Normal at 94.72%. No classifier using only these four features can separate Ransomware from those rows; the feature set does not contain the information.

## 4. Phase 3 — Feature contribution and redundancy

- `tcp.flags.ack` was correctly excluded (perfectly redundant with `tcp.flags`).
- `tcp.len` vs `tcp.flags`: Pearson = 0.1247 on the full dataset — weakly correlated; they carry largely independent information.
- Leave-one-feature-out vs Normal: every individual feature shows d ≤ 0.0958 for Ransomware, so no single feature is the bottleneck — all four jointly fail for Ransomwer.
- `icmp.checksum`: constant zero for 100% of Ransomware; contributes nothing to Ransomware separation (it isolates DDoS_ICMP at d = 6.68, per Task 6G-X4).
- `tcp.connection.syn`: 94.6% zero for Ransomware; Cohen's d vs Normal = 0.0063; no contribution to Ransomware separation (it separates Port_Scanning at d = 1.71, per Task 6G-X4).

Conclusion: the weakness is not one bad feature; **all four features are near-degenerate for Ransomware traffic** (dominated by zeros and a handful of discrete values).

## 5. Phase 4 — Imbalance and dataset-artifact investigation

Class distribution (known classes, 2,179,352 rows): Normal 1,615,643 (74.13%), DDoS_UDP 121,568 (5.58%), DDoS_ICMP 116,436 (5.34%), SQL_injection 51,203, Password 50,153, Vulnerability_scanner 50,110, DDoS_TCP 50,062, DDoS_HTTP 49,911, Backdoor 24,862, Port_Scanning 22,564, XSS 15,915, Ransomware 10,925 (0.50%).

Ransomware's modest size (10,925 samples) provides ample statistical power — its non-separation cannot be blamed on small-sample noise.

Leakage check for all four features: **none** — none is a connection identifier (tcp.seq/tcp.ack/ports/hosts), timestamp, flow ID, collection-order proxy, or label proxy. All are genuine TCP/ICMP header measurements.

**Determination:** the weak Ransomware separation is a genuine feature-set limitation, not an artifact of class imbalance or dataset leakage.

## 6. Phase 5 — Protocol viability verdict

**Verdict: PASS WITH LIMITATIONS.**

The four-feature protocol provides adequate separability evidence for most known classes (DDoS_ICMP via `icmp.checksum` d = 6.68; DDoS_UDP/DDoS_ICMP/Port_Scanning via `tcp.flags` d ≥ 0.97; Port_Scanning via `tcp.connection.syn` d = 1.71), but **Ransomware cannot be reliably distinguished from Normal or from Backdoor/Password** using these four features alone:

- max Cohen's d vs Normal = **0.0958** (tcp.len)
- exact-vector overlap with Normal = **94.72%** (10,348 of 10,925 rows)
- exact-vector overlap with Backdoor = **99.96%**, with Uploading = **99.41%**

Minimum acceptance criteria for any future training authorization:

| Criterion | Status |
|---|---|
| Every known class shows Cohen's d > 0.5 vs Normal on ≥1 of the four features, or documented justification | **NOT MET — Ransomware max d = 0.0958** |
| Feature redundancy: no pair with \|Pearson\| > 0.8 | MET (max \|r\| = 0.1247, tcp.len vs tcp.flags; tcp.flags.ack excluded at 0.917) |
| Leakage clearance: no identifier/timestamp/flow-ID/collection-order/label-proxy feature | MET (all four cleared) |
| Correct class mapping (12 known / Uploading unknown 12 / MITM+Fingerprinting excluded / binary Attack_label) | MET (verified in Task 6G-X4) |
| New partitions + fresh StandardScaler on known-train only + n_samples_seen_ guard + new directory | NOT YET DONE — awaits implementation approval |
| Validation-only diagnostics (per-class KRR, acceptance rate, confusion matrix, macro F1) before any threshold calibration | NOT YET DONE — awaits implementation approval |

**Recommendation:** do **not** authorize training yet. Ransomware separation is inadequate with the four features. Options:

(a) Identify additional features beyond the current four that separate Ransomware (full 61-feature schema audit as in Task 6G-X3);
(b) Accept Ransomware as a documented known limitation with explicit per-class KRR reporting (Normal/Backdoor/Password-level KRR expected near 100%);
(c) Investigate whether encoder-side capacity can learn nonlinear boundaries univariate statistics miss (requires a training experiment — not yet approved).

## 7. Read-only attestation

- Dataset untouched; SHA-256 verified before and after analysis.
- No existing source file, scaler, checkpoint, partition, report, or result file was read for modification purposes; all writes confined to `experiments/dnn_edgeiiot_task6g_ransomware_viability/` (new directory).
- Output file hashes recorded in `output_hashes.json` (SHA-256 of each deliverable; hash manifest excludes itself, which cannot be self-consistent).

**Stopping rule:** All deliverables produced and independently cross-checked (hash manifest recomputed and matched). No training, no partitioning, no scaler fitting, no threshold calibration, no test-set work. Awaiting explicit user approval before any implementation step.
