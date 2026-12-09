# ProtoIDS — Final Experimental Report

**Prototype-Based Open-Set IoT Intrusion Detection**

Consolidates: Task 5 CICIoT2023 (Naman, frozen) · X-IIoTID multiseed +
cumulative component ablation (Ashvin) · UNSW-NB15 first runs (Ashvin).
All post-September numbers are multi-seed paired comparisons; single-run
figures are labelled as such and must not be cited as established results.

---

## 1. Method

Encoder (simplified after ablation, see §4): `input → Linear(128) → ReLU →
Linear(embedding) → L2-normalize`. K learnable L2-normalized prototypes per
known class (KMeans-initialized), cosine distance, class distance = min over
prototypes, logits = −16 × distance. Loss = CrossEntropy + 0.1 × compactness.
Unknown class = reserved index excluded from training, scaler fitting,
prototype learning, and threshold calibration. Threshold = percentile of
known-validation minimum distance, frozen for test.

True open-set protocol throughout: withhold classes → fit scaler on
known-train only → train → calibrate threshold on known-validation only →
score test once. No unknown-class data influences any fitted quantity.

## 2. CICIoT2023 (primary, frozen — Task 5)

31 known + 3 withheld (MITM-ArpSpoofing, VulnerabilityScan,
DictionaryBruteForce), 41 features, 5,449,718 known-train rows.

| | baseline | prototype-movement candidate |
|---|---|---|
| Locked-test KRR | 0.10050 | **0.08614** (−14.29%) |
| Locked-test FAR | 0.01510 | 0.01510 (unchanged, 137 FAs both) |
| Val gate | — | PASS (KRR 0.08570 < 0.100000, FAR 0.013988 ≤ 0.0139884) |

Test set consumed once and closed. Full record: `reports/task5*.md`,
`reports/ProtoIDS_Final_Experimental_Consolidation.md`.

## 3. X-IIoTID (Ashvin) — cross-validated result

820,834 rows × 68 cols (sha256 `7b929005…ffd98a0`), 52 retained features
(4 dropped as identifiers/ports/timestamps, 3 IDS-verdict columns dropped,
constants dropped). Three independent withholding protocols, 6 seeds each:

| protocol | withheld | AUROC range across configs |
|---|---|---|
| s1 (ours) | Scanning_vulnerability, Dictionary, Reverse_shell | 0.81–0.92 |
| s2 (disjoint) | Exfiltration, BruteForce, Modbus_register_reading | 0.74–0.82 |
| fam (families) | C&C, Exfiltration, MQTT, Modbus, TCP Relay | 0.83–0.93 |

**Headline methodological finding:** AUROC spans ~17 points purely from the
withholding choice (0.7512–0.9245). Any single-protocol number is meaningless
in isolation; AUPR is the stable metric. Details:
[`results/documented/X-IIoTID/CROSS_VALIDATION.md`](results/documented/X-IIoTID/CROSS_VALIDATION.md).

### 3.1 K and embedding dimension (paired, 18 cells/config)

On the **old encoder**: only k5_e64 significantly beat the incumbent, on AUPR
only (+0.056 ± 0.029); K=1 was significantly worse.

On the **simplified P3 encoder** (108 cells, re-validation): *every* config is
paired-indistinguishable from k3_e32 on both AUROC and AUPR. The K effect
measured earlier does not survive the encoder simplification. Absolute levels
rose across the board (AUROC 0.88–0.90 vs 0.81–0.84). **Frozen choice:
K=3, dim 32, P3 encoder, 25 epochs.**

### 3.2 Component attribution (cumulative removal P0→P8, 99 cells)

| rank | removal | ΔAUROC | verdict |
|---|---|---|---|
| 1 | L2 normalization | **−0.202** | load-bearing |
| 2 | fc1 (→ linear) | −0.071 | load-bearing |
| 3 | learnable prototypes | −0.065 | load-bearing |
| 4 | compactness loss | −0.056 | load-bearing |
| 5–8 | BatchNorm, fc2, dropout, KMeans init | −0.02…+0.05 | removable |

P8 (bare linear map + frozen random prototypes) falls to AUROC 0.530,
unknown-detection 0.088 — near chance. Known accuracy stays ≈0.98 in every
phase: architecture moves open-set separation, not closed-set accuracy.

### 3.3 Simplified encoder validated (P3)

P3 (dropout + BatchNorm + fc2 removed), paired by protocol×seed:

| epochs | pairs | ΔAUROC | ΔAUPR | ΔUnkF1 |
|---|---|---|---|---|
| 25 | 18 | +0.0376 ± 0.0194 | +0.1072 ± 0.0352 | +0.0635 ± 0.0312 |
| 50 | 9 | +0.0438 ± 0.0282 | +0.1412 ± 0.0694 | +0.0515 ± 0.0223 |

Positive on all three protocols, all three metrics, both epoch budgets.
**Adopted:** `src/protoids/encoder.py` is now the P3 form (15,040 params).

### 3.4 Threshold percentile (descriptive, test split)

| pct | UnkF1 | UnkDetect | TrueFAR |
|---|---|---|---|
| 80 | 0.377 | 0.806 | 0.194 |
| 85 | 0.416 | 0.754 | 0.246 |
| 90 | 0.463 | 0.679 | 0.321 |
| **95** | **0.516** | 0.571 | 0.429 |
| 97 | 0.522 | 0.495 | 0.505 |
| 99 | 0.453 | 0.343 | 0.657 |

95th percentile maximises unknown-F1. Adoption requires validation-only
selection in deployment; this table must not be used to tune on test.

### 3.5 Epochs

10 → 0.811, **25 → 0.850**, 50 → 0.837 AUROC (P0, pooled). 25 is optimal.

## 4. UNSW-NB15 (first runs)

Downloaded from Kaggle (`mrwellsdavid/unsw-nb15`); all four part files
md5-identical to Zenodo's published values. (Partition filenames in that
archive are swapped vs row counts; loader uses files by content.)

First run (194 one-hot features, DoS withheld, K=5/dim32, 25ep):

| metric | value |
|---|---|
| Known accuracy (test) | 0.8548 |
| AUROC (DoS) | **0.5195** |
| AUPR | 0.0607 |
| True FAR | 0.8088 |
| KRR | 0.1495 |

Essentially chance *under that protocol*: DoS flows sit inside the known
distribution in this feature space. Fails the Task 5 gate (KRR < 0.10,
FAR ≤ 0.01399) by a wide margin.

**Designed-protocol variant** (deduped split, 83,778 train rows, same
features): test AUROC rises to **0.81–0.83** (P0 0.8116, P3 0.8250) — so the
0.52 was largely a feature/protocol artefact, consistent with the X-IIoTID
protocol sensitivity. It still fails the gate (FAR 0.44–0.58) and known
accuracy drops to 0.78–0.79, so UNSW remains a hard, weakly separable dataset;
the honest finding is the 0.3 AUROC swing from protocol choice alone.

## 5. DNN-EdgeIIoT — dropped

~70% accuracy with class collapse / hallucinated classes. Implementation and
79-test suite are in git (from `protoids-x24-handoff`, all passing) but the
dataset is not pursued and must not be presented as a second benchmark.

## 6. Resolved since first draft

- K re-validation on the simplified encoder (`p3_kval_*`, 108 cells): all
  configs paired-indistinguishable — frozen choice K=3/dim32/25ep (§3.1).
- UNSW designed-protocol run: AUROC 0.52 → 0.81–0.83 (§4).
- Threshold percentile: data recorded per cell; 95th percentile maximises
  unknown-F1 descriptively, but adoption still requires validation-only
  selection before it can be the frozen operating point.

## 7. Noise floor (read before quoting anything)

AUROC sd ≈ 0.05–0.07 and AUPR sd ≈ 0.09–0.13 across seeds for an identical
configuration; known accuracy sd ≈ 0.0004. Config rankings from single runs
were uncorrelated with themselves across reruns (Spearman 0.32, n.s.).
**Every claim above is from paired multi-seed comparisons.** Single-run
figures elsewhere in this repo's history (notably the September "+6pp AUROC"
sweep headline) are retracted — see `docs/WORKLOG.md`.

## Artefacts

- This report: `colab/REPORT.md` (addendum), `docs/RESULTS.md`
- Ablation: `experiments/results/ablation_phase_report/`, `experiments/results/p3_verdict/`
- Multiseed: `experiments/results/multiseed/`, `colab/results/multiseed_protoids-xiiotid/`
- Cross-validation: `results/documented/X-IIoTID/`
- Noise probe: `experiments/results/noise_probe/`
- UNSW: `experiments/results/unsw_k5_e32_ep25/`, `experiments/processed/unsw_designed/`
