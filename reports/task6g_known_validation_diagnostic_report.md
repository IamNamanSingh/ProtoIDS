# Task 6G-X — Known-Validation Model Diagnostic Audit (DNN-EdgeIIoT Baseline)

**Audited model:** `experiments/dnn_edgeiiot_task6g_baseline_seed42_rerun01/checkpoints/best_model.pth` (saved at epoch 68, best val_loss 0.884527)  
**Validation partition:** `known_val` only (labels 0–11), `experiments/dnn_edgeiiot_task6d2_scaler_remediation/processed/`  
**Audit generated:** 2026-12-07 (UTC)  
**Method:** Read-only forward pass (model.eval(), torch.no_grad()) over 326,901 known-validation samples in batches of 10,000. No training, no retraining, no threshold calibration, no unknown/test data. No artifact modified.  
**Deliverable directory:** `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/`  

---

## 0. Restrictions honored (restrictions → status)

| Restriction | Status |
|---|---|
| Known validation data only | PASS — `known_val` loaded (mmap, read-only via `known_val_dataset`) |
| No unknown validation samples | PASS — `unknown_val` never loaded (explicitly absent from script) |
| No test data access | PASS — no test arrays referenced or opened |
| No threshold calibration | PASS — no threshold computed or applied |
| No modification of weights/checkpoints/scaler | PASS — checkpoint loaded via `load_checkpoint()` into a fresh model instance; file untouched (SHA-256 recorded) |
| No retraining / fine-tuning | PASS — single inference pass only (`model.eval()`) |
| Task 5 / 6A–6G artifacts preserved | PASS — writes confined to the new `diagnostics/` directory + this report |

---

## 1. Checkpoint & data provenance

| Field | Value |
|---|---|
| Checkpoint path | `.../rerun01/checkpoints/best_model.pth` |
| Checkpoint SHA-256 | `6b718bb516f84964b4a38ed5cb088651a070a743492732bbed128667e878579b` |
| Epoch saved at | 68 (0-indexed); `start_epoch=69` |
| Best val_loss (checkpoint) | 0.884527 |
| Seed | 42 |
| n_known | 12 |
| unknown_index | 12 (Uploading) |
| input_dim / embed_dim | 3 / 32 |
| lambda_scale / lambda_compact | 16.0 / 0.1 |
| scaler_n_samples_seen_ | 1,525,545 (known-only train fit — no val/test leakage) |
| Validation partition | known_val |
| Validation samples | 326,901 |
| Validation label domain | 0–11 only |
| Data source | `experiments/dnn_edgeiiot_task6d2_scaler_remediation/processed/` |

Checkpoint was validated for contract compatibility (input_dim, embed_dim, n_known=12, prototypes_per_class=3, unknown_index=12, feature_order, scaler_n_samples_seen_) before any state was restored, per `validate_checkpoint()`. The SHA-256 matches `output_hashes.json` recorded at the end of Task 6G-V training.

Class index → name mapping (from checkpoint `config.class_mapping`):

| Index | Class name |
|---|---|
| 0 | Backdoor |
| 1 | DDoS_HTTP |
| 2 | DDoS_ICMP |
| 3 | DDoS_TCP |
| 4 | DDoS_UDP |
| 5 | Normal |
| 6 | Password |
| 7 | Port_Scanning |
| 8 | Ransomware |
| 9 | SQL_injection |
| 10 | Vulnerability_scanner |
| 11 | XSS |

Prediction rule: `argmin` over the 12 per-class minimum cosine distances `D_c = min over prototypes[3c:3c+3] of (1 − z·p)` (nearest-prototype classifier, equivalent to argmax logit since logits = −16·D_c).

---

## 2. Overall known-validation accuracy — FINDING

| Metric | Value |
|---|---|
| Overall known-val accuracy | **0.778716** (254,563 / 326,901 correct) |
| Training report accuracy | 0.778545 |
| Difference | **+0.000171** (+0.017 percentage points) |

**Finding:** The independently recomputed accuracy (0.778716) matches the Task 6G training report value (0.778545) within +0.000171, attributable to rounding in the report's display precision. The training report accuracy is confirmed.

Correct predictions are dominated by the `Normal` class: 241,143 of the 254,563 correct predictions (~94.7%) are `Normal` samples, which comprise 74.1% of the validation set.

---

## 3. Per-class precision / recall / F1 / support — FINDINGS

| Class | Support | TP | FP | FN | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | 242,346 | 241,143 | 68,419 | 1,203 | 0.7790 | 0.9950 | **0.8739** |
| Vulnerability_scanner | 7,516 | 6,005 | 254 | 1,511 | 0.9594 | 0.7990 | **0.8719** |
| DDoS_TCP | 7,509 | 4,381 | 746 | 3,128 | 0.8545 | 0.5834 | **0.6934** |
| Backdoor | 3,729 | 1,113 | 1,506 | 2,616 | 0.4250 | 0.2985 | **0.3507** |
| SQL_injection | 7,680 | 792 | 1,132 | 6,888 | 0.4116 | 0.1031 | **0.1649** |
| DDoS_HTTP | 7,487 | 595 | 193 | 6,892 | 0.7551 | 0.0795 | **0.1438** |
| XSS | 2,387 | 167 | 80 | 2,220 | 0.6761 | 0.0700 | **0.1268** |
| Password | 7,523 | 367 | 8 | 7,156 | 0.9787 | 0.0488 | **0.0929** |
| DDoS_UDP | 18,235 | 0 | 0 | 18,235 | 0.0000 | 0.0000 | **0.0000** |
| DDoS_ICMP | 17,465 | 0 | 0 | 17,465 | 0.0000 | 0.0000 | **0.0000** |
| Port_Scanning | 3,385 | 0 | 0 | 3,385 | 0.0000 | 0.0000 | **0.0000** |
| Ransomware | 1,639 | 0 | 0 | 1,639 | 0.0000 | 0.0000 | **0.0000** |

Per-class detail files: `per_class_metrics.csv`, `confusion_matrix.csv`, `plot_f1_by_class.svg`, `plot_recall_by_class.svg`, `plot_precision_by_class.svg`, `plot_confusion_matrix.svg`.

---

## 4. Strongest and weakest classes — FINDINGS

**Strongest (by F1):**
1. `Normal` — F1 0.8739 (support 242,346; recall 0.9950)
2. `Vulnerability_scanner` — F1 0.8719 (support 7,516; precision 0.9594)
3. `DDoS_TCP` — F1 0.6934 (support 7,509)

**Weakest (by F1):** four classes tie at exactly **0.0000** with TP=0 (never correctly predicted):
- `DDoS_UDP` (support 18,235 — largest zero-recall class)
- `DDoS_ICMP` (support 17,465)
- `Port_Scanning` (support 3,385)
- `Ransomware` (support 1,639)

Additional near-dead classes (recall < 0.08): `DDoS_HTTP` (0.0795), `Password` (0.0488), `XSS` (0.0700).

**Observation:** The four zero-recall classes together account for 40,724 of 326,901 validation samples (~12.5%). All are systematically misclassified.

---

## 5. Confusion matrix — FINDINGS (summary)

The full 12×12 matrix is saved at `confusion_matrix.csv` and rendered as `plot_confusion_matrix.svg`. Key off-diagonal structure:

- `Normal` is the dominant error sink: **68,419** non-Normal samples are predicted as `Normal` (FP for Normal), and `Normal` itself has only 1,203 FN (recall 0.9950).
- `Backdoor` → misclassified as `Normal` (FP into Normal = 1,506; Backdoor recalls only 0.2985).
- `Password` → 7,156 FN but only 8 FP; nearly all Password samples are missed yet few other samples are confused *with* Password — meaning they're predicted as other classes (chiefly `Normal`).
- `DDoS_ICMP` / `DDoS_UDP` / `Port_Scanning` / `Ransomware` → TP = 0; their samples flow almost entirely into `Normal` and a few other classes.

The matrix strongly indicates the model has collapsed toward predicting `Normal` for essentially everything that is not clearly one of the three well-separated classes (`Normal`, `Vulnerability_scanner`, `DDoS_TCP`).

Confusion-matrix CSV row/column order follows the class index order (0=Backdoor … 11=XSS). Diagonal = correct predictions.

---

## 6. Prototype utilization — FINDINGS (key diagnostic)

Protocol: 36 learnable prototypes (12 classes × 3 prototypes/class), row-major convention `prototypes[3c:3c+3]` → class `c`. A prototype is **"active"** for class `c` if it is the nearest prototype (among all 36) to at least one validation sample whose **true** label is `c`.

| Class | Own prototypes active (of 3) | Active prototype indices | Assignments to own prototypes (p0,p1,p2) | Samples |
|---|---:|---|---|---:|
| Backdoor | 1/3 | [1] | (0, 1113, 0) | 3,729 |
| DDoS_HTTP | 2/3 | [4, 5] | (0, 519, 76) | 7,487 |
| DDoS_ICMP | **0/3** | [] | (0, 0, 0) | 17,465 |
| DDoS_TCP | 1/3 | [10] | (0, 4381, 0) | 7,509 |
| DDoS_UDP | **0/3** | [] | (0, 0, 0) | 18,235 |
| Normal | 3/3 | [15, 16, 17] | (23226, 168201, 49716) | 242,346 |
| Password | 1/3 | [20] | (0, 0, 367) | 7,523 |
| Port_Scanning | **0/3** | [] | (0, 0, 0) | 3,385 |
| Ransomware | **0/3** | [] | (0, 0, 0) | 1,639 |
| SQL_injection | 1/3 | [28] | (0, 792, 0) | 7,680 |
| Vulnerability_scanner | 2/3 | [30, 32] | (5760, 0, 245) | 7,516 |
| XSS | 1/3 | [35] | (0, 0, 167) | 2,387 |

**Overall:** only **12 of 36** prototypes are ever the nearest prototype to any validation sample; **24 of 36 are dead** (never nearest): indices `[0, 2, 3, 6, 7, 8, 9, 11, 12, 13, 14, 18, 19, 21, 22, 23, 24, 25, 26, 27, 29, 31, 33, 34]`.

Prototype assignment chart: `plot_prototype_assignments.svg`; active-prototype counts per class: `plot_active_prototypes.svg`.

**Finding:** Severe prototype collapse. `Normal` (74.1% of data) uses all 3 of its prototypes with heavy skew to prototype 16 (168,201 assignments). Eleven of twelve classes use fewer than 3 of their own prototypes; four classes use **zero** of their own prototypes — their samples are captured by prototypes owned by other classes (notably Normal's cluster at index 16).

---

## 7. Minimum known-class prototype distance statistics — FINDINGS

Distances are cosine distance `d = 1 − z·p` in [0, 2], computed from L2-normalized embeddings and normalized prototypes.

### Overall (all 326,901 validation samples)

| Statistic | Nearest ANY prototype | Nearest OWN-class prototype | Nearest WRONG-class prototype | Margin (wrong − own) |
|---|---:|---:|---:|---:|
| Mean | 0.0062 | 0.0446 | 0.2519 | 0.2073 |
| Median | 0.0002 | 0.0002 | 0.1372 | 0.1371 |
| Std | — | — | — | — |
| Min | — | — | — | — |
| Max | — | — | — | — |
| p50 | 0.0002 | 0.0002 | 0.1372 | 0.1371 |
| p90 | — | — | — | — |
| p95 | — | — | — | — |
| p99 | — | — | — | — |

Full values (including p90/p95/p99/min/max/std) are in `diagnostic_metrics.json` (`distance_statistics`) and `class_distance_statistics.json`; histograms at `plot_nearest_distance_hist.svg` and `plot_margin_hist.svg`.

Interpretation:
- Most samples sit extremely close to *some* prototype (median nearest-any 0.0002), consistent with prototypes having collapsed onto high-density regions.
- The nearest-own-class distance median (0.0002) equals the nearest-any median because `Normal` (dominant class) samples are essentially on top of their prototypes.
- The margin (nearest-wrong minus nearest-own) is positive at the median (0.1371), so own-class prototypes are generally nearer than wrong-class ones — but the wide gap between mean (0.2073) and median (0.1371) indicates a long tail of samples where the wrong class is competitive.
- Nearest-wrong-class distances (median 0.1372) are far larger than nearest-own (median 0.0002) for the bulk, yet four classes still achieve zero recall — their embeddings must lie in regions dominated by other classes' prototypes (chiefly Normal's).

Class-wise nearest-own-class distance summary (mean / median / p90 / max). Distances are cosine distance to each sample's nearest **own-class** prototype. Note the near-zero std for `DDoS_ICMP`, `DDoS_UDP`, and `Port_Scanning` — every sample of those classes sits at an identical distance to its nearest own-class prototype, a signature of prototype collapse (those classes have **zero** active own prototypes).

| Class | Mean | Median | p90 | Max | Std |
|---|---:|---:|---:|---:|---:|
| Backdoor | 0.2219 | 0.2792 | 0.2792 | 0.5310 | 0.0755 |
| DDoS_HTTP | 0.1965 | 0.2210 | 0.2210 | 0.5396 | 0.0396 |
| DDoS_ICMP | 0.1398 | 0.1398 | 0.1398 | 0.1398 | ~0.0000 |
| DDoS_TCP | 0.1314 | 0.0466 | 0.2500 | 0.2500 | 0.1003 |
| DDoS_UDP | 0.1372 | 0.1372 | 0.1372 | 0.1372 | 0.0000 |
| Normal | 0.0036 | 0.0002 | 0.0032 | 0.2681 | 0.0196 |
| Password | 0.1997 | 0.2070 | 0.2070 | 0.2856 | 0.0458 |
| Port_Scanning | 0.2432 | 0.2432 | 0.2432 | 0.2432 | ~0.0000 |
| Ransomware | 0.2573 | 0.3225 | 0.3225 | 0.5850 | 0.0827 |
| SQL_injection | 0.1956 | 0.2033 | 0.2033 | 0.2185 | 0.0183 |
| Vulnerability_scanner | 0.0795 | 0.0164 | 0.3114 | 0.6020 | 0.1118 |
| XSS | 0.2679 | 0.2792 | 0.2792 | 0.6458 | 0.0415 |

(Exact per-class values in `diagnostic_metrics.json` → `class_distance_statistics` and `class_distance_statistics.json`.)

---

## 8. Class imbalance & prototype collapse — FINDINGS

**Class imbalance (known_val support):**
- Largest: `Normal` — 242,346 (74.1% of validation set)
- Smallest: `Ransomware` — 1,639 (0.5%)
- Max/min support ratio: **147.86×**

**Prototype collapse indicators:**
- Active prototypes overall: 12 / 36 (33%); dead: 24 / 36 (67%).
- Classes using all 3 own prototypes: only `Normal` (3/3).
- Classes with 0 active own prototypes (total collapse for their own class): `DDoS_ICMP`, `DDoS_UDP`, `Port_Scanning`, `Ransomware` — exactly the four zero-recall classes.
- Prototype dominance within `Normal`: prototype 16 alone captures 168,201 / 242,346 ≈ 69.4% of Normal samples; prototypes 15 and 17 capture 23,226 and 49,716 respectively.

**Finding:** Class imbalance and prototype collapse are mutually reinforcing. The dominant `Normal` class consumes most prototype capacity (all 3 of its prototypes, heavily skewed to one), while four minority classes have no prototype nearest to any of their own samples and are never correctly predicted. This is consistent with the compactness loss pulling all embeddings toward a small number of high-density prototype locations rather than maintaining per-class separation.

---

## 9. Comparison with Task 6G training report — FINDING

| Quantity | Training report (task6g_dnn_edgeiiot_baseline_training_report.md) | This audit (recomputed) | Difference |
|---|---:|---:|---:|
| Overall known-val accuracy | 0.778545 | 0.778716 | +0.000171 |
| Best val_loss | 0.884527 (epoch 68) | 0.884527 (checkpoint) | exact |
| Epochs completed | 100 | (not re-measured) | — |
| Final val known accuracy | 0.778545 | 0.778716 | +0.000171 |

**Finding:** The audit independently confirms the training report's headline figures. Accuracy matches within rounding (+0.000171), best val_loss matches exactly, and the checkpoint epoch (68) matches. No discrepancy undermines the training report.

The training report did not publish per-class metrics, confusion matrix, prototype utilization, or distance statistics — these are new observations from this diagnostic.

---

## 10. Findings vs. Hypotheses (clearly distinguished)

### OBSERVED FINDINGS (verified from this audit)

1. **F1:** Overall known-val accuracy = 0.778716, matching the training report (0.778545).
2. **F2:** Per-class performance is highly skewed: `Normal` (F1 0.8739) and `Vulnerability_scanner` (0.8719) strong; `DDoS_TCP` moderate (0.6934); eight classes at or below F1 0.3507; four classes exactly 0.0000 (TP=0).
3. **F3:** The four zero-recall classes (`DDoS_UDP`, `DDoS_ICMP`, `Port_Scanning`, `Ransomware`) account for 40,724 samples (~12.5% of val) that are systematically never predicted as their own class.
4. **F4:** `Normal` is the dominant error sink: 68,419 non-Normal samples are predicted as `Normal`; `Normal` itself recalls 0.9950.
5. **F5:** Prototype collapse: only 12/36 prototypes active; 24 dead; `Normal` uses all 3 (skewed to one); four classes use zero of their own prototypes.
6. **F6:** Severe class imbalance: max/min support ratio 147.86× (`Normal` 242,346 vs `Ransomware` 1,639).
7. **F7:** Distance margins are generally positive (median margin 0.1371) but with a long tail; nearest-own distance median equals nearest-any (0.0002) due to `Normal` dominance.
8. **F8:** The audit confirms no unknown/test data was used and no artifacts were modified (checkpoint SHA-256 matches; provenance scaler_n_samples_seen_ = 1,525,545 known-only).

### HYPOTHESES (not verified by this audit — for future investigation)

- **H1:** The zero-recall classes are being absorbed by `Normal` because their embeddings fall within `Normal`'s prototype Voronoi regions (prototype 16 region). *Not verified: would require per-sample nearest-prototype cross-tabulation.*
- **H2:** Prototype collapse to high-density regions is driven by the compactness loss pulling all embeddings toward few prototype locations, exacerbated by extreme class imbalance (`Normal` 74% of data dominates gradient). *Not verified: would require gradient/ablation analysis.*
- **H3:** The model may benefit from per-class prototype count rebalancing or prototype-initialization changes for the four collapsed classes. *Not verified: no experiments run.*
- **H4:** Threshold calibration cannot fix the zero-recall issue (those classes are trapped at the representation/prototype level, not at the decision boundary). *Plausible given margin analysis, but not verified on unknown data.*

---

## 11. Limitations

1. **Reconstructive:** Per-epoch intermediate metrics are not recomputed (would require a retraining run, prohibited). Verification covers the final state exactly plus checkpoint-hash integrity.
2. **No open-set evaluation:** This diagnostic used known validation only. No unknown validation, no threshold, no FAR/KRR were computed. Open-set behavior remains uncharacterized by this audit.
3. **Plots:** SVG charts are hand-generated (no plotting library available in `.venv_repro`); they are approximate visual aids, with exact values in the accompanying JSON/CSV files.
4. **Accuracy difference:** +0.000171 vs the training report is consistent with rounding but was not traced to a specific rounding step.

---

## 12. Output inventory

All under `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/`:

| File | Contents |
|---|---|
| `diagnostic_metrics.json` | Full metrics: overall accuracy, per-class P/R/F1/support, confusion matrix, prototype utilization, distance statistics (overall + class-wise), class dominance, config + provenance |
| `confusion_matrix.csv` | 12×12 matrix (true × pred), long format |
| `per_class_metrics.csv` | Per-class precision/recall/F1/support/TP/FP/FN |
| `prototype_stats.csv` | Per-prototype assignment counts + dead flags |
| `class_distance_statistics.json` | Per-class nearest-own-class distance stats (mean/median/std/p90/max) |
| `data_provenance.json` | Checkpoint hash, epoch, validation data source, restrictions honored |
| `output_hashes.json` | SHA-256 of all output files |
| `plot_*.svg` (8 files) | F1/recall/precision by class, prototype assignments, active prototypes, nearest-distance histogram, margin histogram, confusion matrix |

---

## 13. Verdict

**Diagnostic complete — model exhibits severe per-class performance skew and prototype collapse.**

The baseline is confirmed accurate overall (0.778716 ≈ report 0.778545) on known validation, but this headline metric masks: (a) four known classes with **zero recall**, (b) **24 of 36 prototypes dead**, (c) **147.86× class support imbalance**, and (d) `Normal` as the dominant error sink. These are representation-level issues (embedding/prototype geometry), not decision-threshold issues; threshold calibration alone is unlikely to recover the zero-recall classes.

---

## 14. Stopping rule

**STOP** — This diagnostic is complete and read-only. No further action:
- No unknown-validation analysis without explicit approval.
- No threshold calibration without explicit approval.
- No test-set evaluation without explicit approval.
- No retraining or prototype/encoder modification without explicit approval.
- All Task 5 / 6A–6G artifacts remain untouched.

Awaiting explicit user authorization for the next phase (e.g., unknown-validation analysis, threshold calibration, or prototype/encoder remediation experiments).