# ProtoIDS - Final Experimental Consolidation (Tasks 5B-5N)

ProtoIDS prototypal open-set IoT intrusion detection.

## Status

COMPLETE - reporting and artifact auditing only.
- No model training, fine-tuning, or gradient updates performed.
- No validation-set or test-set inference performed in this step.
- No threshold retuning; frozen threshold at 0.01360210180282595.
- No Task 5B-5N artifact modified, overwritten, or deleted.
- Test set consumed once in Task 5N and now closed; no further test inference authorized.
- All values below are reproduced from existing aggregate artifacts (Task 5B, Task 5D.4, Task 5L, Task 5M, Task 5N); no new experiments were run.

## 1. Purpose and scope

This document consolidates Tasks 5B through 5N into a single, academically defensible final experimental report for the ProtoIDS prototypal open-set IoT intrusion detection system. Deliverables:

1. Consolidated report: this file (reports/ProtoIDS_Final_Experimental_Consolidation.md)
2. Numerical ledger: reports/ProtoIDS_Final_Experimental_Ledger.csv
3. Provenance manifest: reports/ProtoIDS_Final_Artifact_Provenance.json
4. Figures: reports/figures/final_experimental_consolidation/fig1_krr_comparison.svg, fig2_far_preservation.svg, fig3_confusion_counts.svg
5. Executive summary: reports/ProtoIDS_Final_Executive_Summary.md

Provenance chain (read-only): Task 5B dataset reconstruction -> Task 5D.4 baseline metrics audit -> Task 5E.1 frozen threshold provenance -> Task 5L training-only prototype movement controls -> Task 5M frozen validation evaluation (acceptance gate) -> Task 5N frozen final test evaluation (single locked test pass).

## 2. System under evaluation

Architecture (verified read-only in src/protoids):
- Encoder: 41 -> 128 -> 64 -> 32 (BatchNorm, ReLU, Dropout 0.2), L2-normalized 32-D embeddings.
- PrototypeLayer: (93, 32) = 31 known classes x 3 prototypes x 32 dims; unknown class uses compact index 31 with no prototype row.
- Distance: cosine distance d = 1 - z.p, with inference-time F.normalize of both embeddings and prototypes.
- Decision rule: accepted iff global minimum distance < threshold t (strict).
- Positive class = UNKNOWN; negative class = KNOWN.
- KRR = known rejected / known total = FP / (FP + TN).
- FAR = unknown accepted / unknown total = FN / (FN + TP).
- Scaler fitted on known-only training data (n = 5,449,718); no validation/test leakage (Task 5B).
- Frozen threshold t = 0.01360210180282595 (90th percentile of known-validation min-distances, Task 5E.1).

Dataset counts (Task 5B reconstruction, protocol expectations matched exactly):
- Train: 5,449,718 known / 0 unknown (scaler n_samples_seen_ = 5,449,718).
- Validation: 1,167,915 known / 8,936 unknown (total 1,176,851).
- Test: 1,167,779 known / 9,072 unknown (total 1,176,851).

## 3. Candidate under evaluation (Task 5L)

Training-only prototype-selective movement controls, built without validation/test labels or inference:
- 93 prototypes total (31 known classes x 3 prototypes).
- 20 prototype rows moved, all within angular caps and per-class movement budgets.
- 33 prototype rows bitwise-identical (frozen).
- 22 proposed movements rejected by safeguards.
- 18 rows neither moved nor rejected (no movement assigned).
- Candidate hash: 6b8aa8119cc4c80b92d920938e30b5f1f0841c799b8c3af63c8c471bf9a9020b.
- Verification manifest: 7/7 checks passed (shape (93,32), finite values, frozen rows bitwise identical, caps/budgets respected, no validation/test data loaded or inferred, baseline checkpoint unchanged).
- Encoder bitwise identical to baseline; candidate loaded as external read-only tensor.

Baseline checkpoint: experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/best_model.pth, epoch 79, SHA-256 29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd.

Pre-registered acceptance gate (Task 5G): val KRR < 0.100000 AND val FAR <= 0.0139884 (conjunctive).

## 4. Frozen evaluation matrix

All values from single frozen passes; threshold frozen at 0.01360210180282595 for every pass.

| eval set | config | known total | known rejected | unknown total | unknown accepted | KRR | FAR | source |
|---|---|---|---|---|---|---|---|---|
| validation | baseline | 1,167,915 | 116,792 | 8,936 | 125 | 0.1000004281 | 0.0139883617 | Task 5M |
| validation | Task 5L candidate | 1,167,915 | 100,088 | 8,936 | 125 | 0.0856980174 | 0.0139883617 | Task 5M |
| test | baseline | 1,167,779 | 117,365 | 9,072 | 137 | 0.1005027492 | 0.0151014109 | Task 5N |
| test | Task 5L candidate | 1,167,779 | 100,596 | 9,072 | 137 | 0.0861430116 | 0.0151014109 | Task 5n |

Cross-check: validation baseline known rejected 116,792 + known accepted 1,051,123 = 1,167,915; candidate 100,088 + 1,067,827 = 1,167,915. Test baseline TN 1,050,414 + FP 117,365 = 1,167,779; candidate TN 1,067,183 + FP 100,596 = 1,167,779. Unknown: validation 125 accepted + 8,811 rejected = 8,936; test 137 accepted + 8,935 rejected = 9,072 in both passes.

## 5. Key results - test set (single frozen pass)

### 5.1 Test confusion matrices (positive class = UNKNOWN)

Baseline (epoch-79 prototype configuration):
| | Predicted Known | Predicted Unknown | Total |
| Actual Known | TN=1,050,414 | FP=117,365 | 1,167,779 |
| Actual Unknown | FN=137 | TP=8,935 | 9,072 |

Task 5L candidate:
| | Predicted Known | Predicted Unknown | Total |
| Actual Known | TN=1,067,183 | FP=100,596 | 1,167,779 |
| Actual Unknown | FN=137 | TP=8,935 | 9,072 |

### 5.2 Metric deltas (test baseline -> Task 5L candidate)

| metric | baseline | Task 5L candidate | absolute change | relative change |
|---|---|---|---|---|
| KRR | 0.1005027492 | 0.0861430116 | -0.0143597376 | -14.29% |
| FAR | 0.0151014109 | 0.0151014109 | +0.0000000000 | +0.0000% |
| known rejections (FP) | 117,365 | 100,596 | -16,769 | - |
| known accepted (TN) | 1,050,414 | 1,067,183 | +16,769 | +1.60% |
| unknown accepted (FN) | 137 | 137 | +0 | +0.0000% |
| unknown rejected (TP) | 8,935 | 8,935 | +0 | +0.0000% |
| overall accuracy | 0.900043421 | 0.9142933133 | +0.014250 | - |
| known macro F1 | 0.4983861855 | 0.5021733348 | +0.003787 | - |
| overall macro F1 | 0.4869368241 | 0.4911888782 | +0.004252 | - |
| balanced accuracy | 0.4874497291 | 0.4938185628 | +0.006369 | - |
| known classification accuracy (accepted only) | 0.9998743353 | 0.9998772469 | +0.000003 | - |
| known classification accuracy (all accepted-known) | 0.9908004854 | 0.9908441580 | +0.000044 | - |

Known flips: 20,695 total (18,732 rejected -> accepted; 1,963 accepted -> rejected); net known gain +16,769 = TN gain.
Unknown flips: 0 newly accepted, 0 newly rejected; FAR bit-for-bit identical between passes.

### 5.3 Per-class summary (test set, 31 known classes)

5 classes improved (lower KRR), 5 classes worsened (higher KRR), 21 classes unchanged (delta KRR = 0.0000000000).

| class | name | baseline KRR | candidate KRR | delta KRR | net accepted change |
|---|---|---|---|---|---|
| 18 | DoS-SYN_Flood | 0.2217114015 | 0.1453947883 | -0.0763166132 | +3,901 |
| 10 | DDoS-SYN_Flood | 0.1332968065 | 0.0790055573 | -0.0542912492 | +5,549 |
| 20 | DoS-UDP_Flood | 0.1745249740 | 0.1133485597 | -0.0611764143 | +5,116 |
| 12 | DDoS-SynonymousIP_Flood | 0.0418877100 | 0.0094606543 | -0.0324270557 | +2,934 |
| 19 | DoS-TCP_Flood | 0.0545814438 | 0.0533701641 | -0.0012112797 | +82 |
| 8 | DDoS-PSHACK_Flood | 0.0195788088 | 0.0195884869 | +0.0000096781 | -1 |
| 13 | DDoS-TCP_Flood | 0.0245043302 | 0.0275728668 | +0.0030685366 | -349 |
| 21 | Mirai-greeth_flood | 0.1033929574 | 0.1218015561 | +0.0184085987 | -459 |
| 23 | Mirai-udpplain | 0.0239172879 | 0.0240504082 | +0.0001331203 | -3 |
| 22 | Mirai-greip_flood | 0.2332071166 | 0.2332589865 | +0.0000518699 | -1 |
| 0,1,2,3,4,5,6,7,9,11,14,15,16,17,24,25,26,27,28,29,30 | (21 classes) | unchanged | unchanged | 0.0000000000 | 0 |

Gains concentrate in high-volume SYN/UDP DDoS/DoS classes; adverse moves are small (largest +0.01841 on Mirai-greeth_flood, -459 net accepted). Full per-class detail: experiments/reproducibility_2026_12_05/task5n_final_test_evaluation/per_class_test_metrics.csv.

## 6. Validation -> test generalization

| metric | val baseline | val candidate | test baseline | test candidate | val delta | test delta |
|---|---|---|---|---|---|---|
| KRR | 0.1000004281 | 0.0856980174 | 0.1005027492 | 0.0861430116 | -0.0143024107 | -0.0143597376 |
| FAR | 0.0139883617 | 0.0139883617 | 0.0151014109 | 0.0151014109 | +0.0000000000 | +0.0000000000 |

Direction and magnitude are consistent between validation and test: KRR improves by ~0.0143 on both, FAR unchanged bit-for-bit on both. Validation results are descriptive evidence of score reproduction under frozen conditions, not a proof of generalization; no statistical significance testing was performed.

## 7. Unknown detection and FAR preservation

- Unknown false accepts: 137 in baseline pass, 137 in candidate pass; change +0.
- All 137 unknown false accepts predicted nearest to BenignTraffic (known class index 1) in both passes; bitwise identical between passes.
- Unknown rejection rate: 0.9848985891 in both passes.
- Candidate adds zero newly accepted unknowns; FAR identical at validation (0.0139883617 both) and test (0.0151014109 both).
- No threshold adjustment was applied; FAR preservation is structural, not tuned.

## 8. Prototype movement verification (Task 5L / Task 5M)

- 93 prototypes total (31 known classes x 3 prototypes).
- 20 moved, all within angular caps and per-class movement budgets.
- 33 bitwise-identical (frozen); candidate hash unchanged before/after evaluation (6b8aa811...9020b).
- 22 proposed movements rejected by safeguards; 18 rows neither moved nor rejected.
- Encoder bitwise identical; all candidate values finite.
- Candidate built using training-only information; no validation/test labels, no validation/test inference (Task 5L verification: no validation data loaded, no test data loaded, no validation inference, no test inference, 7/7 checks passed).

Per-prototype movement detail: experiments/reproducibility_2026_12_05/task5n_final_test_evaluation/prototype_movement_verification.csv and .../task5m_validation_evaluation/prototype_movement_verification.csv.

## 9. Integrity and preservation

- Baseline checkpoint SHA-256 identical before and after all evaluations: 29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd (Task 5M and Task 5N; baseline reproduction matches Task 5D.4 exactly).
- Candidate file hash identical before and after evaluation: 6b8aa8119cc4c80b92d920938e30b5f1f0841c799b8c3af63c8c471bf9a9020b.
- No source files modified; no optimizer or gradients; no historical artifacts overwritten.
- All new outputs confined to the Task 5M/Task 5N experiment directories plus this consolidation's deliverables under reports/.
- Test set opened exactly once (Task 5N single frozen pass); test set now closed.

## 10. Acceptance verdict

Task 5M gate: PASSED (conjunctive).
1. Val KRR < 0.100000: candidate 0.0856980174 -> PASS.
2. Val FAR <= 0.0139884: candidate 0.0139883617 -> PASS.
3. Per-class guardrail (per-class KRR increase <= 0.05 for val n >= 100): PASS, 0 violations.

Test set confirms validation outcome without retuning: test KRR 0.1005027492 -> 0.0861430116 (-0.0143597376); test FAR unchanged 0.0151014109.

## 11. Stopping rule and final status

Task 5N concluded with a STOP rule: do not retrain, fine-tune, alter prototypes, tune the threshold, or rerun test inference; await explicit user instructions before any further research activity. Task 5O is the terminal documentation step only: consolidated report, numerical ledger, provenance manifest, figures, and executive summary. All work is reporting and artifact auditing; nothing historical was modified. No further research activity is authorized without explicit user instruction.

## 12. Deliverables

| deliverable | path | description |
|---|---|---|
| Consolidated report | reports/ProtoIDS_Final_Experimental_Consolidation.md | this document |
| Numerical ledger | reports/ProtoIDS_Final_Experimental_Ledger.csv | machine-readable val/test metrics for baseline and candidate |
| Provenance manifest | reports/ProtoIDS_Final_Artifact_Provenance.json | artifact inventory, sources, hashes, prohibitions |
| Figure 1 | reports/figures/final_experimental_consolidation/fig1_krr_comparison.svg | KRR baseline vs candidate, validation and test |
| Figure 2 | reports/figures/final_experimental_consolidation/fig2_far_preservation.svg | FAR preservation across all four passes |
| Figure 3 | reports/figures/final_experimental_consolidation/fig3_confusion_counts.svg | TN/FP/FN/TP counts, baseline vs candidate (test) |
| Executive summary | reports/ProtoIDS_Final_Executive_Summary.md | verdict-first one-page summary |

All figures generated from existing aggregate outputs only; pure Python SVG, no new data, no environment modification.

## 13. Limitations

- Single frozen evaluation; results specific to the epoch-79 encoder and the Task 5L training-only candidate.
- No statistical significance testing; no hypothesis tests performed.
- Per-class KRR may be noisy for small test classes (e.g., Uploading_Attack n=33, Recon-PingSweep n=53).
- Validation Results descriptive, not proof of generalization.
- Test set consumed; no further test inference authorized.
- Unknown false accepts are descriptive only; no candidate modification based on them.

## 14. Provenance pointer

Full artifact inventory with sources, hashes, and roles: reports/ProtoIDS_Final_Artifact_Provenance.json.

---
End of consolidated report. STOP: no retraining, fine-tuning, prototype changes, threshold tuning, or test re-inference without explicit user instruction.