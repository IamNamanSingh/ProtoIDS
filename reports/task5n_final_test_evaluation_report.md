# Task 5N Report - Final Locked Test Evaluation of Task 5L Prototype Controls

**Task:** 5N - Final frozen test-set evaluation of Task 5L training-only prototype movement controls
**Status:** COMPLETED (informational; no acceptance gate on test)
**Date:** 2026-12-06T09:10:21Z
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`
**Experiment directory:** `experiments/reproducibility_2026_12_05/task5n_final_test_evaluation/`
**Report:** `reports/task5n_final_test_evaluation_report.md`

## Constraints

- No model training, no fine-tuning, no gradient descent, no optimizer
- Test set opened once for final evaluation; no re-inference
- No threshold retuning; frozen threshold at 0.01360210180282595
- No modification of Task 5L candidate, caps, budgets, or any Task 5B-5L artifact
- No validation-based tuning of movement controls
- No test-based tuning, model selection, or candidate modification
- Candidate loaded as external read-only tensor; baseline checkpoint unchanged

## 1. Executive Summary

This evaluation performed a single frozen test-set pass comparing the epoch-79 baseline
prototype configuration against the Task 5L candidate (training-only prototype-selective
movement controls). Baseline reproduction was confirmed against Task 5D.4.

Baseline:     TN=1,050,414 FP=117,365 FN=137 TP=8935
Candidate:    TN=1,067,183 FP=100,596 FN=137 TP=8935

Baseline KRR: 0.100503, FAR: 0.015101
Candidate KRR: 0.086143, FAR: 0.015101
Delta KRR: -0.014360, Delta FAR: +0.000000

Additional known samples accepted: 18,732
Additional known samples rejected: 1,963
Unknown samples newly accepted: 0
Unknown samples newly rejected: 0

## 2. Preflight Integrity Checks

All preflight checks passed before any inference was performed:
- Baseline checkpoint SHA-256 verified: `29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd`
- Task 5L candidate file hash verified: `6b8aa8119cc4c80b92d920938e30b5f1f0841c799b8c3af63c8c471bf9a9020b`
- Candidate shape: (93, 32), all values finite
- Candidate hash unchanged since Task 5L: True
- Frozen threshold: 0.01360210180282595
- Test memmaps: 1,176,851 samples (1,167,779 known / 9,072 unknown)
- Candidate loaded as external read-only tensor; checkpoint never written

## 3. Historical Baseline Reproduction

Task 5D.4 expected vs reproduced:

| Metric | Task 5D.4 Expected | Reproduced | Match |
| TN | 1,050,414 | 1,050,414 | PASS |
| FP | 117,365 | 117,365 | PASS |
| FN | 137 | 137 | PASS |
| TP | 8,935 | 8,935 | PASS |
| KRR | 0.1005027492 | 0.1005027492 | PASS |
| FAR | 0.0151014109 | 0.0151014109 | PASS |

**Baseline reproduction: OK - matches Task 5D.4

## 4. Task 5L Candidate Test Results

| Metric | Value |
| KRR | 0.0861430116 |
| FAR | 0.0151014109 |
| TN | 1,067,183 |
| FP | 100,596 |
| FN | 137 |
| TP | 8,935 |
| Known accepted | 1,067,183 |
| Known rejected | 100,596 |
| Unknown accepted as known | 137 |
| Unknown rejected | 8,935 |
| Known acceptance rate | 0.9138569884 |
| Unknown acceptance rate | 0.0151014109 |
| Unknown rejection rate | 0.9848985891 |
| Overall accuracy | 0.914293 |
| Known macro F1 | 0.502173 |
| Overall macro F1 | 0.491189 |
| Balanced accuracy | 0.493819 |
| Unknown precision | 0.081575 |
| Unknown recall | 0.984899 |
| Unknown F1 | 0.150671 |

## 5. Confusion Matrices

Positive class = UNKNOWN. Negative class = KNOWN.

### Baseline (epoch-79 prototype configuration)
| | Predicted Known | Predicted Unknown | Total |
| Actual Known | TN=1,050,414 | FP=117,365 | 1,167,779 |
| Actual Unknown | FN=137 | TP=8,935 | 9,072 |

### Task 5L Candidate
| | Predicted Known | Predicted Unknown | Total |
| Actual Known | TN=1,067,183 | FP=100,596 | 1,167,779 |
| Actual Unknown | FN=137 | TP=8,935 | 9,072 |

## 6. Baseline versus Candidate Comparison

| Metric | Baseline | Task 5L | Absolute Change |
| TN | 1,050,414 | 1,067,183 | +16,769 |
| FP | 117,365 | 100,596 | -16,769 |
| FN | 137 | 137 | +0 |
| TP | 8,935 | 8,935 | +0 |
| KRR | 0.1005027492 | 0.0861430116 | -0.0143597376 |
| FAR | 0.0151014109 | 0.0151014109 | +0.0000000000 |
| Known rejections | 117,365 | 100,596 | -16,769 |
| Unknown false accepts | 137 | 137 | +0 |
| Overall accuracy | 0.900043 | 0.914293 | +0.014250 |
| Known macro F1 | 0.498386 | 0.502173 | +0.003787 |
| Overall macro F1 | 0.486937 | 0.491189 | +0.004252 |
| Balanced accuracy | 0.487450 | 0.493819 | +0.006369 |

Additional known samples accepted: 18,732
Additional known samples rejected: 1,963
Unknown samples newly accepted: 0
Unknown samples newly rejected: 0

Compared against historical baseline (Task 5D.4): same counts as reproduced baseline.
No statistical significance testing was performed.

## 7. Per-Class Performance

| Class | Name | Test Count | Base KRR | Cand KRR | Delta KRR | Base Rejected | Cand Rejected | Newly Accepted | Newly Rejected |
| 0 | Backdoor_Malware | 89 | 1.000000 | 1.000000 | +0.000000 | 89 | 89 | 0 | 0 |
| 1 | BenignTraffic | 27,709 | 0.818434 | 0.818434 | +0.000000 | 22,678 | 22,678 | 0 | 0 |
| 2 | BrowserHijacking | 134 | 0.992537 | 0.992537 | +0.000000 | 133 | 133 | 0 | 0 |
| 3 | CommandInjection | 119 | 1.000000 | 1.000000 | +0.000000 | 119 | 119 | 0 | 0 |
| 4 | DDoS-ACK_Fragmentation | 7,292 | 0.163741 | 0.163741 | +0.000000 | 1,194 | 1,194 | 0 | 0 |
| 5 | DDoS-HTTP_Flood | 709 | 1.000000 | 1.000000 | +0.000000 | 709 | 709 | 0 | 0 |
| 6 | DDoS-ICMP_Flood | 180,447 | 0.003187 | 0.003187 | +0.000000 | 575 | 575 | 0 | 0 |
| 7 | DDoS-ICMP_Fragmentation | 11,402 | 0.042098 | 0.042098 | +0.000000 | 480 | 480 | 0 | 0 |
| 8 | DDoS-PSHACK_Flood | 103,326 | 0.019579 | 0.019588 | +0.000010 | 2,023 | 2,024 | -1 | 1 |
| 9 | DDoS-RSTFINFlood | 101,819 | 0.002426 | 0.002426 | +0.000000 | 247 | 247 | 0 | 0 |
| 10 | DDoS-SYN_Flood | 102,208 | 0.133297 | 0.079006 | -0.054291 | 13,624 | 8,075 | 5,549 | -5,549 |
| 11 | DDoS-SlowLoris | 622 | 1.000000 | 1.000000 | +0.000000 | 622 | 622 | 0 | 0 |
| 12 | DDoS-SynonymousIP_Flood | 90,480 | 0.041888 | 0.009461 | -0.032427 | 3,790 | 856 | 2,934 | -2,934 |
| 13 | DDoS-TCP_Flood | 113,735 | 0.024504 | 0.027573 | +0.003069 | 2,787 | 3,136 | -349 | 349 |
| 14 | DDoS-UDP_Flood | 136,717 | 0.110228 | 0.110228 | +0.000000 | 15,070 | 15,070 | 0 | 0 |
| 15 | DDoS-UDP_Fragmentation | 7,224 | 0.215532 | 0.215532 | +0.000000 | 1,557 | 1,557 | 0 | 0 |
| 16 | DNS_Spoofing | 4,570 | 0.989059 | 0.989059 | +0.000000 | 4,520 | 4,520 | 0 | 0 |
| 17 | DoS-HTTP_Flood | 1,805 | 1.000000 | 1.000000 | +0.000000 | 1,805 | 1,805 | 0 | 0 |
| 18 | DoS-SYN_Flood | 51,116 | 0.221711 | 0.145395 | -0.076317 | 11,333 | 7,432 | 3,901 | -3,901 |
| 19 | DoS-TCP_Flood | 67,697 | 0.054581 | 0.053370 | -0.001211 | 3,695 | 3,613 | 82 | -82 |
| 20 | DoS-UDP_Flood | 83,627 | 0.174525 | 0.113349 | -0.061176 | 14,595 | 9,479 | 5,116 | -5,116 |
| 21 | Mirai-greeth_flood | 24,934 | 0.103393 | 0.121802 | +0.018409 | 2,578 | 3,037 | -459 | 459 |
| 22 | Mirai-greip_flood | 19,279 | 0.233207 | 0.233259 | +0.000052 | 4,496 | 4,497 | -1 | 1 |
| 23 | Mirai-udpplain | 22,536 | 0.023917 | 0.024050 | +0.000133 | 539 | 542 | -3 | 3 |
| 24 | Recon-HostDiscovery | 3,331 | 0.998199 | 0.998199 | +0.000000 | 3,325 | 3,325 | 0 | 0 |
| 25 | Recon-OSScan | 2,433 | 0.980682 | 0.980682 | +0.000000 | 2,386 | 2,386 | 0 | 0 |
| 26 | Recon-PingSweep | 53 | 1.000000 | 1.000000 | +0.000000 | 53 | 53 | 0 | 0 |
| 27 | Recon-PortScan | 2,082 | 0.988953 | 0.988953 | +0.000000 | 2,059 | 2,059 | 0 | 0 |
| 28 | SqlInjection | 148 | 1.000000 | 1.000000 | +0.000000 | 148 | 148 | 0 | 0 |
| 29 | Uploading_Attack | 33 | 1.000000 | 1.000000 | +0.000000 | 33 | 33 | 0 | 0 |
| 30 | XSS | 103 | 1.000000 | 1.000000 | +0.000000 | 103 | 103 | 0 | 0 |

Classes with improved acceptance (lower KRR): 5
Classes with worsened acceptance (higher KRR): 5
Classes with unchanged outcomes: 21

Full per-class detail (including precision/recall/F1) saved to per_class_test_metrics.csv.

## 8. Unknown Detection Analysis

Unknown false accepts (baseline):  137
Unknown false accepts (candidate): 137
Change: +0
Unknown rejection rate (baseline): 0.984899
Unknown rejection rate (candidate): 0.984899

Unknown false accepts by predicted known class saved to unknown_prediction_distribution.csv.

Unknown false accepts are descriptive only; no tuning or candidate modification based on these results.

## 9. Validation-to-Test Generalization

| Metric | Val Baseline | Val Candidate | Test Baseline | Test Candidate | Val Delta | Test Delta |
| KRR | 0.1000004281 | 0.0856980174 | 0.1005027492 | 0.0861430116 | -0.0143024107 | -0.0143597376 |
| FAR | 0.0139883617 | 0.0139883617 | 0.0151014109 | 0.0151014109 | +0.0000000000 | +0.0000000000 |

Validation KRR improved: True | Test KRR improved: True
Validation FAR unchanged: True | Test FAR unchanged: True
Direction consistent: True

Validation and test samples are not identical or paired. Validation pass is descriptive evidence, not proof of generalization.

## 10. Limitations

- Single frozen test-set evaluation; no training, no threshold tuning, no candidate modification.
- Results are specific to the frozen epoch-79 encoder and the Task 5L training-only candidate.
- Per-class KRR for small test classes may be noisy.
- Statistical significance was not assessed; no hypothesis tests were performed.
- Test set is now considered consumed for this experiment. No further test inference is authorized.

## 11. Final Scientific Interpretation

The Task 5L candidate prototype-selective movement controls were evaluated once on the held-out test set.
Baseline reproduction matches Task 5D.4 historical metrics exactly.

KRR changed from 0.100503 to 0.086143 (-0.014360).
FAR changed from 0.015101 to 0.015101 (+0.000000).
Known samples newly accepted: 18,732; newly rejected: 1,963.
Unknown samples newly accepted: 0; newly rejected: 0.

No further modifications to prototypes, threshold, or movement constraints are authorized based on these results.
STOP: await explicit user instructions before any further research activity.

---

*No Task 5B-5M artifact was modified. All outputs are under the new Task 5N experiment directory.*
*STOP: do not retrain, fine-tune, alter prototypes, tune threshold, or rerun test inference.*
