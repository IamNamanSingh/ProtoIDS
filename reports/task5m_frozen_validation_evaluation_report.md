# Task 5M Report - Frozen Validation Evaluation of Task 5L Prototype Controls

**Task:** 5M - Frozen validation evaluation of Task 5L training-only prototype movement controls
**Status:** PASSED acceptance criteria
**Date:** 2026-12-06T09:01:17Z
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`
**Experiment directory:** `experiments/reproducibility_2026_12_05/task5m_validation_evaluation/`
**Report:** `reports/task5m_frozen_validation_evaluation_report.md`

## Constraints

- No model training, no fine-tuning, no gradient descent, no optimizer
- No test-set files opened or read; no test inference
- No threshold retuning; frozen threshold at 0.01360210180282595
- No modification of Task 5L candidate, caps, budgets, or any Task 5B-5L artifact
- No validation-based tuning of movement controls
- Candidate loaded as external read-only tensor; baseline checkpoint unchanged

## 1. Executive Summary

This evaluation performed a single frozen validation pass comparing the epoch-79 baseline
prototype configuration against the Task 5L candidate (training-only prototype-selective
movement controls: 20 rows moved, 33 frozen, 22 rejected by safeguards).

Baseline: KRR = 0.1000004281, FAR = 0.0139883617
  (known rejected 116,792/1,167,915, unknown accepted 125/8,936)
Candidate: KRR = 0.0856980174, FAR = 0.0139883617
  (known rejected 100,088/1,167,915, unknown accepted 125/8,936)
Delta: KRR -0.0143024107, FAR +0.0000000000

Acceptance gate: KRR < 0.100000 = PASS, 
FAR <= 0.0139884 = PASS, 
per-class guardrail = PASS
**Overall: PASSED**

## 2. Preflight Verification

All preflight checks passed before any inference was performed:
- Baseline checkpoint SHA-256 verified: `29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd`
- Task 5L candidate file hash verified: `6b8aa8119cc4c80b92d920938e30b5f1f0841c799b8c3af63c8c471bf9a9020b`
- Candidate shape: (93, 32), all values finite
- Frozen threshold: 0.01360210180282595
- Validation memmaps: 1,176,851 samples (1,167,915 known / 8,936 unknown)
- Candidate loaded as external read-only tensor; checkpoint never written

## 3. Baseline Reproduction

The baseline evaluation reproduces the established Task 5E/5H metrics:

| Metric | Expected | Reproduced | Match |
| Known rejected | 116,792 | 116,792 | PASS |
| Known total | 1,167,915 | 1,167,915 | PASS |
| Unknown accepted | 125 | 125 | PASS |
| Unknown total | 8,936 | 8,936 | PASS |
| KRR | 0.1000004281 | 0.1000004281 | PASS |
| FAR | 0.0139883617 | 0.0139883617 | PASS |

## 4. Candidate Results

| Metric | Baseline | Task 5L Candidate | Absolute Change | Relative Change |
| KRR | 0.1000004281 | 0.0856980174 | -0.0143024107 | -14.3023% |
| FAR | 0.0139883617 | 0.0139883617 | +0.0000000000 | +0.0000% |
| Known rejections | 116,792 | 100,088 | -16,704 | -14.3023% |
| Unknown false accepts | 125 | 125 | +0 | +0.0000% |
| Known acceptance rate | 0.900000 | 0.914302 | +0.014302 | - |
| Unknown rejection rate | 0.986012 | 0.986012 | +0.000000 | - |
| Overall accuracy | 0.900545 | 0.914739 | +0.014195 | - |
| Known macro F1 | 0.498578 | 0.502334 | +0.003756 | - |
| Overall macro F1 | 0.487090 | 0.491309 | +0.004219 | - |
| Balanced accuracy | 0.487598 | 0.493907 | +0.006310 | - |

## 5. Acceptance-Gate Verdict

Pre-registered criteria (conjunctive - both must hold):

1. **Val KRR < 0.100000**: candidate = 0.0856980174 -> PASS
2. **Val FAR <= 0.0139884**: candidate = 0.0139883617 -> PASS
3. **Per-class KRR increase <= 0.05 for val n >= 100**: PASS

**VERDICT: Task 5L candidate PASSES all acceptance criteria.**

No threshold adjustment is permitted to turn a failure into a pass.
No new candidate or movement-control modification is based on these results.

## 6. Per-Class Results

| Class | Name | Val Count | Base Rejected | Cand Rejected | Base KRR | Cand KRR | Delta KRR | Newly Accepted | Newly Rejected |
| 0 | Backdoor_Malware | 93 | 93 | 93 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 1 | BenignTraffic | 27,519 | 22,385 | 22,385 | 0.813438 | 0.813438 | +0.000000 | 0 | 0 |
| 2 | BrowserHijacking | 158 | 158 | 158 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 3 | CommandInjection | 132 | 132 | 132 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 4 | DDoS-ACK_Fragmentation | 7,194 | 1,232 | 1,232 | 0.171254 | 0.171254 | +0.000000 | 0 | 0 |
| 5 | DDoS-HTTP_Flood | 706 | 706 | 706 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 6 | DDoS-ICMP_Flood | 182,011 | 533 | 534 | 0.002928 | 0.002934 | +0.000005 | -1 | 1 |
| 7 | DDoS-ICMP_Fragmentation | 11,430 | 497 | 497 | 0.043482 | 0.043482 | +0.000000 | 0 | 0 |
| 8 | DDoS-PSHACK_Flood | 102,985 | 1,987 | 1,986 | 0.019294 | 0.019284 | -0.000010 | 1 | -1 |
| 9 | DDoS-RSTFINFlood | 101,563 | 278 | 278 | 0.002737 | 0.002737 | +0.000000 | 0 | 0 |
| 10 | DDoS-SYN_Flood | 102,644 | 13,484 | 8,078 | 0.131367 | 0.078699 | -0.052667 | 5,406 | -5,406 |
| 11 | DDoS-SlowLoris | 620 | 620 | 620 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 12 | DDoS-SynonymousIP_Flood | 90,795 | 3,720 | 864 | 0.040971 | 0.009516 | -0.031455 | 2,856 | -2,856 |
| 13 | DDoS-TCP_Flood | 113,888 | 2,725 | 3,049 | 0.023927 | 0.026772 | +0.002845 | -324 | 324 |
| 14 | DDoS-UDP_Flood | 136,466 | 14,855 | 14,855 | 0.108855 | 0.108855 | +0.000000 | 0 | 0 |
| 15 | DDoS-UDP_Fragmentation | 7,221 | 1,522 | 1,522 | 0.210774 | 0.210774 | +0.000000 | 0 | 0 |
| 16 | DNS_Spoofing | 4,565 | 4,514 | 4,514 | 0.988828 | 0.988828 | +0.000000 | 0 | 0 |
| 17 | DoS-HTTP_Flood | 1,833 | 1,833 | 1,833 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 18 | DoS-SYN_Flood | 51,115 | 11,304 | 7,394 | 0.221148 | 0.144654 | -0.076494 | 3,910 | -3,910 |
| 19 | DoS-TCP_Flood | 67,056 | 3,577 | 3,497 | 0.053343 | 0.052150 | -0.001193 | 80 | -80 |
| 20 | DoS-UDP_Flood | 83,446 | 14,808 | 9,524 | 0.177456 | 0.114134 | -0.063322 | 5,284 | -5,284 |
| 21 | Mirai-greeth_flood | 24,910 | 2,547 | 3,047 | 0.102248 | 0.122320 | +0.020072 | -500 | 500 |
| 22 | Mirai-greip_flood | 18,867 | 4,476 | 4,477 | 0.237240 | 0.237293 | +0.000053 | -1 | 1 |
| 23 | Mirai-udpplain | 22,314 | 490 | 497 | 0.021959 | 0.022273 | +0.000314 | -7 | 7 |
| 24 | Recon-HostDiscovery | 3,482 | 3,477 | 3,477 | 0.998564 | 0.998564 | +0.000000 | 0 | 0 |
| 25 | Recon-OSScan | 2,500 | 2,452 | 2,452 | 0.980800 | 0.980800 | +0.000000 | 0 | 0 |
| 26 | Recon-PingSweep | 45 | 45 | 45 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 27 | Recon-PortScan | 2,083 | 2,068 | 2,068 | 0.992799 | 0.992799 | +0.000000 | 0 | 0 |
| 28 | SqlInjection | 148 | 148 | 148 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 29 | Uploading_Attack | 35 | 35 | 35 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |
| 30 | XSS | 91 | 91 | 91 | 1.000000 | 1.000000 | +0.000000 | 0 | 0 |

Classes with improved acceptance (lower KRR): 6
Classes with worsened acceptance (higher KRR): 5
Classes with unchanged outcomes: 20
Guardrail violations (per-class Delta KRR > 0.05, val n >= 100): 0

## 7. Sample Flip Analysis

Total flips: 20,704
- Known rejected -> accepted: 18,704
- Known accepted -> rejected: 2,000
- Unknown rejected -> accepted: 0
- Unknown accepted -> rejected: 0

Flip details are saved to `sample_flips.csv` in the experiment directory.
This analysis is diagnostic only; no validation-based tuning was performed.

## 8. Prototype Movement Verification

- Total prototypes: 93
- Moved prototypes: 20
- Bitwise-identical prototypes: 73
- Candidate hash unchanged since Task 5L: True
- Encoder bitwise identical: True
- All candidate values finite: True

Movement details per prototype are saved to `prototype_movement_verification.csv`.

## 9. Limitations

- Single frozen validation evaluation; no training, no threshold tuning, no test-set access.
- Results are specific to the frozen epoch-79 encoder and the Task 5L training-only candidate.
- Per-class KRR for small validation classes (n < 100) may be noisy and is not subject to the guardrail.
- Statistical significance was not assessed; no hypothesis tests were performed.
- The candidate was constructed using training-only information; validation labels were used for evaluation only.

## 10. Recommendation for the Next Step

The Task 5L candidate passes all pre-registered acceptance criteria on validation.
- KRR improved from baseline while FAR remained within the frozen bound.
- No per-class guardrail violations were detected.

Pending explicit user approval, the next step would be test-set evaluation
under the same frozen conditions (separate authorization required).

---

*No Task 5B-5L artifact was modified. All outputs are under the new Task 5M experiment directory.*
*STOP: await explicit user approval before any further experiment or test-set evaluation.*
