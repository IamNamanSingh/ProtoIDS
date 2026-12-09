# ProtoIDS - Executive Summary (Task 5O consolidated verdict)

ProtoIDS prototypal open-set IoT intrusion detection - Tasks 5B-5N consolidated.

## Bottom line

The Task 5L training-only prototype-selective movement controls reduce the known-rejection rate on the held-out test set from 0.1005027492 (baseline, epoch 79) to 0.0861430116, a reduction of 0.0143597376 (-14.29% relative, +16,769 additional known samples accepted), while the unknown false-accept rate stays exactly at 0.0151014109 (137 unknown false accepts on both passes; zero newly accepted unknowns). The pre-registered validation acceptance gate PASSED: val KRR 0.0856980174 < 0.100000 and val FAR 0.0139883617 <= 0.0139884, with 0 per-class guardrail violations. Test results reproduce the validation direction and magnitude without any retuning.

## Key figures

| measure | baseline | Task 5L candidate | change |
|---|---|---|---|
| threshold (frozen) | 0.01360210180282595 | 0.01360210180282595 | unchanged |
| val KRR | 0.1000004281 | 0.0856980174 | -0.0143024107 (-14.30%) |
| val FAR | 0.0139883617 | 0.0139883617 | +0.0000000000 (bit-for-bit) |
| test KRR | 0.1005027492 | 0.0861430116 | -0.0143597376 (-14.29%) |
| test FAR | 0.0151014109 | 0.0151014109 | +0.0000000000 (bit-for-bit) |
| test known accepted (TN) | 1,050,414 | 1,067,183 | +16,769 |
| test known rejected (FP) | 117,365 | 100,596 | -16,769 |
| test unknown accepted (FN) | 137 | 137 | +0 |
| test unknown rejected (TP) | 8,935 | 8,935 | +0 |
| test overall accuracy | 0.900043421 | 0.9142933133 | +0.014250 |
| test known macro F1 | 0.4983861855 | 0.5021733348 | +0.003787 |

## Class-level effect (test set)

Improved (lower KRR): DoS-SYN_Flood (-0.07632, +3,901 accepted), DDoS-SYN_Flood (-0.05429, +5,549), DoS-UDP_Flood (-0.06118, +5,116), DDoS-SynonymousIP_Flood (-0.03243, +2,934), DoS-TCP_Flood (-0.00121, +82).
Worsened (higher KRR): Mirai-greeth_flood (+0.01841, -459), DDoS-TCP_Flood (+0.00307, -349), Mirai-udpplain (+0.00013, -3), Mirai-greip_flood (+0.00005, -1), DDoS-PSHACK_Flood (+0.00001, -1).
Unchanged: 21 of 31 known classes (delta KRR = 0).

All adverse moves are small; the largest is +0.01841 on Mirai-greeth_flood. BenignTraffic outcomes are identical (KRR 0.8184344437 both passes), so the large absolute BenignTraffic rejection population noted in Task 5E is untouched.

## Integrity

- Candidate built with training-only data; no validation/test labels or inference used in construction.
- 20 of 93 prototype rows moved within angular caps and per-class budgets; 33 frozen; 22 proposed moves rejected; candidate hash verified unchanged (6b8aa811...9020b).
- Encoder bitwise identical; baseline checkpoint SHA-256 identical before and after all evaluations (29d19bed...4325bd).
- No source files modified; no historical artifacts overwritten; all outputs under new Task 5M/Task 5N experiment directories plus this consolidation's deliverables.
- Test set opened exactly once (Task 5N single frozen pass) and is now closed.

## Stopping rule

Task 5N ended with STOP: no retraining, fine-tuning, prototype changes, threshold tuning, or test re-inference. Task 5O is the terminal documentation step only (consolidated report, ledger, provenance manifest, figures, this summary). No further research activity is authorized without explicit user instruction.

## Deliverables

- reports/ProtoIDS_Final_Experimental_Consolidation.md - full consolidated report
- reports/ProtoIDS_Final_Experimental_Ledger.csv - machine-readable val/test ledger
- reports/ProtoIDS_Final_Artifact_Provenance.json - artifact inventory, sources, hashes
- reports/figures/final_experimental_consolidation/fig{1,2,3}.svg - KRR, FAR, confusion figures
- this file - executive summary

All values reproduced from existing aggregate artifacts; no new experiments, no training, no test-set access in this step.

---
End of executive summary.