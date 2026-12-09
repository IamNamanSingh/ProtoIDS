# Task 5H Report — Candidate A: Targeted Class-Aware Prototype Re-initialization

**Task:** 5H — Candidate A (prototype re-initialization, NO training)  
**Status:** COMPLETED — acceptance criteria NOT met; STOP. No test-set evaluation. No further candidates.  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0, CPU)  
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`  
**Experiment directory:** `experiments/reproducibility_2026_12_05/task5h_candidate_a/`  
**Report:** `reports/task5h_candidate_a_report.md` (+ `task5h_summary.json` machine-readable summary in the experiment directory)

---

## Bottom line up front

**Candidate A FAILS its pre-registered acceptance criteria and must not be advanced.**

| Criterion | Baseline | Candidate A | Required | Result |
|---|---|---|---|---|
| val KRR | 0.1000004 (116,792 / 1,167,915) | **0.0971766** (113,494 / 1,167,915) | `< 0.100000` | **PASS** |
| val FAR | 0.0139884 (125 / 8,936) | **0.0943375** (843 / 8,936) | `≤ 0.0139884` | **FAIL** (`×6.74` over budget) |
| Per-class KRR increase ≤ 0.05 (val n ≥ 100) | — | no violations | pass | **PASS** |
| All 93 prototype slots present; all finite | — | yes | pass | **PASS** |

Known-class rejection dropped by **3,298 samples (−0.28 pp)**, but unknown-class false accepts rose **718 samples (125 → 843, +0.0803 FAR)**. The experiment confirms the Task 5G feasibility concern: moving prototypes helps the near-threshold known tail but catastrophically weakens the unknown boundary when the encoder is frozen. **No test-set evaluation was performed; Candidate B/C/D remain unimplemented; the baseline checkpoint is untouched.**

---

## 1. Mandate and scope

This is Task 5H Candidate A only — a controlled prototype re-initialization experiment isolating prototype-placement effects:

- Load epoch-79 checkpoint `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/best_model.pth` **read-only**.
- Encoder frozen (eval mode, BatchNorm running statistics); **no optimizer, no gradients, no training, no resume**.
- Test set **never accessed**.
- Threshold frozen at `t = 0.01360210180282595` (Task 5D.4 p90 of known-validation min distances).
- Architecture, prototype count (93 = 31 classes × 3), embedding dim (32) frozen.
- Only prototype vectors of **training-selected** classes may change; unselected rows preserved bitwise identical.
- Class selection uses **training data only**; validation labels for evaluation only, never for selection or initialization.
- All outputs confined to `task5h_candidate_a/` plus this report; no Task 5B–5G artifact or source file modified.

---

## 2. Class-selection methodology (training-only, replaces Task 5G list)

Task 5G's Candidate A list (`[1, 14, 20, 18, 10, 19, 5, 11, 17]`) was derived from validation outcomes and is therefore unsuitable for selection in Task 5H (validation-selection bias). Rule used instead (pre-registered, training-only):

> Rank all 31 known classes by **median cosine distance of their frozen-encoder training embeddings to the nearest current own-class prototype** (epoch-79 encoder, known-only train memmap, zero unknowns); select the top `M = 8`.

Extraction: full forward pass over all 5,449,718 training samples through the frozen encoder (eval mode), L2-normalized 32-D embeddings, written to `task5h_candidate_a/train_embeddings.dat`. Train split asserted to contain zero class-31 rows.

### 2.1 Top-8 training-selected classes (selected)

| Rank | Class | Name | n_train | Median train dist to nearest prototype |
|---|---:|---|---:|---:|
| 1 | 26 | Recon-PingSweep | 249 | 0.49357 |
| 2 | 29 | Uploading_Attack | 140 | 0.47502 |
| 3 | 0 | Backdoor_Malware | 392 | 0.38387 |
| 4 | 30 | XSS | 414 | 0.36161 |
| 5 | 28 | SqlInjection | 590 | 0.35558 |
| 6 | 2 | BrowserHijacking | 665 | 0.35070 |
| 7 | 3 | CommandInjection | 620 | 0.33884 |
| 8 | 11 | DDoS-SlowLoris | 2,757 | 0.20626 |

All eight are classes with small training populations and large median distance to their current prototypes — the same structural profile as the 100%-rejection minorities in Task 5E, but chosen without looking at validation labels.

### 2.2 Comparison with Task 5G's validation-derived proposal

Task 5G proposed `[1, 14, 20, 18, 10, 19, 5, 11, 17]` (9 classes, e.g. BenignTraffic c1, DDoS-UDP_Flood c14). Training-only selection overlaps it in exactly **one class: c11 DDoS-SlowLoris**. BenignTraffic (c1, n_train = 129,538, median train distance 0.02654, rank 17 of 31) was **not selected** by the training-only rule — deliberately, since its selection in Task 5G was validation-driven (BenignTraffic dominates the unknown false-accept population).

### 2.3 Manifest

Full per-class training metrics (all 31 classes), the selection rule, and the Task 5G proposal cross-reference are saved at `task5h_candidate_a/selected_classes.json`.

---

## 3. Re-initialization: Candidate A procedure

For each selected class, KMeans `k = 3` on that class's frozen-encoder training embeddings:

- `n_init = 25` (baseline procedure used 10), `random_state = 42`, `max_iter = 300`, `tol = 1e-4`, k-means++ init, Lloyd's algorithm (sklearn 1.9.1).
- Embeddings are L2-normalized (matching the encoder's inference path); KMeans minimizes Euclidean distance on normalized vectors — the same documented Euclidean-vs-cosine proxy mismatch as the baseline procedure; centers are row-normalized before storage because `prototype_layer.forward` re-normalizes prototypes at inference.
- Non-finite centers or empty clusters → deterministic fallback (checkpoint vectors retained). **No fallbacks occurred.**
- Unselected classes: exact epoch-79 vectors retained, bitwise identical.
- Unknown class index 31 has no prototype row (unchanged).

### 3.1 Cluster diagnostics

| Class | Name | n_train | Cluster sizes | Inertia | Converged | Fallback |
|---|---|---:|---|---|---|---|
| 26 | Recon-PingSweep | 249 | [52, 100, 97] | 31.6813 | yes | no |
| 29 | Uploading_Attack | 140 | [67, 6, 67] | 6.7351 | yes | no |
| 0 | Backdoor_Malware | 392 | [190, 152, 50] | 39.6827 | yes | no |
| 30 | XSS | 414 | [154, 184, 76] | 32.3559 | yes | no |
| 28 | SqlInjection | 590 | [225, 257, 108] | 68.2639 | yes | no |
| 2 | BrowserHijacking | 665 | [323, 299, 43] | 56.8644 | yes | no |
| 3 | CommandInjection | 620 | [253, 251, 116] | 66.8313 | yes | no |
| 11 | DDoS-SlowLoris | 2,757 | [964, 900, 893] | 388.0373 | yes | no |

Full diagnostics in `task5h_candidate_a/cluster_diagnostics.json`. Candidate artifacts: `candidate_prototypes.npy` (full (93, 32) tensor) and `candidate_checkpoint.pth` (epoch-79 state dict with only the 24 selected prototype rows replaced).

---

## 4. Baseline reproduction (validation, before any interpretation)

The driver first evaluated the **frozen baseline** on the validation set with `t = 0.01360210180282595` (strict rule: accepted iff `min_distance < t`):

| Metric | Baseline | Task 5E Phase 3 reference | Match? |
|---|---|---|---|
| Known rejected | 116,792 / 1,167,915 | 116,792 / 1,167,915 | **exact** |
| Unknown accepted (false accepts) | 125 / 8,936 | 125 / 8,936 | **exact** |
| KRR | 0.1000004281 | 0.1000004 | **exact** |
| FAR | 0.0139883617 | 0.0139884 | **exact** |
| Confusion (TN/FP/FN/TP) | 1,051,123 / 116,792 / 125 / 8,811 | — | — |

**Reproduction OK.** Task 5E baseline values reproduced exactly, so Candidate A can be interpreted against them. (`baseline_validation.json`)

Confusion matrix baseline: TN=1,051,123, FP=116,792, FN=125, TP=8,811.

---

## 5. Candidate A validation results

Candidate ran through the identical distance pass with the modified prototype tensor (frozen threshold, frozen encoder):

| Metric | Baseline | Candidate A | Delta |
|---|---|---|---|
| KRR | 0.1000004281 | **0.0971765925** | −0.0028238 |
| FAR | 0.0139883617 | **0.0943375112** | +0.0803491 |
| Known rejected / known total | 116,792 / 1,167,915 | 113,494 / 1,167,915 | −3,298 |
| Unknown accepted / unknown total | 125 / 8,936 | 843 / 8,936 | +718 |
| Unknown rejected | 8,811 | 8,093 | −718 |
| Confusion (TN/FP/FN/TP) | 1,051,123 / 116,792 / 125 / 8,811 | 1,054,421 / 113,494 / 843 / 8,093 | — |

- Known **newly accepted**: 3,298; known **newly rejected**: 0.
- Unknown **newly accepted**: 718; unknown **newly rejected**: 0.
- Unknown min-distance distribution: median 0.11332 → 0.08558 (shifted toward `t`, but no collapse); max accepted distance 0.0135434 → 0.0135956 (still `< t`).
- Per-class guardrail (any class with val n ≥ 100 gaining > 0.05 KRR): **no violations**; every changed class decreased or stayed flat.

### 5.1 Per-class KRR (validation)

| Class | Name | val n | Baseline KRR | Candidate KRR | Δ KRR |
|---|---|---:|---:|---:|---:|
| 0 | Backdoor_Malware | 93 | 1.0000 | 0.7204 | −0.2796 |
| 1 | BenignTraffic | 27,519 | 0.8134 | 0.7613 | −0.0522 |
| 2 | BrowserHijacking | 158 | 1.0000 | 0.7025 | −0.2975 |
| 3 | CommandInjection | 132 | 1.0000 | 0.6667 | −0.3333 |
| 4 | DDoS-ACK_Fragmentation | 7,194 | 0.1713 | 0.1713 | 0.0000 |
| 5 | DDoS-HTTP_Flood | 706 | 1.0000 | 1.0000 | 0.0000 |
| 6 | DDoS-ICMP_Flood | 182,011 | 0.0029 | 0.0029 | 0.0000 |
| 7 | DDoS-ICMP_Fragmentation | 11,430 | 0.0435 | 0.0435 | 0.0000 |
| 8 | DDoS-PSHACK_Flood | 102,985 | 0.0193 | 0.0193 | 0.0000 |
| 9 | DDoS-RSTFINFlood | 101,563 | 0.0027 | 0.0027 | 0.0000 |
| 10 | DDoS-SYN_Flood | 102,644 | 0.1314 | 0.1314 | 0.0000 |
| 11 | DDoS-SlowLoris | 620 | 1.0000 | 0.9210 | −0.0790 |
| 12 | DDoS-SynonymousIP_Flood | 90,795 | 0.0410 | 0.0410 | 0.0000 |
| 13 | DDoS-TCP_Flood | 113,888 | 0.0239 | 0.0239 | 0.0000 |
| 14 | DDoS-UDP_Flood | 136,466 | 0.1089 | 0.1089 | 0.0000 |
| 15 | DDoS-UDP_Fragmentation | 7,221 | 0.2108 | 0.2108 | 0.0000 |
| 16 | DNS_Spoofing | 4,565 | 0.9888 | 0.8578 | −0.1310 |
| 17 | DoS-HTTP_Flood | 1,833 | 1.0000 | 1.0000 | 0.0000 |
| 18 | DoS-SYN_Flood | 51,115 | 0.2211 | 0.2211 | 0.0000 |
| 19 | DoS-TCP_Flood | 67,056 | 0.0533 | 0.0533 | 0.0000 |
| 20 | DoS-UDP_Flood | 83,446 | 0.1775 | 0.1775 | 0.0000 |
| 21 | Mirai-greeth_flood | 24,910 | 0.1022 | 0.1022 | 0.0000 |
| 22 | Mirai-greip_flood | 18,867 | 0.2372 | 0.2372 | −0.0001 |
| 23 | Mirai-udpplain | 22,314 | 0.0220 | 0.0220 | 0.0000 |
| 24 | Recon-HostDiscovery | 3,482 | 0.9986 | 0.8584 | −0.1401 |
| 25 | Recon-OSScan | 2,500 | 0.9808 | 0.8872 | −0.0936 |
| 26 | Recon-PingSweep | 45 | 1.0000 | 0.8222 | −0.1778 |
| 27 | Recon-PortScan | 2,083 | 0.9928 | 0.8579 | −0.1349 |
| 28 | SqlInjection | 148 | 1.0000 | 0.7770 | −0.2230 |
| 29 | Uploading_Attack | 35 | 1.0000 | 0.5143 | −0.4857 |
| 30 | XSS | 91 | 1.0000 | 0.6044 | −0.3956 |

Notable: all eight selected classes improved sharply (Uploading_Attack 1.000 → 0.514; XSS 1.000 → 0.604), plus knock-on improvements on **unselected** classes via cross-class nearest-prototype shifts (BenignTraffic −0.052, Recon-HostDiscovery −0.140, Recon-OSScan −0.094, DNS_Spoofing −0.131, Recon-PortScan −0.135). Classes with competing-class-margin rejections (margin > 0; e.g. DDoS-HTTP_Flood, DoS-HTTP_Flood at 1.000 both before and after) were unaffected, consistent with the Task 5G feasibility analysis.

---

## 6. Acceptance criteria evaluation

| # | Criterion | Required | Candidate A | Verdict |
|---|---|---|---|---|
| A1 | val KRR < 0.100000 | KRR < 0.100000 | 0.0971765925 | **PASS** |
| A2 | val FAR ≤ frozen baseline | FAR ≤ 0.0139883617 | 0.0943375112 | **FAIL** |
| A3 | val FAR ≤ 0.0139884 | FAR ≤ 0.0139884 | 0.0943375112 | **FAIL** |
| A4 | per-class KRR increase ≤ 0.05 (val n ≥ 100) | no class > +0.05 | none | **PASS** |
| A5 | all prototype values finite | yes | yes | **PASS** |
| A6 | all 93 prototype slots present | yes | yes | **PASS** |
| A7 | class ↔ unknown mapping unchanged | yes | yes | **PASS** |
| A8 | unknown min-distance distribution must not collapse toward t | qualitative | median 0.113→0.086; max accepted still < t | **PASS (qualitative)** |

**Overall: FAIL** — FAR exceeded the frozen baseline by +0.0803 (+0.0662 FAR points above the 0.0139884 bar; 843 unknown false accepts vs 125). Per the pre-registered Task 5G gate ("val FAR > 0.0139884 → stop; no test evaluation"), **no test-set evaluation is performed and the experiment stops here.**

---

## 7. Interpretation

1. **KRR improvement is real but modest.** Selecting the eight classes whose training clouds sit farthest from their prototypes cut known rejection by 3,298 samples (−0.28 pp KRR). The largest gains are exactly the small, 100%-rejection minorities (Uploading_Attack, XSS, SqlInjection, Backdoor_Malware, BrowserHijacking, CommandInjection).
2. **FAR is catastrophically sensitive.** The same prototype moves that pulled accepted known samples under `t` also pulled **718 additional unknown samples** under `t` (125 → 843). This happened even though **BenignTraffic prototypes were not touched** (BenignTraffic was not top-8 under the training-only rule): cross-class nearest-prototype shifts alone destroyed the unknown boundary. This is precisely the FAR risk flagged in Task 5G (§6 / §10) — accepted unknowns sit just under `t` (max accepted 0.0135434), so any systematic distance shift converts them to false accepts.
3. **Training-only vs validation-derived selection diverge.** Overlap between the two class lists is one class (c11). This validates the Task 5H design decision to replace validation-derived criteria with training-only diagnostics: the classes that look worst on validation are not the classes whose training clouds are worst-placed.
4. **Verdict:** with a frozen encoder, targeted prototype re-initialization trades FAR for KRR at an unacceptable rate. Candidate A does not clear the acceptance bar and must not proceed to test-set evaluation or to Candidates B/C/D without a new decision (encoder-side repair, FAR-constrained selection, or substantially smaller prototype perturbations would be new proposals, not part of Candidate A).

---

## 8. Preservation checks (all pass)

| Check | Result |
|---|---|
| Baseline checkpoint SHA-256 unchanged | `29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd` (before = after) |
| Encoder parameters identical to baseline | True |
| Non-prototype state identical | True |
| Unselected prototype rows bitwise identical | True (69 of 93 rows) |
| Selected prototype rows changed | 24 rows (classes 0, 2, 3, 11, 26, 28, 29, 30) |
| All candidate prototype values finite | True |
| Test set accessed | False |
| Gradient training / optimizer updates | None (no optimizer created) |
| Training resumed | False |
| Source files modified | False |
| Task 5B–5G artifacts overwritten | False |
| Outputs confined to task5h dir + this report | True |

(`task5h_candidate_a/preservation_checks.json`)

---

## 9. Artifacts

All under `experiments/reproducibility_2026_12_05/task5h_candidate_a/`:

| Artifact | Role |
|---|---|
| `run_task5h_candidate_a.py` | Driver script (read-only experiment; no training) |
| `experiment_metadata.json` | Run provenance: versions, git, hashes, timing, selected classes |
| `selected_classes.json` | Training-only class-selection manifest (rule, top-8, TG-5G cross-ref, all-31 metrics) |
| `cluster_diagnostics.json` | Per-selected-class KMeans diagnostics (sizes, inertia, convergence, fallbacks) |
| `candidate_prototypes.npy` | Candidate (93, 32) prototype tensor |
| `candidate_checkpoint.pth` | Candidate state dict (only prototype_layer.prototypes differs) |
| `train_embeddings.dat` | Frozen-encoder train embeddings (5,449,718 × 32) — intermediate |
| `baseline_validation.json` | Baseline validation evaluation (reproduced Task 5E exactly) |
| `candidate_validation.json` | Candidate A validation evaluation |
| `validation_comparison.json` | Baseline vs candidate, per-class KRR table, confusion matrices |
| `acceptance_criteria.json` | All acceptance criteria and guardrails with pass/fail |
| `preservation_checks.json` | File- and in-RAM preservation verification |
| `task5h_summary.json` | Machine-readable summary (machine-readable counterpart of this report) |
| `val_global_min_dist_{baseline,candidate}.npy` | Per-sample unknown/known min-distance arrays |
| `val_accepted_{baseline,candidate}.npy` | Per-sample accept/reject flags |

Plus this report: `reports/task5h_candidate_a_report.md`.

No file under `task5d3_*`, `task5e_*`, `task5f_*`, `task5g_*`, `results/`, `src/`, or `tests/` was created or modified.

---

## 10. Conclusion and stopping statement

**Candidate A does not pass.** Val KRR improves (0.1000004 → 0.0971766, meets the `< 0.100000` bar) but val FAR collapses (0.0139884 → 0.0943375, far above the `≤ 0.0139884` ceiling). Per pre-registered gates the experiment stops:

- **No test-set evaluation** (test set remains locked; reference values only: KRR 0.1005027 / FAR 0.0151014).
- **No Candidate C**, **no Candidate B**, **no Candidate D** work under this task.
- **No baseline modification** (checkpoint hash unchanged).
- **No source changes** were needed or made; the driver is a standalone experiment script.

If the project wishes to pursue prototype-placement improvements further, a new decision is required — e.g. a FAR-constrained selection procedure, encoder-side repair (currently blocked as Candidate D), or substantially constrained prototype perturbations — none of which are part of Candidate A.

---
*End of report. Machine-readable summary: `experiments/reproducibility_2026_12_05/task5h_candidate_a/task5h_summary.json`.*
