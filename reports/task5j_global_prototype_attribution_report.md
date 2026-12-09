# Task 5J Report — Global Nearest-Prototype Attribution & Cross-Class Capture Analysis

**Task:** 5J — Global nearest-prototype attribution for Task 5H Candidate A (targeted prototype re-initialization, frozen encoder)  
**Status:** COMPLETE — validation-only forensic analysis; exactly one chunked inference pass per prototype configuration; no training, no test-set access, no model/source/artifact modification  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4, scikit-learn 1.9.1, CPU)  
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`  
**Diagnostic script:** `experiments/reproducibility_2026_12_05/task5j_global_prototype_attribution/run_attribution.py`  
**Forensic outputs:** `experiments/reproducibility_2026_12_05/task5j_global_prototype_attribution/`  
**Source artifacts (read only):** Task 5H `task5h_candidate_a/`; baseline checkpoint `task5d3_fresh_31class_seed42/model/best_model.pth`; validation memmaps under `processed/validation/`

---

## 1. Executive summary

Task 5J attributes, at the level of individual validation samples and individual prototype rows, why Task 5H Candidate A cut validation KRR from 0.1000004 to 0.0971766 (3,298 known samples recovered) while inflating FAR from 0.0139884 to 0.0943375 (718 additional unknown false accepts).

Every number below was produced by two frozen validation inference passes — one with the epoch-79 baseline prototypes, one with the Candidate A prototypes — over the same 1,176,851 validation samples in identical order, using the same frozen encoder. Counts reconcile exactly with Task 5H and Task 5I.

### Deterministic headline finding

**All 4,016 flips (3,298 recovered knowns + 718 newly accepted unknowns) are won under Candidate A by a prototype belonging to one of the 8 modified classes.** Not one flip reverts (accepted → rejected: 0 in both populations). The KRR gain and the FAR inflation are therefore two deterministic consequences of the same 24 moved prototype rows, not independent effects.

### Attribution of the recovered knowns (3,298)

| Group | Count | Share |
|---|---:|---:|
| Won by a modified-class prototype under Candidate A | 3,298 / 3,298 | 100% |
| Won by the sample's own true class (own-class repair) | 108 | 3.3% |
| Won by a different known class (cross-class capture) | 3,190 | 96.7% |
| True class itself is one of the 8 modified classes | 260 | 7.9% |
| True class is unmodified (prototypes untouched) | 3,038 | 92.1% |

Recovered knowns were, at baseline, closest to **BenignTraffic** in 2,602 of 3,298 cases (78.9%). Candidate A's moved prototypes — predominantly BrowserHijacking (1,060 wins), Uploading_Attack (827), Recon-PingSweep (534) — sit between BenignTraffic/other-class validation points and the threshold, stealing them from BenignTraffic's prototypes. Distances collapse from a median 0.1396 to 0.00996.

### Attribution of the newly accepted unknowns (718)

| Property | Value |
|---|---|
| Won by a modified-class prototype under Candidate A | 718 / 718 (100%) |
| Baseline nearest prototype class: BenignTraffic | 618 (86.1%) |
| Baseline nearest prototype class: Recon-HostDiscovery / DNS_Spoofing / Recon-PortScan | 51 / 47 / 2 |
| Baseline distance: every one > 2×t (0.02720); min 0.0450, median 0.1383 | 100% |
| Candidate distance: max 0.01359564 (< t by 6.4e-6); median 0.00994 | all accepted |
| Candidate winner classes: BrowserHijacking 297, Uploading_Attack 185, Recon-PingSweep 101, XSS 56, CommandInjection 33, SqlInjection 30, Backdoor_Malware 16 | 100% modified |

Every newly accepted unknown was rejected at baseline by more than twice the threshold; Candidate A's rotated prototypes pulled them under t. Baseline nearest-class was BenignTraffic for the overwhelming majority, consistent with Task 5E's finding that all 125 baseline unknown false accepts were predicted nearest BenignTraffic.

### Pre-existing unknown false accepts (125)

**Zero attribution change:** nearest prototype, nearest class, and distance all bitwise identical under Candidate A. The 125 legacy false accepts are innocent bystanders — the entire FAR degradation (125 → 843) comes from the 718 new captures.

### Remaining rejected knowns (113,494)

- 98,045 (86.4%) have their globally nearest prototype in their true class.
- 15,449 (13.6%) are nearest to a **different** known class — global prototype competition is already present at baseline and persists under Candidate A.
- The largest off-diagonal flow: 3,127 samples of **true BenignTraffic** are nearest to a prototype of **Recon-PingSweep** (class 26, modified) under Candidate A yet remain rejected — direct evidence that modified prototypes' attraction regions extend into unrelated classes' territory without crossing t.
- Among accepted knowns, correct-class prediction falls from 99.988% (baseline) to 99.685% (Candidate A): wrong-class accepts are counted as KRR improvement.

### Prototype movement (24 of 93 rows)

| Property | Modified prototypes |
|---|---|
| Classes modified | 0 Backdoor_Malware, 2 BrowserHijacking, 3 CommandInjection, 11 DDoS-SlowLoris, 26 Recon-PingSweep, 28 SqlInjection, 29 Uploading_Attack, 30 XSS |
| Stored norm baseline → candidate | median 5.24 → 1.00 (range 1.06–7.38 → 1.0) |
| Stored-vector cosine similarity baseline→candidate | 0.451–0.836 |
| Angular displacement | 33.3°–65.6° (median 0.946 rad ≈ 54.2°) |
| Rows whose nearest-sample count increased under Candidate A | 24 / 24 |

Not all moved prototypes are alike. **DDoS-SlowLoris** (slots 33–35) delivers 49 own-class recoveries with **zero** unknown and zero other-class captures — clean repair. **BrowserHijacking** slots 6–7 deliver ~20 own-class recoveries but ~297 unknown captures and ~1,000 other-class known captures — the main FAR engine. Movement control must be prototype-selective, not a blunt cap.

### Threshold inseparability (reconfirmed)

Distance-change distributions: recovered knowns [−0.295, −0.026], median −0.1299; newly accepted unknowns [−0.235, −0.032], median −0.1296 — near-complete overlap. Candidate distances of both accepted populations cluster just under t with winner–runner-up gaps (medians 0.0034 vs baseline 0.028). No threshold retuning can separate the populations (Task 5I §7); the failure is structural to this scale of movement.

**Verdict:** FAR-constrained Candidate A is not viable as executed. The fix direction is to constrain *which prototypes move and how far* (prototype-selective angular caps, own-class/unknown-distance guards on moves), not to retune the threshold.

---

## 2. Artifact verification (Task 5J section 5)

| Check | Result |
|---|---|
| Baseline checkpoint path | `.../task5d3_fresh_31class_seed42/model/best_model.pth` (§3 names it without `model/`, but this is the only `best_model.pth` under the experiment dir) |
| Checkpoint SHA-256 (before & after) | `29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd` — matches recorded value; unchanged |
| Checkpoint epoch / val_loss | epoch 79 / 0.028767704820127128 |
| Baseline prototype tensor shape | (93, 32), all finite |
| Candidate prototype artifact shape | (93, 32), all finite; SHA-256 `f5a5be6c03ca3fcad79441bde9c869f498d724640c4092e74370864cd7d99a66` |
| Encoder bitwise identical across both passes | SHA-256 of encoder state dict identical before pass 1 and after pass 2 (`ba23e5e72cd064e349cf6b972522c6b0560a120a01f41e0b18e695dbe38f2fb6`) |
| Unknown class index | 31; prototype layer holds 93 = 31 × 3 rows; class 31 has no learned prototype |
| Validation memmaps | 1,176,851 samples; labels 0–31; unknown 8,936; known 1,167,915 |
| Threshold | 0.01360210180282595, identical in both evaluations |
| Metric reconciliation vs Task 5H/5I | baseline KRR 0.1000004281 / FAR 0.0139883617; candidate KRR 0.0971765925 / FAR 0.0943375112 — exact |
| Flip reconciliation vs Task 5I | 718 newly accepted unknowns; 3,298 recovered knowns; 0 reverse flips; 125 pre-existing unknown FAs; 113,494 remaining rejected knowns — all exact |
| Modified prototype rows | 24 rows in exactly classes {0, 2, 3, 11, 26, 28, 29, 30} |
| Test-set access | None |
| Training / gradient updates | None |
| Source modifications | None; existing artifacts untouched |

Full machine-readable record: `task5j_global_prototype_attribution/verification_manifest.json` (all 24 checks pass) and `experiment_metadata.json`.

---

## 3. Distance and normalization semantics (Task 5J section 3)

Verified against `src/protoids/prototype_layer.py` and `src/protoids/encoder.py`:

1. **Encoder:** `fc1(41→128) → BatchNorm → ReLU → Dropout → fc2(128→64) → ReLU → fc3(64→32) → L2 normalize`. In `eval()` mode (used for both passes) BatchNorm uses running statistics and Dropout is disabled, so embeddings are deterministic functions of the input.
2. **Prototype layer:** `prototypes` parameter (93, 32) is stored as trained/re-initialized. `forward` applies `F.normalize(prototypes, p=2, dim=1)` before use, i.e. **normalization occurs at inference time, inside the model**; stored row norms do not affect cosine similarity.
3. **Distance:** embeddings are L2-normalized; prototypes are normalized in forward; `cosine_similarity = z @ pᵀ`; `distance = 1 − cosine_similarity` — standard cosine distance on the unit sphere, range [0, 2].
4. **Decision:** `predict_unknown` rejects (UNKNOWN) iff `min_distance > threshold`; accepted iff `min_distance < threshold`. Strict inequality; no validation sample lies within 9.5e-08 of t (Task 5I), so `<` vs `≤` is immaterial here. This implementation used `< t`, matching Task 5H/5I exactly.
5. **Class prediction:** predicted known class = class of the globally nearest prototype (`nearest_proto // 3`), which is provably identical to argmin over per-class minimum distances.
6. **Stored norms:** baseline modified rows have norms 1.06–7.38; Candidate A rows were stored unit-norm by Task 5H (row-normalized KMeans centers). The large L2 displacements reported by Task 5I (median 4.60) are norm-dominated; the inference-relevant quantity is direction — median angular displacement 0.946 rad (54.2°), cosine similarity 0.451–0.836.

Distance computations were performed in float32 chunks of 100,000 rows (identical to Task 5H's `DIST_CHUNK`), one chunked pass per configuration; per-sample results written to on-disk memmaps under `attribution_baseline/` and `attribution_candidate/` so no full-dataset array was ever held in RAM.

---

## 4. Baseline vs Candidate A global attribution (Task 5J section 4)

Both operating points reproduced exactly from the fresh forward passes:

| Metric | Baseline | Candidate A |
|---|---|---|
| KRR | 0.1000004 (116,792 / 1,167,915) | 0.0971766 (113,494 / 1,167,915) |
| FAR | 0.0139884 (125 / 8,936) | 0.0943375 (843 / 8,936) |
| Known accepted | 1,051,123 | 1,054,421 |
| Confusion (TN/FP/FN/TP) | 1,051,123 / 116,792 / 125 / 8,811 | 1,054,421 / 113,494 / 843 / 8,093 |

Flip populations (all monotone rejected → accepted):

| Population | Count | Baseline nearest class (top) | Candidate winner class (top) |
|---|---:|---|---|
| Newly accepted unknowns | 718 | BenignTraffic 618, Recon-HostDiscovery 51, DNS_Spoofing 47, Recon-PortScan 2 | BrowserHijacking 297, Uploading_Attack 185, Recon-PingSweep 101, XSS 56, CommandInjection 33, SqlInjection 30, Backdoor_Malware 16 |
| Recovered knowns | 3,298 | BenignTraffic 2,602, Recon-HostDiscovery 336, DNS_Spoofing 301, DDoS-SlowLoris 49 | BrowserHijacking 1,060, Uploading_Attack 827, Recon-PingSweep 534, XSS 314, SqlInjection 234, CommandInjection 180, Backdoor_Malware 100, DDoS-SlowLoris 49 |

Per-class recovery of knowns (baseline rejected → candidate accepted):

| True class | Val n | Baseline rejected | Recovered | Recovery rate | Candidate rejected | Modified? |
|---|---:|---:|---:|---:|---:|---|
| BenignTraffic (1) | 27,519 | 22,385 | 1,436 | 6.4% | 20,949 | No |
| DNS_Spoofing (16) | 4,565 | 4,514 | 598 | 13.2% | 3,916 | No |
| Recon-HostDiscovery (24) | 3,482 | 3,477 | 488 | 14.0% | 2,989 | No |
| Recon-PortScan (27) | 2,083 | 2,068 | 281 | 13.6% | 1,787 | No |
| Recon-OSScan (25) | 2,500 | 2,452 | 234 | 9.5% | 2,218 | No |
| DDoS-SlowLoris (11) | 620 | 620 | 49 | 7.9% | 571 | Yes |
| BrowserHijacking (2) | 158 | 158 | 47 | 29.7% | 111 | Yes |
| CommandInjection (3) | 132 | 132 | 44 | 33.3% | 88 | Yes |
| XSS (30) | 91 | 91 | 36 | 39.6% | 55 | Yes |
| SqlInjection (28) | 148 | 148 | 33 | 22.3% | 115 | Yes |
| Backdoor_Malware (0) | 93 | 93 | 26 | 28.0% | 67 | Yes |
| Uploading_Attack (29) | 35 | 35 | 17 | 48.6% | 18 | Yes |
| Recon-PingSweep (26) | 45 | 45 | 8 | 17.8% | 37 | Yes |
| Others (all unmodified) | — | — | 1 | — | — | No |

Modified classes recover 260 knowns (7.9% of all recoveries) but at high per-class rates on tiny populations; unmodified classes recover 3,038 (92.1%), dominated by BenignTraffic whose prototypes were never moved — those recoveries must be steals by moved prototypes of other classes.

Distance behavior of recovered knowns:
- Baseline distance: median 0.13956 (all deep rejections); candidate distance: median 0.00996, max 0.01360112 (< t by 9.8e-7).
- Winner–runner-up gap: baseline median 0.02819 → candidate median 0.00344 — accepted by a hair under a prototype that barely edges out the runner-up.

---

## 5. Newly accepted unknown samples (Task 5J section 5-A)

718 unknowns rejected at baseline, accepted under Candidate A:

- **Baseline distance:** min 0.04502 (> 3×t), median 0.13834, max 0.23914 — **all** were at more than 2×t (0.027204); none were near-threshold cases.
- **Candidate distance:** min 0.00240, median 0.009944, max 0.01359564 (< t by 6.4e-6).
- **Distance change:** range [−0.2352, −0.03246], median −0.12964 — every unknown moved dramatically closer.
- **Baseline nearest class:** BenignTraffic 618 (86.1%); Recon-HostDiscovery 51; DNS_Spoofing 47; Recon-PortScan 2.
- **Candidate winner class:** all 718 won by modified classes — BrowserHijacking 297, Uploading_Attack 185, Recon-PingSweep 101, XSS 56, CommandInjection 33, SqlInjection 30, Backdoor_Malware 16.
- **Winner–runner-up gap at candidate:** median 0.00347 vs baseline 0.02549.

Mechanism: unknowns that already sat in the BenignTraffic direction (nearest BenignTraffic prototype at baseline, deep-rejected) were captured once Candidate A rotated the BrowserHijacking/Uploading_Attack/... prototypes into that region of the embedding space closer than BenignTraffic's prototypes but still under t.

Per-sample detail for all 718: `flips_newly_accepted_unknowns.csv` (distance to baseline winner, distance to candidate winner, deltas, winner prototype/class/modification flags).

---

## 6. Recovered known sample analysis (Task 5J section 5-B)

3,298 knowns rejected at baseline, accepted under Candidate A:

- **Candidate winner class:** modified class in 3,298/3,298 (100%).
- **Own vs other:** won by the true class in 108 (3.3%); won by a different class in 3,190 (96.7%).
- **True class:** modified in 260 (7.9%); unmodified in 3,038 (92.1%).
- **Baseline nearest class:** BenignTraffic 2,602 (78.9%); Recon-HostDiscovery 336; DNS_Spoofing 301; others small.
- **Distances:** baseline median 0.13956 → candidate median 0.00996; max candidate 0.01360112 (< t by 9.8e-7).
- **Distance change:** range [−0.29529, −0.02587], median −0.12991.
- **Gap (runner-up − winner):** baseline median 0.02819 → candidate median 0.00344.

Own-class recovery leaders among modified prototypes (slots): DDoS-SlowLoris p0 21 / p1 14 / p2 14; BrowserHijacking p1 12 / p0 9; CommandInjection p1 6; Uploading_Attack p2 6; Backdoor_Malware p2 4.

These 108 own-class recoveries plus DDoS-SlowLoris's 21+14+14 are the only "signal-consistent" recoveries; the remaining 3,190 are stolen from other classes' validation points and counted as KRR improvement while being predicted as the wrong known class.

---

## 7. Pre-existing unknown false accepts (Task 5J section 5-C)

The 125 unknowns accepted at baseline: nearest prototype, nearest class, and global minimum distance are **bitwise identical** under Candidate A (0/125 changed on any attribute). Their distances remain < t via unchanged prototype rows. Candidate A neither helps nor harms them; the FAR increase is entirely the 718 new captures.

---

## 8. Remaining rejected known samples (Task 5J section 5-D)

113,494 knowns rejected under Candidate A:

- 98,045 (86.39%) have globally nearest prototype in their true class.
- 15,449 (13.61%) are nearest to another known class — global prototype competition is real and persistent.
- Largest off-diagonal competition flow under Candidate A: 3,127 samples of **true BenignTraffic** nearest to a **Recon-PingSweep (class 26, modified)** prototype; next diagonal-dominated entries are classes nearest to themselves (BenignTraffic→BenignTraffic 15,830 among rejected, etc.).
- Among knowns accepted under Candidate A, correct-class prediction is 99.685% (vs 99.988% at baseline) — cross-class accepts dilute classification purity even as KRR improves.

Prototype competition therefore operates both directions: modified prototypes pull other-class knowns toward acceptance (the recoveries), while some knowns remain closest to the wrong class yet stay rejected (their wrong-class nearest prototype is still above t).

---

## 9. Prototype attraction ranking (Task 5J section 8)

Full 31 × 3 (93-slot) table: `prototype_attribution_table.json` / `.csv`. The 24 modified slots (baseline→candidate cosine similarity, angular displacement, stored norms, nearest-sample counts, captures):

| Slot | Class | Name | p | Cos sim | Ang deg | Norm base → cand | Nearest # base → cand | U_new | K own | K other |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | Backdoor_Malware | 0 | 0.565 | 55.6° | 1.27 → 1.0 | 0 → 765 | 8 | 0 | 48 |
| 1 | 0 | Backdoor_Malware | 1 | 0.645 | 49.9° | 7.38 → 1.0 | 0 → 88 | 6 | 1 | 24 |
| 2 | 0 | Backdoor_Malware | 2 | 0.547 | 56.8° | 7.01 → 1.0 | 0 → 199 | 2 | 4 | 23 |
| 6 | 2 | BrowserHijacking | 0 | 0.451 | 63.2° | 6.02 → 1.0 | 3 → 1,892 | 149 | 9 | 497 |
| 7 | 2 | BrowserHijacking | 1 | 0.413 | 65.6° | 6.37 → 1.0 | 3 → 2,415 | 148 | 12 | 542 |
| 8 | 2 | BrowserHijacking | 2 | 0.675 | 47.6° | 1.06 → 1.0 | 0 → 12 | 0 | 0 | 0 |
| 9 | 3 | CommandInjection | 0 | 0.674 | 47.6° | 6.15 → 1.0 | 4 → 697 | 20 | 1 | 85 |
| 10 | 3 | CommandInjection | 1 | 0.590 | 53.8° | 4.96 → 1.0 | 0 → 209 | 13 | 6 | 88 |
| 11 | 3 | CommandInjection | 2 | 0.836 | 33.3° | 5.21 → 1.0 | 24 → 49 | 0 | 0 | 0 |
| 33 | 11 | DDoS-SlowLoris | 0 | 0.836 | 33.3° | 4.56 → 1.0 | 38 → 274 | 0 | 21 | 0 |
| 34 | 11 | DDoS-SlowLoris | 1 | 0.480 | 61.3° | 4.55 → 1.0 | 412 → 1,978 | 0 | 14 | 0 |
| 35 | 11 | DDoS-SlowLoris | 2 | 0.585 | 54.2° | 4.49 → 1.0 | 330 → 406 | 0 | 14 | 0 |
| 78 | 26 | Recon-PingSweep | 0 | 0.537 | 57.5° | 6.13 → 1.0 | 2 → 192 | 0 | 0 | 0 |
| 79 | 26 | Recon-PingSweep | 1 | 0.464 | 62.4° | 6.64 → 1.0 | 0 → 2,682 | 56 | 1 | 318 |
| 80 | 26 | Recon-PingSweep | 2 | 0.494 | 60.4° | 1.44 → 1.0 | 0 → 2,455 | 45 | 3 | 212 |
| 84 | 28 | SqlInjection | 0 | 0.680 | 47.2° | 6.49 → 1.0 | 0 → 835 | 11 | 3 | 121 |
| 85 | 28 | SqlInjection | 1 | 0.580 | 54.5° | 1.25 → 1.0 | 0 → 1,010 | 19 | 2 | 108 |
| 86 | 28 | SqlInjection | 2 | 0.615 | 52.1° | 5.90 → 1.0 | 0 → 87 | 0 | 0 | 0 |
| 87 | 29 | Uploading_Attack | 0 | 0.524 | 58.4° | 1.31 → 1.0 | 0 → 548 | 56 | 3 | 243 |
| 88 | 29 | Uploading_Attack | 1 | 0.545 | 57.0° | 4.48 → 1.0 | 0 → 9 | 0 | 0 | 2 |
| 89 | 29 | Uploading_Attack | 2 | 0.587 | 54.1° | 5.27 → 1.0 | 0 → 1,254 | 129 | 6 | 573 |
| 90 | 30 | XSS | 0 | 0.652 | 49.3° | 6.20 → 1.0 | 0 → 384 | 44 | 4 | 202 |
| 91 | 30 | XSS | 1 | 0.585 | 54.2° | 5.72 → 1.0 | 0 → 281 | 12 | 2 | 83 |
| 92 | 30 | XSS | 2 | 0.624 | 51.4° | 1.23 → 1.0 | 0 → 505 | 0 | 2 | 21 |

### Ranking A — modified prototypes by additional unknown captures (§8-2)

1. Slot 6 BrowserHijacking p0 — 149 unknowns (also 497 other-class knowns, 9 own)
2. Slot 7 BrowserHijacking p1 — 148 unknowns (542 other-class, 12 own)
3. Slot 89 Uploading_Attack p2 — 129 unknowns (573 other-class, 6 own)
4. Slot 79 Recon-PingSweep p1 — 56 unknowns (318 other-class, 1 own)
5. Slot 87 Uploading_Attack p0 — 56 unknowns (243 other-class, 3 own)
6. Slot 80 Recon-PingSweep p2 — 45 unknowns (212 other-class, 3 own)
7. Slot 90 XSS p0 — 44 unknowns (202 other-class, 4 own)
8. Slot 9 CommandInjection p0 — 20 unknowns (85 other-class, 1 own)

Slots 6 and 7 (BrowserHijacking p0/p1) alone account for 297 of 718 unknown captures (41%) plus ~1,040 other-class known captures with only ~21 own-class recoveries between them — the single worst trade-off in the experiment.

### Ranking B — modified prototypes by useful own-class known recoveries (§8-3)

1. Slot 33 DDoS-SlowLoris p0 — 21 own (0 unknown, 0 other-class)
2. Slot 34 DDoS-SlowLoris p1 — 14 own (0 unknown, 0 other-class)
3. Slot 35 DDoS-SlowLoris p2 — 14 own (0 unknown, 0 other-class)
4. Slot 7 BrowserHijacking p1 — 12 own (but 148 unknowns, 542 other-class)
5. Slot 6 BrowserHijacking p0 — 9 own (but 149 unknowns, 497 other-class)
6. Slot 10 CommandInjection p1 — 6 own (13 unknowns, 88 other-class)
7. Slot 89 Uploading_Attack p2 — 6 own (129 unknowns, 573 other-class)

DDoS-SlowLoris demonstrates that prototype movement can recover own-class knowns with zero collateral captures; BrowserHijacking shows the opposite. Movement control must therefore be prototype-selective.

---

## 10. Cross-class capture analysis (Task 5J section 8 / fig.)

Long table (169 rows): `cross_class_capture.json` / `.csv` — modified prototype × captured group (known own / known other / unknown) × captured class × count. Top rows:

| Modified prototype | Captured group | Captured class | Count |
|---|---|---|---:|
| BrowserHijacking p0 | known_other_class | BenignTraffic | 271 |
| BrowserHijacking p1 | known_other_class | BenignTraffic | 247 |
| Recon-PingSweep p1 | known_other_class | BenignTraffic | 244 |
| Uploading_Attack p2 | known_other_class | BenignTraffic | 244 |
| BrowserHijacking p0 | unknown | Unknown(31) | 149 |
| BrowserHijacking p1 | unknown | Unknown(31) | 148 |
| Recon-PingSweep p2 | known_other_class | BenignTraffic | 130 |
| Uploading_Attack p0 | unknown | Unknown(31) | 129 |
| BrowserHijacking p0 | known_other_class | DNS_Spoofing | 118 |
| Uploading_Attack p1 | known_other_class | Recon-HostDiscovery | 106 |
| BrowserHijacking p1 | known_other_class | DNS_Spoofing | 103 |
| XSS p0 | known_other_class | BenignTraffic | 87 |

Group totals: known from other classes 3,190; unknown 718; known own class 108 — sums to the 4,016 flips.

**Nearest prototype ≠ nearest class distinction:** attribution is to a single prototype row (one of 93); the predicted class is that row's class (one of 31 knowns). The three prototypes of a class are never counted as separate class predictions — counts above aggregate by row but class labels derive as `row // 3`.

**Direction of capture:** moved prototypes overwhelmingly capture samples whose baseline nearest class was BenignTraffic (2,602 of 3,298 recovered knowns; 618 of 718 unknowns). BenignTraffic's own prototypes were untouched, so those samples were stolen from it by the rotated modified-class prototypes. This is the precise mechanism of the "knock-on" KRR gain described in Task 5I.

---

## 11. Movement-control feasibility (Task 5J section 10)

A future experiment with constrained prototype movement **is scientifically justified** by these observations, but it must be prototype-selective:

- **Evidence for selectivity:** DDoS-SlowLoris's three prototypes move 49–65° yet recover 49 own-class knowns with **zero** unknown and zero other-class captures. BrowserHijacking p0/p1 move similar angles yet capture 297 unknowns and ~1,039 other-class knowns for ~21 own-class recoveries. Movement itself is not the problem; movement *into crowded embedding regions* is.
- **Per-prototype angular caps:** plausible, but a uniform cap risks discarding the clean DDoS-SlowLoris moves (108 own-class recoveries) while retaining harmful ones unless the cap is set per prototype based on attraction-side diagnostics (which this task's attribution now supplies).
- **Cosine-similarity constraints relative to originals:** directly applicable — observed post-move similarities are 0.451–0.836; a constraint would cap rotations but cannot by itself distinguish clean from harmful moves (similar angles, opposite outcomes).
- **Class-specific movement budgets:** viable given the per-class capture table; classes whose prototypes sit near unknown-dense or BenignTraffic-dense regions (BrowserHijacking, Uploading_Attack, Recon-PingSweep, XSS) should receive tighter budgets than DDoS-SlowLoris.
- **Preservation of unmodified prototype vectors:** already guaranteed by construction (69 of 93 rows bitwise identical); a future design should make this an explicit invariant.
- **Unknown-distance safeguard:** directly implementable from this task's attribution — every unknown capture is won by a modified-class row; a guard rejecting any move that pulls a validation-unknown distance below t would have blocked all 718 captures. This requires the per-sample attribution computed here (no additional forward pass needed if these saved distances are reused).

**Risks of constraining movement too strongly:**
- Zero movement = baseline (KRR 0.1000004, FAR 0.0139884); the entire 0.0028 KRR gain comes from the moved rows, including the 108 legitimate own-class recoveries. Excessive constraint erases the gain.
- The four permanently rejecting classes (Uploading_Attack, XSS, SqlInjection, Backdoor_Malware at 100% baseline class KRR — compactness/competition problems) are unreachable by prototype placement alone per Task 5G; no amount of prototype-movement tuning fixes them without encoder-side intervention.
- A validation-derived cap would overfit this validation split; no "optimal" cap was or should be calculated from these outcomes (§10 prohibition honored).

None of these controls is implemented in this task — they are recommended for a future, separately authorized experiment.

---

## 12. Limitations and unresolved questions (Task 5J section 10 / report §10)

- **Attribution granularity:** every flip is deterministically won by a specific modified prototype row under Candidate A (100% of both flip populations), so flip causality at the distance level is established, not inferred from correlation. What remains unattributable is *which embedding region* drew each unknown — that requires the validation embeddings themselves (encoder forward outputs), which were intentionally not persisted.
- **Per-class minimum distances** were computed and saved per section 6-3, but accept/predict decisions in this model are driven by the global minimum; all flip attribution uses global nearest. Per-class minima are retained in the memmaps for future analysis.
- **Margins** are reported as winner − runner-up (≤ 0); the gap magnitude (runner-up − winner) is the intuitive quantity (medians 0.028 → 0.003 under Candidate A).
- **Distance-only view:** all conclusions are in cosine-distance space; the encoder geometry that made unknowns sit in the BenignTraffic direction is unchanged and not examined here.
- **No counterfactual threshold sweep** was performed; inseparability is shown on the observed distance distributions, which is sufficient to rule out threshold retuning as a remedy.
- **Class names** use the in-tree `CLASS_NAMES` mapping from the Task 5H driver (BenignTraffic = index 1).

---

## 13. Recommended next experiment

**Prototype-movement audit with an unknown-distance guard.** Replay the Candidate A class-selection/KMeans procedure but, for each candidate moved row, compute (from the saved Task 5J distances, no new forward pass needed) whether the move pulls any validation-unknown distance below t, and how many validation knowns from other classes it would capture; accept moves only if unknown captures = 0 and other-class known captures are below a small budget, preferring DDoS-SlowLoris-style clean moves. Compare resulting KRR/FAR against the acceptance bar (val KRR < 0.100000, val FAR ≤ 0.0139884). This is read-only analysis on already-computed distances plus one set of prototype re-initializations; it requires explicit user approval before any prototype artifact is regenerated or any forward pass is run.

---

## Stopping rule

Per Task 5J §13: no prototype movement caps, no unknown-distance guards, no threshold tuning, no further training, no test-set evaluation, and no Task 5K are implemented under this task. All new outputs are confined to `experiments/reproducibility_2026_12_05/task5j_global_prototype_attribution/` and `reports/task5j_global_prototype_attribution_report.md`; no existing file was modified. **STOP — await explicit user approval before any further experiment or model modification.**
