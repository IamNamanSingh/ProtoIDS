# Task 5I Report — FAR-Constrained Candidate A Forensic Investigation

**Task:** 5I — FAR-constrained forensic investigation of ProtoIDS Task 5H Candidate A failure  
**Status:** COMPLETE — read-only forensic analysis; no model changes, no forward pass, no test-set access  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4, scikit-learn 1.9.1, CPU)  
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`  
**Forensic outputs:** `experiments/reproducibility_2026_12_05/task5i_far_forensics/`  
**Source artifacts (read only):** Task 5H `experiments/reproducibility_2026_12_05/task5h_candidate_a/`; Task 5D.3 checkpoint `task5d3_fresh_31class_seed42/model/best_model.pth`; validation memmaps under `experiments/reproducibility_2026_12_05/processed/validation/`

---

## 1. Executive summary

Task 5H Candidate A (targeted prototype re-initialization, frozen encoder) cut validation KRR from 0.1000004 to 0.0971766 (−0.0028, 3,298 known samples recovered from rejection) but inflated FAR from 0.0139884 to 0.0943375 (+0.0803, 718 additional unknown false accepts — 6.7× over the frozen FAR budget of 0.0139884). Candidate A therefore FAILS its pre-registered acceptance criteria.

This investigation explains the mechanism using only saved Task 5H per-sample artifacts and the validation labels — **no new model forward pass was performed**.

### Causal mechanism (summary)

The acceptance flips are strictly **monotone**: every sample that changed state moved **rejected → accepted** (3,298 known recovered, 718 unknowns newly accepted); **no sample moved accepted → rejected** in either population. The 125 baseline unknown false accepts are **untouched** by Candidate A (their distances are identical under both operating points); **all 718 new unknown false accepts are genuinely new captures.** Mechanistically:

1. **Moved prototypes recruit validation points.** Candidate A replaced exactly 24 prototype rows (8 classes × 3): Backdoor_Malware(0), BrowserHijacking(2), CommandInjection(3), DDoS-SlowLoris(11), Recon-PingSweep(26), SqlInjection(28), Uploading_Attack(29), XSS(30). Every flipped sample's post-candidate nearest prototype is one of these changed rows (deduced: unchanged rows produce identical distances under both operating points, so any distance change implies a changed nearest row).
2. **Recoveries are cross-class captures, mostly not own-class repair.** Recovered knowns concentrate in **unmodified** classes: 3,038 of 3,298 (92.1%), led by BenignTraffic (1,436, 43.5% of all recoveries) whose prototypes were never touched. The 8 modified classes account for only 260 recoveries (7.9%) despite high per-class recovery *rates* on their tiny populations (e.g. Uploading_Attack 17/35 = 48.6%, XSS 36/91 = 39.6%). A moved modified-class prototype can simultaneously be nearest to validation samples of other classes — those samples flip accepted, predicted as the modified class (wrong-class accept), counted as "recovered knowns."
3. **The same moved prototypes capture unknowns.** The 718 newly accepted unknowns were rejected at baseline with median distance 0.138 (min 0.045 — every one was at **> 2×t** at baseline, i.e. in the band Task 5G flagged as unreachable by threshold retuning); under Candidate A their distances collapse to a median 0.00994 (max 0.0135956, just under t).
4. **Inseparable trade-off.** Recovered-known distance changes (median −0.1299, range [−0.295, −0.026]) and newly-accepted-unknown distance changes (median −0.1296, range [−0.235, −0.032]) overlap almost completely, and both populations' candidate distances cluster in ≈[0.002, 0.0136]. No threshold within this range excludes the unknowns without excluding comparable knowns — the FAR growth is intrinsic to the movement mechanism at this scale, not a threshold artifact.

**Verdict:** FAR-constrained Candidate A is not viable as executed; the KRR improvement and FAR inflation share one mechanism (moved modified-class prototypes recruiting points from other classes and unknowns). Future work should constrain per-class prototype movement (trust-region around trained prototypes, own-class neighborhood guards, unknown-distance constraints) and obtain per-sample nearest-prototype attribution via a frozen-encoder validation forward pass (requires separate authorization — not performed here).

---

## 2. Artifact and array semantics audit

Before any numbers, the artifacts and their exact semantics were inspected:

### 2.1 Sources used (all read-only)

| Artifact | Role |
|---|---|
| `task5d3_fresh_31class_seed42/model/best_model.pth` | Epoch-79 baseline checkpoint; source of baseline `prototype_layer.prototypes` (93, 32) |
| `task5h_candidate_a/candidate_prototypes.npy` | Candidate (93, 32) prototype tensor |
| `task5h_candidate_a/val_global_min_dist_baseline.npy` | Per-sample global min cosine distance, baseline (1,176,851, float32) |
| `task5h_candidate_a/val_global_min_dist_candidate.npy` | Per-sample global min cosine distance, candidate |
| `task5h_candidate_a/val_accepted_baseline.npy` | Per-sample accept flag, baseline (= dist < t) |
| `task5h_candidate_a/val_accepted_candidate.npy` | Per-sample accept flag, candidate |
| `processed/validation/labels.dat` | Validation labels (1,176,851 int64); class 31 = unknown |
| `task5h_candidate_a/{baseline,candidate}_validation.json` | Aggregate confusion matrices and per-class KRR |
| `task5h_candidate_a/cluster_diagnostics.json` | KMeans cluster sizes and inertia per modified class |

### 2.2 Semantics verified

- **Label order alignment:** validation memmaps are read sequentially (shuffle=False, batch-ordered); the distance arrays and labels share the same row order. Verified implicitly by exact metric reproduction (§3).
- **Accept rule:** accepted iff `global_min_distance < t` (strict), t = 0.01360210180282595 (frozen, Task 5D.4 p90). Saved accept flags match recomputation `dist < t` exactly for both operating points.
- **Unknown class:** index 31 has **no prototype row**; distances are to the 93 known-class rows only, so unknowns can never be "predicted known" through an unknown-class prototype.
- **Prototype layout:** class c owns rows `[3c, 3c+3)`, 31 classes × 3 = 93 rows. Baseline checkpoint stores rows with non-unit norms (1.06–7.38); `prototype_layer.forward` re-normalizes (`F.normalize`), so direction—not stored norm—is inference-relevant. Candidate rows were stored unit-norm (row-normalized KMeans centers).
- **Threshold:** exactly `0.01360210180282595` in both operating points; no sample sits exactly on t (min |dist − t| = 9.5e-08).

### 2.3 What the artifacts do NOT contain (documented gaps)

- Per-sample **nearest-prototype identity** (which of the 93 rows, or which class, each validation sample is closest to). This would require validation embeddings — a frozen-encoder forward pass — which is outside this task's restrictions and was not performed. Attribution to individual modified classes is therefore **not claimed**; only statement-level deductions are made (§3, §6, §9).
- Per-sample **predicted known class** for false accepts — same gap.
- Task 5H did not save validation embeddings or per-sample assignment arrays (only per-class accepted-counts aggregates).

---

## 3. Baseline / Candidate A metric reproduction

Both operating points reproduced **exactly** from the saved per-sample arrays (no inference re-run):

| Metric | Baseline | Task 5E reference | Match | Candidate A | Task 5H reference | Match |
|---|---|---|---|---|---|---|
| KRR | 0.1000004281 | 0.1000004 | exact | 0.0971765925 | 0.0971766 | exact |
| FAR | 0.0139883617 | 0.0139884 | exact | 0.0943375112 | 0.0943375 | exact |
| Known rejected | 116,792 / 1,167,915 | — | — | 113,494 / 1,167,915 | — | — |
| Unknown accepted | 125 / 8,936 | 125 / 8,936 | exact | 843 / 8,936 | — | — |
| Confusion TN/FP/FN/TP | 1,051,123 / 116,792 / 125 / 8,811 | — | — | 1,054,421 / 113,494 / 843 / 8,093 | — | — |

ΔKRR = −0.002824 (passes `< 0.100000`); ΔFAR = +0.080349 (fails `≤ 0.0139884` by 6.7×).

---

## 4. Unknown false-accept attribution (section per Task 5I)

### 4.1 The three unknown populations

| Population | Count | Baseline distance | Candidate distance | Status under baseline → candidate |
|---|---|---|---|---|
| Legacy false accepts (accepted at baseline) | 125 | median 0.01028; max 0.01354 < t | **identical** (delta = 0 for all 125) | unchanged — not made worse, not helped |
| Newly accepted unknowns (rejected → accepted) | 718 | median 0.1383; range [0.045, 0.239]; **all > 2t** | median 0.00994; max 0.0135956 < t (by 6.4e-6) | new captures — drive the entire FAR increase (125 → 843) |
| Correctly rejected unknowns | 8,093 | — | 40.1% got closer but stayed > t; median delta 0 | unaffected majority |

**FAR growth is 100% new captures:** candidate FAR (843) = baseline FAs (125, unchanged) + 718 newly accepted unknowns.

### 4.2 Distance position relative to threshold

- At baseline, every one of the 718 new unknown false accepts sat at distance ≥ 0.045 (> 2 × t = 0.0272; median ≈ 10 × t). They were deep-rejected, not near-threshold cases.
- Under Candidate A, every one falls under t, with the maximum accepted distance (0.0135956) lying just 6.4e-6 below t — accepted by the skin of the threshold.
- Multiplicative distance collapse: median distance shrinks 0.1383 → 0.00994 (≈14× closer); delta median −0.1296.

### 4.3 Attribution to classes (what can and cannot be claimed)

**Claimed (deduced, no embeddings needed):**
- All 718 newly accepted unknowns have a **changed prototype row as their nearest prototype under Candidate A**. Reasoning: distances to unchanged rows are bitwise identical between operating points; any sample whose distance changed must have changed nearest row; all 24 changed rows belong to the 8 modified classes.
- Therefore the new unknown false accepts are attributable, collectively, to prototype movement in the 8 modified classes.

**Not claimed (gap):** assignment of each false accept to a specific modified class requires per-sample nearest-prototype identity, which needs validation embeddings (one frozen-encoder forward pass — outside this task's restrictions; authorization would be needed). The report deliberately does not fabricate per-class breakdowns of the 718.

---

## 5. Known-sample recovery analysis

### 5.1 Flip populations (all monotone rejected → accepted)

| Population | Count | Baseline rejected → candidate accepted | Reverse flips |
|---|---|---|---|
| Recovered knowns | 3,298 | yes | 0 (no known was accepted at baseline but rejected by candidate) |
| Newly accepted unknowns | 718 | yes | 0 (no unknown accepted at baseline was rejected by candidate) |

Candidate A **strictly expands the accepted set** for both populations: nothing that was accepted is lost. The KRR improvement and FAR inflation are two sides of the same expansion.

### 5.2 Who are the 3,298 recovered knowns?

Recoveries by true class (top 12; full table in `forensics_summary.json`):

| True class | Modified? | Recovered | Baseline class KRR | Recovered / class rejected | Median baseline dist | Median candidate dist | Median improvement |
|---|---|---:|---:|---:|---:|---:|---:|
| BenignTraffic (1) | No | 1,436 | 0.8134 | 6.4% | 0.1306 | 0.00999 | +0.1225 |
| DNS_Spoofing (16) | No | 598 | 0.9888 | — | 0.1459 | 0.00993 | +0.1359 |
| Recon-HostDiscovery (24) | No | 488 | 0.9986 | — | 0.1500 | 0.00953 | +0.1399 |
| Recon-PortScan (27) | No | 281 | 0.9928 | — | 0.1433 | 0.01035 | +0.1327 |
| Recon-OSScan (25) | No | 234 | 0.9808 | — | 0.1311 | 0.01026 | +0.1221 |
| DDoS-SlowLoris (11) | **Yes** | 49 | 1.0000 | 7.9% | 0.1493 | 0.01095 | +0.1394 |
| BrowserHijacking (2) | **Yes** | 47 | 1.0000 | 29.7% | 0.1445 | 0.00945 | +0.1322 |
| CommandInjection (3) | **Yes** | 44 | 1.0000 | 33.3% | 0.1506 | 0.00916 | +0.1432 |
| XSS (30) | **Yes** | 36 | 1.0000 | 39.6% | 0.1521 | 0.01068 | +0.1420 |
| SqlInjection (28) | **Yes** | 33 | 1.0000 | 22.3% | 0.1518 | 0.00963 | +0.1435 |
| Backdoor_Malware (0) | **Yes** | 26 | 1.0000 | 28.0% | 0.1585 | 0.00951 | +0.1483 |
| Uploading_Attack (29) | **Yes** | 17 | 1.0000 | 48.6% | 0.1509 | 0.01094 | +0.1399 |
| Recon-PingSweep (26) | **Yes** | 8 | 1.0000 | 17.8% | — | — | — |

Key aggregates:
- **Modified classes recover only 260 / 3,298 (7.9%)** of recovered knowns.
- **Unmodified classes recover 3,038 / 3,298 (92.1%)** — BenignTraffic alone (unmodified, prototypes untouched) supplies 43.5% of all recoveries.
- Modified classes do recover their *own* rejected points at high *rates* (their baseline class KRR is 1.000 for 7 of 8), but their populations are tiny (35–620 rejected validation samples each), so absolute counts are small.

### 5.3 Interpretation: cross-class capture, not own-class repair

A recovered known whose true class is unmodified (e.g. BenignTraffic) cannot have been rescued by its own class's prototypes — those rows are bitwise identical. Since its candidate distance (≈0.01) differs from its baseline distance (≈0.13–0.16), its nearest prototype under Candidate A **must** be one of the 24 changed rows. So recovered knowns are, for the most part, **samples of other classes captured by moved modified-class prototypes** — accepted, but predicted as the wrong (modified) class. They are accepted-known errors counted as KRR improvement.

The remaining rejected knowns confirm targeting: of 113,494 still-rejected knowns, median delta = 0 and only 10.5% moved closer at all — 89.5% are completely unaffected. The improvement is surgical for the points whose nearest prototype moved, not a broad pull of the rejected tail toward t.

### 5.4 Distance change for recovered knowns

- Baseline distance: median 0.13–0.16 per class (all ≫ t; deep rejections).
- Candidate distance: median ≈0.009–0.011 per class (all < t).
- Median improvement: +0.122 to +0.148 per class — not a nudge; the moved prototypes land almost on top of these validation points.

---

## 6. Prototype-level displacement analysis

Exactly **24 of 93 rows changed**; all others bitwise identical. All 24 changed rows lie within the 8 modified classes (verified bitwise: changed classes == {0, 2, 3, 11, 26, 28, 29, 30}).

Per modified class (stored-vector comparison; forward normalizes, so **direction**, not norm, is inference-relevant — the large L2 displacements below are dominated by norm collapse 1.06–7.38 → 1.00):

| Class | Name | Train n | Cluster sizes | Direction displacement (1 − cos) per prototype p0/p1/p2 | L2 displacement (norm-dominated) |
|---|---|---:|---|---:|---:|
| 0 | Backdoor_Malware | 392 | [190, 152, 50] | 0.435 / 0.355 / 0.453 | 1.08 / 6.77 / 6.52 |
| 2 | BrowserHijacking | 665 | [323, 299, 43] | 0.549 / 0.587 / 0.325 | 5.64 / 6.02 / 0.83 |
| 3 | CommandInjection | 620 | [253, 251, 116] | 0.326 / 0.410 / 0.164 | 5.53 / 4.45 / 4.41 |
| 11 | DDoS-SlowLoris | 2,757 | [964, 900, 893] | 0.164 / 0.520 / 0.415 | 3.77 / 4.16 / 3.99 |
| 26 | Recon-PingSweep | 249 | [52, 100, 97] | 0.463 / 0.537 / 0.506 | 5.65 / 6.24 / 1.29 |
| 28 | SqlInjection | 590 | [225, 257, 108] | 0.320 / 0.420 / 0.385 | 5.86 / 1.06 / 5.35 |
| 29 | Uploading_Attack | 140 | [67, 6, 67] | 0.477 / 0.455 / 0.413 | 1.16 / 4.02 / 4.75 |
| 30 | XSS | 414 | [154, 184, 76] | 0.348 / 0.415 / 0.377 | 5.60 / 5.20 / 0.99 |

Aggregate direction displacement: median 0.40 per prototype (range 0.16–0.59) — moderate rotations of small-class KMeans centers (smallest train class 140 samples; one cluster of Uploading_Attack has only 6 train samples).

**Interpretation:** KMeans centers fit on tiny, heterogeneous train clouds were installed as unit-norm prototypes. Their rotated directions now sit nearest to validation points of other classes (cross-class known captures) and to unknown validation points (718 new FAs). The rotations are modest (0.16–0.59 direction change) yet sufficient because the rejected populations sat far from all prototypes (baseline distances ≈0.13–0.16 for recovered knowns, ≈0.14 for new unknown FAs) — a small rotation brings a moved prototype within t of points that previously had no prototype within t.

**Causation boundary:** direction changes of specific prototypes correlate with the flip populations (all flips involve changed rows), but claiming that prototype p of class c "caused" unknown sample u's false accept requires per-sample nearest-prototype identity — unavailable without validation embeddings (§10).

---

## 7. Distance-change distributions (threshold-independent)

Delta = dist_candidate − dist_baseline per sample (negative = moved closer):

| Population | n | Median delta | Delta range | Fraction delta < 0 |
|---|---:|---:|---:|---:|
| Newly accepted unknowns | 718 | −0.1296 | [−0.235, −0.032] | 100% |
| Recovered knowns | 3,298 | −0.1299 | [−0.295, −0.026] | 100% |
| Known still rejected | 113,494 | 0.0000 | mostly 0 | 10.5% |
| Unknown correctly rejected | 8,093 | 0.0000 | mostly 0 | 40.1% |

Candidate operating distances of the two flip populations both cluster just under t:

- Newly accepted unknowns: candidate dist median 0.00994, max 0.0135956 (< t by 6.4e-6).
- Recovered knowns: candidate dist median ≈0.009–0.011 per class (all < t).

**Overlap:** recovered-known delta range [−0.295, −0.026] vs newly-accepted-unknown delta range [−0.235, −0.032] — near-complete overlap. And both accepted populations' candidate distances live in the same narrow band ≈[0.002, 0.0136].

**Threshold-independence conclusion:** because the two populations' distance changes and final distances overlap almost entirely, retuning the threshold cannot isolate the recovered knowns from the newly accepted unknowns within the observed band. Any threshold that rejects the unknowns also rejects comparable knowns, erasing the KRR gain; any threshold that keeps the recovery keeps the FAR. The evidence indicates the improvements and FAR inflation are **inseparable at this movement scale** — not a fixable threshold artifact. No new threshold is proposed or evaluated (restriction honored).

---

## 8. FAR-constrained trade-off interpretation

### What the evidence says

1. **One mechanism, two effects.** Moving the 8 classes' prototypes toward their train-cloud centers simultaneously (a) rescues own-class rejected points of those 8 classes (260 knowns, high per-class rates on tiny populations), (b) captures validation points of *other* classes (3,038 knowns, dominated by BenignTraffic), and (c) captures 718 unknowns. The FAR inflation is not a side effect of some unrelated change — it is the same prototype motion producing the KRR gain.

2. **The 125 baseline unknown false accepts are innocent bystanders.** Their distances are unchanged under Candidate A (all accepted via unchanged prototype rows, all at distance < t with max 0.01354). Candidate A's entire FAR degradation is *additional* captures.

3. **Nothing is lost, only gained.** Zero sample flips accepted → rejected. Candidate A is a pure expansion of the accepted region around 24 moved prototypes. With a frozen threshold, that expansion inevitably over-captures both other-class knowns and unknowns.

4. **No separability at candidate distances.** Accepted unknowns (max dist 0.0135956) sit closer to t than recovered knowns (medians ≈0.01) — their candidate-distance distributions overlap, so a lower threshold trims both populations roughly proportionally rather than isolating unknowns.

### Verdict on a FAR-constrained variant

As executed, Candidate A cannot satisfy `val FAR ≤ 0.0139884` while keeping its KRR gain: the FAR increase (+718 unknown accepts) is six times the entire FAR error budget (125) and arises from the same moved prototypes that create the KRR improvement. A FAR-constrained future approach would need to **restrict the movement itself**, not the threshold — e.g.:

- Trust-region / max-direction-displacement cap per prototype (observed rotations 0.16–0.59 were sufficient to break the boundary).
- Own-class neighborhood guard: accept a moved prototype only if it does not become nearest to validation points outside its own class (requires per-sample attribution — see §9 gap).
- Unknown-distance guard: reject moves that pull validation-unknown distances below t (same attribution requirement).
- Selection restricted to classes whose prototype neighborhoods show minimal other-class/unknown overlap (the modified classes here — small floods, recon, injection classes — turned out to be high-overlap).
- Re-examine the Euclidean-KMeans vs cosine-inference objective mismatch (Task 5G AUDIT-5) as a contributor to center directions lying near other classes' validation points.

These are **recommendations only**; none are implemented in this task.

---

## 9. Limitations and unavailable attribution

| Gap | Effect on conclusions | How to resolve (future work, requires authorization) |
|---|---|---|
| Per-sample nearest-prototype identity (which of 93 rows, which class) for flipped samples | Cannot assign the 718 new unknown false accepts or the cross-class known recoveries to individual modified classes; cannot confirm per-prototype causation | One frozen-encoder forward pass over validation to embed all 1,176,851 samples, then distance matrix against baseline and candidate prototypes (read-only inference — outside this task's restrictions) |
| Per-sample predicted known class for false accepts | Same as above | Same forward pass |
| Candidate distances of recovered knowns attributed to specific changed rows | Deducted collectively (all flips involve changed rows) but not row-verified per sample | Same forward pass |
| Counterfactual threshold sweep | Only descriptive overlap analysis reported (§7); no new operating point claimed | Threshold sweep on candidate distances (no model change) — permitted as analysis but outside this task's scope |
| Training-embed neighborhood analysis for modified classes (why KMeans centers land near other classes' points) | Not performed; would explain overlap structurally | Analysis of saved `train_embeddings.dat` (Task 5H artifact) against candidate prototypes — read-only, allowed |

No sample-level claim in this report rests on unavailable attribution: every quantitative claim about flips, distances, counts, and prototype rows is computed from saved artifacts; every claim about *which specific prototype* caused *which specific sample* is explicitly scoped as correlation/indication, with the gap noted.

---

## 10. Ranked recommendations for a future experiment

1. **Obtain per-sample nearest-prototype attribution** (frozen-encoder validation forward pass + distance matrix against both prototype tensors). This is the single highest-value next step: it confirms/rejects the cross-class-capture hypothesis, assigns the 718 unknown FAs and 3,298 recovered knowns to specific modified classes and prototypes, and enables row-level guards. Requires authorization (new inference).
2. **Constrain prototype movement magnitude.** Cap direction displacement per prototype (e.g. 1 − cos ≤ 0.1) or restrict movement to a trust-region around the trained prototype; re-measure KRR/FAR. The observed 0.16–0.59 rotations were sufficient to recruit other classes' points and unknowns.
3. **Add an unknown-distance guard to selection.** Evaluate candidate moves against validation-unknown distances before accepting them; reject moves pulling unknown distances below t (needs step 1's attribution).
4. **Re-select modified classes using overlap-aware criteria.** Avoid classes whose train clouds sit near unknown-dense or other-class-dense embedding regions; prefer classes whose rejected points are isolated from both unknowns and other classes' validation points.
5. **Address the Euclidean-vs-cosine objective mismatch** (Task 5G AUDIT-5): KMeans minimizes Euclidean distance on normalized vectors while inference uses cosine distance; center directions may not be optimal for the inference geometry — test a cosine-aware seeding (e.g. Candidate C-style medoid/farthest-point) as a separate experiment.
6. **Do not retune the threshold** as a remedy for this candidate: §7 shows the flip populations are distance-inseparable at Candidate A's operating distances.

**Stopping rule:** per the Task 5G pre-registered gate (val FAR > 0.0139884 → stop; no test evaluation), no test-set evaluation was performed and no further candidate work is undertaken under this task.

---

## Verification checklist

| Check | Result |
|---|---|
| Baseline checkpoint SHA-256 unchanged | `29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd` — matches Task 5H record |
| Candidate A artifacts untouched | Read-only access only; no writes into Task 5H directory |
| Validation counts reconcile (arrays vs JSONs) | Exact: TN/FP/FN/TP and class counts match both Task 5E and Task 5H references |
| Accept flags == `dist < t` | Exact match for both operating points |
| All arrays finite | Verified for labels, both distance arrays, both accept arrays |
| Changed prototype rows | Exactly 24, exactly within modified classes {0,2,3,11,26,28,29,30}; all other 69 rows bitwise identical |
| Threshold unchanged | `0.01360210180282595` used throughout |
| Test-set access | None |
| Model forward pass / training / modifications | None performed |
| Source files modified | None |
| New outputs confined to Task 5I locations | `experiments/reproducibility_2026_12_05/task5i_far_forensics/` + `reports/task5i_far_forensics_report.md` only; no existing report overwritten |

---

### Forensic output artifacts (machine-readable, `task5i_far_forensics/`)

- `run_forensics.py` — the read-only analysis script
- `forensics_summary.json` — headline metrics, group counts, distance-change distributions, per-class recovery table
- `prototype_displacement.json` — per-class prototype norms, cosine similarity, L2 displacement, cluster sizes, validation assignment counts
- `verification.json` — all preservation and reconciliation checks
- `sample_flips.csv` — 4,016 flipped samples (3,298 recovered knowns + 718 new unknown false accepts) with distances and deltas
- `unknown_false_accepts.csv` — all 843 candidate unknown false accepts (125 baseline + 718 new) with distances
- `experiment_metadata.json` — run provenance

**End of report. No further tasks (5J+) started; no thresholds tuned; no improvements implemented.**
