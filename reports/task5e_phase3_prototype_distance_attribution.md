# Task 5E Phase 3 — Validation-Only Prototype Distance Attribution (READ-ONLY)

**Task:** 5E — False Positive and Threshold Forensic Analysis (ProtoIDS open-set IDS)  
**Phase:** 3 — Validation-only prototype distance attribution  
**Status:** COMPLETE  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)  
**Frozen model:** `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/best_model.pth` (epoch 79, val_loss 0.02876770)  
**Frozen threshold:** `0.01360210180282595` (90th percentile of known-validation min distances, from Task 5D.4 `open_set_evaluation.json`)  
**Deliverable:** this report; per-sample attribution memmaps + `phase3_analysis.json` under `experiments/reproducibility_2026_12_05/task5e_phase3_validation_diagnostics/`

---

## Scope and restrictions observed

- Single forward pass over the **validation** set only (Task 5B memmap, 1,176,851 samples).
- **Test set NOT touched** — no test-set inference, no test-set metrics (per Task 5E restrictions).
- No model, prototype, source, or threshold changes; no training/retraining/resume; threshold not tuned.
- All outputs confined to `task5e_phase3_validation_diagnostics/`; no Task 5D or earlier Task 5E report modified.
- Distances computed with the model's exact forward pass (cosine distance `1 − z·p` with L2-normalized embedding and prototypes, normalized inside `prototype_layer.forward`); no alternative distance formula.
- Class names are **inferred by joining** two label-mapping artifacts on original label index: `experiments/.../results/ciciot_label_mapping.json` (original → compact) and `results/baselines/ciciot_label_mapping.json` (original → attack name). No name-mapping artifact exists on disk for compact → name directly, so class names below are join-derived, not read from a single authoritative table.
- Unknown class = compact 31 = withheld originals 17 (DictionaryBruteForce), 22 (MITM-ArpSpoofing), 32 (VulnerabilityScan). No prototype exists for class 31.

---

## 1. Methodology — per-sample distance attribution (measurements 1–8)

`run_phase3_diagnostics.py` ran one validation forward pass (4598 batches of 256, 23.7 s) and saved, for **every** validation sample, using the model's exact forward:

| # | Artifact (memmap dtype/shape) | Meaning |
|---|---|---|
| 1 | `labels.dat` (n, int64) | True compact class label (0–30 known, 31 unknown) |
| 2 | `min_dist_per_class.dat` (n, 31, float32) | Min distance to any prototype in each of the 31 known classes |
| 3 | `nearest_proto_in_class.dat` (n, int8) | Nearest prototype index 0/1/2 within the true class (−1 for unknowns) |
| 4 | `global_min_dist.dat` (n, float32) | Min distance to any prototype across all classes |
| 5 | `pred_class.dat` (n, int32) | Predicted nearest known class (argmin over 31) |
| 6 | `margin.dat` (n, float32) | own-class min distance − nearest competing-class min distance (NaN for unknowns) |
| 7 | `accepted.dat` (n, bool) | Accepted iff `global_min_dist < threshold` (strict, matches `predict_unknown`) |
| 8 | derived in `analyze_phase3.py` | own-class distance (= min_dist_per_class[:, true class]) per sample; per-class aggregates |

Per-sample own-class distance for a known sample = distance to nearest prototype of its own class (measurement 3's index applies to the 3 prototypes of the true class).  
`margin > 0` ⇒ some competing class's nearest prototype is closer than the own class's ⇒ rejection has a **competition** component.  
`margin ≤ 0` ⇒ own class is nearest but its distance is still ≥ threshold ⇒ rejection is **pure distance-magnitude** (sample far from every prototype of its own class).

`analyze_phase3.py` loaded the memmaps (read-only) and produced `phase3_analysis.json` (same directory) with all aggregates used below.

---

## 2. Overall validation operating point (reproduces Task 5D.4 on validation)

| | Predicted known | Predicted unknown (31) | Total |
|---|---|---|---|
| Actual known | 1,051,123 accepted | 116,792 rejected | 1,167,915 |
| Actual unknown (31) | 125 accepted as known | 8,811 rejected | 8,936 |

- **Val KRR = 116,792 / 1,167,915 = 0.100000** — exactly 10.00%, as designed by the p90 calibration on known-validation distances (this pass independently reproduces the stored result; it was not re-derived from test data).
- **Val FAR = 125 / 8,936 = 0.0140** (~1.40%), consistent with the stored test FAR of 1.51%.
- Band structure on known-validation min distances (matches Phase 1): 67.44% below t/2; only ~2.6% of known samples lie in [0.90t, 1.10t) — the near-threshold zone is sparse, so threshold placement is not the lever driving KRR.

---

## 3. What causes a known rejection? Distance magnitude vs competition

Of the 116,792 rejected known validation samples:

| Cause signature | Count | Share of rejections | Interpretation |
|---|---|---|---|
| `margin ≤ 0` (own class nearest, far from its prototypes) | 106,205 | **90.94%** | Pure distance-magnitude rejection: the sample's own-class prototype set does not reach it |
| `margin > 0` (a competing class's prototype closer) | 10,587 | **9.06%** | Competition-shaped: another class is even nearer; rejection accepted because even that competitor is ≥ threshold |
| Distance ≥ 2× threshold (0.0272) | 58,508 | **50.10%** | Far rejections — not borderline cases |
| Distance ≥ 1.10× threshold | 43,226 | 37.01% | |
| Distance in [t, 1.10t) | 15,519 | 13.28% | Borderline rejections |

**Conclusion:** Known rejections are overwhelmingly (90.9%) samples that are simply far from every prototype of their own class — prototype under-coverage / embedding distance magnitude — not samples pushed out by a close competitor. Half of all rejections sit at ≥ 2× the threshold. Moving the threshold cannot materially reduce KRR without destroying FAR (unknown distances are centered at ~8.3× threshold).

---

## 4. Per-class results (all 31 known classes, validation)

Classes are reported by compact index with join-derived names; withheld originals 17/22/32 do not appear (they form unknown class 31). Distances in cosine-distance units; threshold t = 0.0136021. "own (rej) med." = median own-class distance among rejected samples of that class; "margin (rej) med." = median own−competing margin among rejected; "proto use (rej)" = counts of nearest prototype index 0/1/2 among rejected samples (dominant index bolded conceptually).

| Compact | Class | Known n | Rejected | Class KRR | Own dist (rej) median | ×t | Margin (rej) median | Proto use (rej) [p0,p1,p2] |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Backdoor_Malware | 93 | 93 | **1.0000** | 0.38140 | 28× | +0.1977 | [0, 51, 42] |
| 1 | **BenignTraffic** | 27,519 | 22,385 | **0.8134** | 0.03226 | 2.4× | −0.1898 | [9,840, 11,595, 950] |
| 2 | BrowserHijacking | 158 | 158 | **1.0000** | 0.35256 | 26× | +0.2099 | [88, 70, 0] |
| 3 | CommandInjection | 132 | 132 | **1.0000** | 0.33299 | 24× | +0.1787 | [102, 0, 30] |
| 4 | DDoS-ACK_Fragmentation | 7,194 | 1,232 | 0.1713 | 0.03667 | 2.7× | −0.4921 | [1,131, 0, 101] |
| 5 | DDoS-HTTP_Flood | 706 | 706 | **1.0000** | 0.11242 | 8.3× | −0.2975 | [28, 0, 678] |
| 6 | DDoS-ICMP_Flood | 182,011 | 533 | 0.0029 | 0.12928 | 9.5× | −0.4456 | [211, 322, 0] |
| 7 | DDoS-ICMP_Fragmentation | 11,430 | 497 | 0.0435 | 0.27377 | 20× | −0.1386 | [67, 196, 234] |
| 8 | DDoS-PSHACK_Flood | 102,985 | 1,987 | 0.0193 | 0.04538 | 3.3× | −0.5499 | [1,913, 74, 0] |
| 9 | DDoS-RSTFINFlood | 101,563 | 278 | 0.0027 | 0.13479 | 9.9× | −0.5481 | [105, 173, 0] |
| 10 | DDoS-SYN_Flood | 102,644 | 13,484 | 0.1314 | 0.01900 | 1.4× | −0.5433 | [3,420, 9,825, 239] |
| 11 | DDoS-SlowLoris | 620 | 620 | **1.0000** | 0.21242 | 15.6× | −0.2357 | [35, 375, 210] |
| 12 | DDoS-SynonymousIP_Flood | 90,795 | 3,720 | 0.0410 | 0.01562 | 1.1× | −0.5236 | [3,519, 48, 153] |
| 13 | DDoS-TCP_Flood | 113,888 | 2,725 | 0.0239 | 0.01409 | 1.0× | −0.5146 | [2,400, 179, 146] |
| 14 | DDoS-UDP_Flood | 136,466 | 14,855 | 0.1089 | 0.01785 | 1.3× | −0.3363 | [249, 14,606, 0] |
| 15 | DDoS-UDP_Fragmentation | 7,221 | 1,522 | 0.2108 | 0.03448 | 2.5× | −0.5574 | [0, 1,402, 120] |
| 16 | DNS_Spoofing | 4,565 | 4,514 | **0.9888** | 0.14708 | 10.8× | −0.0095 | [626, 2,284, 1,604] |
| 17 | DoS-HTTP_Flood | 1,833 | 1,833 | **1.0000** | 0.09599 | 7.1× | −0.3484 | [47, 647, 1,139] |
| 18 | DoS-SYN_Flood | 51,115 | 11,304 | 0.2211 | 0.01897 | 1.4× | −0.4003 | [10,923, 307, 74] |
| 19 | DoS-TCP_Flood | 67,056 | 3,577 | 0.0533 | 0.03654 | 2.7× | −0.6035 | [3,085, 235, 257] |
| 20 | DoS-UDP_Flood | 83,446 | 14,808 | 0.1775 | 0.01997 | 1.5× | −0.3706 | [250, 14,402, 156] |
| 21 | Mirai-greeth_flood | 24,910 | 2,547 | 0.1022 | 0.05388 | 4.0× | −0.1940 | [2,433, 0, 114] |
| 22 | Mirai-greip_flood | 18,867 | 4,476 | 0.2372 | 0.05306 | 3.9× | −0.2184 | [154, 4,270, 52] |
| 23 | Mirai-udpplain | 22,314 | 490 | 0.0220 | 0.17417 | 12.8× | −0.3250 | [196, 143, 151] |
| 24 | Recon-HostDiscovery | 3,482 | 3,477 | **0.9986** | 0.09619 | 7.1× | −0.1022 | [1,745, 894, 838] |
| 25 | Recon-OSScan | 2,500 | 2,452 | **0.9808** | 0.19412 | 14.3× | +0.0870 | [1,142, 1,221, 89] |
| 26 | Recon-PingSweep | 45 | 45 | **1.0000** | 0.44755 | 32.9× | +0.2824 | [27, 18, 0] |
| 27 | Recon-PortScan | 2,083 | 2,068 | **0.9928** | 0.18607 | 13.7× | +0.0484 | [1,013, 1,055, 0] |
| 28 | SqlInjection | 148 | 148 | **1.0000** | 0.35887 | 26.4× | +0.1866 | [79, 0, 69] |
| 29 | Uploading_Attack | 35 | 35 | **1.0000** | 0.41968 | 30.9× | +0.2759 | [0, 0, 35] |
| 30 | XSS | 91 | 91 | **1.0000** | 0.37458 | 27.5× | +0.2138 | [91, 0, 0] |
| **Total** | | 1,167,915 | 116,792 | 0.1000 | | | | |

Reading notes:
- **10 classes reject 100% of validation samples:** compact 0, 2, 3, 5, 11, 17, 26, 28, 29, 30 (3,861 samples total). All are small classes (35–1,833 samples); their rejected own-class distances have medians of 0.096–0.448, i.e. **7–33× the threshold** — these samples are far from every prototype of their own class, which is prototype under-coverage (K-means + compactness loss with 3 prototypes per class did not span the class's validation embedding spread), not threshold miscalibration.
- **Very high rejection on small-to-mid classes:** Recon-HostDiscovery 0.9986 (3,477), DNS_Spoofing 0.9888 (4,514), Recon-OSScan 0.9808 (2,452), Recon-PortScan 0.9928 (2,068).
- **Absolute-volume drivers on large populations:** BenignTraffic (22,385 rejections = **19.2% of all rejections**), DDoS-UDP_Flood (14,855, 12.7%), DoS-UDP_Flood (14,808, 12.7%), DDoS-SYN_Flood (13,484, 11.5%), DoS-SYN_Flood (11,304, 9.7%). These five classes ≈ 76,836 ≈ **66%** of all known rejections.
- Best-covered classes (KRR ≤ 0.003): DDoS-SYN_Flood... no: DDoS-RSTFINFlood 0.0027, DDoS-ICMP_Flood 0.0029 — large populations with near-complete acceptance, showing the geometry can be good when prototypes cover the class spread.
- **Known accepted but predicted as a *different* known class:** only 137 samples across all classes (DNS_Spoofing 51, Recon-OSScan 48, Recon-PortScan 15, Mirai-greip_flood 7, Recon-HostDiscovery 5, DDoS-ICMP_Fragmentation 1) — so accepted knowns are almost always predicted as their true class; the false-positive problem is rejection, not misassignment among known classes.

---

## 5. Prototype usage within classes (measurements 3 & 6)

Each known class has exactly 3 prototypes (indices 0, 1, 2). How validation samples of a class distribute over them indicates whether the class's embedding is multimodal and whether one prototype is starved:

- **BenignTraffic (compact 1, largest class):** rejected samples split [9,840 / 11,595 / 950] across prototypes 0/1/2 — prototype 2 is the nearest for only 950 of 22,385 rejected samples (4.3%); across *all* BenignTraffic samples usage is [12,796 / 13,773 / 950]. The class is visibly bimodal (prototypes 0 and 1 carry the mass) while prototype 2 is nearly unused ⇒ multimodal benign traffic under-covered by 3 prototypes; one prototype effectively dead. BenignTraffic's rejected own-distance median 0.03226 (2.4×t) with margin median −0.1898 (own class nearest) confirms magnitude-driven rejection: benign embeddings sit between/beyond the active prototypes.
- **Single-prototype dominance (starvation of the other two):** DDoS-UDP_Flood [249 / 14,606 / 0], DoS-UDP_Flood [250 / 14,402 / 156], DDoS-SYN_Flood [3,420 / 9,825 / 239] (73% on p1), Mirai-greip_flood [154 / 4,270 / 52] (95% on p1), DDoS-ACK_Fragmentation [1,131 / 0 / 101] (92% on p0), DDoS-HTTP_Flood [28 / 0 / 678] (96% on p2), Uploading_Attack [0 / 0 / 35] (100% p2), XSS [91 / 0 / 0] (100% p0), SqlInjection [79 / 0 / 69].
- **Three-way split (healthy coverage):** DNS_Spoofing [626 / 2,284 / 1,604], Recon-HostDiscovery [1,745 / 894 / 838], Recon-PortScan [1,013 / 1,055, 0], DDoS-ICMP_Fragmentation [67 / 196 / 234]. Even here, KRR is very high (98–99%), so three prototypes still do not reach most samples of these classes — under-coverage is a spread problem, not merely an index-allocation problem.

Multimodality check on BenignTraffic: samples concentrate on prototypes 0 and 1 with a clear gap at prototype 2 (only 3.4% of all-class usage), consistent with two embedding modes captured and a third mode (or spread) unrepresented. This is the classic signature you would look at before any change (e.g., more prototypes per class, different K-means seeding) — no change made here.

---

## 6. Unknown-class (compact 31) diagnostic comparison

Unknowns (withheld DictionaryBruteForce/MITM-ArpSpoofing/VulnerabilityScan, n = 8,936) vs their nearest distance to any **known** prototype:

| Statistic | Unknown min distance to known classes |
|---|---:|
| Min | 0.00376 |
| p10 | 0.04945 |
| Median | 0.11332 (**8.3× t**) |
| Mean | 0.14164 |
| p90 | 0.32045 |
| Max | 0.68002 |
| Accepted as known (< t) | 125 (FAR 1.40%) |

- Accepted unknowns (the FAR errors): all 125 lie just below the threshold (min 0.00376, median 0.01028, max 0.01354 < t); 20% fall in [0.90t, t). These are the only unknowns near the decision boundary — FAR is driven by a tiny sliver of unknowns whose embeddings happen to sit close to known prototypes.
- **Every one of the 125 accepted unknowns is predicted nearest to BenignTraffic (compact 1) prototypes.** Unknowns that slip through are mapped into the benign class's prototype basin — note BenignTraffic is also the largest absolute source of known rejections, so this class's prototype basin is both under-covered for its own knowns and overly permissive for unknowns that land near it.
- Separation sanity: unknown min distances barely overlap known accepted distances; unknowns below 1.1×t = 161, below 2×t = 458 of 8,936. FAR cannot be meaningfully reduced by threshold motion without accepting almost none of them — and would not touch the 90.9% magnitude-driven known rejections.

---

## 7. Threshold-proximity bands (known validation, session-computed)

| Band | Known count | Fraction of known | Rejected in band |
|---|---:|---:|---:|
| [0, t/2) | 787,677 | 67.44% | 0 |
| [t/2, 0.75t) | 200,084 | 17.13% | 0 |
| [0.75t, 0.90t) | 49,983 | 4.28% | 0 |
| [0.90t, t) | 13,379 | 1.15% | 0 |
| [t, 1.10t) | 15,519 | 1.33% | 15,519 |
| [1.10t, 1.25t) | 15,057 | 1.29% | 15,057 |
| [1.25t, 2t) | 27,708 | 2.37% | 27,708 |
| [2t, ∞) | 58,508 | 5.01% | 58,508 |

No known sample is rejected within [0, t) (strict `<` acceptance boundary behaves as designed), and half of all rejections are at ≥ 2× threshold — far rejections, immune to threshold retuning.

---

## 8. Limitations

- Validation-only: all numbers above are validation-set diagnostics; test-set per-class behavior is **not available** and was not computed (test-set inference prohibited under Task 5E). Validation KRR/FAR track the stored test aggregates (KRR 10.00% vs stored 10.05%; FAR 1.40% vs stored 1.51%), so the validation picture is a strong proxy, but per-class test attribution was not produced.
- Class names are join-derived from two mapping artifacts (original → compact; original → attack name); no compact→name table exists on disk, so names are inferred, not authoritative.
- This phase is forensic and read-only: no model/prototype/threshold changes, no retraining, no improvements attempted or recommended as action. Fixes (e.g., prototype count, K-means seeding for multimodal classes such as BenignTraffic, prototype starvation) are explicitly out of scope and left for future work with fresh approvals.
- No test-set access, no source modifications, no historical artifacts overwritten.

---

## 9. Conclusion

The validation forward pass attributes the 10% known rejection rate (116,792 samples) as follows:

1. **90.9% of rejections are distance-magnitude driven** — the sample's own class is the nearest class but its distance still exceeds the threshold; prototypes of the sample's true class do not reach it.
2. **Half of all rejections (58,508) lie at ≥ 2× the threshold** — far rejections; threshold retuning cannot fix them.
3. **Responsibility is concentrated:** 10 small classes reject 100% of their samples (prototype under-coverage, own-distances 7–33× t); BenignTraffic alone contributes 19.2% of all rejections (22,385 of 116,792) at 81.3% class KRR; five large classes (BenignTraffic, DDoS-UDP_Flood, DoS-UDP_Flood, DDoS-SYN_Flood, DoS-SYN_Flood) supply ≈ 66% of all rejections.
4. **Prototype usage is uneven:** BenignTraffic is bimodal with one of 3 prototypes nearly unused (950/27,519); several classes are dominated by a single prototype while the other two are starved.
5. **Unknown side is healthy:** unknowns sit at median 8.3× threshold; FAR (125/8,936 = 1.40%) comes from 125 borderline unknowns, all predicted nearest to BenignTraffic prototypes.

The high KRR is therefore a **prototype-embedding coverage problem on specific classes** (notably BenignTraffic and the ten 100%-rejection minority classes), not a threshold-calibration problem: the frozen p90 threshold reproduces exactly 10.00% known rejection on validation by construction, and the rejected knowns are predominantly far — not borderline — from their own prototypes.

**Phase 3 complete.** No further steps in Task 5E were performed beyond this report; no test-set access, no training, no source/model/threshold changes, no Task 5F started.

---

## Outputs (all read-only, under `task5e_phase3_validation_diagnostics/`)

| File | Contents |
|---|---|
| `labels.dat` | per-sample true compact label (n,) int64 |
| `min_dist_per_class.dat` | per-sample min distance to prototypes of each of 31 classes (n, 31) float32 |
| `nearest_proto_in_class.dat` | nearest prototype index 0/1/2 within true class; −1 for unknowns (n,) int8 |
| `global_min_dist.dat` | per-sample global min distance across all classes (n,) float32 |
| `pred_class.dat` | predicted nearest known class (n,) int32 |
| `margin.dat` | own-class min − nearest competing-class min; NaN for unknowns (n,) float32 |
| `accepted.dat` | accepted iff global min dist < threshold (n,) bool |
| `metadata.json` | run provenance: checkpoint, epoch, threshold, counts, array conventions |
| `phase3_analysis.json` | overall, per-class, unknown, and threshold-band aggregates used in this report |
| `analyze_phase3.py` | analysis script (read-only over the memmaps) |
| `run_phase3_diagnostics.py` | forward-pass script that produced the memmaps |
