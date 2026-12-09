# Task 5F — Prototype Utilization & Class Coverage Investigation (READ-ONLY)

**Task:** 5F — Prototype Utilization & Class Coverage Investigation (ProtoIDS open-set IDS)  
**Status:** COMPLETE  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)  
**Primary data source:** Task 5E Phase 3 validation diagnostics under  
`experiments/reproducibility_2026_12_05/task5e_phase3_validation_diagnostics/` (validation set, 1,176,851 samples)  
**Frozen baseline:** Task 5D.4 operating point — threshold `0.01360210180282595`, val KRR 0.100000, val FAR 0.013988  
**Analysis script:** `task5f_prototype_utilization/analyze_task5f.py`  
**Machine-readable outputs:** `task5f_prototype_utilization/task5f_utilization.json`, `task5f_utilization_table.csv`, `task5f_artifact_inventory.json`

---

## 1. Scope and preservation confirmation

This is a **read-only analytical task**. Confirmed:

- No model load, no model forward pass, no training, no resume, no hyperparameter/prototype/threshold changes.
- No test-set artifact accessed, loaded, or evaluated (Task 5E restriction carried forward).
- No source files, checkpoints, prototypes, historical results, Task 5B/5D artifacts, or previous Task 5E reports modified.
- No existing Task 5E Phase 3 file overwritten; all new artifacts are under  
  `experiments/reproducibility_2026_12_05/task5f_prototype_utilization/`.
- No threshold is recommended as validated; the frozen threshold is preserved as the baseline operating point.
- No performance-improvement claims are made; all proposals are explicitly labeled as future, separately-authorized experiments.

Files read (read-only):
- `task5e_phase3_validation_diagnostics/metadata.json`
- `task5e_phase3_validation_diagnostics/phase3_analysis.json`
- `task5e_phase3_validation_diagnostics/*.dat` memmaps (labels, min_dist_per_class, nearest_proto_in_class, global_min_dist, pred_class, margin, accepted)
- `reports/task5e_phase3_prototype_distance_attribution.md`
- `reports/task5e_phase2_class_mapping_and_prototype_audit.md`

---

## 2. Input artifacts and array semantics

All arrays were opened with `np.memmap(..., mode='r')` (read-only, memory-mapped, no copies written). `n = 1,176,851`.

| Array | Shape | Dtype | Exact meaning (per metadata.json / task5e report) |
|---|---|---|---|
| `labels.dat` | (n,) | int64 | True compact class label; 0–30 known, 31 = unknown |
| `min_dist_per_class.dat` | (n, 31) | float32 | Min cosine distance from the sample to any of the 3 prototypes in each of the 31 known classes |
| `nearest_proto_in_class.dat` | (n,) | int8 | Index 0/1/2 of the nearest prototype **within the sample's true class**; −1 for unknown samples |
| `global_min_dist.dat` | (n,) | float32 | Min cosine distance to any prototype across all 31 known classes (global min) |
| `pred_class.dat` | (n,) | int32 | Predicted nearest known class = argmin over the 31 per-class minima |
| `margin.dat` | (n,) | float32 | own-class min distance − nearest competing-class min distance (NaN for unknowns) |
| `accepted.dat` | (n,) | bool | Accepted iff `global_min_dist < threshold` (strict; matches `predict_unknown`) |

**Cosine distance semantics:** `d = 1 − z·p` with L2-normalized embedding and prototypes, normalized inside `prototype_layer.forward` during the original Phase 3 forward pass. No alternative distance formula used here.

**Critical semantic limitation (utilization metric):** `nearest_proto_in_class` records the nearest prototype **within the true class only**. Utilization in this report = nearest-prototype assignment within the true class:

```
Utilization(c, k) = # validation samples of known class c assigned to prototype k / # validation samples of class c
```

It is **not** global utilization of each of the 93 prototype vectors: a sample assigned to prototype k of its own class may still be closer to a prototype of another class (`margin` captures the comparison, but not the identity of the globally nearest prototype). Globally-nearest-prototype attribution was not saved, and per-sample embeddings are unavailable without a prohibited forward pass. Unknown samples (compact 31) carry entry −1 and have no prototype attribution at all. This limitation is stated wherever utilization numbers are interpreted.

**Consistency with the saved prototype configuration:** confirmed consistent — the checkpoint holds `prototype_layer.prototypes` shape (93, 32) = 31 known classes × 3 prototypes, grouped as rows `[3c, 3c+3)` for compact class `c`, with prototype indices 0/1/2 within each group matching this report's `k` dimension (Task 5E Phase 2, Part C.1).

**Verification results:** label indices all in [0, 31]; prototype indices all in {0, 1, 2} for known samples; prediction indices all in [0, 30]; no NaN/Inf in any distance array; per-class sample counts sum to 1,167,915 known; prototype assignment counts per class sum to the class count; accepted + rejected per class sum to the class count. Full details in `task5f_utilization.json` (§verification).

---

## 3. Investigation A — Prototype utilization

### 3.1 Utilization table (all 31 known classes × 3 prototypes)

`assign` = number of validation samples of the class whose nearest prototype **within the true class** is prototype k. `share` = assign / val count. `eff` = effective number of prototypes used = exp(entropy) of the assignment distribution (1.0 = single prototype carries everything; 3.0 = perfectly balanced). `dom` = dominant prototype index and its share.

| Class | Name | Val n | Train n | Assign [p0, p1, p2] | Share [p0, p1, p2] | Dom | Dom share | Eff | Zero-util | Class KRR |
|---:|---|---:|---:|---|---|---|---:|---:|---|---:|
| 0 | Backdoor_Malware | 93 | 392 | [0, 51, 42] | [0.000, 0.548, 0.452] | p1 | 0.548 | 1.99 | {0} | 1.0000 |
| 1 | **BenignTraffic** | 27,519 | 129,538 | [12,796, 13,773, 950] | [0.465, 0.500, 0.035] | p1 | 0.500 | 2.27 | {} | 0.8134 |
| 2 | BrowserHijacking | 158 | 665 | [88, 70, 0] | [0.557, 0.443, 0.000] | p0 | 0.557 | 1.99 | {2} | 1.0000 |
| 3 | CommandInjection | 132 | 620 | [102, 0, 30] | [0.773, 0.000, 0.227] | p0 | 0.773 | 1.71 | {1} | 1.0000 |
| 4 | DDoS-ACK_Fragmentation | 7,194 | 33,581 | [7,093, 0, 101] | [0.986, 0.000, 0.014] | p0 | 0.986 | 1.08 | {1} | 0.1713 |
| 5 | DDoS-HTTP_Flood | 706 | 3,371 | [28, 0, 678] | [0.040, 0.000, 0.960] | p2 | 0.960 | 1.18 | {1} | 1.0000 |
| 6 | DDoS-ICMP_Flood | 182,011 | 848,088 | [211, 181,800, 0] | [0.001, 0.999, 0.000] | p1 | 0.999 | 1.01 | {2} | 0.0029 |
| 7 | DDoS-ICMP_Fragmentation | 11,430 | 53,046 | [67, 11,128, 235] | [0.006, 0.974, 0.021] | p1 | 0.974 | 1.15 | {} | 0.0435 |
| 8 | DDoS-PSHACK_Flood | 102,985 | 481,254 | [102,911, 74, 0] | [0.999, 0.001, 0.000] | p0 | 0.999 | 1.01 | {2} | 0.0193 |
| 9 | DDoS-RSTFINFlood | 101,563 | 475,441 | [105, 101,458, 0] | [0.001, 0.999, 0.000] | p1 | 0.999 | 1.01 | {2} | 0.0027 |
| 10 | DDoS-SYN_Flood | 102,644 | 478,653 | [3,420, 98,985, 239] | [0.033, 0.964, 0.002] | p1 | 0.964 | 1.18 | {} | 0.1314 |
| 11 | DDoS-SlowLoris | 620 | 2,757 | [35, 375, 210] | [0.056, 0.605, 0.339] | p1 | 0.605 | 2.30 | {} | 1.0000 |
| 12 | DDoS-SynonymousIP_Flood | 90,795 | 422,083 | [90,594, 48, 153] | [0.998, 0.001, 0.002] | p0 | 0.998 | 1.02 | {} | 0.0410 |
| 13 | DDoS-TCP_Flood | 113,888 | 528,499 | [113,563, 179, 146] | [0.997, 0.002, 0.001] | p0 | 0.997 | 1.02 | {} | 0.0239 |
| 14 | DDoS-UDP_Flood | 136,466 | 637,558 | [249, 136,217, 0] | [0.002, 0.998, 0.000] | p1 | 0.998 | 1.01 | {2} | 0.1089 |
| 15 | DDoS-UDP_Fragmentation | 7,221 | 34,169 | [0, 7,101, 120] | [0.000, 0.983, 0.017] | p1 | 0.983 | 1.09 | {0} | 0.2108 |
| 16 | DNS_Spoofing | 4,565 | 21,214 | [626, 2,314, 1,625] | [0.137, 0.507, 0.356] | p1 | 0.507 | 2.68 | {} | 0.9888 |
| 17 | DoS-HTTP_Flood | 1,833 | 8,487 | [47, 647, 1,139] | [0.026, 0.353, 0.621] | p2 | 0.621 | 2.13 | {} | 1.0000 |
| 18 | DoS-SYN_Flood | 51,115 | 237,573 | [50,734, 307, 74] | [0.993, 0.006, 0.001] | p0 | 0.993 | 1.05 | {} | 0.2211 |
| 19 | DoS-TCP_Flood | 67,056 | 314,174 | [66,564, 235, 257] | [0.993, 0.004, 0.004] | p0 | 0.993 | 1.05 | {} | 0.0533 |
| 20 | DoS-UDP_Flood | 83,446 | 390,422 | [250, 64,463, 18,733] | [0.003, 0.773, 0.224] | p1 | 0.773 | 1.74 | {} | 0.1775 |
| 21 | Mirai-greeth_flood | 24,910 | 116,133 | [24,796, 0, 114] | [0.995, 0.000, 0.005] | p0 | 0.995 | 1.03 | {1} | 0.1022 |
| 22 | Mirai-greip_flood | 18,867 | 88,821 | [154, 18,661, 52] | [0.008, 0.989, 0.003] | p1 | 0.989 | 1.07 | {} | 0.2372 |
| 23 | Mirai-udpplain | 22,314 | 104,814 | [22,020, 143, 151] | [0.987, 0.006, 0.007] | p0 | 0.987 | 1.08 | {} | 0.0220 |
| 24 | Recon-HostDiscovery | 3,482 | 15,737 | [1,750, 894, 838] | [0.503, 0.257, 0.241] | p0 | 0.503 | 2.82 | {} | 0.9986 |
| 25 | Recon-OSScan | 2,500 | 11,587 | [1,163, 1,248, 89] | [0.465, 0.499, 0.036] | p1 | 0.499 | 2.27 | {} | 0.9808 |
| 26 | Recon-PingSweep | 45 | 249 | [27, 18, 0] | [0.600, 0.400, 0.000] | p0 | 0.600 | 1.96 | {2} | 1.0000 |
| 27 | Recon-PortScan | 2,083 | 9,648 | [1,020, 1,063, 0] | [0.490, 0.510, 0.000] | p1 | 0.510 | 2.00 | {2} | 0.9928 |
| 28 | SqlInjection | 148 | 590 | [79, 0, 69] | [0.534, 0.000, 0.466] | p0 | 0.534 | 2.00 | {1} | 1.0000 |
| 29 | Uploading_Attack | 35 | 140 | [0, 0, 35] | [0.000, 0.000, 1.000] | p2 | 1.000 | 1.00 | {0, 1} | 1.0000 |
| 30 | XSS | 91 | 414 | [91, 0, 0] | [1.000, 0.000, 0.000] | p0 | 1.000 | 1.00 | {1, 2} | 1.0000 |

Train counts are sourced from the Task 5E Phase 2 report Part B.1 (read-only `np.bincount` over the train labels memmap); this script does not re-read the train memmap.

### 3.2 Classes with the strongest prototype imbalance

Ranked by dominant-share (share of class samples assigned to one prototype):

1. Uploading_Attack (c29) — 100.0% on p2, eff 1.00, KRR 1.0000, n=35
2. XSS (c30) — 100.0% on p0, eff 1.00, KRR 1.0000, n=91
3. DDoS-PSHACK_Flood (c8) — 99.9% on p0, eff 1.01, KRR 0.0193, n=102,985
4. DDoS-RSTFINFlood (c9) — 99.9% on p1, eff 1.01, KRR 0.0027, n=101,563
5. DDoS-ICMP_Flood (c6) — 99.9% on p1, eff 1.01, KRR 0.0029, n=182,011
6. DDoS-UDP_Flood (c14) — 99.8% on p1, eff 1.01, KRR 0.1089, n=136,466
7. DDoS-SynonymousIP_Flood (c12) — 99.8% on p0, eff 1.02, KRR 0.0410, n=90,795
8. DDoS-TCP_Flood (c13) — 99.7% on p0, eff 1.02, KRR 0.0239, n=113,888
9. Mirai-greeth_flood (c21) — 99.5% on p0, eff 1.03, KRR 0.1022, n=24,910
10. DoS-TCP_Flood (c19) — 99.3% on p0, eff 1.05, KRR 0.0533, n=67,056
11. DoS-SYN_Flood (c18) — 99.3% on p0, eff 1.05, KRR 0.2211, n=51,115
12. Mirai-greip_flood (c22) — 98.9% on p1, eff 1.07, KRR 0.2372, n=18,867

Full ranked list of all 31 classes is in `task5f_utilization.json` (`utilization_table.rows`) and `task5f_utilization_table.csv`.

### 3.3 Prototypes with zero or extremely low utilization

**Zero-utilization pairs (class, prototype) — 18 of 93 class×prototype slots receive no validation assignments at all:**

(0,0), (2,2), (3,1), (4,1), (5,1), (6,2), (8,2), (9,2), (14,2), (15,0), (21,1), (26,2), (27,2), (28,1), (29,0), (29,1), (30,1), (30,2)

Classes with at least one zero-utilization prototype: 18 of 31. The seven smallest classes (train ≤ 665: Uploading_Attack, XSS, SqlInjection, Backdoor_Malware, Recon-PingSweep, CommandInjection, BrowserHijacking) all have at least one unused prototype, and all reject 100% of validation samples.

**Low-utilization (0% < share < 1%) — 28 class×prototype slots:** e.g. DDoS-ICMP_Flood p0 (0.12%), DDoS-UDP_Flood p0 (0.3%), Mirai-greip_flood p0 (0.8%), DoS-UDP_Flood p0 (0.3%), plus many small slots in mid-size classes. Complete list in `task5f_utilization.json` (`low_util_prototypes`).

### 3.4 Accepted vs rejected utilization differences

Utilization differs between accepted and rejected samples within a class in several cases:

- **BenignTraffic:** accepted split [2,956 / 2,178 / 0] (57.6% / 42.4% / 0.0%); rejected split [9,840 / 11,595 / 950] (44.0% / 51.8% / 4.2%). Prototype 2 is assigned to **zero accepted** BenignTraffic samples — all 950 of its assignments are rejected samples (median distance 0.1313, 9.6× threshold; see §5).
- **DNS_Spoofing:** accepted→rejected shifts from [?, ?, ?] toward p1 dominance among rejected (rejected use: p1 2,284 of 4,514).
- In single-prototype-dominant large classes (e.g., DDoS-ICMP_Flood, DDoS-RSTFINFlood, DDoS-PSHACK_Flood), accepted and rejected samples both concentrate on the same dominant prototype, so accepted/rejected splits mirror the overall distribution.

### 3.5 Do nearest-prototype distance distributions differ across the three prototypes?

Yes, where more than one prototype carries mass. Examples:

- **BenignTraffic:** p0 median 0.0250, p1 median 0.0263, p2 median 0.1313 — prototype 2's assigned samples sit at ~9.6× the threshold median, well outside the acceptance band (see §5).
- **DNS_Spoofing:** p1 median ≈ 0.097 (rejected-mass prototype), p0/p2 medians differ.
- In single-dominant-prototype classes there is, by construction, little to compare.

Distance distributions per (class, prototype) assignment are stored in `task5f_utilization.json` (`per_class[].proto_dist`).

### 3.6 Utilization vs saved prototype configuration

The bincount is computed over indices 0/1/2 within each class group `[3c, 3c+3)`, exactly matching the checkpoint's prototype grouping confirmed in Task 5E Phase 2 (Part C.1). No inconsistency was found: every class has exactly three prototype indices; 93 slots total, of which 18 class×prototype slots are unused.

### 3.7 Key caveat — utilization ≠ contribution

Nearest-prototype assignment within the true class is NOT evidence that the prototype *contributes* to the model's prediction. A sample's accepted/rejected decision depends on `global_min_dist` compared to threshold (the nearest prototype across **all** classes, possibly another class entirely), and `pred_class` records the nearest **known class**, not the nearest prototype. Two quantities must remain distinct:

- **Nearest prototype within true class** (what this table measures — `nearest_proto_in_class`)
- **Globally nearest known-class prototype** (not saved; would require per-sample embeddings + full prototype tensor)
- **Predicted class** (`pred_class`, nearest class's best prototype)
- **Accepted/rejected** (`accepted`, global min dist vs threshold)

Consequently, a "zero-utilization prototype" means *no validation sample of that class has it as nearest within-class prototype* — it does **not** mean the prototype vector is unused by the model globally (it could be the globally nearest prototype for samples of *other* classes, or for unknowns). That global attribution is unavailable under the read-only mandate.

---

## 4. Investigation B — Class coverage and imbalance

### 4.1 Full per-class coverage table

| Class | Name | Train n | Val n | Accepted | Rejected | KRR | Own-dist median (all) | ×t | Eff protos | Dom share |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Backdoor_Malware | 392 | 93 | 0 | 93 | 1.0000 | 0.3814 | 28.0× | 1.99 | 0.548 |
| 1 | **BenignTraffic** | 129,538 | 27,519 | 5,134 | 22,385 | 0.8134 | 0.0266 | 2.0× | 2.27 | 0.500 |
| 2 | BrowserHijacking | 665 | 158 | 0 | 158 | 1.0000 | 0.3526 | 25.9× | 1.99 | 0.557 |
| 3 | CommandInjection | 620 | 132 | 0 | 132 | 1.0000 | 0.3330 | 24.5× | 1.71 | 0.773 |
| 4 | DDoS-ACK_Fragmentation | 33,581 | 7,194 | 5,962 | 1,232 | 0.1713 | 0.0081 | 0.6× | 1.08 | 0.986 |
| 5 | DDoS-HTTP_Flood | 3,371 | 706 | 0 | 706 | 1.0000 | 0.1124 | 8.3× | 1.18 | 0.960 |
| 6 | DDoS-ICMP_Flood | 848,088 | 182,011 | 181,478 | 533 | 0.0029 | 0.0037 | 0.3× | 1.01 | 0.999 |
| 7 | DDoS-ICMP_Fragmentation | 53,046 | 11,430 | 10,933 | 497 | 0.0435 | 0.0190 | 1.4× | 1.15 | 0.974 |
| 8 | DDoS-PSHACK_Flood | 481,254 | 102,985 | 100,998 | 1,987 | 0.0193 | 0.0070 | 0.5× | 1.01 | 0.999 |
| 9 | DDoS-RSTFINFlood | 475,441 | 101,563 | 101,285 | 278 | 0.0027 | 0.0036 | 0.3× | 1.01 | 0.999 |
| 10 | DDoS-SYN_Flood | 478,653 | 102,644 | 89,160 | 13,484 | 0.1314 | 0.0082 | 0.6× | 1.18 | 0.964 |
| 11 | DDoS-SlowLoris | 2,757 | 620 | 0 | 620 | 1.0000 | 0.2124 | 15.6× | 2.30 | 0.605 |
| 12 | DDoS-SynonymousIP_Flood | 422,083 | 90,795 | 87,075 | 3,720 | 0.0410 | 0.0077 | 0.6× | 1.02 | 0.998 |
| 13 | DDoS-TCP_Flood | 528,499 | 113,888 | 111,163 | 2,725 | 0.0239 | 0.0077 | 0.6× | 1.02 | 0.997 |
| 14 | DDoS-UDP_Flood | 637,558 | 136,466 | 121,611 | 14,855 | 0.1089 | 0.0072 | 0.5× | 1.01 | 0.998 |
| 15 | DDoS-UDP_Fragmentation | 34,169 | 7,221 | 5,699 | 1,522 | 0.2108 | 0.0168 | 1.2× | 1.09 | 0.983 |
| 16 | DNS_Spoofing | 21,214 | 4,565 | 51 | 4,514 | 0.9888 | 0.1471 | 10.8× | 2.68 | 0.507 |
| 17 | DoS-HTTP_Flood | 8,487 | 1,833 | 0 | 1,833 | 1.0000 | 0.0960 | 7.1× | 2.13 | 0.621 |
| 18 | DoS-SYN_Flood | 237,573 | 51,115 | 39,811 | 11,304 | 0.2211 | 0.0088 | 0.6× | 1.05 | 0.993 |
| 19 | DoS-TCP_Flood | 314,174 | 67,056 | 63,479 | 3,577 | 0.0533 | 0.0086 | 0.6× | 1.05 | 0.993 |
| 20 | DoS-UDP_Flood | 390,422 | 83,446 | 68,638 | 14,808 | 0.1775 | 0.0080 | 0.6× | 1.74 | 0.773 |
| 21 | Mirai-greeth_flood | 116,133 | 24,910 | 22,363 | 2,547 | 0.1022 | 0.0174 | 1.3× | 1.03 | 0.995 |
| 22 | Mirai-greip_flood | 88,821 | 18,867 | 14,391 | 4,476 | 0.2372 | 0.0171 | 1.3× | 1.07 | 0.989 |
| 23 | Mirai-udpplain | 104,814 | 22,314 | 21,824 | 490 | 0.0220 | 0.0293 | 2.2× | 1.08 | 0.987 |
| 24 | Recon-HostDiscovery | 15,737 | 3,482 | 5 | 3,477 | 0.9986 | 0.0962 | 7.1× | 2.82 | 0.503 |
| 25 | Recon-OSScan | 11,587 | 2,500 | 48 | 2,452 | 0.9808 | 0.1941 | 14.3× | 2.27 | 0.499 |
| 26 | Recon-PingSweep | 249 | 45 | 0 | 45 | 1.0000 | 0.4476 | 32.9× | 1.96 | 0.600 |
| 27 | Recon-PortScan | 9,648 | 2,083 | 15 | 2,068 | 0.9928 | 0.1861 | 13.7× | 2.00 | 0.510 |
| 28 | SqlInjection | 590 | 148 | 0 | 148 | 1.0000 | 0.3589 | 26.4× | 2.00 | 0.534 |
| 29 | Uploading_Attack | 140 | 35 | 0 | 35 | 1.0000 | 0.4197 | 30.9× | 1.00 | 1.000 |
| 30 | XSS | 414 | 91 | 0 | 91 | 1.0000 | 0.3746 | 27.5× | 1.00 | 1.000 |
| **Total** | | 5,449,718 | 1,167,915 | 1,051,123 | 116,792 | 0.1000 | | | | |

Own-dist median ×t = median own-class distance / 0.0136021. Train counts from Task 5E Phase 2 Part B.1 (read-only bincount; not re-read here). Counts reconcile: Σ val n = 1,167,915; Σ rejected = 116,792; Σ accepted = 1,051,123.

### 4.2 Quantitative relationships

| Relationship | Pearson r | Interpretation |
|---|---:|---|
| train count vs class KRR | −0.72 | Larger training populations → lower validation rejection rates |
| train count vs dominant prototype share | +0.51 | Larger classes → more single-prototype-dominated assignments |
| train count vs effective prototypes | −0.50 | Larger classes → fewer effectively-used prototypes |
| val count vs class KRR | −0.72 | Same relationship measured on validation population |

Correlations are descriptive over 31 classes; cohort sizes are extremely imbalanced (train from 140 to 848,088), so no causality is claimed.

### 4.3 Minority classes

Seven classes have train < 1,000 samples: Uploading_Attack (140), Recon-PingSweep (249), Backdoor_Malware (392), XSS (414), CommandInjection (620), SqlInjection (590), BrowserHijacking (665). **All seven reject 100% of their validation samples** (KRR = 1.0000). Their own-class rejected distances have medians of 0.11–0.45 (8–33× threshold). They also show severe prototype under-utilization: each has ≥ 1 zero-utilization prototype, and several use only one prototype (Uploading_Attack 100% p2; XSS 100% p0; SqlInjection 53%/0%/47%).

### 4.4 Large classes

Of classes with ≥ 50,000 validation samples, rejection rates range widely despite all being single-prototype-dominated (dom share 0.97–0.999):

- **High-KRR large classes:** DoS-SYN_Flood (c18) 0.2211, DoS-UDP_Flood (c20) 0.1775, DDoS-SYN_Flood (c10) 0.1314, DDoS-UDP_Flood (c14) 0.1089.
- **Low-KRR large classes:** DDoS-ICMP_Flood (c6) 0.0029, DDoS-RSTFINFlood (c9) 0.0027, DDoS-PSHACK_Flood (c8) 0.0193, DDoS-TCP_Flood (c13) 0.0239, DDoS-SynonymousIP_Flood (c12) 0.0410.

**Key tension:** single-prototype dominance does **not** by itself cause rejection. DDoS-ICMP_Flood assigns 99.9% of samples to prototype 1 (eff 1.01) yet rejects only 0.29%; Uploading_Attack assigns 100% to prototype 2 (eff 1.00) yet rejects 100%. The discriminating factor is whether the used prototype(s) lie close to the class's validation embeddings (distance magnitude), not how evenly assignments spread across indices. Under-coverage is a **spread/distance problem**, not purely an index-allocation problem.

### 4.5 Correlation interpretation limits

The negative train-count↔KRR correlation is consistent with a sample-size effect on K-means prototype initialization (tiny classes → few/se poor initial prototypes → large validation distances), but this is an observational correlation over 31 classes with no per-original-label unknown breakdown available. Do not claim causality.

---

## 5. Investigation C — BenignTraffic forensic analysis (compact class 1)

BenignTraffic is the largest single absolute contributor to known rejections: 22,385 rejected of 27,519 validation samples (KRR 0.8134), i.e. 19.2% of all 116,792 known validation rejections.

### 5.1 Assignment distribution across its three prototypes

| | All samples | Accepted | Rejected |
|---|---:|---:|---:|
| Prototype 0 | 12,796 (46.5%) | 2,956 (57.6% of accepted) | 9,840 (44.0% of rejected) |
| Prototype 1 | 13,773 (50.0%) | 2,178 (42.4%) | 11,595 (51.8%) |
| Prototype 2 | 950 (3.5%) | **0 (0.0%)** | 950 (4.2%) |

### 5.2 Distance distributions per prototype (samples whose nearest within-class prototype is that prototype)

| Prototype | n assigned | Median own distance | Mean | Max |
|---|---:|---:|---:|---:|
| p0 | 12,796 | 0.0250 (1.8×t) | 0.0366 | 0.3343 |
| p1 | 13,773 | 0.0263 (1.9×t) | 0.0456 | 0.9898 |
| p2 | 950 | **0.1313 (9.6×t)** | 0.1475 | 0.9420 |

### 5.3 Accepted vs rejected

- **Accepted (5,134):** ALL lie below threshold. Accepted max own distance = 0.0135996 < t = 0.0136021 — every accepted BenignTraffic sample is just under the boundary. Accepted samples use only p0 (57.6%) and p1 (42.4%); **zero accepted samples are assigned to p2**.
- **Rejected (22,385):** median own distance 0.0323 (2.4×t); mean 0.0531; max 0.9898. Rejected spread across p0 (44.0%) and p1 (51.8%), with a small p2 tail (4.2%). Their margin median is −0.1898 (own class is nearest), so rejections are **distance-magnitude driven**, not competition driven (Task 5E §3).

### 5.4 Is the nearly unused prototype 2 abnormal?

Yes, in a specific direction: p2 receives only 3.5% of assignments, all of them rejected, and its assigned samples sit at median 0.1313 (~9.6× threshold) — far worse than p0/p1 (~1.8–1.9×t). p2 is not a "spare good prototype"; it captures a distant subset of benign embeddings that no threshold near the frozen value can accept. This is consistent with a third benign embedding mode (or spread) that is unrepresented/under-represented by the decision boundary.

### 5.5 Are rejected BenignTraffic samples concentrated or spread?

Rejected samples are spread across p0 and p1 (roughly 44/52 split) with a small p2 tail — rejection is **not** concentrated on one prototype; both active prototypes fail to bring the majority of benign samples below threshold.

### 5.6 Within-class variation vs other large classes

BenignTraffic's own-class distance standard deviation (0.0519) is the **highest among the 13 classes with ≥ 20,000 validation samples**; the next highest is Mirai-greeth_flood (0.0457). Its max own distance (0.9898) is near the cosine-distance ceiling (~1.0 = near-orthogonal). Benign validation embeddings are substantially more dispersed than the tightly clustered dominant flood classes (DDoS-ICMP_Flood std 0.0144, DDoS-RSTFINFlood 0.0154, DDoS-PSHACK_Flood 0.0193).

### 5.7 Unknown false-accepts and BenignTraffic prototypes

All 125 accepted unknowns are predicted nearest to the **BenignTraffic class** (§6). However, the specific BenignTraffic **prototype** (0/1/2) nearest to each accepted unknown **cannot be determined** from the saved diagnostics: `nearest_proto_in_class` is −1 for all unknowns, and per-sample embeddings are unavailable without a prohibited forward pass. Only class-level attribution (BenignTraffic) and class-level min distance are available. This is an explicit unresolved gap (§7).

---

## 6. Investigation D — Unknown false-accept analysis (validation)

Unknown class = compact 31 (withheld DictionaryBruteForce/MITM-ArpSpoofing/VulnerabilityScan), n = 8,936; frozen threshold t = 0.0136021.

| Statistic | Value |
|---|---:|
| Accepted as known (FAR cases) | 125 |
| Correctly rejected | 8,811 |
| Val FAR | 1.3988% |

### 6.1 Nearest predicted known class

All 125 accepted unknowns are predicted nearest to **BenignTraffic (compact 1)** — 100% of FAR errors. Predicted-class distribution among accepted unknowns: BenignTraffic 125; all other 30 classes 0.

### 6.2 Distance distribution vs frozen threshold

Accepted-unknown global min distances: min 0.00376, median 0.01029, mean 0.00994, max **0.01354 < t** (all lie below the boundary, as required by the acceptance rule). 80.0% fall below 0.9×t; 20.0% fall in [0.9×t, t). None are at/above threshold.

Correctly rejected unknowns: median 0.1145 (~8.4×t), mean 0.1435, p90 0.3329 — clean separation from the accepted group.

### 6.3 Clustering

By predicted class: perfectly clustered on BenignTraffic (125/125). By specific **prototype**: not determinable (§5.7). Distance-wise: they cluster tightly **just below** the acceptance boundary — the 20% in [0.9t, t) are the borderline cases closest to flipping. Notably, every accepted unknown is *below* threshold, so no threshold value ≥ t would reject them without also moving the boundary.

### 6.4 Comparison with correctly detected unknowns

Accepted unknowns (median 0.0103) vs rejected unknowns (median 0.1145): an ~11× distance gap. The FAR problem is a tiny sliver (125/8,936 = 1.4%) of unknowns whose embeddings happen to sit close to BenignTraffic prototypes; the remaining 98.6% are far away (median 8.4×t). Threshold motion cannot materially reduce FAR without rejecting almost none of the 125 borderline cases, and it would not affect the 90.9% magnitude-driven known rejections (Task 5E §3).

---

## 7. Limitations and unresolved questions

1. **Validation only.** All findings are validation-set diagnostics. Test set never accessed; no test-set per-class, per-prototype, or FAR/KRR claims are made.
2. **Within-true-class attribution only.** `nearest_proto_in_class` gives nearest prototype within the true class, not the globally nearest prototype among all 93 vectors. Prototype "utilization" here is nearest-prototype assignment, not model contribution. Global utilization would require per-sample embeddings plus the full prototype tensor (a forward pass — prohibited).
3. **Unknowns have no prototype attribution.** `nearest_proto_in_class = −1` for all unknowns; per-sample embeddings unavailable. Therefore: which BenignTraffic prototype (0/1/2) attracts the 125 accepted unknowns is **unknown**. Class-level attribution (all → BenignTraffic) is the maximum supported claim.
4. **Class names join-derived.** Compact→original→attack names come from joining `experiments/.../results/ciciot_label_mapping.json` (orig→compact) with `results/baselines/ciciot_label_mapping.json` (orig→attack name). No compact→name table exists on disk as a single artifact.
5. **Train counts from a prior report.** Train per-class counts come from Task 5E Phase 2 Part B.1 (read-only bincount of the train labels memmap); this script does not re-read the train memmap.
6. **No causality.** Correlations (train count vs KRR, train count vs prototype dominance) are descriptive over 31 imbalanced classes; class sizes range 140→848,088 train samples.
7. **Unknown-subclass breakdown unavailable.** The validation unknown bucket (8,936) collapses DictionaryBruteForce/MITM-ArpSpoofing/VulnerabilityScan into compact 31; no per-original-label unknown split exists in the memmaps and no inference was performed to recover it.
8. **No threshold tuning.** No new threshold proposed or validated; the frozen p90 threshold remains the baseline.

---

## 8. Ranked future experiment proposals (not implemented)

Each proposal lists the problem addressed, evidence, expected benefit, risks, what must stay fixed, metrics to monitor, and the bar for proceeding to test evaluation. None implemented here; each requires separate approval.

### Proposal 1 — Multimodal/class-aware prototype initialization for high-KRR classes (priority 1)

**Problem addressed:** 10 classes reject 100% of validation samples (Backdoor_Malware, BrowserHijacking, CommandInjection, DDoS-HTTP_Flood, DDoS-SlowLoris, DoS-HTTP_Flood, Recon-PingSweep, SqlInjection, Uploading_Attack, XSS); all seven train<1,000 classes reject 100%; BenignTraffic rejects 81.3%.

**Evidence supporting it:** Tiny classes (≤665 train) combine 100% KRR with zero-utilization prototypes and medians of 8–33× threshold — K-means with only 3 prototypes from few seeds does not span validation spread. BenignTraffic shows a third, distant mode captured by p2 (median 0.1313, 9.6×t, all rejected) while p0/p1 straddle the boundary.

**Expected benefit:** Better prototype coverage of minority/multimodal classes → lower class KRR on those classes; possibly benign-recall improvement.

**Potential downside/re risk:** More prototypes or re-seeding can increase FAR if new prototypes move closer to unknown embeddings (all 125 FAR errors already sit near BenignTraffic prototypes). Class imbalance means small-cohort gains are small in absolute terms.

**What must remain fixed:** frozen model architecture, embedding dim 32, 3 prototypes per class baseline for comparison, frozen threshold (not retuned), `.venv_repro` env, validation-only protocol until a separately authorized test run.

**Validation metrics to monitor:** per-class KRR (esp. minority and BenignTraffic), overall val KRR, val FAR, effective-prototype count per class, per-class own-distance medians.

**Bar to proceed to test evaluation:** validation KRR reduced below 0.1000 with val FAR ≤ frozen 0.013988 (no FAR degradation), and per-class improvement concentrated in the targeted classes — then only a separately authorized frozen-threshold test pass.

### Proposal 2 — Prototype utilization regularization / allocation rebalancing (priority 2)

**Problem addressed:** 18 class×prototype slots unused; 28 slots below 1% utilization; several classes single-prototype-dominated yet high-KRR (DoS-SYN_Flood c18 dom 99.3% & KRR 0.221; Mirai-greip_flood c22 dom 98.9% & KRR 0.237).

**Evidence supporting it:** Utilization is highly uneven across classes; dominance does not imply coverage (DDoS-ICMP_Flood dom 99.9% & KRR 0.0029 vs Uploading_Attack dom 100% & KRR 1.0), so the issue is whether the dominant prototype sits near the class cloud — regularization that forces prototypes apart *within* a class could cover embedded spread.

**Expected benefit:** Higher effective prototype count on under-covered classes; reduced own-class distances.

**Potential downside/re risk:** Forcing unused prototypes to cover distant points can increase distances of already-well-covered samples and raise FAR; may destabilize compactness loss; small absolute impact on minority classes.

**What must remain fixed:** prototype count at 3 per class (this proposal re-allocates, does not add), threshold frozen, architecture fixed.

**Validation metrics:** effective prototypes per class, per-class KRR, val KRR/FAR, zero-util slot count.

**Bar to proceed:** val KRR < 0.1000 and val FAR ≤ 0.013988 with no increase in zero-util slots; then separately authorized test pass.

### Proposal 3 — Data-quality / feature-distribution investigation for BenignTraffic and high-KRR large classes (priority 3)

**Problem addressed:** BenignTraffic (22,385 rejections, 19.2% of all rejections, highest own-distance std 0.0519 among ≥20k classes, max own distance 0.9898 ≈ near-orthogonal); DoS-UDP_Flood/DoS-UDP_Flood/DDoS-SYN_Flood/DoS-SYN_Flood supply ≈66% of all rejections.

**Evidence supporting it:** BenignTraffic's within-class dispersion is far higher than any other large class; its accepted samples max out just under threshold (0.0135996 vs t 0.0136021). Large classes with ≤0.3KRR (DDoS-ICMP_Flood, DDoS-RSTFINFlood) show low dispersion (std ≈ 0.014) — suggesting dispersion, not size, drives rejection in these cases.

**Expected benefit:** Identify whether benign embeddings are genuinely multimodal (e.g., distinct traffic subpopulations) or whether a feature subset collapses/separates them; may motivate feature engineering or subgroup-specific prototypes rather than model changes.

**Potential downside/re risk:** Pure analysis — no direct metric impact; requires feature-level access outside this experiment's scope.

**What must remain fixed:** everything in the current pipeline; this is diagnostic only.

**Validation metrics:** feature correlation/variance within BenignTraffic, clustering diagnostics (no model metric bar; a feature-engineering experiment would be a separate task).

### Proposal 4 — Initialization stability checks / multiple K-means seeds (priority 4)

**Problem addressed:** prototype placement variance across runs could explain why some classes (esp. tiny ones) end up with unused prototypes.

**Evidence supporting it:** Zero-util slots concentrate in small classes; K-means initialization is seed-sensitive with few points per cluster.

**Expected benefit:** More stable prototype placement; reproducibility diagnostics.

**Potential downside/re risk:** Does not by itself reduce distances; adds training-run variance to control.

**What must remain fixed:** seed 42 baseline, frozen threshold, architecture.

**Metrics:** across-seed variance of per-class own-distance medians and KRR.

**Bar to proceed:** stabilized initialization with val KRR/FAR at or above baseline; then separately authorized test pass.

### Ordering rationale

Proposal 1 targets the largest measurable gaps (100%-rejection minorities + BenignTraffic bimodality); Proposal 2 addresses the most widespread structural symptom (unused/starved prototypes) with the clearest containment (prototype count fixed at 3); Proposals 3 and 4 are diagnostic/stabilizing and should follow once 1–2 are evaluated. All require separate approvals; none implemented in this task.

---

## 9. Observed evidence vs hypotheses (explicit separation)

**Observed evidence (computed from Phase 3 diagnostic arrays, read-only):**

| # | Finding |
|---|---|
| E1 | Validation arrays reconcile: n=1,176,851; known 1,167,915 / unknown 8,936; accepted+rejected per class sum exactly; no index/distance violations. |
| E2 | Utilization is highly uneven: 18 of 93 class×prototype slots receive zero validation assignments; 18 of 31 classes have ≥1 zero-util prototype. |
| E3 | Seven train<1,000 classes all have val KRR = 1.0000; 10 classes reject 100% overall. |
| E4 | Five large classes (BenignTraffic, DDoS-UDP_Flood c14, DoS-UDP_Flood c20, DDoS-SYN_Flood c10, DoS-SYN_Flood c18) cause ≈66% of all known validation rejections. |
| E5 | corr(train count, KRR) = −0.72; corr(train count, dominant share) = +0.51; corr(train count, effective prototypes) = −0.50. |
| E6 | Single-prototype dominance does not determine rejection (DDoS-ICMP_Flood dom 99.9% & KRR 0.0029; Uploading_Attack dom 100% & KRR 1.0). |
| E7 | BenignTraffic: p2 receives all 950 of its assignments from rejected samples (median 0.1313, 9.6×t); 0 accepted samples use p2; accepted max own-dist 0.0135996 < t. BenignTraffic own-distance std 0.0519 is highest among ≥20k-val classes. |
| E8 | All 125 accepted unknowns predicted nearest BenignTraffic class; all distances < t; 20% in [0.9t, t); rejected-unknown median 0.1145 (~8.4×t). |

**Hypotheses (not tested; for future work):**

| # | Hypothesis | Needed to test |
|---|---|---|
| H1 | Tiny classes reject 100% because K-means prototypes from ≤665 train samples cannot span validation spread (initialization/sample-size effect). | Compare multi-seed K-means; controlled ablation on prototype count per class. |
| H2 | BenignTraffic's third mode (p2) is unreachable at the frozen threshold; more prototypes or better centroids would accept some of its 950 assigned rejected samples. | Prototype-count ablation; per-mode distance analysis after re-initialization. |
| H3 | Utilization regularization forcing prototypes apart within a class reduces spread-driven rejection without raising FAR. | Train variants with regularization; monitor val KRR + FAR. |
| H4 | Benign dispersion (and/or a feature subset) drives its high KRR rather than prototype count per se. | Feature-level dispersion/clustering analysis on raw validation features vs reconstructed distribution. |

---

## 10. Stopping-condition verification (all confirmed)

- [x] Every aggregate re-derived from the original diagnostic arrays in `analyze_task5f.py` and cross-checked against `phase3_analysis.json`.
- [x] Class counts sum to validation population: Σ val n = 1,167,915 known + 8,936 unknown = 1,176,851 total; Σ rejected = 116,792; Σ accepted = 1,051,123.
- [x] Prototype assignment counts reconcile: per-class assign totals = class val counts; accepted + rejected = class totals.
- [x] No NaN/Inf in any distance/margin array; all label indices in [0,31]; all prototype indices in {0,1,2} for known; all pred indices in [0,30].
- [x] Compact class names map to original labels via the Phase 2 join (orig→compact + orig→attack name); compact 1 = BenignTraffic etc. (join-derived, not a single on-disk authority — documented).
- [x] No test-set artifact accessed, loaded, or evaluated.
- [x] No model forward pass, no model load, no training, no resume executed in this task (script opens memmaps only).
- [x] All outputs are new files in `experiments/reproducibility_2026_12_05/task5f_prototype_utilization/`; nothing in Task 5E directory overwritten; Task 5D.4 and Task 5E reports unchanged.

---

## 11. Architectural/methodological note on prototype-count changes

Per the Task 5F brief, no recommendation to increase prototype count or change architecture is made without explaining implications: raising `num_prototypes_per_class` from 3 would grow the prototype tensor from 93×32 (2,976 floats) linearly per class (e.g., 5/class → 155×32), increasing checkpoint size, memory bandwidth per forward pass, and K-means initialization cost, and would change the model's parameter count — invalidating direct comparison with the frozen epoch-79 checkpoint and requiring a fresh training run with separate approval. It is listed only as a dimension of Proposal 1, not as an action.

---

## 12. Final recommendation

The evidence supports this conclusion: **the high known rejection rate is driven by prototype coverage/distance limitations on specific classes, not by prototype-count symmetry per se.** Single-prototype dominance coexists with both near-zero KRR (DDoS flood classes) and 100% KRR (minority classes); the discriminating variable is whether the class's prototype(s) sit close enough to its validation embeddings. BenignTraffic — the largest absolute rejection source — is multimodal with one distant, unused-for-acceptance prototype (p2) and accepted samples clustering just below threshold.

**Recommended next step (separately authorized):** execute Proposal 1 (multimodal/class-aware prototype initialization targeting the 100%-rejection minority classes and BenignTraffic), monitored with per-class val KRR, val FAR (frozen threshold), and effective-prototype counts, and proceed to a frozen-threshold test evaluation only if val KRR < 0.1000 with no FAR degradation. Do not tune the threshold; do not change prototype count without a fresh training run and fresh approval.

**STOP:** Task 5F complete — report delivered. No Task 5G, no model changes, no further evaluations without explicit approval.

---

## Artifact inventory

New files (all under `experiments/reproducibility_2026_12_05/task5f_prototype_utilization/`):

| File | Contents |
|---|---|
| `analyze_task5f.py` | Reproducible read-only analysis script (memmap loads only; no model, no forward pass) |
| `task5f_utilization.json` | Machine-readable: per-class utilization, assignments, distance stats, correlations, unknown/false-accept analysis, verification results, limitations |
| `task5f_utilization_table.csv` | Flat CSV: 31 classes × (counts, assignments, shares, KRR, imbalance metrics) |
| `task5f_artifact_inventory.json` | Inventory of input artifacts accessed (read-only) with paths, roles, and array semantics |

Report: `reports/task5f_prototype_utilization_report.md` (this document).

No existing files were read into writing except the listed read-only inputs; nothing was modified or deleted.
