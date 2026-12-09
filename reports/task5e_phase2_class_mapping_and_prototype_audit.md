# Task 5E Phase 2 — Class Mapping and Prototype Artifact Audit

**Task:** 5E — False Positive and Threshold Forensic Analysis (ProtoIDS open-set IDS)  
**Phase:** 2 — Class-mapping resolution + class-distribution audit + prototype-artifact audit  
**Status:** COMPLETE  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)  
**Restrictions observed:** No training, no test-set inference, no validation inference, no threshold calculations/changes, no source-code modifications, no checkpoint/prototype modifications, no changes to existing artifacts.

Prior reports: `reports/task5e_phase0_artifact_inventory.md`, `reports/task5e_phase1_threshold_forensics.md`.

---

## Part A — Compact class identities (resolved)

### A.1 The two label-mapping artifacts

Two distinct label mappings exist on disk:

| File | Format | Content |
|---|---|---|
| `results/baselines/ciciot_label_mapping.json` | `{"multiclass": {"label_to_int": {...}, "int_to_label": {...}, "classes": [...]}, "binary": {...}}` | 34 original classes: **attack label → original encoded index** and reverse. This is the source of CICIoT23 attack names. |
| `experiments/reproducibility_2026_12_05/results/ciciot_label_mapping.json` | flat `{"0": 0, ..., "16": 16, "18": 17, ..., "31": 29, "33": 30}` | 31 entries: **original encoded index → compact class index** used during training/inference. |

**Resolution of the Phase 0 vs Phase 1 discrepancy:** Phase 0 found only the flat experiments mapping (original→compact) and reported class names unavailable on disk; Phase 1 inherited that gap. The attack names *are* available — in the baseline mapping at workspace-root `results/baselines/ciciot_label_mapping.json`, which was not consulted in Phase 1. Joining the two resolves compact → original → attack label for all 31 known classes.

### A.2 How compact indices are derived (confirmed from source)

`src/protoids/dataset.py` `create_data_loaders()` (open-set path):
- Withheld original classes removed: **17 (DictionaryBruteForce), 22 (MITM-ArpSpoofing), 32 (VulnerabilityScan)**.
- `known_labels_set` = original indices seen in training after withholding.
- `sorted_known_labels = sorted(known_labels_set)` → `new_label_to_int[orig] = enumerate position`.
- So **compact class index = rank among sorted known original labels**. Withheld originals are mapped to `unknown_class_index = 31` in val/test (train has zero unknowns).

Tested against the flat mapping (e.g. orig 18→compact 17, orig 24→compact 22, orig 33→compact 30) — fully consistent.

### A.3 Complete 31-class mapping table (confirmed)

| Compact | Original encoded | CICIoT23 attack label | Withheld (→unknown 31)? |
|---:|---:|---|---|
| 0 | 0 | Backdoor_Malware | No |
| 1 | 1 | BenignTraffic | No |
| 2 | 2 | BrowserHijacking | No |
| 3 | 3 | CommandInjection | No |
| 4 | 4 | DDoS-ACK_Fragmentation | No |
| 5 | 5 | DDoS-HTTP_Flood | No |
| 6 | 6 | DDoS-ICMP_Flood | No |
| 7 | 7 | DDoS-ICMP_Fragmentation | No |
| 8 | 8 | DDoS-PSHACK_Flood | No |
| 9 | 9 | DDoS-RSTFINFlood | No |
| 10 | 10 | DDoS-SYN_Flood | No |
| 11 | 11 | DDoS-SlowLoris | No |
| 12 | 12 | DDoS-SynonymousIP_Flood | No |
| 13 | 13 | DDoS-TCP_Flood | No |
| 14 | 14 | DDoS-UDP_Flood | No |
| 15 | 15 | DDoS-UDP_Fragmentation | No |
| 16 | 16 | DNS_Spoofing | No |
| 17 | 18 | DoS-HTTP_Flood | No |
| 18 | 19 | DoS-SYN_Flood | No |
| 19 | 20 | DoS-TCP_Flood | No |
| 20 | 21 | DoS-UDP_Flood | No |
| 21 | 23 | Mirai-greeth_flood | No |
| 22 | 24 | Mirai-greip_flood | No |
| 23 | 25 | Mirai-udpplain | No |
| 24 | 26 | Recon-HostDiscovery | No |
| 25 | 27 | Recon-OSScan | No |
| 26 | 28 | Recon-PingSweep | No |
| 27 | 29 | Recon-PortScan | No |
| 28 | 30 | SqlInjection | No |
| 29 | 31 | Uploading_Attack | No |
| 30 | 33 | XSS | No |
| **31** | **{17, 22, 32}** | **{DictionaryBruteForce, MITM-ArpSpoofing, VulnerabilityScan}** | **Yes — UNKNOWN** |

Classes are 0-indexed compact; prototype group `c` occupies rows `[3c, 3c+3)` of the prototype tensor.

**Unresolved:** no artifact stores a compact-index → attack-name table directly; the table above is produced by joining the baseline mapping with the flat experiments mapping, both of which exist on disk and are internally consistent. No assumption of index equality across mappings was made — the join was derived empirically from the two files.

---

## Part B — Class distribution audit (Task 5B labels only, no inference)

Computed by `np.bincount` over the existing memmap label files (train/validation/test labels.dat) — read-only, no model forward pass.

Counts confirmed against Task 5B verified totals: train 5,449,718 (0 unknown), validation 1,176,851 (8,936 unknown), test 1,176,851 (9,072 unknown).

### B.1 Full per-class table

| Compact | Attack label | Train count | % of known train | Val count | Test count | Val rejected (≥t) | Val KRR |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Backdoor_Malware | 392 | 0.007% | 93 | 89 | 93 | 1.000000 |
| 1 | BenignTraffic | 129,538 | 2.377% | 27,519 | 27,709 | 22,385 | 0.813438 |
| 2 | BrowserHijacking | 665 | 0.012% | 158 | 134 | 158 | 1.000000 |
| 3 | CommandInjection | 620 | 0.011% | 132 | 119 | 132 | 1.000000 |
| 4 | DDoS-ACK_Fragmentation | 33,581 | 0.616% | 7,194 | 7,292 | 1,232 | 0.171254 |
| 5 | DDoS-HTTP_Flood | 3,371 | 0.062% | 706 | 709 | 706 | 1.000000 |
| 6 | DDoS-ICMP_Flood | 848,088 | 15.562% | 182,011 | 180,447 | 533 | 0.002928 |
| 7 | DDoS-ICMP_Fragmentation | 53,046 | 0.973% | 11,430 | 11,402 | 497 | 0.043482 |
| 8 | DDoS-PSHACK_Flood | 481,254 | 8.831% | 102,985 | 103,326 | 1,987 | 0.019294 |
| 9 | DDoS-RSTFINFlood | 475,441 | 8.724% | 101,563 | 101,819 | 278 | 0.002737 |
| 10 | DDoS-SYN_Flood | 478,653 | 8.783% | 102,644 | 102,208 | 13,484 | 0.131367 |
| 11 | DDoS-SlowLoris | 2,757 | 0.051% | 620 | 622 | 620 | 1.000000 |
| 12 | DDoS-SynonymousIP_Flood | 422,083 | 7.745% | 90,795 | 90,480 | 3,720 | 0.040971 |
| 13 | DDoS-TCP_Flood | 528,499 | 9.698% | 113,888 | 113,735 | 2,725 | 0.023927 |
| 14 | DDoS-UDP_Flood | 637,558 | 11.699% | 136,466 | 136,717 | 14,855 | 0.108855 |
| 15 | DDoS-UDP_Fragmentation | 34,169 | 0.627% | 7,221 | 7,224 | 1,522 | 0.210774 |
| 16 | DNS_Spoofing | 21,214 | 0.389% | 4,565 | 4,570 | 4,514 | 0.988828 |
| 17 | DoS-HTTP_Flood | 8,487 | 0.156% | 1,833 | 1,805 | 1,833 | 1.000000 |
| 18 | DoS-SYN_Flood | 237,573 | 4.359% | 51,115 | 51,116 | 11,304 | 0.221148 |
| 19 | DoS-TCP_Flood | 314,174 | 5.765% | 67,056 | 67,697 | 3,577 | 0.053343 |
| 20 | DoS-UDP_Flood | 390,422 | 7.164% | 83,446 | 83,627 | 14,808 | 0.177456 |
| 21 | Mirai-greeth_flood | 116,133 | 2.131% | 24,910 | 24,934 | 2,547 | 0.102248 |
| 22 | Mirai-greip_flood | 88,821 | 1.630% | 18,867 | 19,279 | 4,476 | 0.237240 |
| 23 | Mirai-udpplain | 104,814 | 1.923% | 22,314 | 22,536 | 490 | 0.021959 |
| 24 | Recon-HostDiscovery | 15,737 | 0.289% | 3,482 | 3,331 | 3,477 | 0.998564 |
| 25 | Recon-OSScan | 11,587 | 0.213% | 2,500 | 2,433 | 2,452 | 0.980800 |
| 26 | Recon-PingSweep | 249 | 0.005% | 45 | 53 | 45 | 1.000000 |
| 27 | Recon-PortScan | 9,648 | 0.177% | 2,083 | 2,082 | 2,068 | 0.992799 |
| 28 | SqlInjection | 590 | 0.011% | 148 | 148 | 148 | 1.000000 |
| 29 | Uploading_Attack | 140 | 0.003% | 35 | 33 | 35 | 1.000000 |
| 30 | XSS | 414 | 0.008% | 91 | 103 | 91 | 1.000000 |
| 31 | UNKNOWN (withheld {17,22,32}) | 0 | — | 8,936 | 9,072 | — | — |

Val rejection counts/rates are carried forward from Phase 1 (one validation forward pass over the frozen model); no new inference was performed for this report.

### B.2 Minority classes (train < 1,000)

| Compact | Attack label | Train count | % of known train | Val KRR |
|---:|---|---:|---:|---:|
| 29 | Uploading_Attack | 140 | 0.003% | 1.000000 |
| 26 | Recon-PingSweep | 249 | 0.005% | 1.000000 |
| 0 | Backdoor_Malware | 392 | 0.007% | 1.000000 |
| 30 | XSS | 414 | 0.008% | 1.000000 |
| 28 | SqlInjection | 590 | 0.011% | 1.000000 |
| 3 | CommandInjection | 620 | 0.011% | 1.000000 |
| 2 | BrowserHijacking | 665 | 0.012% | 1.000000 |

**All seven minority classes reject 100% of their validation samples.** Every class with train ≤ 665 has val KRR = 1.0. Three classes with train 1,400–3,371 (DDoS-HTTP_Flood 3,371, DDoS-SlowLoris 2,757) also reject 100%.

### B.3 Frequency vs rejection rate — observations

- **Strong minority → 100% rejection relationship:** classes with tiny train populations (≤ 665 samples) are rejected wholesale on validation. With only 3 K-means prototypes initialized from very few training embeddings and compactness loss (λ=0.1), these prototypes do not span the validation embedding spread of their class. This is prototype under-coverage, not threshold miscalibration.
- **Not all rejected volume comes from minorities:** the largest absolute known-rejection contributors on validation are mid/large classes — BenignTraffic (compact 1; 22,385 rejected, KRR 0.813), DDoS-UDP_Flood (compact 14; 14,855 rejected, KRR 0.109), DoS-UDP_Flood (compact 20; 14,808 rejected, KRR 0.177), DDoS-SYN_Flood (compact 10; 13,484 rejected, KRR 0.131), DoS-SYN_Flood (compact 18; 11,304 rejected, KRR 0.221). These five alone account for ≈ 77,000 of 116,792 validation known rejections (~66%).
- **Highest KRR among large classes (≥10k val samples):** DoS-SYN_Flood (0.221), Mirai-greip_flood (0.237), DDoS-UDP_Fragmentation (0.211), DoS-UDP_Flood (0.177), DDoS-SYN_Flood compact 10 (0.131), DDoS-UDP_Flood compact 14 (0.109), Mirai-greeth_flood (0.102).
- **Lowest KRR among large classes:** DDoS-ICMP_Flood (0.0029), DDoS-RSTFINFlood (0.0027), DDoS-PSHACK_Flood (0.019) — the dominant DDoS flood classes are accepted at very high rates despite being the biggest training populations.

### B.4 Unknown class distribution

| Split | Unknown (compact 31) | Unknown sources (original labels) |
|---|---:|---|
| Train | 0 | none (withheld excluded from training) |
| Validation | 8,936 | DictionaryBruteForce(17) + MITM-ArpSpoofing(22) + VulnerabilityScan(32) |
| Test | 9,072 | same three classes |

Class-level original-label breakdown of the unknown bucket is **not available** from the memmaps (labels were collapsed to 31 during preprocessing) — an unresolved gap.

---

## Part C — Prototype artifact audit (epoch-79 checkpoint, read-only)

Inspected `experiments/reproducibility_2026_12_05/task5d3_fresh_31class_seed42/model/best_model.pth` (epoch 79, `best_val_loss` 0.028767704820127128) and standalone `model/prototypes.npy`. No modifications.

### C.1 Shape and class ordering — confirmed

| Item | Value | Expected | Status |
|---|---|---|---|
| `prototype_layer.prototypes` shape | (93, 32) | 31 known × 3 prototypes × 32 dims | PASS |
| dtype | float32 | float32 | PASS |
| Grouping by compact class | rows `[3c, 3c+3)` for class `c` | matches `initialize_prototypes` loop order | PASS |
| Class ordering | compact 0..30 in `new_label_to_int` rank order | consistent with label mapping join | PASS |
| No prototype for unknown class 31 | absent (93 not 96) | correct for open-set | PASS |

The prototype tensor ordering corresponds exactly to the training label mapping (compact = sorted-known rank), and prototype group c belongs to compact class c in all downstream code (`prototype_layer.forward` reshapes to `(batch, num_classes, num_prototypes_per_class)` with `num_classes = 31`).

### C.2 Normalization of saved prototypes — confirmed NOT unit-norm

Saved checkpoint prototypes are the raw learnable parameters:

- Row L2 norms: min 1.060, max 7.375, mean 4.315, std 1.426.
- **0 / 93 rows within 1e-3 of unit norm.**

This is expected behavior: L2 normalization is applied at forward time via `F.normalize(self.prototypes, p=2, dim=1)` in `prototype_layer.py`; the checkpoint stores unnormalized learnable parameters. Cosine distance `1 − z·p` is computed on normalized embeddings and normalized prototypes at inference. Not a defect; no modification warranted.

### C.3 Architecture configuration — confirmed consistent

From `protoids_args` embedded in the checkpoint:

| Config | Value | Derived / cross-check |
|---|---|---|
| input_dim | 41 | matches manifest retained_columns count |
| num_classes | 32 | 31 known + 1 unknown |
| embedding_dim | 32 | prototype column width |
| num_prototypes_per_class | 3 | 31 × 3 = 93 rows ✓ |
| dropout_rate | 0.2 | — |
| unknown_class_index | 31 | unknown bucket ✓ |
| training_config | lr 0.001, λ_compact 0.1 | matches audit |

`best_val_loss` (0.028767704820127128) equals the minimum in `training_history.json` at epoch 79 — checkpoint is the genuine best-val-loss model, not an arbitrary epoch.

### C.4 Checkpoint vs standalone prototypes.npy

| Comparison | Result |
|---|---|
| Standalone `prototypes.npy` shape | (93, 32), float32 |
| Identical to epoch-79 checkpoint prototypes? | **No** (max abs diff ≈ 0.100) |
| Explanation | `prototypes.npy` was saved at end of training from `model.pth` (final epoch 99); `best_model.pth` holds epoch-79 prototypes. They legitimately differ. Both exist on disk unmodified. |

Note for downstream forensic work: if prototype vectors are referenced, `best_model.pth` = epoch 79 (best val loss, used for 5D.4 evaluation); `prototypes.npy` = epoch 99 (final). They are not interchangeable.

---

## Part D — Report summary: confirmed vs unresolved

### Confirmed (verified from artifacts on disk, read-only)

1. **Class mapping:** compact 0–30 ↔ original encoded ↔ CICIoT23 attack label fully resolved by joining `results/baselines/ciciot_label_mapping.json` (attack names) with the flat experiments mapping (original→compact). Withheld originals 17/22/32 → unknown 31.
2. **Compact index derivation:** rank among sorted known original labels, per `dataset.py`; empirically matches the flat mapping.
3. **Class distribution:** full train/val/test counts per class obtained from memmap labels (no inference). Minority classes (<1,000 train) all show val KRR = 1.0; bulk of absolute rejection volume sits in 5 mid/large classes.
4. **Prototype tensor:** shape (93,32), grouped `[3c,3c+3)` by compact class, ordering matches label mapping, no unknown-class prototype, config self-consistent, epoch-79 best-val checkpoint.
5. **Prototype normalization:** saved rows are raw learnable parameters (norms 1.06–7.38); normalization happens in forward. Expected, not a defect.
6. **Epoch alignment:** standalone `prototypes.npy` (epoch 99) differs from checkpoint (epoch 79) by design.

### Unresolved (gaps; would require new approvals / new artifacts)

1. **Original-label breakdown of the unknown bucket:** memmap labels collapsed all three withheld classes to 31, so the validation/test unknown count (8,936 / 9,072) cannot be split among DictionaryBruteForce/MITM-ArpSpoofing/VulnerabilityScan from existing artifacts. Would require re-reading source CSVs or a preserved per-class unknown split (not present; no inference performed).
2. **Test-set per-class rejection rates:** Phase 1 per-class KRR is validation-only; test-set forward passes are prohibited under Task 5E restrictions. Compact-class test KRR is not available and was not computed.
3. **Per-class distances / prototype-responsibility analysis:** which prototype(s) of a rejected class are nearest, and per-sample distance attribution, are not stored and would require validation/test forward pass (not performed in Phase 2; Phase 1 did aggregate validation distances only).

---

## Restrictions statement

This phase performed:
- read-only reads of JSON/NPY/PTH/PyTorch checkpoint files,
- `np.bincount` over existing memmap label files (no inference),
- one torch checkpoint load for inspection (no forward pass, no modification).

It did **not**: train, resume, run any validation/test/inference forward pass, change any threshold, modify source, alter any checkpoint/prototype/label artifact, or create any artifact inside experiment/Task 5B paths. No temporary scripts remain on disk.
