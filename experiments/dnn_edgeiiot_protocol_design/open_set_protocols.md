# Task 6B Phase 4 — Class Taxonomy & Open-Set Protocols (DNN-EdgeIIoT)

**Status:** Design only — read-only. No splits or withholding performed.
**Source of truth:** Task 6A `class_distribution_type.csv` / `class_distribution_label.csv` + `dataset_schema_report.json`.

## 1. Verified class taxonomy (`Attack_type`)

| Class | Count | % of rows | Role in open-set design |
|---|---|---|---|
| Normal | 1,615,643 | 72.80% | Benign traffic; candidate known class |
| DDoS_UDP | 121,568 | 5.48% | Attack family; candidate known |
| DDoS_ICMP | 116,436 | 5.25% | Attack family; candidate known |
| SQL_injection | 51,203 | 2.31% | Attack family; candidate known |
| Password | 50,153 | 2.26% | Attack family; candidate known |
| Vulnerability_scanner | 50,110 | 2.26% | Attack family; candidate known |
| DDoS_TCP | 50,062 | 2.26% | Attack family; candidate known |
| DDoS_HTTP | 49,911 | 2.25% | Attack family; candidate known |
| Uploading | 37,634 | 1.70% | Attack family; candidate known/unknown |
| Backdoor | 24,862 | 1.12% | Attack family; candidate unknown (rare) |
| Port_Scanning | 22,564 | 1.02% | Attack family; candidate unknown (rare) |
| XSS | 15,915 | 0.72% | Attack family; candidate unknown (rare) |
| Ransomware | 10,925 | 0.49% | Attack family; candidate unknown (rare) |
| MITM | 1,214 | 0.05% | Attack family; too rare for reliable modeling |
| Fingerprinting | 1,001 | 0.05% | Attack family; too rare for reliable modeling |

`Attack_label == 0` ⟺ `Attack_type == "Normal"` exactly (1,615,643 rows). `Attack_label == 1` covers all 14 attack families (603,558 rows).

### Class imbalance
Severe: Normal is 72.8%; the five rarest families (Fingerprinting, MITM, Ransomware, XSS, Backdoor/Port_Scanning) are each ≤1.12%. MITM (1,214) and Fingerprinting (1,001) are so small that reliable prototype learning per class is doubtful without aggregation.

### Overlap considerations
- DDoS_UDP / DDoS_ICMP / DDoS_TCP / DDoS_HTTP are all denial-of-service families differing mainly in transport protocol; semantically related but distinct labels in the data — keep separate unless evidence shows the features cannot distinguish them.
- SQL_injection, XSS, Password, Uploading, Vulnerability_scanner are web-application attacks; potentially overlapping in network behavior (HTTP-mediated) but distinct labels — keep separate by default.
- Backdoor, Port_Scanning, Ransomware, MITM, Fingerprinting are distinct intrusion categories with low counts.
- `Normal` should be treated as a **known class** in Protocol A (the model must learn what benign looks like to reject attacks), consistent with ProtoIDS' known-vs-unknown framing.

## 2. Open-set principle for this dataset

The file contains **no unknown-class samples** — it is fully labeled closed-set data. Open-set unknowns must therefore be **manufactured by class withholding**: entire `Attack_type` families are held out of training and presented only in validation/test as the unknown class (ProtoIDS unknown index = N_known).

This is consistent with the CICIoT2023 ProtoIDS design (`withheld_classes`, `open_set=True` in `src/protoids/dataset.py`) and avoids inventing attack-family mappings.

## 3. Protocol A — Known Normal + known attacks + withheld attacks

### Design
- Train on `Normal` + a selected subset of attack families (known classes).
- Withhold one or more entire attack families from training; present them in validation and test as unknown.
- The model learns prototypes for known classes only; unknown detection uses the validation-calibrated threshold on min distance to known prototypes.

### Example composition (illustrative — withheld families to be chosen per Phase 4 guidance, not to optimize results)

| Partition | Known classes (train) | Unknown classes (val/test) |
|---|---|---|
| Training | Normal, DDoS_UDP, DDoS_ICMP, DDoS_TCP, DDoS_HTTP, SQL_injection, Password, Vulnerability_scanner, Uploading | — |
| Validation | Same 9 known (subset of train) | Backdoor, Port_Scanning, XSS, Ransomware (withheld) |
| Test | Same 9 known | Backdoor, Port_Scanning, XSS, Ransomware (withheld) |

### Specifications
| Item | Specification |
|---|---|
| Known classes | 9 (Normal + 8 attack families); N_known = 9, unknown index = 9 |
| Withheld classes | 4–5 attack families chosen for diversity (DDoS, web, brute-force, malware) — not chosen to make results look good |
| Training composition | Known-class samples only, sampled from the full file per future split design |
| Validation composition | Known-class samples (for threshold calibration + KRR) + withheld-family samples (for FAR) |
| Test composition | Same structure as validation, held out until final locked evaluation |
| Class imbalance risks | Normal dominates training (72.8%); rare withheld families (Fingerprinting 1,001, MITM 1,214) provide few unknown test samples → FAR estimates on those families have wide confidence intervals |
| Minimum sample-size considerations | Withheld families should have ≥ hundreds of samples in test to give a stable FAR; MITM/Fingerprinting (~1k each) are borderline — prefer withholding families with ≥5k samples (e.g. Backdoor 24,862, Port_Scanning 22,564, Uploading 37,634, Ransomware 10,925) for stable FAR |
| Reproducibility requirements | Fixed random seed; fixed withheld-class list recorded in manifest; feature set fixed before splitting; scaler fitted on known-train only; threshold calibrated on known-validation only |

### Why Protocol A
Matches ProtoIDS' core open-set contract: known classes have prototypes, unknowns are rejected by distance. Simple to explain, easy to audit, directly comparable to the CICIoT2023 Task 5M/5N evaluation pattern.

## 4. Protocol B — Multiple unknown attack families

### Design
- Train on `Normal` + a smaller core of attack families.
- Withhold **multiple** entire attack families (more than Protocol A) to assess whether ProtoIDS recognizes a broad variety of unseen attacks, including dissimilar families.

### Example composition (illustrative)

| Partition | Known classes (train) | Unknown classes (val/test) |
|---|---|---|
| Training | Normal, DDoS_UDP, DDoS_ICMP, SQL_injection, Password | — |
| Validation | Same 5 known | DDoS_TCP, DDoS_HTTP, Vulnerability_scanner, Uploading, Backdoor, Port_Scanning, XSS, Ransomware |
| Test | Same 5 known | Same 8 withheld |

### Specifications
| Item | Specification |
|---|---|
| Known classes | 5 (Normal + 4 attack families); N_known = 5, unknown index = 5 |
| Withheld classes | 8–9 attack families spanning DDoS, web, brute-force, malware, scanning |
| Training composition | Known-class samples only |
| Validation composition | Known + all withheld-families as unknown |
| Test composition | Same structure as validation |
| Class imbalance risks | Known side still Normal-dominated; unknown side is a mixture of 8+ families with very different base rates — macro FAR may be dominated by large families (DDoS_HTTP 49,911) while small families (Ransomware 10,925) contribute few errors |
| Minimum sample-size considerations | Each withheld family should retain ≥1k test samples for per-family FAR reporting; Fingerprinting/MITM (~1k) too small to be their own unknown cohort — either exclude them from the experiment or aggregate into a "rare withheld" bucket explicitly labeled as such |
| Reproducibility requirements | Same as Protocol A; additionally document the aggregation rule if rare families are bucketed |

### Why Protocol B
Stresses the open-set detector with diverse unseen behavior. Higher chance of exposing prototype-generalization limits, but FAR becomes an aggregate over dissimilar attack types — harder to interpret per-family.

## 5. Class-count decision for ProtoIDS configuration

| Protocol | N_known | Unknown index | Total classes (model) |
|---|---|---|---|
| A (example) | 9 | 9 | 10 |
| B (example) | 5 | 5 | 6 |

Neither protocol uses 31 known classes. The ProtoIDS model for DNN-EdgeIIoT must be instantiated with `num_classes = N_known + 1`, `unknown_class_index = N_known`, and `num_prototypes_per_class` chosen per Phase 6 (not assumed to be 3). Prototypes = N_known × prototypes_per_class (not assumed to be 93).

## 6. Guardrails (pre-registered)

- Withheld classes are chosen **before** seeing validation/test results; the list is recorded in `design_manifest.json` and frozen.
- Validation and test labels are **never** used to select features, choose withheld families, or tune the threshold beyond the pre-specified calibration procedure.
- Rare families (MITM, Fingerprinting) are not silently dropped: either included with explicit small-sample caveats or excluded with a documented reason and count.
- Normal is included as a known class in both protocols (benign must be modeled to define "known").
- Unknown samples never enter the supervised training loss (consistent with `src/protoids/training.py` known-masking).

These protocols are **designs only**; no withholding, splitting, or evaluation occurs in this task.
