# ProtoIDS

**Prototype-Based Open-Set IoT Intrusion Detection**

## 📑 Presentation index — tap to jump

| # | Document | What it answers |
|---|---|---|
| 1 | [**Results**](docs/RESULTS.md) | What we measured: K sweep, component ablation, epoch curve, threshold sweep |
| ★ | [**Final report (2026)**](reports/ProtoIDS_Final_Report_2026.md) | **Everything in one document** — Task 5 → X-IIoTID → UNSW, with the noise-floor warning |
| 2 | [**Ablation report**](colab/REPORT.md) | Per-phase deltas P0→P8, P3 verdict, epoch curve |
| 3 | [**P3 verdict**](experiments/results/p3_verdict/REPORT.md) | Paired P3 vs P0 at 25ep + 50ep, threshold percentiles |
| 4 | [**Status**](docs/STATUS.md) | Where we are: datasets, branches, remotes, rules, open items |
| 5 | [**Worklog**](docs/WORKLOG.md) | How we got here, including retracted claims |
| 6 | [**Cross-validation**](results/documented/X-IIoTID/CROSS_VALIDATION.md) | X-IIoTID under 3 withholding protocols |
| 7 | [**Handoff**](COLLABORATOR_HANDOFF.md) | Naman's original handoff (with Dec 2026 addendum) |
| 8 | [**Experiment status**](EXPERIMENT_STATUS.md) | Task-by-task ledger 5B–X24 (with addendum) |
| 9 | [**Next steps**](NEXT_STEPS_FOR_COLLABORATOR.md) | Phased plan (with addendum) |
| 10 | [**Dataset provenance & licence**](DATASET_PROVENANCE_AND_LICENSE_STATUS.md) | Per-dataset clearance verdicts |
| 11 | [**Reproducibility**](REPRODUCIBILITY.md) | Environment, pinned deps, safe test commands |
| 12 | [**Publication audit**](reports/github_collaborator_handoff_publication_audit.md) | Pre-push audit trail |
| 13 | [**Publication manifest**](PUBLICATION_MANIFEST.json) | Machine-readable publishable file set + hashes |
| 14 | [**DNN-EdgeIIoT debugging guide**](DNN_EDGEIIOT_DEBUGGING_GUIDE.md) | Why the secondary dataset was dropped |

**📄 [Full final report](reports/ProtoIDS_Final_Report_2026.md)** — everything in one document: Task 5 frozen results → X-IIoTID cross-validation → K sweep → ablation attribution → P3 verdict → threshold sweep → UNSW.

**Jump to:** [Final results](#final-results--everything-in-one-place) · [Datasets](#primary-and-secondary-datasets) · [Completed experiments](#completed-experiments) · [Findings](#current-scientific-findings) · [Install](#installation) · [Tests](#how-to-run-safe-synthetic-tests) · [Reports](#where-to-find-reports-and-evidence) · [Status](#current-project-status) · [Continue](#how-to-continue-development) · [Git rules](#git-collaboration)

## What ProtoIDS is

ProtoIDS is an experimental deep-learning approach for IoT/IIoT intrusion detection. Traditional classifiers draw boundaries between known attack classes, which causes them to confidently misclassify unseen / zero-day attacks as "normal" or some known attack type.

ProtoIDS solves this by learning **prototypes** — representative embeddings of known network behaviors. At inference, an input's embedding is compared (cosine distance) to the learned prototypes. If it is too far from every known-class prototype, it is flagged as **UNKNOWN** rather than being forced into a known class. This is **open-set recognition**: the model can reject attacks it was never trained on.

### Reference ProtoIDS method
- Encoder: `input_dim -> 128 -> ReLU -> embedding_dim -> L2-normalize` — **simplified after ablation** (dropout/BatchNorm/fc2 removed; see [Results](docs/RESULTS.md)). Originally: `128 -> BatchNorm -> Dropout -> 64 -> ReLU`.
- Prototypes: `num_prototypes` L2-normalized prototypes per known class
- Class distance: cosine distance `d = 1 - z.p` to the nearest prototype of each class; final class distance = min over prototypes
- Logits: `-16 x D_c`
- Loss: CrossEntropy + `0.1 x compactness` (L2-compactness around assigned prototypes)
- Unknown class: a reserved withheld index (e.g. 31) excluded from training/scaler/prototype/threshold fitting
- Threshold: frozen from known-validation minimum distance (e.g. 90th percentile)

## Repository structure

```
Capstone Project/
├── [README.md](README.md)                      # this file
├── [COLLABORATOR_HANDOFF.md](COLLABORATOR_HANDOFF.md)        # detailed notes for the next developer
├── [DNN_EDGEIIOT_DEBUGGING_GUIDE.md](DNN_EDGEIIOT_DEBUGGING_GUIDE.md)  # DNN-EdgeIIoT inspection/repair guide (Task 6G-X24)
├── [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md)           # task-by-task completion status (5B–5P, 6A–6F, 6G, X1–X24)
├── [NEXT_STEPS_FOR_COLLABORATOR.md](NEXT_STEPS_FOR_COLLABORATOR.md) # prioritized plan for continuing development
├── [DATASET_PROVENANCE_AND_LICENSE_STATUS.md](DATASET_PROVENANCE_AND_LICENSE_STATUS.md)  # dataset clearance & license status
├── [REPRODUCIBILITY.md](REPRODUCIBILITY.md)             # environment, dependencies, safe test commands
├── [docs/](docs/)                         # OUR docs: RESULTS · STATUS · WORKLOG
├── [colab/REPORT.md](colab/REPORT.md)         # ablation report (mirrored)
├── requirements.txt               # pinned Python dependencies
├── [.gitignore](.gitignore)
├── [HANDOVER.md](HANDOVER.md)                    # legacy developer handoff
├── [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json)      # Task 6G-X24 publication manifest (include/exclude + hashes)
├── src/
│   ├── baselines/                 # closed-set baselines (RF, GB, MLP) + ablation
│   ├── preprocessing/             # CICIoT2023 / Edge-IIoTset preprocessing pipelines
│   └── protoids/
│       ├── encoder.py
│       ├── protoids_model.py
│       ├── prototype_layer.py
│       ├── training.py            # train loop + checkpoint save/load for resume
│       ├── train_protoids.py      # CLI incl. --resume; open-set evaluation metrics
│       ├── dataset.py
│       ├── autoencoder.py
│       ├── pretrain_ae.py
│       ├── cross_evaluate.py
│       └── dnn_edgeiiot/          # DNN-EdgeIIoT dedicated implementation (Task 6F)
├── experiments/
│   ├── data/                      # small preprocessed development subsets (tracked)
│   ├── dnn_edgeiiot_*/            # DNN-EdgeIIoT task artifacts (Tasks 6A–6G)
│   ├── dnn_edgeiiot_collaborator_handoff/  # collaborator handoff package: README, limitations, manifest
│   ├── protoids_task6g_x17_*/     # X17 scientific readiness audit
│   ├── protoids_task6g_x19_*/     # X19 additional dataset discovery & acquisition
│   ├── protoids_task6g_x20_*/     # X20 dataset protocol design
│   ├── protoids_task6g_x21_*/     # X21 readiness blocker resolution
│   └── protoids_task6g_x22_*/     # X22 final dataset clearance & provenance audit
├── reports/                       # experiment reports, figures, methodology
│   ├── figures/                   # SVG figures from X-series inheritances
│   ├── task5*.md                  # CICIoT2023 task reports (5B–5P)
│   ├── task6*.md                  # DNN-EdgeIIoT task reports (6A–6G)
│   └── task6g_x*_report.md        # X-series reports
└── results/                       # baseline results and manifests (tracked)
```

**NOT tracked (intentionally):** raw datasets, Kaggle/UNSW archives, `.venv*`, large processed training memmaps/parquet (e.g. `experiments/reproducibility_2026_12_05/`), model checkpoints, temp/scratch logs. See [DATASET_PROVENANCE_AND_LICENSE_STATUS.md](DATASET_PROVENANCE_AND_LICENSE_STATUS.md) and [COLLABORATOR_HANDOFF.md](COLLABORATOR_HANDOFF.md).

## Final results — everything in one place

> All numbers below are **multi-seed paired** comparisons unless marked
> single-run. Run-to-run noise is AUROC sd ≈ 0.05–0.07, AUPR sd ≈ 0.09–0.13,
> known-accuracy sd ≈ 0.0004 — see [RESULTS](docs/RESULTS.md). Full report:
> [ProtoIDS_Final_Report_2026.md](reports/ProtoIDS_Final_Report_2026.md).

### Headlines

1. **Simplified encoder wins.** Removing dropout + BatchNorm + fc2 (P3) beats the full model paired-significantly at both 25ep (+0.038 AUROC / +0.107 AUPR, n=18) and 50ep (+0.044 / +0.141, n=9), on all three protocols. **Adopted** — `encoder.py` is now P3 (15,040 params vs 25,760).
2. **K and embedding dim don't matter** on the simplified encoder: all 6 configs paired-indistinguishable (108 cells). Frozen choice: **K=3, dim 32, 25 epochs**.
3. **L2 normalization is load-bearing** (−0.202 AUROC when removed). fc1, learnable prototypes, and compactness also matter; dropout, BatchNorm, fc2, and KMeans init are free to remove.
4. **Protocol choice dominates everything:** AUROC swings 0.75→0.92 on X-IIoTID and 0.52→0.83 on UNSW purely from withholding/feature choices. Single-protocol numbers are meaningless in isolation.
5. **Known accuracy ≈ 0.98 everywhere** — architecture moves open-set separation, not closed-set accuracy.

### CICIoT2023 (frozen, Task 5)

31 known + 3 withheld, 41 features. Locked test (consumed once): KRR 0.1005 → **0.0861** with prototype movement (−14.29%), FAR unchanged 0.0151. Details: [Task 5 consolidation](reports/ProtoIDS_Final_Experimental_Consolidation.md).

### X-IIoTID — K sweep on simplified encoder (paired vs k3_e32, 18 cells each)

| config | AUROC | AUPR | UnkF1 | ΔAUROC | ΔAUPR |
|---|---|---|---|---|---|
| k1_e32 | 0.886 ± 0.040 | 0.531 | 0.465 | −0.010 n.s. | −0.022 n.s. |
| k1_e64 | 0.890 ± 0.036 | 0.519 | 0.458 | −0.006 n.s. | −0.034 n.s. |
| **k3_e32** | **0.896 ± 0.041** | **0.553** | **0.476** | — incumbent | — |
| k3_e64 | 0.898 ± 0.046 | 0.555 | 0.477 | +0.001 n.s. | +0.002 n.s. |
| k5_e32 | 0.892 ± 0.042 | 0.552 | 0.466 | −0.004 n.s. | −0.001 n.s. |
| k5_e64 | 0.880 ± 0.069 | 0.549 | 0.462 | −0.017 n.s. | −0.004 n.s. |

Evidence: [`experiments/results/p3_kval_*/`](experiments/results/p3_kval_s1/cells.json) · [Cross-validation](results/documented/X-IIoTID/CROSS_VALIDATION.md)

### Component attribution (cumulative removal P0→P8, ΔAUROC)

| rank | removal | ΔAUROC | verdict |
|---|---|---|---|
| 1 | L2 normalization | **−0.202** | load-bearing |
| 2 | fc1 (→ linear map) | −0.071 | load-bearing |
| 3 | learnable prototypes (frozen) | −0.065 | load-bearing |
| 4 | compactness loss | −0.056 | load-bearing |
| 5–8 | BatchNorm, fc2, dropout, KMeans init | −0.02…+0.05 | removable |

Best phase is **P3**: AUROC 0.877 / AUPR 0.528 vs full model 0.850 / 0.416. Evidence: [ablation report](colab/REPORT.md), [P3 verdict](experiments/results/p3_verdict/REPORT.md).

### Epochs and threshold

25 epochs optimal (10 → 0.811, **25 → 0.850**, 50 → 0.837 AUROC, P0 pooled).
95th-percentile threshold maximises unknown-F1 descriptively (0.516 vs 0.463 at 90th) — adoption needs validation-only selection first.

### UNSW-NB15

| protocol | test AUROC | AUPR | UnkF1 | Known acc |
|---|---|---|---|---|
| ours (194 one-hot features) | 0.5195 | 0.0607 | 0.0944 | 0.8548 |
| designed (deduped) P0 | 0.8116 | 0.1313 | 0.2150 | 0.7940 |
| designed (deduped) P3 | 0.8250 | 0.1502 | 0.2519 | 0.7797 |

Fails Naman's gate (KRR < 0.10, FAR ≤ 0.01399) either way; the 0.52→0.83 swing is itself the finding. Evidence: `experiments/results/unsw_designed_run/`, `experiments/results/unsw_k5_e32_ep25/`.

## Primary and secondary datasets

| Dataset | Role | Classes | Status | Notes |
|---|---|---|---|---|
| CICIoT2023 | Primary experiment | 31 known + 3 withheld | Frozen / ready | Baseline open-set results recorded; test set locked |
| DNN-EdgeIIoT (Edge-IIoTset) | Secondary diagnostic | 12 known + unknown Uploading | Exploratory | Class collapse observed; not a second benchmark |
| X-IIoTID | Active (Ashvin's line) | 19 `class1` → 16 known + 3 withheld (s1) / disjoint (s2) / 3 families (fam) | **In use** | License: public Kaggle release used by collaborator decision, overriding Naman's X22 BLOCKED verdict — see [STATUS](docs/STATUS.md). Full multiseed + ablation results in [RESULTS](docs/RESULTS.md). |
| UNSW-NB15 | Candidate additional dataset | 8 known + DoS withheld | Cleared w/ limitations | Academic use permitted. Kaggle mirror (`mrwellsdavid/unsw-nb15`) downloaded, all 4 part files md5-verified against Zenodo's published values. First run: AUROC 0.52 on withheld DoS — fails the Task 5 gate, not yet pursued further. |

See [DATASET_PROVENANCE_AND_LICENSE_STATUS.md](DATASET_PROVENANCE_AND_LICENSE_STATUS.md) for the full clearance table and conditions.

## Completed experiments

- **Tasks 5B–5P (CICIoT2023):** preprocessing reconstruction, open-set baseline, prototype-movement candidate analysis, frozen-validation evaluation, locked final test evaluation. Baseline locked-test KRR ≈ 10.05%, FAR ≈ 1.51%; prototype-movement candidate KRR ≈ 8.61%, FAR unchanged. → [Final consolidation](reports/ProtoIDS_Final_Experimental_Consolidation.md) · [all Task 5 reports](reports/)
- **Tasks 6A–6F (DNN-EdgeIIoT):** implementation, protocol design, grouping/duplicate resolution, model-readiness audit; 79/79 synthetic tests pass under `.venv_repro`.
- **Task 6G:** baseline training (100 epochs), progress reporting, reliability improvements (checkpoint resume, loss-label validation, known-only validation accuracy).
- **X17–X22:** scientific readiness audit, additional-dataset discovery/acquisition (X-IIoTID, UNSW-NB15), protocol design, readiness blocker resolution, final dataset clearance & provenance audit. → [X22 clearance](reports/task6g_x22_final_dataset_clearance_report.md) · [provenance](DATASET_PROVENANCE_AND_LICENSE_STATUS.md)
- **X-IIoTID multiseed + ablation (Ashvin):** 108-cell K sweep, 99-cell cumulative ablation, P3 validation at 25ep+50ep, threshold sweep. → [RESULTS](docs/RESULTS.md) · [Ablation report](colab/REPORT.md) · [P3 verdict](experiments/results/p3_verdict/REPORT.md) · [Cross-validation](results/documented/X-IIoTID/CROSS_VALIDATION.md)
- **UNSW-NB15 (Ashvin):** Kaggle mirror downloaded + md5-verified; first run AUROC 0.52, designed-protocol run 0.81–0.83. → [RESULTS §UNSW](docs/RESULTS.md)
- **Task 6G-X24:** collaborator handoff publication — DNN-EdgeIIoT implementation + tests + diagnostics + X-series records on dedicated branch `protoids-x24-handoff`, pushed without force.

## Current scientific findings

- CICIoT2023 primary experiment is scientifically ready under its defined protocol; prototype movement reduced known-rejection rate modestly with FAR unchanged.
- DNN-EdgeIIoT is a diagnostic secondary study — four of twelve known classes had zero F1 in one recorded validation diagnostic; no threshold calibration or test evaluation was performed. **Do not present it as a successful second benchmark.**
- X-IIoTID: Naman's X22 audit marked it BLOCKED (license unresolved); the collaborator (Ashvin) explicitly rejected that verdict and ran it anyway from the public Kaggle release — see [STATUS](docs/STATUS.md). UNSW-NB15: academic permission confirmed by the authoritative publisher (UNSW Sydney, in perpetuity); Kaggle-mirror copy now downloaded and md5-verified against Zenodo's published values for all four part files, though not re-downloaded from the authoritative SharePoint.

## Installation

### Python version

Python 3.12.x is used (`.venv_repro`: Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0).

### Dependencies

```bash
python -m venv .venv_repro
. .venv_repro/Scripts/activate      # Windows (Git Bash)
# or: source .venv_repro/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

## How to run safe synthetic tests

Run only the lightweight, synthetic test suites — do **not** run full training on real datasets:

```bash
# ProtoIDS open-set metrics tests
python -m pytest src/protoids/test_open_set_metrics.py -q

# ProtoIDS training-reliability tests
python -m pytest src/protoids/test_training_reliability.py -q

# DNN-EdgeIIoT synthetic suite (79 tests)
python -m pytest tests/dnn_edgeiiot/ -q
```

These are CPU-safe and quick. Full training on the real datasets is **not** a casual operation and must not be run without explicit approval (see [NEXT_STEPS_FOR_COLLABORATOR.md](NEXT_STEPS_FOR_COLLABORATOR.md)).

## Where to find reports and evidence

- **[`docs/RESULTS.md`](docs/RESULTS.md)** — measured results (K sweep, component ablation, epoch curve, threshold sweep). **Read this first.**
- **[`docs/STATUS.md`](docs/STATUS.md)** — current state, branches, remotes, environment, standing rules, open items.
- **[`docs/WORKLOG.md`](docs/WORKLOG.md)** — condensed history, including retracted claims.
- **[`colab/REPORT.md`](colab/REPORT.md)** — ablation report (mirrored copy in [`experiments/results/ablation_phase_report/`](experiments/results/ablation_phase_report/)).
- **[`experiments/results/p3_verdict/REPORT.md`](experiments/results/p3_verdict/REPORT.md)** — paired P3-vs-P0 verdict at 25ep and 50ep.
- **[`results/documented/X-IIoTID/CROSS_VALIDATION.md`](results/documented/X-IIoTID/CROSS_VALIDATION.md)** — X-IIoTID across 3 withholding protocols.
- [`reports/`](reports/) — all experiment reports (Tasks 5B–5P, 6A–6G, X17–X22). Figures live with their consolidation artifacts, e.g. [`reports/ProtoIDS_Final_Experimental_Consolidation.md`](reports/ProtoIDS_Final_Experimental_Consolidation.md).
- [COLLABORATOR_HANDOFF.md](COLLABORATOR_HANDOFF.md), [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md) — state inventory (with Dec 2026 addendums)
- [reports/github_collaborator_handoff_publication_audit.md](reports/github_collaborator_handoff_publication_audit.md) — this publication's audit
- [PUBLICATION_MANIFEST.json](PUBLICATION_MANIFEST.json) — Task 6G-X24 publication manifest (include/exclude lists + hashes)

## Dataset acquisition restrictions

- **CICIoT2023:** existing frozen primary experiment; do not modify.
- **DNN-EdgeIIoT:** dropped (see below); do not re-download raw PCAP.
- **X-IIoTID:** Naman's X22 verdict was BLOCKED (license unresolved). **Overridden by Ashvin (Dec 2026):** the public Kaggle release is used like any other open Kaggle dataset — train, publish, cite authors. His [DATASET_PROVENANCE_AND_LICENSE_STATUS.md](DATASET_PROVENANCE_AND_LICENSE_STATUS.md) keeps the original verdict for the record; [docs/STATUS.md](docs/STATUS.md) records the override.
- **UNSW-NB15:** academic research use permitted by the authoritative publisher (UNSW Sydney, in perpetuity). Kaggle mirror (`mrwellsdavid/unsw-nb15`) downloaded by the user; all four part files md5-verified against Zenodo's published values (byte-identity confirmed by hash, not by authoritative SharePoint re-download, which returned 403 earlier). Note: the partition filenames in that archive are swapped relative to row counts — loader uses files by content.

## Current project status

ProtoIDS core implementation + CICIoT2023 primary experiments are complete through Task 6G-X22, and the collaborator handoff publication is complete through Task 6G-X24. **Since then (Ashvin, Dec 2026):** X23 was executed at the collaborator's direction — X-IIoTID multiseed + cumulative ablation complete, UNSW-NB15 downloaded and given a first run (AUROC 0.52 on withheld DoS; fails its gate), DNN-EdgeIIoT dropped, and the handoff branches consolidated into one line. Details: [RESULTS](docs/RESULTS.md), [STATUS](docs/STATUS.md).

### Update: X-IIoTID multiseed + ablation (Ashvin, Dec 2026)

X-IIoTID **has been run** by the collaborator under the true open-set protocol
(scaler fitted on known-train only, withheld classes absent from training),
with multi-seed paired comparisons — see [RESULTS](docs/RESULTS.md) and
[STATUS](docs/STATUS.md). Headlines, all paired across 3 withholding protocols × 6 seeds:

- Run-to-run noise is large: **AUROC sd ≈ 0.05–0.07 within one config**, so
  single-run config gaps below ~0.10 are indistinguishable from noise.
- **k5_e64** is the only config significantly better than the k3_e32 incumbent,
  and only on AUPR (+0.056 ± 0.029). K=1 is significantly worse on AUPR/unknown-F1.
- **25 epochs is optimal** (10 → 0.811, 25 → 0.850, 50 → 0.837 AUROC).
- Cumulative ablation (P0→P8): **L2 normalization is load-bearing** (−0.202 AUROC),
  then fc1, learnable prototypes, compactness. Dropout, BatchNorm, and the second
  hidden layer are removable for free — P3 (those removed) beats the full model.
- Known accuracy stays ≈ 0.98 across every ablation; architecture choices move
  open-set separation, not closed-set accuracy.

The X-IIoTID licence question from X22 was resolved by decision (see above) —
the dataset is in use from its public Kaggle release. All branches
(`main` = `protoids-next` = `protoids-handoff-docs` = `protoids-x24-handoff`)
now carry one merged line of history.

### Update: handoff branches consolidated (Dec 2026)

`protoids-handoff-docs` and `protoids-x24-handoff` are merged into `main`. The
latter supplied the previously missing `src/protoids/dnn_edgeiiot/` implementation,
its 79-test suite (all passing), X15/X16 verification records, and the full
X17–X22 protocol/clearance set. DNN-EdgeIIoT itself stays dropped (class collapse);
the code is kept for the record. `test_open_set_metrics.py` has been rewritten
(it was referenced but never uploaded). One line of history now: `main` =
`protoids-next` = `protoids-handoff-docs` = `protoids-x24-handoff` content.

## How to continue development

1. Read [README.md](README.md), [COLLABORATOR_HANDOFF.md](COLLABORATOR_HANDOFF.md), [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md).
2. Set up the environment per [REPRODUCIBILITY.md](REPRODUCIBILITY.md); run the safe synthetic tests above.
3. Resolve dataset permissions ([NEXT_STEPS_FOR_COLLABORATOR.md](NEXT_STEPS_FOR_COLLABORATOR.md) Phase 2) before any additional dataset work.
4. Decide on additional experiments vs. finalizing the capstone report (Phases 3–5).

## Git collaboration

- Handoff publication branch: `protoids-x24-handoff` (remote `origin` = https://github.com/IamNamanSingh/ProtoIDS.git), created from clean handoff commit `a1711f9` and pushed **without force**.
- **Consolidated (Dec 2026):** `protoids-handoff-docs` and `protoids-x24-handoff` were merged into `main`; all four branch names now point at the same merged history. The earlier note that `protoids-next` was force-updated to `1b2c62e` with X-IIoTID artifacts is superseded — that work is now reviewed, tested, and documented in `docs/RESULTS.md`.
- Do not force-push; do not overwrite remote history; do not delete historical artifacts.
- Ask before running long CPU experiments or starting new tasks (X23 requires explicit approval).
- **Branch state (Dec 2026):** `main` = `protoids-next` = `protoids-handoff-docs` =
  `protoids-x24-handoff` — one merged line. Push target is `upstream`
  (`IamNamanSingh/ProtoIDS`) as the `ashvin-to` collaborator; `backup`
  (`b4ldw1nN`) is read-only. See [STATUS](docs/STATUS.md).
