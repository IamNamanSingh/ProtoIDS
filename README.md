# ProtoIDS

**Prototype-Based Open-Set IoT Intrusion Detection**

## What ProtoIDS is

ProtoIDS is an experimental deep-learning approach for IoT/IIoT intrusion detection. Traditional classifiers draw boundaries between known attack classes, which causes them to confidently misclassify unseen / zero-day attacks as "normal" or some known attack type.

ProtoIDS solves this by learning **prototypes** — representative embeddings of known network behaviors. At inference, an input's embedding is compared (cosine distance) to the learned prototypes. If it is too far from every known-class prototype, it is flagged as **UNKNOWN** rather than being forced into a known class. This is **open-set recognition**: the model can reject attacks it was never trained on.

### Reference ProtoIDS method
- Encoder: `input_dim -> 128 -> BatchNorm -> ReLU -> Dropout -> 64 -> ReLU -> embedding_dim -> L2-normalize` (embedding_dim = 32)
- Prototypes: `num_prototypes` L2-normalized prototypes per known class
- Class distance: cosine distance `d = 1 - z.p` to the nearest prototype of each class; final class distance = min over prototypes
- Logits: `-16 x D_c`
- Loss: CrossEntropy + `0.1 x compactness` (L2-compactness around assigned prototypes)
- Unknown class: a reserved withheld index (e.g. 31) excluded from training/scaler/prototype/threshold fitting
- Threshold: frozen from known-validation minimum distance (e.g. 90th percentile)

## Repository structure

```
Capstone Project/
├── README.md                      # this file
├── COLLABORATOR_HANDOFF.md        # detailed notes for the next developer
├── DNN_EDGEIIOT_DEBUGGING_GUIDE.md  # DNN-EdgeIIoT inspection/repair guide (Task 6G-X24)
├── EXPERIMENT_STATUS.md           # task-by-task completion status (5B–5P, 6A–6F, 6G, X1–X24)
├── NEXT_STEPS_FOR_COLLABORATOR.md # prioritized plan for continuing development
├── DATASET_PROVENANCE_AND_LICENSE_STATUS.md  # dataset clearance & license status
├── REPRODUCIBILITY.md             # environment, dependencies, safe test commands
├── requirements.txt               # pinned Python dependencies
├── .gitignore
├── HANDOVER.md                    # legacy developer handoff
├── PUBLICATION_MANIFEST.json      # Task 6G-X24 publication manifest (include/exclude + hashes)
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

**NOT tracked (intentionally):** raw datasets, Kaggle/UNSW archives, `.venv*`, large processed training memmaps/parquet (e.g. `experiments/reproducibility_2026_12_05/`), model checkpoints, temp/scratch logs. See `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` and `COLLABORATOR_HANDOFF.md`.

## Primary and secondary datasets

| Dataset | Role | Classes | Status | Notes |
|---|---|---|---|---|
| CICIoT2023 | Primary experiment | 31 known + 3 withheld | Frozen / ready | Baseline open-set results recorded; test set locked |
| DNN-EdgeIIoT (Edge-IIoTset) | Secondary diagnostic | 12 known + unknown Uploading | Exploratory | Class collapse observed; not a second benchmark |
| X-IIoTID | Candidate additional dataset | 8 known + Weaponization withheld | **BLOCKED** | License unresolved — do not use for non-read-only work |
| UNSW-NB15 | Candidate additional dataset | 8 known + DoS withheld | Cleared w/ limitations | Academic use permitted; Kaggle-mirror byte identity unverified |

See `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` for the full clearance table and conditions.

## Completed experiments

- **Tasks 5B–5P (CICIoT2023):** preprocessing reconstruction, open-set baseline, prototype-movement candidate analysis, frozen-validation evaluation, locked final test evaluation. Baseline locked-test KRR ≈ 10.05%, FAR ≈ 1.51%; prototype-movement candidate KRR ≈ 8.61%, FAR unchanged.
- **Tasks 6A–6F (DNN-EdgeIIoT):** implementation, protocol design, grouping/duplicate resolution, model-readiness audit; 79/79 synthetic tests pass under `.venv_repro`.
- **Task 6G:** baseline training (100 epochs), progress reporting, reliability improvements (checkpoint resume, loss-label validation, known-only validation accuracy).
- **X17–X22:** scientific readiness audit, additional-dataset discovery/acquisition (X-IIoTID, UNSW-NB15), protocol design, readiness blocker resolution, final dataset clearance & provenance audit.
- **Task 6G-X24:** collaborator handoff publication — DNN-EdgeIIoT implementation + tests + diagnostics + X-series records on dedicated branch `protoids-x24-handoff`, pushed without force.

## Current scientific findings

- CICIoT2023 primary experiment is scientifically ready under its defined protocol; prototype movement reduced known-rejection rate modestly with FAR unchanged.
- DNN-EdgeIIoT is a diagnostic secondary study — four of twelve known classes had zero F1 in one recorded validation diagnostic; no threshold calibration or test evaluation was performed. **Do not present it as a successful second benchmark.**
- X-IIoTID: usage license unresolved → BLOCKED. UNSW-NB15: academic permission confirmed by the authoritative publisher, but local Kaggle-mirror copy byte-identity to the authoritative release is unverified.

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

These are CPU-safe and quick. Full training on the real datasets is **not** a casual operation and must not be run without explicit approval (see `NEXT_STEPS_FOR_COLLABORATOR.md`).

## Where to find reports and evidence

- `reports/` — all experiment reports (Tasks 5B–5P, 6A–6G, X17–X22)
- `reports/figures/` — SVG figures
- `COLLABORATOR_HANDOFF.md`, `EXPERIMENT_STATUS.md` — state inventory
- `reports/github_collaborator_handoff_publication_audit.md` — this publication's audit
- `PUBLICATION_MANIFEST.json` — Task 6G-X24 publication manifest (include/exclude lists + hashes)

## Dataset acquisition restrictions

- **CICIoT2023:** existing frozen primary experiment; do not modify.
- **DNN-EdgeIIoT:** existing Edge-IIoTset-derived artifacts; do not re-download raw PCAP.
- **X-IIoTID:** license unresolved → **BLOCKED**. Do not redistribute; do not run non-read-only experiments until permission is resolved.
- **UNSW-NB15:** academic research use permitted by the authoritative publisher (UNSW Sydney, in perpetuity), but the local Kaggle-mirror copy's byte-identity to the authoritative release is unverified. Re-download from the authoritative UNSW source and confirm match before any non-read-only use.

## Current project status

ProtoIDS core implementation + CICIoT2023 primary experiments are complete through Task 6G-X22, and the collaborator handoff publication is complete through Task 6G-X24. No experiment execution (training/inference/calibration/evaluation) occurred in X22–X24. The next developer should not start X23 (dataset experiments on X-IIoTID/UNSW-NB15) until explicit user approval and dataset clearance conditions are met.

### Update: X-IIoTID multiseed + ablation (Ashvin, Dec 2026)

X-IIoTID **has been run** by the collaborator under the true open-set protocol
(scaler fitted on known-train only, withheld classes absent from training),
with multi-seed paired comparisons — see `docs/RESULTS.md` and
`docs/STATUS.md`. Headlines, all paired across 3 withholding protocols × 6 seeds:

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

The X-IIoTID license question from X22 remains open and is now the gating
decision — see `docs/STATUS.md`. Branch `protoids-handoff-docs` is the merged
line (this README's docs + the X-IIoTID work); `main`/`protoids-next` mirror it.

### Update: handoff branches consolidated (Dec 2026)

`protoids-handoff-docs` and `protoids-x24-handoff` are merged into `main`. The
latter supplied the previously missing `src/protoids/dnn_edgeiiot/` implementation,
its 79-test suite (all passing), X15/X16 verification records, and the full
X17–X22 protocol/clearance set. DNN-EdgeIIoT itself stays dropped (class collapse);
the code is kept for the record. `test_open_set_metrics.py` has been rewritten
(it was referenced but never uploaded). One line of history now: `main` =
`protoids-next` = `protoids-handoff-docs` = `protoids-x24-handoff` content.

## How to continue development

1. Read `README.md`, `COLLABORATOR_HANDOFF.md`, `EXPERIMENT_STATUS.md`.
2. Set up the environment per `REPRODUCIBILITY.md`; run the safe synthetic tests above.
3. Resolve dataset permissions (`NEXT_STEPS_FOR_COLLABORATOR.md` Phase 2) before any additional dataset work.
4. Decide on additional experiments vs. finalizing the capstone report (Phases 3–5).

## Git collaboration

- Handoff publication branch: `protoids-x24-handoff` (remote `origin` = https://github.com/IamNamanSingh/ProtoIDS.git), created from clean handoff commit `a1711f9` and pushed **without force**.
- Local `protoids-next` (`a1711f9`) was NOT pushed: remote `origin/protoids-next` was force-updated after preflight to commit `1b2c62e` containing unreviewed X-IIoTID experiment artifacts under a BLOCKED license; those changes were not merged, overwritten, or deleted.
- Do not force-push; do not overwrite remote history; do not delete historical artifacts.
- Ask before running long CPU experiments or starting new tasks (X23 requires explicit approval).
