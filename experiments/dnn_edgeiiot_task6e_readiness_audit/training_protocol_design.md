# Task 6E Phase 6 — Training Protocol Design (ProtoIDS, DNN-EdgeIIoT)

**Status:** design only. No training executed. No model files created.
**Goal:** a complete, executable training procedure specification for a future Task 6F/6G implementation.

## Frozen (Task 6C / 6C.1) — must not be changed silently

| Element | Frozen value |
|---|---|
| input_dim | 3 (tcp.len, http.content_length, mqtt.hdrflags) |
| N_known / unknown index / total model classes | 12 / 12 / 13 (Protocol A, corrected by 6C.1) |
| Prototypes per class / total | 3 / 36 |
| Prototype matrix shape | (36, 32); no unknown prototypes |
| Embedding dim | 32, L2-normalized |
| Encoder skeleton | Linear(3→128) → BN → ReLU → Dropout(0.2) → Linear(128→64) → ReLU → Linear(64→32) → L2-normalize |
| Distance | cosine d(z,p) = 1 − z·p; class distance = min over 3 prototypes; logits = −16 × D_c |
| Loss domain | CE over known classes 0..11 only; unknown (12) masked; compactness λ_compact=0.1 |
| λ_scale / λ_compact | 16.0 / 0.1 |
| Optimizer | Adam, lr=0.001 |
| Scheduler | ReduceLROnPlateau(val_loss, mode='min', factor=0.5, patience=10) |
| Seed | 42 |
| Split | group-aware stratified 70/15/15 (Strategy A hash), seed 42 — already materialized in Task 6D.2 |
| Scaler | StandardScaler fit on known-train only; n_samples_seen_ guard == 1,525,545 |
| Threshold calibration | NOT part of training; occurs after, on known-validation distances only |
| Unknown in training | none |

## First-cut (untested, require baseline validation — BLOCKED pending training per 6C.1)

| Element | First-cut value | Status |
|---|---|---|
| Epoch limit | 100 | untested assumption |
| Batch size | 256 (recommended; CPU) | untested assumption |
| prototypes_per_class | 3 | candidate 1–4; untested |
| λ_scale | 16.0 | loss balance unknown on this data |
| λ_compact | 0.1 | loss balance unknown on this data |
| Threshold percentile | 90th (known-val only) | KRR/FAR tradeoff unknown |

**Do not assume CICIoT2023 hyperparameters are optimal for DNN-EdgeIIoT.** Treat the above as a baseline configuration to be validated by a training experiment.

## Recommended training procedure (design)

### Data loading
- Training loader: **known_train only** (1,525,545 rows, labels 0–11). Shuffle=True, drop_last=False, batch_size=256 (recommended), num_workers=0 (CPU, deterministic).
- Validation set: known_val (326,901 rows, labels 0–11) for model selection and known-class monitoring; unknown_val (5,645 rows, label 12) for **reporting/sanity only**, never in loss, never in prototype fitting, never in threshold calibration.
- Test set: **untouched** during training. Consumed once under a separately authorized evaluation task.

### Loss per batch
- CE over known class logits (12) for known-target rows.
- Compactness: mean squared distance from each known embedding to its nearest own-class prototype, × λ_compact.
- Scale term: −λ_scale × min-distance logits (implicit in logits = −16 × D_c).
- Unknown-masked: any row with label 12 is excluded from CE and compactness. (No label-12 rows exist in known_train, but the code path must handle it defensively.)
- Total loss = CE + compactness.

### Optimizer + scheduler
- Adam(lr=0.001) on encoder + prototype parameters.
- ReduceLROnPlateau(val_loss, min, factor=0.5, patience=10), stepped on mean validation loss over known_val each epoch.

### Epoch limit
- 100 epochs (first-cut). Early stopping optional (see below).

### Validation cadence
- Every epoch: compute known_val loss (CE + compactness, known labels only) and known-val known-class accuracy; report per-epoch.
- Unknown_val distances computed each epoch for **sanity reporting only** (KRR/FAR on unknown_val are not the calibrated metric and must not drive decisions).

### Checkpoint strategy
- Save after every epoch: model state_dict, optimizer state_dict, scheduler state_dict, RNG states (torch CPU + cuda if any + Python random + numpy), current epoch, best_val_loss, config hash (input_dim, N_known, prototypes/class, λ values, seed, feature list).
- Best checkpoint = lowest validation loss; copy to `best_model.pth`.
- Resume support: `--resume <checkpoint>` restores model+optimizer+scheduler+RNG+epoch+best_val_loss; reject resume if config incompatible (e.g. protoids_v1 or different N_known/input_dim); overwrite protection (do not overwrite an existing best without explicit flag).

### RNG-state preservation
- Seed 42 set at process start for torch, numpy, Python random, and DataLoader worker init (worker_init_fn). Save/restore full RNG state in checkpoints for bitwise-resumable runs.

### Training history fields (per epoch, logged to JSONL/CSV)
epoch, train_loss, train_ce, train_compactness, train_known_acc, val_loss, val_known_acc, lr, epoch_seconds, val_unknown_count (rows), val_unknown_mean_min_distance (sanity only), best_val_loss_so_far, checkpoint_saved (bool).

### Early stopping policy (optional, recommended)
- Patience = 15 epochs on val_loss; restore best weights. Independent of ReduceLROnPlateau patience (10). Document if enabled.

## Boundaries (hard)

- Known_train enters supervised loss and prototype fitting (post-training).
- Known_val enters model selection (best checkpoint by val loss) and known-class monitoring.
- Unknown_val enters sanity reporting only — NOT loss, NOT prototype fitting, NOT threshold calibration.
- Test set: never opened during training.
- Threshold: never calibrated during training or validation; calibrated once after training on known-validation distances (90th percentile).

## Settings requiring explicit approval before implementation

- Changing input_dim (needs additional verified-clean columns — currently BLOCKED).
- Changing N_known / unknown index / prototype count (frozen: 12/12/36).
- Changing epoch_limit, batch_size, λ_scale, λ_compact, threshold percentile, scheduler patience (first-cut; baseline run will validate).
- Enabling/disabling early stopping and its patience.
