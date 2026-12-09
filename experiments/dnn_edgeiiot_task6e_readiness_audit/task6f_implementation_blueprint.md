# Task 6E Phase 9 — Implementation Blueprint for Task 6F (ProtoIDS, DNN-EdgeIIoT)

**Status:** design only. No model implementation files created or edited in this task.
**Goal:** concrete, safe blueprint for a future Task 6F implementation. Keep implementation separate from the existing CICIoT23 pipeline where necessary.

## Suggested artifact directory
`experiments/dnn_edgeiiot_task6f_training/` (new; nothing under CICIoT23 or Task 6D dirs is modified)

Subdirectories:
- `model/` — model definition + checkpoint(s)
- `processed/` — symlink or reference to Task 6D.2 corrected arrays (read-only; do not copy)
- `checkpoints/` — epoch checkpoints + best_model.pth (+RNG/best_val_loss/config)
- `logs/` — training history JSONL + per-epoch metrics CSV
- `verification/` — integrity + leakage gate results
- `prototype_init/` — prototypes.npy + manifest (post-training, Phase 5 design)
- `eval/` — validation + single locked test outputs (read-only test)

## Suggested script names (all new files; none edit existing source)

| Script | Purpose |
|---|---|
| `task6f_model.py` | ProtoIDS model class: encoder + prototypes + forward (distances/logits); eval()/train() toggle |
| `task6f_dataset.py` | Dataset + DataLoader contract: known_train only for training; known_val/unknown_val for validation |
| `task6f_proto_init.py` | KMeans k=3 per class on known-train embeddings (frozen encoder), seed 42, fallback, save prototypes.npy + manifest |
| `task6f_train.py` | Training loop: CE + compactness, Adam, ReduceLROnPlateau, checkpoint save/resume, early stopping option |
| `task6f_checkpoint.py` | Checkpoint schema + save/load + config compatibility check + overwrite protection |
| `task6f_validate.py` | Validation inference: known-class loss/accuracy, unknown-val sanity distances |
| `task6f_calibrate_threshold.py` | τ = 90th percentile of known-val min distances (post-training, known-val only) |
| `task6f_evaluate.py` | Single locked test inference: KRR/FAR/full metrics/confusion matrix |
| `task6f_verify_gate.py` | Pre-training verification gate: n_samples_seen_==1,525,545, unknown-in-train==0, zero shared duplicate-group IDs, CSV SHA-256 unchanged |

## Expected model class interface (spec, not code)

```
class ProtoIDS(nn.Module):
    def __init__(self, input_dim=3, embed_dim=32, n_known=12,
                 prototypes_per_class=3, lambda_scale=16.0,
                 lambda_compact=0.1, unknown_index=12):
        ...
    # encoder: nn.Sequential(Linear(3,128), BN, ReLU, Dropout(0.2),
    #                        Linear(128,64), ReLU, Linear(64,32))
    # prototypes: nn.Parameter(torch.zeros(n_known*prototypes_per_class, embed_dim))
    def encode(self, x) -> Tensor      # [batch, 32] L2-normalized
    def distances(self, z) -> Tensor   # [batch, n_known] min over 3 prototypes per class
    def logits(self, z) -> Tensor      # [batch, n_known] = -lambda_scale * distances
    def forward(self, x) -> dict       # distances, logits, embedding
    def compactness_loss(self, z, y) -> Tensor  # mean sq dist to nearest own-class proto, known only
    def classification_loss(self, logits, y) -> Tensor  # CE over known 0..11, unknown_index masked
```

- `n_known=12`, `unknown_index=12`, total trainable known classes = 12 (not 13).
- Prototype parameter shape `(n_known * prototypes_per_class, embed_dim)` = `(36, 32)`.
- Prototype rows `[3c : 3c+3]` → class `c` (documented convention).
- Unknown index 12 is never a CE target and never gets a prototype.

## Dataset loader contract

- Training split: known_train only (`processed/X_known_train.npy`, `y_known_train.npy`), labels 0–11.
- Validation split: known_val X/y for loss+accuracy; unknown_val X (label 12) for sanity distances only.
- Test split: read-only, single pass, separate evaluation task.
- Serialization: numpy `.npy` float32 X / int64 y (Task 6D.2 corrected arrays). Do not re-split or re-scale.
- Scaler: load Task 6D.2 `scaler/standard_scaler.joblib`; assert `n_samples_seen_ == 1,525,545`; transform only (never refit).
- Key ordering: ascending global row index; labels match row manifests.

## Prototype initialization interface

- Input: frozen trained encoder, known-train embeddings (eval mode), labels 0–11, seed 42.
- Per class c ∈ 0..11: KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42) on class embeddings; 3 centers → prototypes[3c:3c+3].
- Empty/underpopulated fallback: 3 random rows from that class's embeddings (random_state=42), logged.
- L2-normalize all 36 prototypes; save `prototypes.npy` (float32, (36,32)) + manifest + SHA-256.
- No validation/test/unknown/excluded data; no unknown-class prototypes.

## Training interface

- Loss per batch: CE(logits, y) over known 0..11 (mask label 12) + λ_compact × compactness(z, y). Logits = −λ_scale × D_c.
- Optimizer: Adam(lr=0.001) over encoder + prototype parameters.
- Scheduler: ReduceLROnPlateau(val_loss, min, factor=0.5, patience=10).
- Epoch limit: 100 (first-cut); optional early stopping patience 15 on val_loss.
- Validation each epoch: known_val loss + known-class accuracy; unknown-val sanity distances only.
- Unknown-val must never enter val_loss or prototype fitting.

## Checkpoint schema

```
{
  "model_state_dict": ...,
  "optimizer_state_dict": ...,
  "scheduler_state_dict": ...,
  "rng": {"torch": ..., "numpy": ..., "python_random": ...},
  "epoch": int,
  "best_val_loss": float,
  "config": {input_dim, n_known, unknown_index, prototypes_per_class,
             lambda_scale, lambda_compact, seed, features, scaler_n_samples_seen_},
  "dataset_sha256": "1d3ef6c7...fd7",
  "checksum": "<sha256 of state_dict bytes>"
}
```

- Resume: `--resume <ckpt>` restores all of the above; reject if config mismatches current run (e.g. protoids_v1, different input_dim/N_known); overwrite protection on best_model.pth.
- Hash-verify checkpoint immutability across runs (verify gate).

## Validation interface

- known_val: loss (CE + compactness, known labels), known-class accuracy.
- unknown_val: mean/global min distances for sanity reporting only; NOT used for τ.
- Report per-epoch: train_loss, val_loss, train_known_acc, val_known_acc, lr, epoch_seconds, best_val_loss.

## Logging schema

- `logs/training_history.jsonl`: one JSON object per epoch with the history fields above.
- `logs/metrics.csv`: flattened per-epoch metrics for plotting.
- `logs/run_manifest.json`: seed, config, dataset hash, start/end timestamps, git/status note.

## Unit tests (to be written by implementation task)

1. `test_scaler_guard.py` — assert scaler.n_samples_seen_ == 1,525,545; transform is train-fit only.
2. `test_label_domain.py` — train labels ⊆ {0..11}, all 12 present; unknown val/test all label 12; no -1 in active arrays.
3. `test_array_shapes_dtypes.py` — X float32 (n,3), y int64 (n,), all finite.
4. `test_model_dims.py` — encoder input 3, output 32; prototypes (36,32); distances (batch,12); logits (batch,12).
5. `test_unknown_masked_loss.py` — label-12 rows excluded from CE/compactness (no crash, no contribution).
6. `test_prototype_shape_order.py` — prototypes[3c:3c+3] → class c; L2-normalized rows.
7. `test_checkpoint_resume.py` — save/load restores model+opt+sched+RNG; config mismatch rejected; overwrite protection.
8. `test_no_test_access.py` — test files not opened during training/validation.

## Reproducibility tests

- Same seed 42 + same processed arrays + same checkpoint → identical prototypes (bit-for-bit).
- Same seed + same data → identical training curve across two runs (deterministic DataLoader, CPU).
- Checkpoint resume reproduces the pre-resume trajectory exactly.

## Safety checks (verification gate — hard stop on any failure)

- `n_samples_seen_ == 1,525,545` (scaler fit on known-train only).
- Unknown-in-training rows == 0.
- Excluded (-1) rows == 0 in active arrays.
- Zero shared duplicate-group IDs between train/val/test (Strategy A grouping).
- Dataset SHA-256 unchanged: `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7`.
- Config compatibility check on resume (reject protoids_v1 / dim mismatch).
- Overwrite protection on best_model.pth.

## Failure and stop conditions (halt and await user approval)

- Scaler n_samples_seen_ != 1,525,545.
- Any label 12 in known_train or any -1 in active arrays.
- Training loss goes NaN or gradients explode (check per-epoch).
- Validation loss does not decrease across the full epoch limit without early-stopping improvement (investigate learning rate / λ balance).
- Any attempt to open test files during training/validation.
- Config mismatch on resume with no explicit override flag.

## What Task 6F must NOT do (per Task 6E stopping rules)

- No threshold calibration during training or validation.
- No unknown-val in loss/prototype-fitting.
- No test-set access until a separately authorized evaluation task.
- No modification of Task 6D.2 corrected artifacts (read-only reference).
- No modification of the frozen protocol.
- No changes to CICIoT23 pipeline sources.
