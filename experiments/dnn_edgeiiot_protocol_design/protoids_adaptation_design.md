# Task 6B Phase 6 — ProtoIDS Adaptation Design (DNN-EdgeIIoT)

**Status:** Design only — read-only. No model created, no training run.
**Source of truth:** `src/protoids/encoder.py`, `protoids_model.py`, `prototype_layer.py`, `training.py` (CICIoT2023 reference); Task 6A audit; Phase 2 feature strategies.

## 1. What carries over vs. what must be re-derived

| Element | CICIoT2023 reference | DNN-EdgeIIoT decision | Rationale |
|---|---|---|---|
| Encoder skeleton | Linear→BN→ReLU→Dropout→Linear→ReLU→Linear→L2 norm | Reuse skeleton; **resize first layer** to selected feature count | Methodology (prototype distance in normalized embedding) is sound; input dimension is dataset-specific |
| Embedding dimension | 32 | Keep 32 (reusable) | Dimensionality of embedding space is not dataset-specific; 32-D is adequate for ≤15 known classes |
| Prototypes per class | 3 | Re-validate (1–4 candidates) | With ~14 attack families and up to ~2.2M rows, 3 is a reasonable default; 1–4 should be re-validated on DNN-EdgeIIoT |
| Known classes | 31 | N_known per protocol (e.g. 5 or 9) | DNN-EdgeIIoT has 15 `Attack_type` values; 31 is invalid here |
| Unknown class index | 31 | N_known (e.g. 5 or 9) | Index = number of known classes; unknown is a logical extra class with no prototype |
| Distance | Cosine `d = 1 − z·p` | Reuse | Cosine distance on L2-normalized embeddings is the ProtoIDS core; dataset-agnostic |
| Threshold τ | Frozen 0.01360210180282595 (CICIoT2023 90th-percentile known-val) | **Recalibrate** on DNN-EdgeIIoT validation set | τ is dataset- and feature-specific; reusing the CICIoT2023 value automatically is prohibited |
| Optimizer | Adam, lr=0.001 | Reuse as starting point; re-validate | Adam lr=0.001 is a sane default but must be re-confirmed on DNN-EdgeIIoT |
| Loss | classification (−16× distance logits, CE) + compactness (mean true-class distance), λ=0.1 | Reuse form; re-validate λ and scale | Loss form is architecture-native; λ and logit scale are hyperparameters to re-validate |
| Class imbalance handling | class_weights passed to CrossEntropy | Use class weights derived from known-train distribution | Normal is 72.8%; weighted loss or macro-F1 monitoring needed |
| Prototype initialization | K-means k=3 per class on known-train embeddings, random fallback for empty | Reuse; empty-class fallback needed for rare families | K-means init is sound; rare classes (MITM 1,214, Fingerprinting 1,001) risk empty clusters |

**Bottom line:** Preserve the ProtoIDS methodology (encoder → L2 embedding → per-class prototypes → cosine distance → thresholded unknown rejection). Re-derive input dimension, class count, prototype count, and threshold from DNN-EdgeIIoT data. Do **not** force 41 features, 31 classes, 93 prototypes, or the CICIoT2023 threshold.

## 2. Configuration design (per open-set protocol)

The configurations below use Protocol A's illustrative N_known = 9 as the primary worked example; Protocol B (N_known = 5) substitutes N_known = 5 everywhere.

### 2.1 Input dimension
- Strategy A (recommended): `input_dim = 8`
- If Strategy B adopted later: `input_dim` = post-encoding column count (~20–24)
- Encoder `fc1` resized from 41 → `input_dim`; all later layers unchanged.

### 2.2 Encoder architecture
```
input (input_dim) → Linear(input_dim, 128) → BatchNorm1d(128) → ReLU → Dropout(0.2)
                → Linear(128, 64) → ReLU
                → Linear(64, embedding_dim=32) → L2 normalize
```
- Dropout 0.2 and BatchNorm placement reused from CICIoT2023.
- `embedding_dim = 32` reused (reproducible with seed 42).

### 2.3 Prototype layer
- `num_classes = N_known` (e.g. 9); prototypes exist only for known classes.
- `num_prototypes_per_class`: default 3 (reusable), candidates 1, 2, 3, 4 to re-validate.
- Total prototypes = N_known × prototypes_per_class (e.g. 27, not 93).
- Initialization: K-means (k = prototypes_per_class) per class on known-train embeddings, random-normal fallback for empty classes; random_state = 42.
- Prototypes are learnable parameters, L2-normalized in the forward pass for cosine distance.

### 2.4 Model class contract
- `ProtoIDS(input_dim=8, num_classes=N_known+1, embedding_dim=32, num_prototypes_per_class=3, dropout_rate=0.2, unknown_class_index=N_known)`
- `num_known_classes = num_classes − 1 = N_known` (unknown class gets no prototype; distance injected as large constant in `predict_class`/`predict_unknown`, per `protoids_model.py`).

### 2.5 Loss functions (form reused, hyperparameters re-validated)
- `classification_loss`: similarities = −16.0 × min_distances_per_class; CrossEntropy over known classes only; class weights from known-train distribution (inverse frequency or `sklearn.class_weight.compute_class_weight`).
- `compactness_loss`: mean distance from each known-train embedding to its true class's nearest prototype.
- `total = class_loss + λ × compactness_loss`; λ default 0.1, re-validated.
- Unknown-class samples excluded from both losses via known-mask (`batch_y != unknown_class_index`), consistent with `src/protoids/training.py`.

### 2.6 Optimizer & scheduler
- Adam, lr=0.001 (reusable starting point).
- `ReduceLROnPlateau(mode='min', factor=0.5, patience=10)` on validation loss (reusable).
- Re-validate lr and patience on DNN-EdgeIIoT; do not assume CICIoT2023 values transfer.

### 2.7 Threshold calibration (unknown detection)
- After training, compute min-distance-to-nearest-known-prototype for every **known** validation sample.
- τ = 90th percentile of known-validation min distances (ProtoIDS convention, per Task 5B provenance).
- Unknown-validation distances are **never** used to set τ.
- Recalibrate τ for every feature-set/prototype-count variant; never reuse CICIoT2023's 0.01360210180282595.

### 2.8 Class imbalance handling
- Training is Normal-dominated (72.8%). Options (re-validate):
  - Class-weighted CrossEntropy (weights inverse to known-train class frequency).
  - Macro-F1 as the validation model-selection metric (not accuracy).
  - Optional: supervised loss restricted to known samples (already in `training.py`).
- Do not oversample unknowns (none in training) or duplicate minority attack families without documenting the distortion.

## 3. Constraints inherited from ProtoIDS (reusable)

| Constraint | Status for DNN-EdgeIIoT |
|---|---|
| Unknown samples excluded from supervised loss | Keep (known-mask in `training.py`) |
| Threshold strict inequality (`min_distance > τ` → UNKNOWN) | Keep |
| Known-class accuracy reported on known samples only | Keep |
| Prototype count per class fixed across classes | Keep (re-validate the number) |
| Cosine distance on L2-normalized embeddings | Keep |
| Encoder input layer sized to feature count | Resize `fc1` to `input_dim` |

## 4. Artifact isolation

All DNN-EdgeIIoT ProtoIDS artifacts (model definition, checkpoint, scaler, encoders, memmaps, results) must live under a separate experiment directory (e.g. `experiments/dnn_edgeiiot_protoids_v1/`) and **must not** share paths or filenames with the CICIoT2023 work under `experiments/reproducibility_2026_12_05/`. No existing checkpoint, prototype, or source file is modified.

## 5. What remains to be validated (not decided here)

- Final `input_dim` (depends on Strategy A/B/C adoption and column verification).
- Final `N_known` and withheld-family list (depends on Protocol A/B adoption).
- `num_prototypes_per_class` (1–4).
- Learning rate, λcompact, class-weight scheme.
- Threshold percentile (90th is the convention; re-confirm on DNN-EdgeIIoT validation).
- Whether embedding_dim=32 remains optimal or should shrink (e.g. 16) given fewer classes/features.

All of the above are hyperparameters for a future, user-approved training experiment. This document specifies the design space; it does not select final values.
