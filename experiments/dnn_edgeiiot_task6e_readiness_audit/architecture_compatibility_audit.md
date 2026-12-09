# Task 6E Phase 4 — Architecture Compatibility Audit (ProtoIDS, DNN-EdgeIIoT)

**Status:** read-only design inspection. No model instantiated, trained, or inferred.
**Protocol basis:** Task 6C frozen model configuration (Phase 6), corrected by Task 6C.1 class-count arithmetic (N_known=12, unknown index=12, total classes=13, prototypes=36). Corrected inputs from Task 6D.2 (input_dim=3, scaler fit on known-train only).

## Audited proposed architecture

| Element | Proposed specification | Source |
|---|---|---|
| Input | 3 features: tcp.len, http.content_length, mqtt.hdrflags | Task 6C / task6d_lib.FEATURES |
| Encoder | Linear(3→128) → BatchNorm → ReLU → Dropout(0.2) → Linear(128→64) → ReLU → Linear(64→32) → L2-normalize | Task 6C Phase 6 |
| Embedding dim | 32, L2-normalized | Task 6C |
| Prototypes | 3 per known class, 36 total, shape (36, 32), NO unknown prototypes | Task 6C corrected by 6C.1 (39→36) |
| Prototype→class indexing | prototypes[3c : 3c+3] belong to class c, c in 0..11 | inferred/minimal convention |
| Distance | d(z, p) = 1 − z·p (cosine), z and p L2-normalized | Task 6C |
| Class distance | D_c = min distance across the 3 prototypes of class c | Task 6C |
| Known-class distance matrix | (batch_size, 12) | derived |
| Classification logits | −16 × D_c → (batch_size, 12) | Task 6C λ_scale=16.0 |
| Loss | CE over 12 known classes only; unknown index 12 masked; compactness λ_compact=0.1 | Task 6C |
| Unknown prototypes | none | Task 6C |

## Item-by-item compatibility

### 1. Input dimensions — COMPATIBLE
Corrected processed arrays X are float32, shape (n, 3), feature order [tcp.len, http.content_length, mqtt.hdrflags]. input_dim=3 matches the encoder's first Linear(3→128). StandardScaler fit on known-train only (n=1,525,545); all val/test/unknown/excluded transformed with the frozen fit.

### 2. Output dimensions — COMPATIBLE (with clarification)
The model outputs a known-class distance matrix (batch, 12) and logits (batch, 12). There is NO 13th trainable output/logit. Uploading (unknown index 12) is not a supervised class: it contributes no CE target and no prototype. The model's trainable class dimension is 12 known classes; index 12 exists only in the label encoding for open-set decision (distance vs threshold), not as an output logit. This matches the contract: "12 known classes, not 13 trainable known classes."

### 3. Prototype tensor shape — COMPATIBLE
(36, 32) = 12 classes × 3 prototypes × 32-D embedding. Consistent with corrected class count. No prototype for the unknown class (index 12), consistent with "no unknown prototypes."

### 4. Prototype-to-class indexing — AMBIGUITY (minor, document convention)
The prototype matrix layout (prototypes[3c : 3c+3] → class c) is the natural convention but is NOT explicitly stated in the frozen protocol. Before implementation, confirm row-major class-major ordering: class c owns consecutive prototype rows 3c, 3c+1, 3c+2. Initialize ordering must match the distance-min reduction (reshape (batch, 12, 3).min(dim=2)).

### 5. Distance calculation — COMPATIBLE
d(z, p) = 1 − z·p with both L2-normalized ∈ [0, 2]; smaller = closer. Class distance = min over 3 prototypes per class → nearest-prototype assignment, standard for open-set prototype networks.

### 6. Logit sign and scaling — COMPATIBLE
logits = −16 × D_c, so larger logit = smaller distance = more likely known. CE over known classes with these logits rewards small known distances. λ_scale=16.0 is a first-cut, untested value (carried from CICIoT2023 methodology); validate on baseline.

### 7. Loss compatibility with labels — COMPATIBLE
CE over labels 0–11 only; unknown index 12 masked (never a CE target). Labels arrays verified: train labels ∈ 0..11 (all 12 present), val/test known ∈ 0..11, unknown val/test all label 12 (masked). No unknown label can enter the supervised loss provided the loss code masks label 12 / excludes rows with label 12.

### 8. L2 normalization — COMPATIBLE
Embedding L2-normalized before distance; prototypes initialized from KMeans on embeddings then normalized (design, Phase 5). Cosine distance on the unit sphere is well defined.

### 9. BatchNorm behavior — COMPATIBLE IN EVAL, CAUTION IN TRAIN
BatchNorm after Linear(3→128) uses batch statistics in train mode and running statistics in eval mode. For validation/test inference the model must be in eval() mode. Small batches (e.g. rare-class subsets) produce noisy batch statistics in train mode — a potential (not confirmed) instability; use batch_size ≥ 256 where possible.

### 10. Dropout behavior — COMPATIBLE IN EVAL
Dropout(0.2) active only in train mode; disabled in eval(). No impact on validation/test inference when model.eval() is used.

### 11. Scheduler compatibility — COMPATIBLE
Adam lr=0.001 + ReduceLROnPlateau(val_loss, mode='min', factor=0.5, patience=10). Steps on validation loss; requires a validation loss computed each epoch on known_val (supervised CE + compactness on known only). Unknown-val must not enter val_loss.

### 12. CPU memory and runtime considerations — FEASIBLE, UNMEASURED
1,525,545 training rows, 100-epoch limit, CPU-only environment (Task 5B). Per-batch distance computation over 36 prototypes × 32-D embeddings is modest. Full 100-epoch CPU training may be slow; benchmark one epoch and consider smoke-test subsets. Memory per batch is small (batch × 32 embeddings plus batch × 12 × 3 distances).

## Ambiguities requiring resolution before implementation (not silently resolved)

1. **Prototype matrix row-major convention** — confirm prototypes[3c:3c+3] → class c ordering matches the (batch, 12, 3).min(dim=2) reduction.
2. **λ_scale=16.0, λ_compact=0.1, lr=0.001, epoch_limit=100, threshold percentile=90** — first-cut values carried from CICIoT2023 methodology; explicitly untested on DNN-EdgeIIoT (Task 6C.1 marks them BLOCKED pending baseline training). They are frozen as proposed defaults for Task 6F implementation but must be validated, not assumed optimal.
3. **CE reduction / label masking mechanics for index 12** — the loss must explicitly exclude mask label-12 rows; confirm implementation does this rather than passing label 12 into CE (which would be a label error).
4. **Distance-matrix dtype/device** — compute in float32 on CPU; confirm no accidental float64 promotions that slow training.

## Conclusion

The proposed architecture is **dimensionally consistent** with the corrected Task 6D.2 artifacts and the Task 6C (6C.1-corrected) protocol: input 3, embedding 32, 36 prototypes (36×32), known-class distance matrix (batch, 12), logits (batch, 12), CE over 12 known classes. No changes to the frozen architecture are required. The open items are conventions and untested first-cut hyperparameters, documented in Phase 8 / risk register; none block implementation.
