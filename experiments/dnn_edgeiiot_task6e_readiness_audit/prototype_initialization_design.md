# Task 6E Phase 5 — Prototype Initialization Design (ProtoIDS, DNN-EdgeIIoT)

**Status:** design only. No KMeans fitted, no embeddings generated, no artifacts created.
**Goal:** safe, deterministic, reproducible initialization of 36 prototypes (3 per known class) for a future implementation task.

## Constraints (must hold)

- KMeans runs on **known-training embeddings only** (partition code 0, 1,525,545 rows).
- No validation, test, held-out unknown, or excluded (MITM/Fingerprinting) row participates.
- Unknown class (Uploading, index 12) receives NO prototypes.
- Deterministic seed: 42 (frozen).
- Three prototypes per known class → 36 total, shape (36, 32).
- Prototypes L2-normalized (cosine space).
- Prototype-to-class ordering: prototypes[3c : 3c+3] → class c (class-major, row-major).
- Reproducible: same encoder weights + same seed → same prototypes.

## Recommended initialization procedure (design)

1. **Train the encoder first.** Prototype initialization requires class-conditional embeddings, so it occurs AFTER a baseline encoder is trained on known-train only (frozen encoder for prototype init). The encoder is trained with CE + compactness on known labels 0–11.
2. **Extract known-train embeddings.** Forward-pass all 1,525,545 known-train rows through the frozen encoder in eval mode (BatchNorm running stats, dropout disabled), CPU, batches of 256, producing E_train ∈ R^(1,525,545 × 32), L2-normalized.
3. **Stratify by class.** Split E_train by label c ∈ 0..11.
4. **KMeans k=3 per class.** For each class c with n_c ≥ 3 rows, run sklearn KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42) on that class's embeddings; take the 3 cluster centers as class c's prototypes.
5. **Empty / underpopulated cluster fallback.** If a class has n_c < 3 (none expected; smallest known class Ransomware ~10.9k train rows), or a KMeans cluster is empty, fall back to: draw 3 random rows from that class's embeddings (random_state=42) as prototypes. Log any fallback occurrence.
6. **Normalize prototypes.** L2-normalize each of the 36 prototype vectors to unit norm.
7. **Assemble matrix.** P ∈ R^(36, 32), row-major class-major: P[3c:3c+3] = class c's 3 normalized prototypes.
8. **Persist + checksum.** Save prototypes.npy + a manifest with shape, dtype, per-class prototype rows, KMeans parameters, seed, source checkpoint hash, emitter embedding stats, and SHA-256 of prototypes.npy.

## What must NOT happen

- No validation/test/unknown/excluded row in KMeans.
- No prototype for Uploading (index 12).
- No re-fitting of the scaler or encoder during prototype init.
- No threshold or decision rule involved.
- No test-set access.

## Expected initialization artifacts (to be created by the future implementation task)

| Artifact | Description | Checksum to record |
|---|---|---|
| `prototypes.npy` | float32, shape (36, 32), L2-normalized, class-major | SHA-256 |
`prototype_init_manifest.json` | n per class, KMeans params, seed, fallback log, source checkpoint hash, per-class prototype rows | SHA-256 |

The exact SHA-256 values cannot be known pre-implementation (they depend on the trained encoder). The implementation task must record them; this design specifies their form.

## Reproducibility statement

Given identical processed arrays (Task 6D.2), identical encoder checkpoint, identical seed 42, and identical KMeans hyperparameters, prototype initialization is deterministic. Re-running from the same checkpoint reproduces prototypes bit-for-bit (KMeans k-means++ with fixed random_state is deterministic given identical input order).
