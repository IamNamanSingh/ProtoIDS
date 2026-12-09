# ProtoIDS — Every Term Explained (for me)

> Personal study notes. Not committed on purpose. Written for Ashvin, assuming
> a working knowledge of ML basics but no assumed knowledge of metrics maths.
> All numbers referenced are from this repo's own runs.

---

## 0. The 30-second version of the whole system

```
packet/flow features (52 numbers)
        │
        ▼
   ENCODER (small MLP)  ──►  embedding z  (32 or 64 numbers, length 1)
        │
        ▼
   PROTOTYPES  (K per class, also length-1 vectors in the same space)
        │
        ▼
   distance to nearest prototype of each class  ──►  predicted class = smallest distance
        │
        ▼
   if smallest distance  >  threshold  ──►  "UNKNOWN"  (we reject it)
```

Everything below is a piece of that diagram, or a way of scoring how well it works.

---

## 1. Core building blocks

### Embedding / latent vector (`z`)
The encoder compresses 52 input numbers into 32 (or 64) numbers that *summarise
the behaviour* of the flow. Think of it as coordinates on a map: flows that
behave similarly end up at nearby coordinates, even if their raw features differ.

Mathematically it's just a function `z = f(x)` where `f` is the MLP. The
important property isn't the dimensions — it's that **similar behaviour ⇒ nearby z**.

### L2 normalization
Rescaling `z` so its length is exactly 1:

```
z_norm = z / ||z||        where  ||z|| = sqrt(z₁² + z₂² + … + z₃₂²)
```

After this, every embedding lives on the surface of a unit sphere. Why it
matters: we measure similarity with **cosine distance**, which only sees the
*direction* of a vector, not its length. Normalizing first makes "distance"
mean purely "how different is the direction".

> Our ablation found this is the single most important component (−0.202 AUROC
> when removed). Without it, a flow with a large-magnitude embedding looks far
> from *every* prototype regardless of behaviour — scale drowns signal.

### fc1, fc2, fc3 (fully-connected layers)
`fc` = fully connected = a matrix multiply + bias: `y = Wx + b`. Each is a
learned linear transformation.

| name | shape (dim 32) | job |
|---|---|---|
| fc1 | 52 → 128 | first hidden layer: mix the raw features into 128 combinations |
| fc2 | 128 → 64 | second hidden layer (removed in P3) |
| fc3 / head64 / head128 | 64 (or 128) → embedding_dim | final projection into embedding space |

"128" and "64" are the **widths** (number of neurons). Bigger width = more
capacity to carve complex boundaries, but also more parameters to overfit.

### ReLU
`ReLU(x) = max(0, x)`. Kills negative values. Without a non-linearity like
this, stacking linear layers collapses into a single linear map (matrices
multiply into one matrix) — the network couldn't learn curved boundaries.
P4 in the ablation removes fc1 *and* fc2, leaving `direct` (one linear map),
which is exactly that collapse — and it costs −0.071 AUROC.

### BatchNorm (BN)
After fc1, it re-centres/rescales each neuron's activations across the batch
to mean 0, variance 1, then applies learned scale/shift. Purpose: keeps
activations in a sane range so training is stable. It turned out to be
removable for free on this dataset (P2 delta ≈ +0.004) — the features are
already standardized, so BN had little left to fix.

### Dropout
During training only: randomly zeroes each activation with probability `p`
(ours: 0.2), rescaling the survivors by `1/(1−p)`. Forces redundancy — the
network can't rely on any single neuron. Removed in P1, and removal actually
*helped* (+0.018 AUROC) — with 535k training rows, overfitting wasn't the problem.

### Prototype
A learnable vector in embedding space, representing "what this class looks
like". There are **K per class**. A class may behave in several distinct ways
(e.g. DoS via SYN flood vs UDP flood), so K > 1 lets one class own several
neighbourhoods on the sphere.

Prototype distance for a sample:

```
d(z, p) = 1 − cos(z, p) = 1 − z·p        (both unit length, so this is exact)
class distance D_c(z) = min over that class's K prototypes of d(z, p)
predicted class = argmin_c D_c(z)
```

### KMeans initialization
Before training, prototypes start wherever KMeans puts them: run the encoder
over the training set, cluster each class's embeddings into K clusters, use
the cluster centres as initial prototypes. Without it (P7), prototypes start
as small random vectors. Interesting result: removing it was roughly neutral
(+0.047 AUROC but −0.041 AUPR) — training mostly recovers.

### Compactness loss
Extra loss term that pulls each sample's embedding toward its *own* class's
nearest prototype:

```
L_compact = mean over samples of d(z, prototype of true class)
L_total   = L_CE + λ · L_compact        (λ = 0.1 in our runs)
```

Cross-entropy alone teaches "which class", but says nothing about *clustering*.
Compactness makes each class a tight ball, which is what makes the
distance-threshold UNKNOWN mechanism work. Removing it (P6) was load-bearing:
AUROC fell to 0.52–0.55 on the fam protocol (near chance).

### Logits = −16 × distance
Cross-entropy expects large-magnitude logits; cosine distances live in [0, 2],
which would give a near-uniform softmax and no gradient signal. Multiplying
by −16 sharpens it. This was the fix that took training from 1–2% to 84% accuracy.

### Threshold (τ)
A single number on distance. If `min distance > τ` → UNKNOWN, else accept the
nearest class. Calibrated as a **percentile of known-validation distances**:
e.g. 95th percentile means "accept 95% of known validation traffic".

**Adopted operating point: 95th percentile** (validation-selected; see §6).

### Withheld / unknown class
Classes completely removed from training — never scaled on, never clustered,
no prototypes. They appear only in validation/test, labelled with a reserved
index (e.g. 16 when there are 16 known classes). The model must *reject* them
via distance, never classify them.

---

## 2. The ablation phases P0–P8 (cumulative removal)

Each phase removes one more component **and keeps it removed**. The delta
between consecutive phases is that component's marginal contribution.

| phase | cumulative removals | what the model is |
|---|---|---|
| **P0_full** | — | fc1→BN→ReLU→Dropout→fc2→ReLU→fc3, L2-norm, compactness, KMeans init, learnable prototypes |
| **P1_no_dropout** | dropout | P0 minus dropout |
| **P2_no_bn** | + BatchNorm | P1 minus BN |
| **P3_no_fc2** | + fc2 | **one hidden layer only** — adopted |
| **P4_no_fc1** | + fc1 | single linear map `direct` |
| **P5_no_l2norm** | + L2 normalization | embeddings unnormalized |
| **P6_no_compactness** | + compactness loss | λ = 0 |
| **P7_no_kmeans** | + KMeans init | random prototype init |
| **P8_frozen_prototypes** | + learnable prototypes | prototypes fixed at init |

**P3 is the shipped encoder** (`src/protoids/encoder.py`):
`Linear(52→128) → ReLU → Linear(128→embedding) → L2-normalize`, 15,040 params
vs 25,760 for P0.

Attribution ranking (ΔAUROC when that step is removed):

```
L2 norm −0.202  >  fc1 −0.071  >  frozen prototypes −0.065  >  compactness −0.056
  >>  BatchNorm +0.004, fc2 +0.005, dropout +0.018, KMeans +0.047 (all ≈ free)
```

---

## 3. Classification metrics (closed-set)

Given true label `y` and prediction `ŷ` over the known classes:

| metric | formula | plain meaning |
|---|---|---|
| Accuracy | correct / total | fraction exactly right (misled by imbalance) |
| Precision (class c) | TP_c / (TP_c + FP_c) | of everything called c, how much really was c |
| Recall (class c) | TP_c / (TP_c + FN_c) | of everything truly c, how much we caught |
| F1 (class c) | 2·P·R / (P+R) | harmonic mean of precision & recall |
| Macro-F1 | mean of per-class F1 | every class counts equally — use this under imbalance |
| MCC | correlation-like, −1…+1 | balanced single number; 0 = chance |

**Why macro matters here:** X-IIoTID s1 has classes from 400k rows (Normal) to
44 (Worms-equivalent sizes vary by dataset). Accuracy would reward ignoring
rare classes entirely. Macro-F1 doesn't let you.

## 4. Open-set metrics (the interesting half)

Now one of the labels is "UNKNOWN" (a withheld attack). Two decisions happen:
**(a)** which known class, **(b)** known-vs-unknown rejection by threshold.

### The confusion counts

With `y=1` meaning *actually unknown* and `ŷ=1` meaning *predicted unknown*:

```
            predicted known    predicted unknown
known  (0)      TN                 FP     ← known wrongly rejected
unknown(1)      FN                 TP     ← unknown correctly rejected
```

### Rates derived from them

| metric | formula | reads as |
|---|---|---|
| Unknown detection rate (= unknown recall) | TP / (TP+FN) | "of the unseen attacks, what fraction did we flag?" |
| **True FAR** | FN / (TP+FN) = 1 − detection | "of unseen attacks, what fraction slipped through as known" |
| **KRR** (known rejection rate) | FP / (FP+TN) | "of legitimate known traffic, what fraction did we wrongly reject" |
| Unknown precision | TP / (TP+FP) | "of everything we flagged, how much really was unknown" |
| Unknown F1 | harmonic mean of precision & recall | single tradeoff number for the rejection decision |

⚠️ **Naming trap (we documented this):** the project defines *True FAR* as the
fraction of **unknowns accepted as known** — the inverse of the standard
open-set FAR convention in some literature. Always check which direction a
paper means. In this repo: `true_far_unknown_accepted` in code,
`open_set_far_known_rejected` = FP/(FP+TN) for the other direction. And the
committed CICIoT JSON has its `unknown_precision`/`unknown_recall` fields
swapped relative to their values — see `docs/WORKLOG.md`.

### AUROC

Slide the threshold from −∞ to +∞. At each setting compute:

```
TPR = TP/(TP+FN)   (unknowns caught)
FPR = FP/(FP+TN)   (knowns wrongly rejected)
```

Plot TPR vs FPR → the **ROC curve**. **AUROC = area under it.**
0.5 = coin flip, 1.0 = perfect separation at some threshold.

Equivalent reading: *pick one random unknown and one random known sample;
AUROC is the probability the unknown one has the larger distance.*
That's why it's threshold-free — it measures ranking quality, not a chosen τ.

### AUPR (average precision)

Same idea on the precision–recall curve. Precision is brutally sensitive to
class prevalence: if unknowns are 1% of traffic, even a good detector flags
mostly known samples, so precision stays low and AUPR looks harsh. That's
precisely why AUPR is the more honest metric here — unknown traffic is ~7% of
our test splits, so AUROC flatters (0.92) while AUPR (0.55) tells the harder truth.

**Rule of thumb from our data:** AUROC swings ±0.17 across protocols while
AUPR stays comparatively stable — report AUPR first.

## 5. Statistical machinery (why we keep saying "paired")

### Seed noise

Same config, same data, different random seed ⇒ AUROC sd ≈ 0.05–0.07,
AUPR sd ≈ 0.09–0.13, known-accuracy sd ≈ 0.0004. Measured directly:
re-running an identical 18-config sweep gave Spearman rank correlation
**0.32 (n.s.)** between the two runs' rankings. Single-run comparisons below
~0.10 AUROC are noise. This is the single most important fact in the project.

### Paired comparison

Compare config A vs B **on the same protocol and seed**, then average the 18
differences. Shared randomness (same data split, same shuffle where possible)
cancels, so the *difference* has much smaller variance than either number
alone. This is why effects of +0.038 AUROC can be significant (CI ±0.019)
while the raw means (sd 0.05) overlap completely.

### 95% CI and "indistinguishable"

```
CI  =  mean_diff ± 1.96 · sd_diff / √n
```

If that interval excludes 0 → "better"/"worse". If it includes 0 →
**indistinguishable**: not "equal", just "this experiment can't tell them
apart". Most of our K/dim comparisons landed here — correctly.

### How many seeds do you need?

From the noise probe (AUROC sd 0.060):

| gap you want to resolve | seeds needed |
|---|---|
| 0.01 | 140 |
| 0.02 | 35 |
| 0.03 | 16 |
| 0.05 | 6 |

## 6. Threshold percentile (the adoption decision)

τ = percentile_p of known-validation minimum distances. Sweeping p on
validation (never test) for the frozen P3 config:

| p | val unkF1 | val detect | test unkF1 |
|---|---|---|---|
| 80 | 0.373 | 0.80 | 0.377 |
| 85 | 0.413 | 0.75 | 0.416 |
| 90 | 0.459 | 0.67 | 0.460 |
| **95** | **0.509** | 0.56 | **0.510** |
| 97 | 0.509 | 0.48 | 0.512 |
| 99 | 0.445 | 0.34 | 0.453 |

95th and 97th tie on validation F1; 95th detects materially more unknowns
(0.56 vs 0.48), so **95th adopted** as the default operating point everywhere.
Adoption rule validated: selection on validation, test reported once after.

## 7. Protocol terminology

| term | meaning |
|---|---|
| **Withheld class** | an attack type removed from training entirely to simulate a zero-day |
| **Known / unknown split** | known = trained on; unknown = withheld, must be rejected |
| **s1 / s2 / fam** | our three X-IIoTID withholding protocols (ours / disjoint / whole families) |
| **True open-set protocol** | withhold → fit scaler on known-train only → train prototypes on known only → calibrate τ on known-val only → score test once |
| **Leakage** | any path where unknown/test information influences training (e.g. fitting the scaler on all rows before withholding — the bug that invalidated the September numbers) |
| **Frozen threshold** | τ fixed from validation and never re-tuned on test |
| **K** | prototypes per class (our frozen choice: 3) |
| **dim / embedding_dim** | embedding size (frozen: 32) |
| **λ (lambda_compact)** | weight of the compactness loss (0.1) |
| **epoch** | one full pass over the training set |
| **cell** | one (protocol × config × seed) unit of a sweep — our unit of replication |
| **paired** | comparisons matched on protocol+seed so shared variance cancels |

## 8. UNSW-NB15 specifics

- **DoS withheld** as the unknown class (Naman's X22 design).
- **Gate:** KRR < 0.100000 **and** FAR ≤ 0.0139884 on validation (inherited from CICIoT Task 5).
- Our first run: AUROC 0.5195 (chance). Designed-protocol run (deduped): 0.81–0.83.
  → the 0.52 was mostly a protocol/feature artefact; UNSW is hard but not hopeless.
  Still fails the gate by a wide margin either way.
- The Kaggle archive's partition filenames are **swapped** vs row counts —
  `UNSW_NB15_training-set.csv` holds 82,332 rows. Loader uses files by content.
- md5s of all four part files match Zenodo's published values exactly.

## 9. Dataset cheat-sheet

| dataset | rows | features used | classes | status |
|---|---|---|---|---|
| CICIoT2023 | 7.85M | 41 | 31 + 3 withheld | frozen (Task 5) |
| X-IIoTID | 820,834 | 52 | 19 `class1` → 16 + withheld | active, complete |
| UNSW-NB15 | 257,673 (partition) | 194 one-hot | 9 + DoS withheld | answered, hard negative |
| DNN-EdgeIIoT | — | — | 12 + Uploading | **dropped** (~70%, class collapse) |

## 10. One-line summaries to steal for your presentation

- "L2 normalization is the component that makes distance mean anything — remove it and we fall to chance."
- "Protocol choice moves AUROC by 0.17–0.30; model architecture moves it by 0.04. We measured both."
- "Single-run comparisons in this literature are mostly below the noise floor we measured (sd ≈ 0.06 AUROC)."
- "A one-hidden-layer encoder with no BatchNorm or dropout beats the original — simpler is better here."
- "Known accuracy never moves (~0.98); everything interesting happens in unknown separation."
