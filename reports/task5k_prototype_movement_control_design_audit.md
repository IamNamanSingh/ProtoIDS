# Task 5K — Prototype-Selective Movement Control: Experimental Design Audit

**Task:** 5K — Prototype-selective movement control: experimental design audit (ProtoIDS open-set IDS)  
**Status:** COMPLETE — design-only audit; NO implementation, NO training, NO test-set access, NO source modifications  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU-only)  
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`  
**Audit report:** `reports/task5k_prototype_movement_control_design_audit.md`  
**Design audit directory:** `experiments/reproducibility_2026_12_05/task5k_design_audit/`  
**Evidence base (all read-only):** Task 5H report + artifacts; Task 5I forensic report + artifacts; Task 5J attribution report + artifacts; Task 5G design protocol + report; source under `src/protoids/`

---

## 0. Stopping rule

This audit strictly observes the Task 5J §13 stopping rule and the Task 5K §14 stopping rule:

- No movement-control implementation is created in executable form.
- No prototype array is modified.
- No forward pass is performed.
- No validation inference is performed.
- No test data is accessed.
- No threshold is changed.
- No historical report or artifact is overwritten.
- No training is performed.
- Task 5L is not begun.

**STOP — await explicit user approval before any implementation or experiment.**

---

## 1. Executive summary

Task 5H Candidate A demonstrated that moving 24 of 93 prototype rows (8 classes × 3 prototypes) reduces validation KRR from `0.1000004` to `0.0971766` (−0.28 pp, 3,298 known samples recovered) but inflates validation FAR from `0.0139884` to `0.0943375` (+0.0803, 718 additional unknown false accepts — 6.7× over the frozen FAR budget). Task 5J established deterministically that all 4,016 acceptance flips are won under Candidate A by one of the 24 moved prototype rows, with 100% zero reversals.

This audit designs four prototype-selective movement-control strategies that aim to **preserve the KRR improvement while preventing the FAR inflation** by constraining *which prototypes move and how far*, rather than retuning the threshold (shown inseparable by Task 5I §7 / Task 5J §7.3). All four strategies are read-only designs. No numerical cap or budget is selected from validation outcomes; all construction parameters are derived from training-only information or fixed a priori.

### Key evidence that movement control is justified

| Observation | Source | Design implication |
|---|---|---|
| All 4,016 flips won by moved prototypes (100%) | Task 5J §1 | Constraining 24 moved rows controls both KRR gain and FAR inflation |
| DDoS-SlowLoris: 49 own-class recoveries, 0 unknown/other captures | Task 5J Ranked B | Some movements are clean; not all movement is harmful |
| BrowserHijacking p0/p1: ~297 unknown captures + ~1,040 other-class known captures, ~21 own-class recoveries | Task 5J Ranked A/B | Some movements are high-collateral; must be blocked or capped |
| Stored norms collapse 1.06–7.38 → 1.0; direction displacement 33.3°–65.6° (median 54.2°) | Task 5J §9 | Forward-time normalization makes direction, not stored norm, inference-relevant |
| Threshold retuning inseparable (candidate winner–runner-up gap medians ~0.0034 vs baseline ~0.028) | Task 5I §7 / Task 5J §7.3 | Movement constraint, not threshold, is the correct control |
| All 718 new unknown FAs won by modified prototypes; all >2×t at baseline | Task 5J §5 | An unknown-distance guard on moves would block all 718 captures |

### Recommended primary experiment

**Prototype-movement audit with training-only constraints:** replay the Candidate A class-selection/KMeans procedure but apply (a) per-prototype angular caps derived from training-only stability/dispersion diagnostics, (b) class-specific movement budgets derived from training sample count and dispersion, and (c) a training-only unknown-distance safeguard using training-known embeddings (no validation unknown labels). Accept candidate moves only if they pass all three screens. Compare resulting KRR/FAR against the pre-registered acceptance bar (val KRR < 0.100000 with val FAR ≤ 0.0139884) under a separately authorized validation run.

---

## 2. Source-code inspection and verification (§4)

Inspected `src/protoids/prototype_layer.py`, `src/protoids/encoder.py`, `src/protoids/protoids_model.py` against the six verification questions:

### Q1 — Does normalization occur during forward inference?

**Yes.** `prototype_layer.py:104-106`:

```python
prototypes_norm = F.normalize(self.prototypes, p=2, dim=1)
```

Every forward pass re-normalizes all 93 prototype rows to unit length. `encoder.py:62` similarly re-normalizes embeddings via `F.normalize(embedding, p=2, dim=1)`. Both encoder and prototype-vector normalization occur at inference time, inside `forward` in `eval()` mode.

### Q2 — Do stored prototype norms affect actual cosine distances?

**No.** Since both `z` and `p` are L2-normalized at inference time, `d(z,p) = 1 − z·p` depends only on direction. Stored row norms are irrelevant to distance computation. Task 5J confirmed: Candidate A stored norms were row-normalized to 1.0 (vs baseline 1.06–7.38), but the inference-relevant quantity is direction — median angular displacement 54.2°, cosine similarity 0.451–0.836.

### Q3 — How is prototype class ownership represented?

**Contiguous row blocks.** `prototype_layer.py:29-33` allocates `(num_classes × num_prototypes_per_class, embedding_dim)` = `(93, 32)`. Class `c` owns rows `[3c, 3c+3)`, prototype index `k ∈ {0,1,2}` maps to row `3c + k`. Unknown class 31 has no prototype row (`protoids_model.py:46-48`).

### Q4 — How is the global nearest-prototype decision calculated?

**Two-stage min.** `prototype_layer.py:108-122` computes per-prototype cosine distances `(batch, 93)`, reshapes to `(batch, 31, 3)`, then takes `min` over the prototype axis → `min_distances_per_class` `(batch, 31)`. `protoids_model.py:145-146` (`predict_class`) and `predict_unknown` (`protoids_model.py:165`) take the global minimum over classes; `predict_unknown` rejects iff `min_distance > threshold` (strict), accepted iff `min_distance < threshold`. Unknown class distance is set to `1e6` (`protoids_model.py:91-108`), so it never wins `argmin`.

### Q5 — Can prototype movement be constrained without changing encoder parameters?

**Yes.** Prototypes are a separate `nn.Parameter` (`prototype_layer.py:36-38`). Constraining prototype vectors (projected gradient clipping, post-init row replacement, trust-region projection) touches only `prototype_layer.prototypes`; `encoder` parameters are untouched. The frozen epoch-79 encoder remains completely unchanged.

### Q6 — Can the existing implementation preserve the 93-row prototype structure?

**Yes.** `PrototypeLayer` fixes `num_prototypes_total = num_classes × num_prototypes_per_class` at construction (prototype_layer.py:33) and reshapes distances to `(batch, 31, 3)` in forward (prototype_layer.py:115-117). Any movement control that replaces individual rows in-place (same shape, same count) preserves the structure without architectural change.

---

## 3. Design Candidate 1: Angular movement constraints

### 3.1 Definition

For original prototype row `p_i` (epoch-79 trained value) and candidate row `q_i` (proposed replacement), define angular displacement:

\[
\theta_i = \cos^{-1}\left(\frac{p_i \cdot q_i}{\|p_i\| \|q_i\|}\right) \in [0,\pi]\text{ radians}
\]

Equivalently cosine similarity `s_i = cos(θ_i) ∈ [-1, 1]`. Since inference normalizes both vectors, `θ_i` is exactly the change in inference-relevant direction. A per-prototype cap:

\[
\theta_i \leq \theta_{\max,i} \quad \text{or equivalently} \quad s_i \geq s_{\min,i}
\]

The constrained candidate is:

\[
q'_i = \text{normalize}\big(\cos(\theta_{\max,i})\,p_i + \sin(\theta_{\max,i})\, \operatorname{normalize}(q_i - \cos(\theta_i)\,p_i)\big)
\]

i.e. project `q_i` onto the spherical cap around `p_i` of angular radius `θ_max,i`.

### 3.2 Cap variants

| Variant | Description |
|---|---|
| Uniform cap | Same `θ_max` for all 93 rows (and implicitly unchanged rows have θ = 0). |
| Class-specific caps | One `θ_max` per known class `c`, applied to all 3 rows of class `c`. |
| Prototype-specific caps | One `θ_max` per row `i ∈ [0,93)`. |

### 3.3 Degrees vs cosine similarity

**Cosine similarity is preferred** for implementation because the forward pass already computes `z·p` dot products; `s_i = p_i·q_i / (||p_i|| ||q_i||)` requires no trigonometric inverse and is directly comparable to distance metrics (distances range [0,2], similarity range [-1,1]). Degrees are more interpretable for human review; both can be reported with `θ = arccos(s)`.

### 3.4 Selecting caps without validation unknown labels

Caps must be fixed **a priori from training-only information** or set as design constants, never selected from validation outcomes (Task 5J §11 explicitly prohibits computing an "optimal" cap from validation outcomes — overfit risk). Proposed construction:

- **Training-prototype stability:** For each row `i`, estimate stability as the dispersion of the class's training embeddings around its prototypes (own-distance std per class, available from Task 5H `train_embeddings.dat` + baseline prototypes — read-only). Classes with high dispersion may need larger caps; compact classes can use tight caps.
- **Cap hierarchy proposal (design constants, not optimized):**
  - Compact, well-covered classes (e.g. DDoS-ICMP_Flood KRR 0.0029): `θ_max = 0` (frozen) — no movement needed.
  - Moderate classes: `θ_max` proportional to own-class rejected-distance std (training-only).
  - Small minority classes: larger `θ_max` allowed but with collateral screens (Candidate 3).
- **No validation unknown labels are used.** Caps are defined at control-construction time using training embeddings and baseline prototype positions only.

### 3.5 Risks of overly restrictive caps

- Zero movement = baseline (KRR 0.1000004, FAR 0.0139884); the entire 0.0028 KRR gain of Candidate A comes from the 24 moved rows, including 108 legitimate own-class repairs (DDoS-SlowLoris p0/p1/p2: 49 recoveries, zero collateral). Excessively tight caps erase the KRR signal.
- A cap alone cannot distinguish *clean* from *harmful* movement at similar angles (Task 5J §11: DDoS-SlowLoris moves 49–65° with zero collateral; BrowserHijacking p0/p1 move similar angles with 297 unknown captures). Caps must be combined with collateral screens (Candidate 2/3/4).

### 3.6 Can a cap preserve DDoS-SlowLoris while preventing BrowserHijacking?

A **prototype-specific cap informed by training-only collateral screening** can: DDoS-SlowLoris's moved prototypes are far from other-class training points (isolated training cloud), while BrowserHijacking p0/p1 moved into a region dense with other-class and unknown validation points. On training-only information, BrowserHijacking's train cloud overlaps other classes' embedding regions more (cluster sizes [323, 299, 43] show a sparse third cluster — instability signal). A cap derived from cluster dispersion/instability could restrict BrowserHijacking more tightly while allowing DDoS-SlowLoris movement. This is a hypothesis to be tested, not a verified outcome.

---

## 4. Design Candidate 2: Class-specific movement budgets

### 4.1 Definition

Each known class `c` receives a movement budget `β_c` limiting total angular displacement across its `k_c = 3` prototypes:

\[
\sum_{k=0}^{2} \theta_{3c+k} \leq \beta_c
\quad\text{or}\quad
\max_k \theta_{3c+k} \leq \beta_c
\]

Excess displacement beyond budget is projected down (spherical projection toward the trained prototype). Classes with `β_c = 0` are frozen entirely.

### 4.2 Budget construction inputs (training-only)

| Input | Rationale | Read-only source |
|---|---|---|
| Class train sample count `n_train(c)` | Smaller classes → noisier KMeans centers → tighter budget to avoid overfitting to few points | Task 5H `selected_classes.json` / train memmaps |
| Training embedding dispersion (own-distance std) | High dispersion → prototypes may legitimately need larger movement to cover tail | Baseline prototypes + train embeddings |
| Number of prototypes per class | Fixed at 3 (all slots used or not) — budget distributed across 3 rows | Architecture constant |
| Prototype utilization (Task 5F) | Zero-utilization slots contribute nothing; budget could be reallocated | Task 5F `task5f_utilization.json` |
| Within-class multimodality | Multimodal classes need coverage, may justify larger budget | Distance-band analysis (Task 5G §4.2) |
| Cross-class competition on training-known samples | If prototypes already nearest to other-class training points, movement risk is high | Training embeddings vs baseline prototypes (read-only analysis) |

### 4.3 Zero-budget classes

Classes should receive `β_c = 0` (frozen) when:

- The class is already well-covered (low class KRR, e.g. DDoS-ICMP_Flood 0.0029) — movement risk with no KRR headroom.
- The class's training cloud sits far from `t` with `margin > 0` (competition-driven rejections, e.g. the 100%-rejection minorities in Task 5G §4.2 Uploading_Attack, XSS, SqlInjection, Backdoor_Malware at margin>0 100%) — prototype movement cannot reach `t`, so movement has no KRR upside but full FAR downside.
- The class's train embeddings overlap heavily with other classes' embedding regions (high cross-class nearest-neighbor rate on training data) — movement likely recruits other-class points.

### 4.4 Minority vs large heterogeneous classes

| Dimension | Minority classes (n_train < 1,000) | Large heterogeneous classes (n_train > 100,000) |
|---|---|---|
| KMeans reliability | Low (e.g. Uploading_Attack cluster of 6 points) | High (stable centers) |
| Per-class KRR estimate | Noisy (n_val as low as 35) | Reliable |
| Budget philosophy | Tight cap, require collateral screen | Larger cap acceptable, monitor aggregate FAR |
| KRR headroom | Tiny populations → absolute KRR impact small even at high per-class rates | Large populations → small per-class KRR change = large absolute count |
| FAR risk | High relative to population (moved prototype can dominate small class's acceptance region) | Lower relative risk per prototype |

### 4.5 Trade-off

Tighter budgets for minorities protect FAR but may prevent rescuing the 100%-rejection minorities (which require encoder-side repair per Task 5G §4 anyway). Larger budgets for large classes capture more KRR signal (BenignTraffic, DDoS-UDP_Flood dominate rejection counts) but carry higher FAR risk because all accepted unknowns sit nearest to BenignTraffic (Task 5E/5F). Budgets must be paired with Candidate 3/4 screens.

---

## 5. Design Candidate 3: Training-only unknown-distance safeguards

### 5.1 Definition

A candidate moved prototype row `q_i` (for class `c`) is accepted only if it passes a safeguard constructed from **training-known data only**. The safeguard screens movements that would expand acceptance regions into areas occupied by unknown-like or other-class-known training points.

### 5.2 Potential safeguard approaches (training-only)

| Approach | Mechanism | Training data required |
|---|---|---|
| Training-known distance distribution constraint | For each class `c`, compute the distribution of distances from training-known samples of `c` to its prototypes. Reject moves whose candidate distances to `c`'s training points exceed a percentile of the baseline distribution. | Train embeddings + labels (class `c`) |
| Class-conditional distance envelopes | Per class `c`, envelope = [p5, p95] of own-class training distances. A moved prototype whose nearest-training distance falls outside the envelope for too many training points is rejected. | Train embeddings + labels |
| Training embedding coverage checks | Verify every training-known sample of class `c` still has at least one prototype of `c` within `t + margin` (or within baseline coverage range). Moves that uncover training points are rejected. | Train embeddings + labels |
| Prototype-to-training-sample distance changes | Compute `Δdist = dist(q_i, x_train) − dist(p_i, x_train)` for all training samples `x`; reject moves that bring `q_i` closer than `t` to training samples of *other* classes (cross-class encroachment). | Train embeddings + labels (all classes) |
| Nearest-class competition check (training-known) | For each training-known sample, check whether a moved prototype of another class becomes its nearest prototype (cross-class competition on training data). Reject moves exceeding a budget of flipped training assignments. | Train embeddings + labels (all classes) |
| Conservative movement rejection rule | Reject any move where angular displacement > cap AND the prototype's nearest training neighbors include samples from other classes. | Train embeddings + labels + cap |

### 5.3 Critical leakage restriction

**The 718 unknown captures identified in Task 5J are diagnostic evidence only.** They must **not** be used to:

- Construct the safeguard (e.g. setting an unknown-distance cutoff based on observed unknown captures).
- Tune the safeguard (e.g. selecting a threshold that blocks exactly the 718 captures).
- Select among safeguard variants based on how many of the 718 each blocks.

Validation labels may be used **only** for subsequent evaluation under a separately approved experiment. The safeguard is designed and applied using training-known data exclusively.

### 5.4 Fundamental limitation

A safeguard that inspects only known training samples **cannot guarantee** that unknown samples remain outside acceptance regions. Unknown validation samples (8,936) live in embedding regions not represented by training-known data. A movement that passes the training-only safeguard could still capture unknown validation samples if unknowns overlap the moved prototype's attraction region in embedding space. This is an inherent limitation of open-set recognition with a frozen encoder: **unknown-distance guarantees require exposing unknown data at some stage**, which is barred here by the construction-time restriction. The safeguard reduces (but cannot eliminate) FAR risk.

### 5.5 Relationship to Task 5J evidence

Task 5J showed all 718 new unknown FAs have baseline nearest class BenignTraffic (618/718) and all baseline distances > 2×t. A training-only cross-class-encroachment screen (Candidate 3, approach 4) would flag BrowserHijacking p0/p1 moves because those prototypes move toward regions containing many BenignTraffic training points (the 2,602 recovered knowns had baseline nearest class BenignTraffic). Whether this screen would catch unknown-capturing moves specifically is unknown without validation unknowns — a limitation, not a failure.

---

## 6. Design Candidate 4: Selective prototype freezing

### 6.1 Definition

A policy that permits movement **only** for prototypes meeting evidence of useful own-class coverage, and freezes (β = 0) all others. Each prototype row `i` (class `c`, slot `k`) receives a freeze/move decision based on training-only diagnostics.

### 6.2 Per-prototype scoring inputs (training-only)

| Signal | Computed from | Interpretation |
|---|---|---|
| Own-class assignment count | Training samples for which this prototype is the nearest own-class prototype | Higher = more useful coverage |
| Own-class distance distribution | Distances from own-class training samples to this prototype | Low mean/std = compact coverage |
| Utilization (Task 5F) | Fraction of validation/training assignments to this slot | Zero-utilization slots = unused |
| Cross-class competition on training | Training samples of *other* classes for which this prototype is nearest (global) | High = movement-risky |
| Prototype stability | Cosine similarity between KMeans center and trained prototype position (baseline checkpoint) | Low = KMeans and training disagree; move may destabilize |
| Class-level train count & dispersion | `n_train(c)`, own-distance std | Small/noisy classes → conservative |

### 6.3 Prototype categories

| Category | Criterion (training-only) | Policy |
|---|---|---|
| Useful | High own-class assignment count, low cross-class competition, stable | Allow movement within cap |
| Redundant | High own-class count, another prototype of same class covers overlapping region | Freeze or tight cap |
| Underutilized | Low/zero assignment count | **Do not automatically freeze** — see §6.4 |
| Cross-class risky | Nearest to many other-class training samples | Freeze (movement would recruit other-class points and potentially unknowns) |

### 6.4 Why not automatically freeze underutilized prototypes

Task 5F found 18 of 93 class×prototype slots receive zero validation assignments. Underutilization can reflect:

1. **Legitimate multimodality:** A class's true decision boundary may have modes not densely populated in training but present in validation/test. A low-utilization prototype may be covering a rare but real mode.
2. **Insufficient training coverage:** The prototype exists but no training sample fell closest to it (e.g. BenignTraffic p2, 950 rejected-only assignments — the slot exists but is starved). Freezing it permanently would prevent future coverage expansion.
3. **Task 5F's own caveat:** "single-prototype dominance does not determine rejection" — DDoS-ICMP_Flood rejects 99.9% on p1 with KRR 0.0029 vs Uploading_Attack 100% on p2 with KRR 1.0. Utilization is not a reliable proxy for usefulness.

Therefore, underutilized prototypes should receive a **tight cap + collateral screen**, not automatic freezing. Freezing should be reserved for prototypes with **positive evidence of cross-class risk** (signal 4 above).

### 6.5 Distinguishing useful vs risky prototypes

A prototype is *movable* only if all hold:
- Own-class assignment count above a training-derived floor (not zero, not an outlier-low count).
- Cross-class competition count below a training-derived ceiling.
- Angular stability with trained position above a threshold (KMeans ≠ trained prototype indicates instability).
- Class not in the margin>0-dominated set (where movement cannot reach `t`).

---

## 7. Strategy comparison table

| Method | Required inputs | Training-only? | Expected benefit | Main risk | Implementation complexity | Leakage risk | Compatible with frozen encoder? | Compatible with 93 fixed slots? |
|---|---|---|---|---|---|---|---|---|
| **A. Angular movement caps** | Baseline prototypes, candidate prototypes, per-prototype/class cap (design constant or training-derived) | Yes (cap fixed a priori; per-class dispersion from training) | Caps direction change; prevents extreme rotations like BrowserHijacking p0/p1 (54.2°–65.6°) | Cannot distinguish clean vs harmful movement at similar angles; overly tight caps erase KRR gain (108 DDoS-SlowLoris repairs) | Low (row projection in prototype_layer) | Low (cap set a priori) | Yes | Yes |
| **B. Class-specific movement budgets** | `n_train(c)`, class dispersion, per-class cross-class competition on training | Yes | Reallocates movement toward classes that need it; freezes well-covered classes | Per-class KRR noisy for small classes (n_val 35–665); budgeting may block useful minority-class movement | Low (per-class row limits) | Low (training-only statistics) | Yes | Yes |
| **C. Training-only unknown-distance safeguards** | Train embeddings + labels, baseline + candidate prototypes, distance envelopes/encroachment screens | Yes | Blocks moves that pull prototypes toward other-class training regions (where unknown captures concentrate per Task 5J) | Cannot guarantee unknown exclusion (unknowns not in training data); may over-block clean moves | Medium (distance screens over 5.4M training samples) | None (training-only) | Yes | Yes |
| **D. Selective prototype freezing** | Per-prototype utilization, own-class assignment count, cross-class competition, stability | Yes | Preserves clean movements (DDoS-SlowLoris: 49 recoveries, 0 collateral); blocks risky moves (BrowserHijacking p0/p1) | Underutilization ≠ uselessness; freezing may discard rare-mode coverage | Medium (per-prototype scoring + decision rule) | Low (training-only) | Yes | Yes |
| **E. Combined conservative strategy** | All above: cap + budget + safeguard + freeze decision | Yes | Layers of defense; each technique covers others' blind spots | Most complex to specify and audit; risk of over-constraint erasing all KRR gain | Medium-High (pipeline of screens) | Low (all inputs training-only or a priori) | Yes | Yes |

**Recommendation:** Strategy E (combined conservative strategy) as the primary design, applied via a staged pipeline: (1) freeze cross-class-risky prototypes (D-4 signal), (2) apply class-specific budgets (B), (3) apply per-prototype angular caps (A), (4) screen remaining moves with training-only unknown-distance safeguards (C). This order applies the strongest constraints first, minimizing FAR risk while preserving the clean DDoS-SlowLoris-style movements.

---

## 8. Next experiment design

### Primary experiment: Prototype-movement audit with training-only constraints

#### 8.1 Hypothesis

Constraining prototype movement via training-only angular caps, class-specific budgets, cross-class freezing, and training-only distance safeguards preserves most of Candidate A's KRR improvement (3,298 known recovered) while preventing the FAR inflation (718 unknown false accepts), by allowing only movements that do not recruit other-class training points or expand into unknown-dense embedding regions.

#### 8.2 Independent variable

Movement-control strength/configuration: the combination of (per-prototype angular cap, per-class budget, freeze decision rule, safeguard screen). Control group = Candidate A (unconstrained movement, as executed) and baseline (no movement). Experimental group = constrained movement per Strategy E.

#### 8.3 Fixed variables

- Encoder: frozen epoch-79 checkpoint `task5d3_fresh_31class_seed42/model/best_model.pth` (SHA-256 `29d19bedba52c121dcec30d778f06d2ca23c3912f74cc182ab7773adef4325bd`), no training, no gradient updates.
- Architecture: 41→128→64→32, dropout 0.2, embedding dim 32.
- Prototype tensor: 93 rows × 32 dims, 31 known classes × 3 prototypes, unknown class 31 has no row.
- Threshold: `t = 0.01360210180282595` (frozen, Task 5D.4 p90).
- Accept rule: accepted iff `min_distance < t` (strict).
- Class set: 31 known classes (0–30); unknown = 31.
- Data for control construction: training-known embeddings and labels only (zero class-31 rows, asserted).
- No validation unknown labels used in control construction.
- No test-set access.

#### 8.4 Control group

- Baseline: epoch-79 prototypes, no movement (KRR 0.1000004, FAR 0.0139884).
- Candidate A (unconstrained): 24 rows moved, KRR 0.0971766, FAR 0.0943375 (reference only, shows failure mode).

#### 8.5 Experimental group

Constrained prototype movement per Strategy E applied to the same 8 training-selected classes as Candidate A (classes {0, 2, 3, 11, 26, 28, 29, 30}), with:

1. **Freeze screen (Candidate 4):** Freeze prototypes with high cross-class competition on training-known samples (recomputed read-only from train embeddings + baseline prototypes).
2. **Class-specific budget (Candidate 2):** `β_c` per class from `n_train(c)` and dispersion.
3. **Per-prototype angular cap (Candidate 1):** `θ_max,i` from training dispersion + stability.
4. **Training-only safeguard (Candidate 3):** Reject moves causing cross-class encroachment on training-known samples or exceeding distance envelopes.

All moves applied to a copy of the baseline 93×32 tensor; unmodified rows bitwise identical to baseline.

#### 8.6 Data permitted during control construction

| Data | Permitted? | Use |
|---|---|---|
| Training-known features | Yes | Embedding pass, KMeans, distance screens |
| Training-known labels | Yes | Per-class grouping, own-class metrics |
| Training embeddings (precomputed) | Yes | All safeguard, budget, cap, freeze computations |
| Validation-known features | No (for construction) | Only for subsequent authorized validation evaluation |
| Validation-known labels | No (for construction) | Only for subsequent authorized validation evaluation |
| Validation-unknown features | **No** | Diagnostic evidence only (Task 5J); not used in construction |
| Validation-unknown labels | **No** | Diagnostic evidence only; not used in construction |
| Test features / labels | **No** | Completely locked |

#### 8.7 Validation evaluation protocol

Under a **separately explicit authorization**:

1. Load constrained 93×32 prototype tensor (read-only copy).
2. Single frozen validation inference pass (same as Task 5J: chunked, bitwise-identical encoder, identical sample order).
3. Compute KRR, FAR, confusion matrix, per-class KRR.
4. Compare against acceptance criteria (below).
5. Save all artifacts under a new experiment directory (never overwrite Task 5H/I/J artifacts).

#### 8.8 Metrics

- **Primary:** val KRR, val FAR (frozen threshold).
- **Guardrails:** per-class KRR increase ≤ 0.05 for classes with val n ≥ 100; val unknown median global-min distance must not collapse toward `t`; all 93 prototype slots finite; unknown class mapping unchanged.
- **Secondary (diagnostic):** per-class KRR and accept rate (focus: BenignTraffic c1, 10 minority 100%-rejection classes, DDoS-UDP/SYN floods); prototype utilization (eff, zero-utilization slots); share of rejected known at ≥2×t; margin-band flow; accepted-max distance vs `t`.

#### 8.9 Acceptance criteria

All criteria must be satisfied (averaged across seeds if multiple seeds used):

1. **Val KRR < 0.100000** (baseline 0.1000004281; pre-registered Task 5F bar, Task 5G §7).
2. **Val FAR ≤ 0.0139884** (baseline 125/8,936; pre-registered Task 5F bar, Task 5G §7).
3. Per-class KRR increase ≤ 0.05 for any class with val n ≥ 100 (guardrail, Task 5G §7).

All three criteria are pre-registered in Task 5G §7; no new numerical criteria are invented here.

#### 8.10 Failure criteria

Any of:
- Val FAR > 0.0139884 (pre-registered stop gate, Task 5G §7: "val FAR > 0.0139884 → stop; no test evaluation").
- Val KRR not < 0.100000 (no KRR signal).
- Per-class KRR increase > 0.05 for any class with val n ≥ 100 (regression guardrail).
- Any source file, model file, or prototype artifact modified outside the new experiment directory.

On failure: stop, do not proceed to secondary experiment or test evaluation without new approval.

#### 8.11 Reproducibility requirements

- Environment: `.venv_repro`, Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4, scikit-learn 1.9.1, CPU only.
- Seeds: torch 42, numpy 42; KMeans `random_state=42`; DataLoader `num_workers=0`, fixed order.
- Capture: git branch/commit/dirty status, dependency versions, platform, full config JSON, timings, checkpoint paths.
- Artifacts: new files only under a new experiment directory (never into `task5d3_*`, `task5h_*`, `task5i_*`, `task5j_*`); manifest recording all inputs, hashes, and outputs.
- Read-only memmap pattern (`np.memmap(mode='r')`) following Task 5E/5F.
- No existing file overwritten; no source modified.

### Secondary experiment (if primary is authorized and passes)

**Single-parameter ablation of the combined strategy:** run the constrained movement with one control dimension removed at a time (e.g. no angular cap, no budget, no safeguard, no freeze) to quantify each dimension's marginal contribution to KRR preservation vs FAR prevention. This informs whether the full combined complexity is warranted. Requires separate authorization after primary results.

---

## 9. Leakage matrix (§11)

| Data | Control construction | Hyperparameter selection | Validation evaluation | Final test evaluation |
|---|---|---|---|---|
| Training-known features | **Permitted** — embedding pass, KMeans, screens | Permitted (fixed a priori or training-derived) | Not permitted (evaluation data) | Permitted only via model, not direct access |
| Training-known labels | **Permitted** — per-class grouping | Permitted | Not permitted | Permitted only via model |
| Training embeddings | **Permitted** — all safeguard/budget/cap/freeze computations | Permitted | Not permitted | Permitted only via model |
| Validation-known features | **Not permitted** for construction | **Not permitted** | Permitted (under separate authorization) | Permitted only via model |
| Validation-known labels | **Not permitted** for construction | **Not permitted** | Permitted (under separate authorization) | Permitted only via model |
| Validation-unknown features | **Not permitted** — diagnostic evidence only (Task 5J) | **Not permitted** | Permitted (under separate authorization) | Permitted only via model |
| Validation-unknown labels | **Not permitted** — diagnostic evidence only (Task 5J) | **Not permitted** | Permitted (under separate authorization) | Permitted only via model |
| Test features | **Not permitted** | **Not permitted** | **Not permitted** | Permitted only under separate authorization, after validation clears all criteria |
| Test labels | **Not permitted** | **Not permitted** | **Not permitted** | Permitted only under separate authorization, after validation clears all criteria |

### Diagnostic vs construction-permitted evidence (explicit distinction)

**Diagnostic evidence (Task 5I/5J) — construction-prohibited:**
- All 718 new unknown false accepts (counts, classes, distances).
- Per-sample nearest-prototype attribution for flipped samples.
- Validation-unknown distance distributions.
- Any threshold selection based on validation unknown behavior.

**Construction-permitted (training-only):**
- Training-known features, labels, embeddings.
- Baseline prototype positions and distances to training samples.
- Class-level training statistics (n_train, dispersion, utilization).
- Cross-class competition among training-known samples.

**Evaluation-permitted (under separate authorization):**
- Validation-known and validation-unknown features/labels for metrics computation only (never for hyperparameter selection or control construction).

**Test data:** locked completely; accessed only under separate authorization after validation clears all pre-registered criteria.

---

## 10. Assumptions and limitations

| # | Assumption / limitation | Basis | Impact if violated |
|---|---|---|---|
| 1 | Forward-time prototype normalization makes stored norms inference-irrelevant; only direction matters. | `prototype_layer.py:104-106`, verified in Task 5J §3 | Angular caps based on direction remain valid regardless. |
| 2 | Training-only cross-class encroachment screens correlate with unknown-capture risk. | Task 5J: 718 unknown FAs won by modified prototypes whose baseline nearest class was BenignTraffic (618/718). | Safeguard may miss unknown captures if unknowns occupy regions unrepresented in training-known data (inherent open-set limitation). |
| 3 | Candidate A's class selection (training-only top-8 by median train distance) is a reasonable starting point. | Task 5H §2 | Other class selections may behave differently; audit does not evaluate them. |
| 4 | Per-class KRR for val n < 100 is noisy; class-level conclusions for minorities are indicative only. | Task 5G §7 power note | Guardrail applies only to val n ≥ 100; minorities assessed diagnostically. |
| 5 | Threshold retuning cannot separate recovered knowns from newly accepted unknowns. | Task 5I §7 / Task 5J §7.3 (distance distributions overlap; winner-gap medians 0.0034 vs 0.028) | Movement constraint is the correct control; threshold is not an alternative remedy. |
| 6 | DDoS-SlowLoris-style clean moves exist and are reproducible. | Task 5J Ranked B (49 own-class recoveries, 0 collateral) | If clean moves don't generalize, constrained movement may yield near-zero KRR gain. |
| 7 | No validation unknown labels may be used to select caps/budgets/safeguards. | Task 5K §5.3 explicit restriction | Violating this would invalidate the scientific integrity of the design. |
| 8 | Encoder geometry (which made unknowns sit nearest to BenignTraffic) is unchanged and unexamined here. | Task 5J §12 | Prototype movement alone may be insufficient for classes whose clouds sit at 0.2–0.9 distance (Task 5G Candidate D, encoder-side, blocked). |

---

## 11. Evidence traceability

All quantitative claims trace to existing artifacts:

| Claim | Evidence artifact |
|---|---|
| Baseline KRR 0.1000004281 / FAR 0.0139883617 | Task 5H `acceptance_criteria.json`; Task 5I `forensics_summary.json`; Task 5J `report_facts.json` |
| Candidate A KRR 0.0971765925 / FAR 0.0943375112 | Same three artifacts |
| 3,298 recovered knowns / 718 new unknown FAs / 0 reversals | Task 5J `report_facts.json` (`flips.K_new=3298`, `U_new=718`, `K_rev=0`, `U_rev=0`) |
| 108 own-class / 3,190 cross-class recoveries | Task 5J `report_facts.json` (`k_new.own_class_captures=108`, `cross_class_captures=3190`) |
| 260 true-class-modified / 3,038 true-class-unmodified recoveries | Task 5J `report_facts.json` (`k_new.true_class_modified=260`, `true_class_unmodified=3038`) |
| All 718 unknown FAs won by modified prototypes | Task 5J §5 / `report_facts.json` |
| 125 legacy unknown FAs bitwise unchanged | Task 5J §7 / `unknown_false_accept_stability.csv` |
| Angular displacement 33.3°–65.6° (median 54.2°) | Task 5J `report_facts.json` (`prototype.median_angular_displacement_rad=0.9459`) |
| Stored norms baseline 1.06–7.38 → candidate 1.0 | Task 5J `report_facts.json` (`prototype.median_stored_norm_baseline=5.2392`, `candidate=1.0`) |
| DDoS-SlowLoris: 49 own-class, 0 unknown, 0 other-class | Task 5J Ranked B / `prototype_attribution_table.json` (slots 33–35) |
| BrowserHijacking p0/p1: ~297 unknown + ~1,040 other-class known, ~21 own | Task 5J Ranked A/B (slots 6–7) |
| Threshold t = 0.01360210180282595 | Task 5H §4 / Task 5D; frozen throughout |
| 93 = 31 × 3 prototype layout | `prototype_layer.py:33`, Task 5G AUDIT-1 |
| Unknown class 31 has no prototype row | `protoids_model.py:46-48`, Task 5I §2.2 |
| Forward normalizes prototypes; norms don't affect distance | `prototype_layer.py:104-106`, Task 5J §3 |
| Acceptance bar val KRR < 0.100000 AND val FAR ≤ 0.0139884 | Task 5G §7, Task 5F bar |

No claim in this report rests on evidence not yet produced. Any numerical cap/budget value not derived from training-only information is explicitly marked as a design constant to be fixed a priori, never optimized on validation outcomes.

---

## 12. Deliverables

Created under `reports/` and `experiments/reproducibility_2026_12_05/task5k_design_audit/`:

| Deliverable | Path | Contents |
|---|---|---|
| Main audit report | `reports/task5k_prototype_movement_control_design_audit.md` | This document — all 14 sections |
| Design manifest | `experiments/reproducibility_2026_12_05/task5k_design_audit/design_manifest.json` | Evidence base, verification results, scope, stopping rule |
| Strategy comparison table | `experiments/reproducibility_2026_12_05/task5k_design_audit/strategy_comparison.md` | §7 comparison table as standalone markdown |
| Leakage matrix | `experiments/reproducibility_2026_12_05/task5k_design_audit/leakage_matrix.md` | §9 matrix + diagnostic/construction distinction |
| Proposed experiment protocol | `experiments/reproducibility_2026_12_05/task5k_design_audit/experiment_protocol.md` | §8 experiment design (hypothesis, variables, criteria, reproducibility) |
| Assumptions and limitations | Included in main report §10 | Standalone section in main report |
| Evidence references | Included in main report §11 | Traceability table |

No runnable experiment code is placed in the design audit directory. All files are documentation, JSON manifests, or mathematical pseudocode only. The directory contains no `.py` implementation scripts, no training drivers, and no inference code.

---

## 13. Final verification (§13)

| Check | Status |
|---|---|
| No source files modified | Verified — only `Read` used on `src/protoids/*.py` |
| No model files modified | Verified — no writes to any `.pth` file |
| No prototype arrays modified | Verified — no writes to `candidate_prototypes.npy` or checkpoint prototype tensors |
| No training performed | Verified — no optimizer, no `train_protoids.py` invocation |
| No forward pass performed | Verified — design audit only; no inference executed |
| No validation inference performed | Verified — no validation forward pass in this task |
| No test data accessed | Verified — test set never loaded or evaluated |
| No threshold changed | Verified — `t = 0.01360210180282595` treated as frozen constant |
| No historical reports overwritten | Verified — new report at `reports/task5k...rd.md` only |
| All claims traceable to existing evidence or marked as hypotheses | Verified — §11 traceability table; §10 limitations list |

---

## 14. Stopping rule (§14)

After completing this audit:

- **Do not** implement the recommended strategy (Strategy E or any variant).
- **Do not** run a prototype movement experiment.
- **Do not** train or fine-tune the model.
- **Do not** run validation inference.
- **Do not** access the test set.
- **Do not** begin Task 5L.

**Write the final report and stop.** Await explicit user approval before any implementation, experiment, training, inference, or test-set access.

---

*End of Task 5K audit. All outputs are design-only and read-only. Task 5H/I/J artifacts and all source files remain unmodified.*
