# Task 5G Report — Class-Aware Prototype Initialization: Experimental Design & Feasibility Audit

**Task:** 5G — Class-Aware Prototype Initialization: Experimental Design & Feasibility Audit (ProtoIDS open-set IDS)  
**Status:** COMPLETE — design-only; report ready for review; NO implementation performed  
**Date:** 2026-12-06  
**Environment:** `.venv_repro` (Python 3.12.4, torch 2.15.0+cpu, CPU)  
**Working directory:** `C:\Users\LENOVO\Desktop\workspace\Capstone Project`

## 1. Mandate and scope (verbatim)

Task 5G is a strictly **read-only design task**: produce a reviewed/approvable experimental protocol for testing whether class-aware, multimodal prototype initialization can reduce known-class rejection (KRR) while preserving unknown-class detection (FAR).

Confirmed for this task: no model load, no forward pass, no training, no resume, no checkpoint load/eval, no prototype initialization, no test-set access, no architecture/prototype-count/threshold/hyperparameter changes, no source modifications, no Task 5B–5F artifact overwritten, no experimental checkpoint. All new artifacts under `experiments/reproducibility_2026_12_05/task5g_experimental_design/`; this report at `reports/task5g_experimental_design_report.md`. Candidates B/C/D are specified as designs only and are not implemented. Task 5H is not started. **STOP after this report — explicit approval required before any implementation.**

## 2. Decision requested

Approve the pre-registered protocol below (Candidates A and C in the first matrix arm; Candidate A recommended first). On approval, Task 5H may implement Candidate A only. Candidates B, C, D require separate decisions. No code runs, no training, and no test evaluation occur without that approval.

## 3. Baseline operating point (verified, read-only)

From Task 5D.3/5D.4 artifacts (checkpoint `task5d3_fresh_31class_seed42/model/best_model.pth`, epoch 79, val_loss 0.02877):

| Quantity | Value |
|---|---|
| Frozen threshold `t` (p90 of known-val min distance) | 0.01360210180282595 |
| Train | 5,449,718 known / 0 unknown (scaler `n_samples_seen_` = 5,449,718) |
| Validation | 1,167,915 known / 8,936 unknown (total 1,176,851) |
| Test (LOCKED — reference only) | 1,167,779 known / 9,072 unknown |
| Val KRR | 116,792 / 1,167,915 = **0.1000004** |
| Val FAR | 125 / 8,936 = **0.0139884** |
| Test KRR (reference) | 0.1005027 | Test FAR (reference) | 0.0151014 |

Rejection decomposition on validation (Task 5E Phase 3):
- **90.94%** of rejected known samples: `margin <= 0` (own class nearest but too far — under-coverage / distance-magnitude driven).
- **9.06%**: `margin > 0` (a competing class is closer — prototype placement within the true class cannot fix these).
- **50.10%** (58,508 samples): rejected at `≥ 2 × t` — unreachable by threshold retuning.
- **10 classes reject 100%**: c0 Backdoor_Malware (val 93), c2 BrowserHijacking (158), c3 CommandInjection (132), c5 DDoS-HTTP_Flood (706), c11 DDoS-SlowLoris (620), c17 DoS-HTTP_Flood (1,833), c26 Recon-PingSweep (45), c28 SqlInjection (148), c29 Uploading_Attack (35), c30 XSS (91).
- **BenignTraffic (c1)** is the largest absolute contributor: 22,385 rejected / class KRR 0.8134 = 19.2% of all rejections; bimodal prototype usage [12,796 / 13,773 / 950] with prototype 2 starved and all of its assignments rejected; accepted max own-distance 0.0135996 < t.
- Unknowns: global min distance median 0.1133 (8.3 × t); all 125 accepted unknowns predicted nearest to BenignTraffic; max accepted distance 0.0135434 < t (FAR errors sit just under threshold).
- Prototype utilization (Task 5F): 18 of 93 class×prototype slots receive zero validation assignments; 18 of 31 classes have ≥ 1 zero-utilization slot; 9 classes show dominant-prototype share ≥ 99.8%.

From Task 5F, the proceed-to-test bar: **val KRR < 0.1000 with val FAR ≤ frozen 0.0139884**. (Baseline val KRR is 0.1000004 — the bar is deliberately just below baseline.)

## 4. Current initialization audit (abridged; full detail with code refs in the protocol)

The audited procedure (`src/protoids/prototype_layer.py:initialize_prototypes`, called from `src/protoids/run_task5d3_training.py:282`):

1. **Layout:** one learnable tensor (93, 32) = 31 known classes × 3 prototypes × 32 dims; class `c` owns rows `[3c, 3c+3)`; no prototype row for unknown class 31 (injected as distance 1e6 at inference).
2. **KMeans:** per class, `KMeans(n_clusters=3, random_state=42, n_init=10)` on that class's training embeddings (sklearn 1.9.1 defaults: k-means++, max_iter 300, tol 1e-4, lloyd); centers written into the tensor rows.
3. **Data:** encoder forward (no_grad, eval) over the full train split only; train split asserts zero unknowns; class 31 never submitted to KMeans.
4. **Empty handling:** a class with zero train samples skips KMeans — its 3 slots keep the random `N(0, 0.1)` init. Not triggered by current data (smallest train class 140).
5. **Geometry note:** KMeans minimizes Euclidean distance on normalized vectors; inference uses cosine distance `1 − z·p` — related but not identical objectives (centers are means of unit vectors, re-normalized at inference).
6. **Leakage checks pass:** scaler fit on known-only train rows; init on train embeddings only; threshold frozen from Task 5D.4; test never enters the pipeline. Preservation flags in experiment_record.json all clean.
7. **Reproducibility:** torch/numpy seeds 42 set before model creation; KMeans random_state 42; but the embedding pass uses `train_loader` with `shuffle=True`, so KMeans++ seeding is seed-determined yet order-sensitive — record seed + library versions, do not expect mathematical order-invariance.
8. **Training drift:** prototypes are `nn.Parameter`s moved by compactness/classification loss over 100 epochs — initialization sets the basin only; any KRR claim must survive full training.
9. **Prediction semantics:** `predict_unknown` — UNKNOWN iff `min_distance > threshold` (strict); accepted iff `< threshold`.

## 5. Feasibility analysis (minority classes, read-only)

Computed solely by aggregating Task 5E Phase 3 `phase3_analysis.json` and Task 5F outputs — no new computation, no model access.

- **Numerically feasible everywhere:** smallest train class 140 ≥ k=3; KMeans k=3 computable for all 31 classes. Smallest val class 35 → per-class KRR there is noisy (diagnostic only).
- **Not all rejections are fixable by prototype placement:** 4 of the 100%-rejection classes (Uploading_Attack, XSS, SqlInjection, Backdoor_Malware) reject 100% with 0% far-from-all share — competitors are closer, so moving true-class prototypes cannot help; their embedding clouds sit at 0.3–0.5 distance ≫ t. These need **encoder-side intervention first** (documented as Candidate D, blocked on a separate training approval).
- **Where placement *can* help:** rejected samples whose own-class distance sits just above `t` — validation bands `[t, 1.1×t)` (15,519), `[1.1×t, 1.25×t)` (15,057), `[1.25×t, 2×t)` (27,708), totaling 58,284 known ≈ 5% of validation known — plus BenignTraffic (rejected median 0.0531 ≈ 2.4×t; min 0.0136047 ≈ 1.0×t; 97.5% far-from-all), the largest rejection contributor.
- **Verdict:** with a frozen encoder, class-aware initialization should be expected to yield a **modest, targeted** KRR reduction, not a structural fix. The structural ceiling (~half of rejections unreachable by placement) is a reason to run the controlled experiment and measure, not a reason to promise an outcome.

FAR risk to manage: all 125 accepted unknowns are BenignTraffic-nearest with distances below t; changes to BenignTraffic prototypes are the highest-FAR-risk modification, so the val-FAR guardrail is essential.

## 6. Candidate designs (on paper only; none implemented)

| Candidate | Concept | Data | Slots | Code surface | FAR risk | Expected effect | Disposition |
|---|---|---|---|---|---|---|---|
| Control | Current Task 5D.3 procedure | Train embeddings | 93 fixed | none (baseline) | baseline | baseline | matrix arm |
| A | Targeted class-aware re-init at fixed k=3; warm-start from trained prototypes + k-means++ restarts (n_init=25) for distance-driven near-threshold classes; frozen encoder | Train embeddings only | 93 fixed | `initialize_prototypes` extension (per-class config) | medium (BenignTraffic) | small–moderate, `[t, 2×t)` bands | **RECOMMENDED FIRST** |
| C | Coverage-first multimodal seeding (per-class medoid + greedy farthest-point; optional single KMeans polish) | Train embeddings only | 93 fixed | `initialize_prototypes` replacement/mode flag | medium | targets ≥ 2×t tail where clouds permit | second matrix arm |
| B | Class-aware slot reallocation (variable k_c, Σ = 93) | Train embeddings | variable | ragged PrototypeLayer storage + masked forward + checkpoint format | medium–high | uncertain, largest possible | **DEFERRED** |
| D | Encoder repair prerequisite then re-init | Train embeddings | 93 fixed | encoder + training loop + init | requires new experiment | structural (100%-rejection minorities) | **BLOCKED, documented** |

All candidates keep architecture, (93, 32) tensor (B excepted), embedding dim 32, frozen threshold, and training embeddings only for initialization.

## 7. Controlled experiment design (for execution after approval)

- Matrix: candidates {Control, Candidate A, Candidate C} × seeds {42, 123, 2026}.
- Data: training embeddings for initialization; **validation set only for metrics**; test set LOCKED.
- Flow (specification): load Task 5D.3 checkpoint read-only → forward train → candidate init → write candidate `prototypes.npy` under `task5g_experimental_design/` (never into task5d3 dirs, no overwrite) → fresh training mirroring 5D.3 config → validation metrics.
- Hyperparameters fixed a priori (no validation-set tuning — leakage of the threshold calibration set).
- Within-subjects paired per-sample comparison; report mean ± std across seeds; McNemar or bootstrap CI pre-registered as analysis method.

## 8. Metrics and pre-registered acceptance criteria

**Primary pass:** val KRR < 0.100000 AND val FAR ≤ 0.0139884 (averaged across seeds).  
**Guardrails (any violation → stop, no test evaluation):** per-class KRR increase ≤ 0.05 for any class with val n ≥ 100; 93 slots / 3 per class unchanged for A and C; val unknown median global-min distance must not collapse toward `t`.  
**Secondary (diagnostic):** per-class KRR/accept rate (BenignTraffic, the 10 × 100%-rejection classes, the flood classes), prototype utilization/effective prototypes and zero-util slots, share rejected at ≥ 2×t (reduce the 58,508), margin-band flow, unknown distance distribution and accepted-unknown max distance vs `t`.

Test set: evaluated only after separate explicit approval and only if validation clears all criteria. Aggregate KRR on n = 1,167,915 known gives ample power for gating; per-class KRR for val n 35–665 is diagnostic only.

## 9. Reproducibility plan

Environment pinned (`.venv_repro`, versions above, CPU); seeds torch 42 / numpy 42; KMeans `random_state` recorded; DataLoader `num_workers=0`; order dependence of `shuffle=True` documented. Every run captures git branch/commit/dirty status, dependency versions, platform, python executable, config JSON, timings, and paths. Outputs are new files only under `task5g_experimental_design/` + manifest `task5g_manifest.json`; analysis scripts use `np.memmap(mode='r')` (Task 5E/5F pattern). This protocol + manifest + report form the complete reviewable specification for Task 5H.

## 10. Risks and limitations

- Frozen-encoder bound: roughly half of validation rejections are at ≥ 2×t or in clouds with min distance 0.2–0.9 ≫ t; placement cannot reach `t`. Expect modest movement, not elimination of the ~10% KRR.
- Prototype drift over 100 training epochs can amplify or erase init effects.
- Euclidean KMeans vs cosine inference geometry mismatch.
- Order sensitivity of KMeans++ under shuffled train loading (mitigated by fixed seed + recording).
- Small-class noise (val n 35–665) for the minority classes.
- FAR leakage via BenignTraffic prototypes (mitigated by guardrail).
- True-class-only utilization attribution (Task 5F limitation); globally-nearest attribution unavailable without embeddings (would require a forward pass — may be added in Task 5H analysis if approved).
- Empty-class random-fallback is latent risk if class composition changes (not triggered by current data).

## 11. Change surface for Task 5H (future only)

Expected touches: `src/protoids/prototype_layer.py` (`initialize_prototypes` extension for A/C — forward unchanged) plus a new driver under `task5g_experimental_design/`. No changes expected to `encoder.py`, `training.py`, `dataset.py`, `protoids_model.py` for A/C. Candidate B would additionally require ragged storage, masking, and a checkpoint format change — explicitly deferred. Nothing in this list is touched by this task.

## 12. Approval gates and stopping conditions

- This report awaits explicit user approval; no implementation, training, experimental checkpoint, or Task 5H until approved.
- On approval: Candidate A only in Task 5H. B/C/D remain designs-only.
- Future-run stopping conditions: val FAR > 0.0139884; any class (val n ≥ 100) KRR increase > 0.05; val KRR not < 0.100000 after Candidate A → do not proceed to B/C without new approval.

## 13. Deliverables

| Path | Role |
|---|---|
| `experiments/reproducibility_2026_12_05/task5g_experimental_design/task5g_design_protocol.md` | Full experimental protocol (audit AUDIT-1…AUDIT-10, feasibility table, candidates A–D, experiment matrix, acceptance criteria, reproducibility plan, risks, approval gates) |
| `experiments/reproducibility_2026_12_05/task5g_experimental_design/task5g_manifest.json` | Machine-readable artifact inventory with preservation confirmation |
| `reports/task5g_experimental_design_report.md` | This report |

## 14. Bottom line

Class-aware, multimodal prototype initialization is **feasible to test** (all classes have ≥ 3 × k samples; train-only initialization is leak-free; the design surface is small) but is **not a structural fix**: roughly half of validation rejections sit beyond what prototype placement can reach with a frozen encoder, and four 100%-rejection classes are competing-class problems. The honest experiment is a small, controlled, validation-only measurement with pre-registered acceptance criteria (val KRR < 0.1000, val FAR ≤ 0.0139884, per-class guardrails) and a hard stop before touching the test set.

**STOP. This is a design deliverable only. Nothing is implemented. Task 5H requires explicit approval; Candidates B/C/D are not implemented.**
