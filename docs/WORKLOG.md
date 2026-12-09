# WORKLOG — how we got here (distilled)

Full narrative is in git history (`git log --oneline main`). This is the
condensed version so a future reader doesn't have to reconstruct it.

## Sept — foundations (both authors)

- CICIoT2023 + Edge-IIoTset forensic analysis, leakage columns identified
  (IPs, ports, timestamps, payloads), preprocessing pipelines, dev subset
  (~235k rows), RF/GBM/MLP baselines.
- Fixed a double-scaling bug that produced 1–2% accuracy (scaler re-fit on
  already-scaled parquet → std ~1e-06 → 915k outliers).
- ProtoIDS implemented: MLP encoder → L2-normalized embedding → learnable
  per-class prototypes, cosine distance, UNKNOWN via calibrated threshold.
  Fixed GPU device mismatch and logit-scale collapse (−16 × distance).

## Sept 15 — Ashvin's line (`archive/protoids-next-e6cadb3`)

Full-data 5.5M training: accuracy 0.84 (dev) → 0.9616 (full), AUROC 0.9487.
Autoencoder pretraining (MSE 0.239 → 0.020). **Caveat recorded by Ashvin
himself:** those open-set numbers were leaky (scaler fit on all 34 classes
before withholding) and must not be cited as valid open-set results.

## Sept 26 — Naman's line (now `protoids-handoff-docs` base)

True open-set pipeline, threshold analysis, distance-distribution analysis
(`a7bdcb2`…`78a6dac`). This line is the ancestor of the Dec handoff branch.

## Sept 30 — branches pulled, X-IIoTID added (Ashvin)

- Local `protoids-next` was an orphaned root; archived it, reset to Naman's
  finalized handover (`50607c8`), restored untracked data artifacts.
- X-IIoTID downloaded from Kaggle (355,308,902 bytes, sha256
  `7b929005…ffd98a0`). Loader with runtime schema discovery (real file is the
  68-column release: `class1/2/3`, not the 42-column variant).
- Leakage filter tokenises names — substring matching wrongly dropped
  `Scr_ip_bytes`, `Avg_ideal_time`, etc. Dropped third-party IDS verdicts
  (`anomaly_alert`, `OSSEC_*`) as non-observable behaviour.
- Withheld initially by frequency, then corrected to a justified set
  (Scanning_vulnerability, Dictionary, Reverse_shell) spanning three attack
  categories. Protocol verified: scaler fitted on exactly the known-train
  rows, withheld classes absent from training.
- Reference run (K=3): known acc 0.9938, AUROC 0.8629, AUPR 0.4570.
- Single-seed sweep picked K=1/dim64 (+6pp AUROC). **Later retracted** —
  see cross-validation below.
- Colab tooling built (local runtime + hosted T4). T4 data transfer via
  chunked zip after the contents API rejected the 355 MB CSV.

## Oct 1 — cross-validation overturns the headline

Three withholding protocols (S1 ours, S2 disjoint, F whole families), each
with K=1/dim64 and K=3/dim32:

- AUROC spans **0.7512 → 0.9245** purely from the withholding choice.
- K=1 wins AUROC on S1/F, **loses on S2**. "K=1 beats K=3" not established.
- AUPR is the stable metric; family holdout (F) is the strongest protocol.
- Temporal split added; discovered attacks cluster early in the 303-day span,
  so pure temporal splits contain no unknowns in val/test.
- Corrected `results/documented/X-IIoTID/README.md`, added
  `CROSS_VALIDATION.md`. Committed `4c5d1b3`.

## Oct 1–2 — the noise measurement (most important finding)

Re-running the S1 sweep with identical config/seed/protocol gave AUROC
differences up to **0.164**, sd **0.068**, Spearman rank correlation between
runs **0.319 (n.s.)** — the ranking was uncorrelated with itself.

Noise probe (3 seeds, one config): AUROC sd 0.060, AUPR sd 0.090, but known
accuracy sd **0.0004**. Conclusion: single-run gaps < ~0.05 AUROC (35 seeds
needed for 0.02) are unmeasurable at this budget; the 18-config grid ranking
was noise.

Attempted determinism (cuDNN deterministic, TF32 off, per-trial re-seed,
CUBLAS workspace). Still not bitwise reproducible on this GPU stack, so
multi-seed averaging is the sound basis, not determinism flags.

## Oct 2026 — Colab saga

- `colab exec` has **no `-c` flag** (stdin or `-f` only) — broke every script.
- `colab status` exits 0 for nonexistent sessions → phantom reuse.
- Session VM reaped mid-run with `cells.json` only on the VM → 15 trials lost.
  Henceforth: mirror results locally immediately.
- `colab ssh` finally set up: dedicated passphrase-less key (the CLI derives
  the pubkey from the key *file*, bypassing ssh-agent), ProxyCommand with
  `-i`, no `%p`. SSH auto-creates a **CPU** runtime unless `--gpu` is given.
- The offer of the T4's 15.6 GB never materialised as speedup: trials are
  Python/data-bound, T4 ran 163 s vs local 3050's 109 s.

## Dec 8 — Naman's handoff branch

`protoids-handoff-docs` (`18cf537`, `e25d7ce`, `a1711f9`): six handoff docs,
publication audit/manifest, and Task 5D.2 training reliability
(`--resume` checkpointing, label validation, known-only val metrics).
Docs reference code not in git (DNN-EdgeIIoT impl, both test files, X-series
artifacts) — they live on his Windows machine.

Key verdicts from his X22 audit: X-IIoTID **BLOCKED** (license unresolved),
UNSW-NB15 cleared with limitations (Kaggle mirror unverified).

## Dec 8 — port + ablation + multiseed (this work)

- Ported Task 5D.2 onto our X-IIoTID line (`8132405`): `training.py`
  wholesale, `--resume` adapted by hand. Fixed two bugs in his version:
  swapped fp/fn in open-set counts, missing checkpoint-dir creation.
  Wrote the missing `test_training_reliability.py` (10/10 pass).
- DNN-EdgeIIoT dropped per Ashvin's direction (70%, hallucinated classes).
- **Multiseed K sweep** (108 cells, local + Colab): only k5_e64 significantly
  beats the k3_e32 incumbent, and only on AUPR. K=1 significantly worse.
- **Cumulative ablation P0→P8** (99 cells): L2 normalization is the
  load-bearing component (−0.202 AUROC); fc1, learnable prototypes, and
  compactness also matter; dropout/BatchNorm/fc2/KMeans are free to remove.
  25 epochs optimal. Report: `colab/REPORT.md`.
- Nothing committed during the overnight runs except the 5D.2 port, per the
  commit-only-on-milestones rule. Everything below that rule's threshold
  (routine sweep progress) stayed uncommitted until this push.

## Open threads

- X-IIoTID license decision (blocked per Naman, in use by us).
- Validate the simplified P3 encoder at 6 seeds before adopting.
- Merge `protoids-handoff-docs` docs, updated for these findings.
- UNSW-NB15 authoritative re-download.
