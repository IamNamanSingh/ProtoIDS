# Task 6F Synthetic Test Summary

Generated: 2026-12-05
Suite: `tests/dnn_edgeiiot/` (6 modules, synthetic in-memory data only)
Runner: `python -m unittest discover -s tests/dnn_edgeiiot`
Environment: Python 3.12.4, torch 2.15.0+cpu, numpy 1.26.4 (`.venv_repro`)

## Result

| Metric | Value |
|---|---|
| Tests run | 79 |
| Passed | 79 |
| Failed | 0 |
| Errors | 0 |
| Overall | PASS |

Per-module:

| Module | Run | Passed | Failed | Errored |
|---|---|---|---|---|
| test_model | 21 | 21 | 0 | 0 |
| test_loss | 11 | 11 | 0 | 0 |
| test_prototype_init | 14 | 14 | 0 | 0 |
| test_dataset | 18 | 18 | 0 | 0 |
| test_training | 6 | 6 | 0 | 0 |
| test_checkpoint | 9 | 9 | 0 | 0 |

## What was verified

- **test_model.py** — encoder output shape/dim, L2-normalized embeddings, deterministic forward in eval mode,
  distance matrix shape (batch x 12), logits shape, prototype matrix shape (36 x 32), finite outputs,
  prototype class-slice convention `prototypes[3c:3c+3] -> class c`, invalid contract arguments rejected
  (wrong input_dim/embed_dim/n_known/prototypes_per_class/unknown_index), train/eval toggle behavior.
- **test_loss.py** — known labels accepted; unknown label 12, negative labels, labels >= 13 rejected;
  gradient flow to encoder parameters and to prototypes explicitly; gradients zeroed between steps;
  total_loss structure (class_loss, compact_loss, loss) and finiteness enforcement.
- **test_prototype_init.py** — 36 prototypes total, 3 per class, L2-normalized rows, deterministic init
  (seed 42), different seed -> different result, correct class-prototype ordering, no cross-class assignment,
  empty-cluster fallback, small-class handling, label-domain guards reject unknown 12 / negative / missing classes.
- **test_dataset.py** — explicit path loading (no globbing), mmap without full RAM copy, shape/dtype/finiteness
  validation, row-count enforcement (relaxed via strict_row_count=False for synthetic tests),
  label-domain checks per partition, test partitions excluded, `assert_no_test_loader` guard, unknown_val kept
  separate from training interface.
- **test_training.py** — one synthetic training batch and one synthetic validation batch, optimizer step changes
  parameters, scheduler step works, deterministic seeding, label-domain rejection of unknown in training.
- **test_checkpoint.py** — save/load round-trip, resume restores model/optimizer/scheduler/RNG/epoch/best_val_loss,
  RNG state restored after restore, incompatible checkpoints rejected (wrong input_dim, embed_dim, class count,
  feature order, missing required key), never silently reshapes or partially loads.

## Constraints honored (implementation + synthetic testing only)

- No real training executed (`fit()` defined but never called).
- No real-data inference or forward pass on real arrays.
- No KMeans/prototype fitting on real embeddings.
- No threshold calibration (no decision threshold implemented).
- No test-set arrays opened (no test DataLoader constructible).
- Unknown index 12 masked from all supervised loss paths.
- No modification of Task 5*, Task 6A-6E, or CICIoT23 files; no X-IIoTID access.

## Limitations

All validation is synthetic. Real-data behavior (training convergence, validation KRR/FAR,
threshold selection) has not been measured and requires explicit user approval plus an authorized
training run before Task 6G.

## Deliverables

See `experiments/dnn_edgeiiot_task6f_implementation/`:
implementation_manifest.json, implementation_integrity.json, test_results.json,
synthetic_test_summary.md, configuration_snapshot.json, artifact_provenance.json, safety_audit.json,
and `reports/task6f_dnn_edgeiiot_implementation_report.md`.
