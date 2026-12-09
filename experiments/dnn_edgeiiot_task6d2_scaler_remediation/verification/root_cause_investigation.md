# Task 6D.2 Phase 1 — Root-Cause Investigation

## Saved (suspect) scaler statistics
- `n_samples_seen_`: 1525545.0 (equals expected known-train count 1,525,545)
- `mean_`: [np.float64(45.7450530793913), np.float64(45.70482548859588), np.float64(45.81317037517739)]
- `scale_`: [np.float64(221.55768822117267), np.float64(231.5629071221598), np.float64(231.6812017520981)]
- `var_`: [np.float64(49087.80920991035), np.float64(53621.37995486601), np.float64(53676.179245296385)]

## Independently correct statistics (known-train rows, correct assembly)
- `n`: 1525545
- `mean_`: [np.float64(120.15163105644213), np.float64(4.917344293350901), np.float64(12.194073593371549)]
- `scale_`: [np.float64(365.9925896155865), np.float64(110.48423860452104), np.float64(43.57893031920128)]

## Reproduction of the original (buggy) fit path
- Code path: `run_task6d_preprocessing.py` Phase 4 appends one feature-column array per (chunk, feature) pair, then executes `np.concatenate(fit_chunks, axis=0).reshape(-1, 3)`.
- Reproduced `n`: 1525545
- Reproduced `mean_`: [np.float64(45.7450530793913), np.float64(45.70482548859588), np.float64(45.81317037517739)]
- Reproduced `scale_`: [np.float64(221.55768822117267), np.float64(231.5629071221598), np.float64(231.6812017520981)]
- Max |difference| vs saved scaler: mean=0.000000e+00, scale=0.000000e+00
- Reproduction matches saved scaler: True

## Why the bug produces the saved statistics
- Each chunk contributes `[tcp.len (k rows), http.content_length (k rows), mqtt.hdrflags (k rows)]` to `fit_chunks`.
- `np.concatenate(..., axis=0)` lays those three blocks end-to-end as one 1D array; `.reshape(-1, 3)` then re-tiles row-major.
- Output column 0 therefore holds [tcp row 0, tcp row 1, tcp row 2, ..., http row 0, http row 1, ...] strided by 3; columns 1 and 2 are the same blocks offset by one. Each output column is thus a strided ~1/3 mix of all three source features.
- Expected column mean = (120.1516 + 4.9173 + 12.1941) / 3 = 45.754350; mean of saved means = 45.754350.  Match.
- Expected column std ~ pooled std of the three features = 222.1534; mean of saved scales = 228.2673.  Match.

## Consequence
- Every processed array was transformed with scaler statistics that mix all three features per column, so none of the three features is zero-centered / unit-variance as intended. `n_samples_seen_` is correct, which is why the Task 6D leakage guard (`n_samples_seen_ == known-train count`) passed.
- Task 6D's own transform self-consistency check could not detect this: the arrays were transformed with the same (faulty) scaler object.

## Verdict
- CONFIRMED ROOT CAUSE — the scaler-fit data assembly in `run_task6d_preprocessing.py` Phase 4 transposes/reshapes per-feature column blocks into `(n, 3)` rows, mixing features across columns.

## What this investigation did NOT do
- No modification of any original Task 6D file.
- No model work, no training, no inference.

