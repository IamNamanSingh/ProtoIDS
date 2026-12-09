# Task 6D.1 — Implementation Safety Audit (read-only)

## Scripts inspected
- `run_task6d_partitioning.py` (23,741 bytes)
- `run_task6d_preprocessing.py` (16,189 bytes)
- `task6d_lib.py` (6,043 bytes)

## Determinism evidence
- seed_hardcoded_in_lib: True
- seed_passed_to_split: True
- group_order_from_csv_occurrence: True
- whole_group_assignment: True
- no_unknown_in_train_by_construction: True
- scaler_fit_known_train_only: True
- manifest_serves_as_provenance: True
- temp_map_removed_after_pass2: True

## Manifest re-read determinism
- SHA-256 pass 1: cbd63b6f5d9afa41858e229e06db40e389158efa2be571fea792082cf1ed12a0
- SHA-256 pass 2: cbd63b6f5d9afa41858e229e06db40e389158efa2be571fea792082cf1ed12a0
- Identical: True

## Training/model keywords found in scripts (should be none outside sklearn StandardScaler)
- run_task6d_partitioning.py: {'size_bytes': 23741, 'seed_42_present': False, 'csv_opened_read_only': True, 'outputs_under_t6d': True, 'training_or_model_keywords_found': {'inference': 1}}
- run_task6d_preprocessing.py: {'size_bytes': 16189, 'seed_42_present': False, 'csv_opened_read_only': True, 'outputs_under_t6d': True, 'training_or_model_keywords_found': {'.fit(': 1, 'threshold': 1, 'inference': 1}}
- task6d_lib.py: {'size_bytes': 6043, 'seed_42_present': True, 'csv_opened_read_only': True, 'outputs_under_t6d': True, 'training_or_model_keywords_found': {}}

## Read-only compliance
- The audit script writes only under `experiments/dnn_edgeiiot_task6d1_independent_audit/`.
- The dataset, all Task 6D artifacts, and all Task 6A–6C.3 artifacts were opened read-only.
- No partitions regenerated, no scaler refit, no arrays rewritten.

## Limitations
- Exact-row duplicate grouping (Strategy A) cannot protect against semantically similar flows that differ in identifiers/timestamps; this is a documented limitation of Task 6C.2, not a Task 6D defect.
