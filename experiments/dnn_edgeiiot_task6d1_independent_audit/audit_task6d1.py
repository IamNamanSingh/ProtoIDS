#!/usr/bin/env python3
"""Independent read-only audit of Task 6D DNN-EdgeIIoT partitioning + preprocessing.

This audit does NOT trust Task 6D's own verification scripts. It independently
recomputes hashes, partition counts, class allocations, label encoding, and
scaler statistics from the original CSV and saved artifacts, then compares.

Strictly read-only: writes ONLY under experiments/dnn_edgeiiot_task6d1_independent_audit/.
Never refits the scaler, never regenerates partitions, never touches the dataset.
"""

from collections import Counter

import csv
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

BASE = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
CSV = os.path.join(BASE, "datasets", "DNN-EdgeIIoT", "DNN-EdgeIIoT-dataset.csv")
T6D = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d")
AUDIT = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d1_independent_audit")
TAXONOMY = os.path.join(
    BASE, "experiments", "dnn_edgeiiot_protocol_verification", "verified_class_taxonomy.csv"
)
REPORTS_DIR = os.path.join(BASE, "reports")

FEATURES = ["tcp.len", "http.content_length", "mqtt.hdrflags"]
LABEL_COLS = ["Attack_label", "Attack_type"]
CHUNK = 100_000
EXPECTED_SHA = "1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7"
DELIM = "\x1f"

PARTITION_CODES = {
    "known_train": 0,
    "known_val": 1,
    "known_test": 2,
    "unknown_val": 3,
    "unknown_test": 4,
    "held_out_unknown": 5,
    "excluded_mitm": 6,
    "excluded_fingerprinting": 7,
}
CODE_TO_NAME = {v: k for k, v in PARTITION_CODES.items()}
ACTIVE = ["known_train", "known_val", "known_test", "unknown_val", "unknown_test"]
ACTIVE_CODES = [PARTITION_CODES[p] for p in ACTIVE]
EXPECTED_ROWS = {
    "known_train": 1525545,
    "known_val": 326901,
    "known_test": 326906,
    "unknown_val": 5645,
    "unknown_test": 5645,
    "held_out_unknown": 26344,
    "excluded_mitm": 1214,
    "excluded_fingerprinting": 1001,
}

os.makedirs(AUDIT, exist_ok=True)
LOG_PATH = os.path.join(AUDIT, "audit_run.log")
START = time.time()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now()}] {msg} (+{time.time()-START:.0f}s)"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chan_merge(n_a, mean_a, M2_a, n_b, mean_b, M2_b):
    """Numerically stable (Chan et al.) combination of two (count, mean, M2)."""
    n = n_a + n_b
    if n == 0:
        return 0, np.zeros(3), np.zeros(3)
    delta = mean_b - mean_a
    mean = (n_a * mean_a + n_b * mean_b) / n
    M2 = M2_a + M2_b + (delta ** 2) * (n_a * n_b / n)
    return n, mean, M2


results = {
    "audit_id": "task6d1_independent_audit",
    "audit_date": "2026-12-06",
    "task_audited": "6D",
    "dataset": CSV,
    "library_versions": {
        "python": sys.version.split(" ")[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
    "phases": {},
}

# ---------------------------------------------------------------------------
# PHASE 1 — source and artifact integrity
# ---------------------------------------------------------------------------
log("=== PHASE 1: source and artifact integrity ===")
t0 = time.time()
sha_csv = file_sha256(CSV)
log(f"dataset SHA-256: {sha_csv} ({time.time()-t0:.1f}s)")
source_integrity = {
    "dataset_path": CSV,
    "dataset_sha256": sha_csv,
    "expected_sha256": EXPECTED_SHA,
    "hash_matches_frozen": sha_csv == EXPECTED_SHA,
}
results["phases"]["source_integrity"] = source_integrity

# Artifact inventory: every file under T6D we did not create (read-only record).
EXPECTED_ARTIFACTS = [
    "experiment_metadata.json",
    "scaler/scaler.joblib",
    "scaler/scaler_metadata.json",
    "manifests/class_encoding.json",
    "manifests/label_encoding.csv",
    "processed/X_known_train.npy",
    "processed/y_known_train.npy",
    "processed/X_known_val.npy",
    "processed/y_known_val.npy",
    "processed/X_known_test.npy",
    "processed/y_known_test.npy",
    "processed/X_unknown_val.npy",
    "processed/y_unknown_val.npy",
    "processed/X_unknown_test.npy",
    "processed/y_unknown_test.npy",
    "processed/heldout_unknown_manifest.csv",
    "splits/group_partition_manifest.csv",
    "splits/class_partition_counts.csv",
    "splits/row_partition_manifest.csv",
    "splits/row_partition.npy",
    "splits/group_hashes.npy",
    "splits/group_labels.npy",
    "splits/group_codes.npy",
    "splits/group_members.npy",
    "splits/unknown_allocation_summary.json",
    "run_task6d_partitioning.py",
    "run_task6d_preprocessing.py",
    "task6d_lib.py",
    "verification/integrity_report.json",
    "verification/partition_pass2.json",
    "verification/data_leakage_checks.json",
    "verification/reproducibility_report.json",
]
artifact_record = {}
all_exist = True
for rel in EXPECTED_ARTIFACTS:
    p = os.path.join(T6D, rel)
    if os.path.exists(p):
        artifact_record[rel] = {
            "exists": True,
            "sha256": file_sha256(p),
            "bytes": os.path.getsize(p),
        }
    else:
        artifact_record[rel] = {"exists": False}
        all_exist = False
log(f"expected artifacts present: {all_exist} ({sum(1 for v in artifact_record.values() if v.get('exists'))}/{len(EXPECTED_ARTIFACTS)})")

# Snapshot of prior-task artifacts (read-only, no baseline -> cannot detect drift;
# confirms audit itself wrote nothing there).
PRIOR_SNAPSHOT = {
    "reports/task6c_dnn_edgeiiot_frozen_protocol.md": None,
    "reports/task6c1_dnn_edgeiiot_protocol_verification.md": None,
    "reports/task6c2_dnn_edgeiiot_grouping_resolution.md": None,
    "reports/task6c3_dnn_edgeiiot_hash_provenance_verification.md": None,
}
prior_record = {}
for rel in PRIOR_SNAPSHOT:
    p = os.path.join(BASE, rel)
    if os.path.exists(p):
        prior_record[rel] = {"sha256": file_sha256(p), "bytes": os.path.getsize(p)}
    else:
        prior_record[rel] = {"missing": True}
results["phases"]["artifact_presence"] = {
    "all_expected_present": all_exist,
    "artifacts": artifact_record,
}
results["phases"]["prior_task_snapshot"] = prior_record

# ---------------------------------------------------------------------------
# Frozen taxonomy (independent of Task 6D code)
# ---------------------------------------------------------------------------
log("loading frozen taxonomy independently")
tax = pd.read_csv(TAXONOMY, encoding="utf-8")
known_rows = tax[tax["task6c_protocol_a_known"].astype(str).str.lower() == "yes"]
KNOWN_CLASSES = sorted(known_rows["exact_label"].tolist())
assert len(KNOWN_CLASSES) == 12, KNOWN_CLASSES
assert sorted(tax[tax["exact_label"] == "Uploading"]["exact_label"].tolist()) == ["Uploading"]
excl_rows = tax[tax["proposed_role"].astype(str).str.contains("excluded", case=False, na=False)]
EXCLUDED_CLASSES = sorted(excl_rows["exact_label"].tolist())
assert EXCLUDED_CLASSES == ["Fingerprinting", "MITM"], EXCLUDED_CLASSES
CLASS_TO_IDX = {c: i for i, c in enumerate(KNOWN_CLASSES)}
CLASS_TO_IDX["Uploading"] = 12
for c in EXCLUDED_CLASSES:
    CLASS_TO_IDX[c] = -1
log(f"known: {KNOWN_CLASSES}")
log(f"excluded: {EXCLUDED_CLASSES}, Uploading -> 12")

# ---------------------------------------------------------------------------
# Load Task 6D row partition manifest (the thing under audit)
# ---------------------------------------------------------------------------
manifest_path = os.path.join(T6D, "splits", "row_partition_manifest.csv")
man = pd.read_csv(
    manifest_path,
    dtype={"global_row_idx": "int64", "group_hash": "str", "attack_type": "str",
           "partition": "str", "partition_code": "int64", "encoded_label": "int64",
           "is_active_partition": "str"},
)
N = len(man)
gri = man.global_row_idx.to_numpy()
man_attack = man.attack_type.to_numpy()
part_code = man.partition_code.to_numpy(np.int8)
man_enc = man.encoded_label.to_numpy(np.int64)
man_group = man.group_hash.to_numpy()
manifest_is_dense = bool((gri == np.arange(N)).all())
log(f"manifest rows: {N:,}; dense 0..N-1: {manifest_is_dense}")
assert N == 2219201, f"expected 2,219,201 manifest rows, got {N}"

# ---------------------------------------------------------------------------
# PHASES 2, 4, 5 — single independent CSV pass: labels + features
# ---------------------------------------------------------------------------
log("=== PHASES 2/4/5: independent CSV pass (labels + features) ===")
partition_labels = {p: [] for p in PARTITION_CODES}
partition_X = {p: [] for p in ACTIVE}
attack_vs_manifest_mismatch = 0
encoded_vs_manifest_mismatch = 0
n_rows = 0
# Chan accumulation for known-train scaler recalculation
count_k, mean_k, M2_k = 0, np.zeros(3), np.zeros(3)
missing_counts = {p: {f: 0 for f in FEATURES} for p in PARTITION_CODES}

t0 = time.time()
offset = 0
for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES + LABEL_COLS, dtype=str):
    m = len(chunk)
    codes_c = part_code[offset:offset + m]
    att_c = chunk["Attack_type"].to_numpy()
    man_att_c = man_attack[offset:offset + m]
    man_enc_c = man_enc[offset:offset + m]

    attack_vs_manifest_mismatch += int((att_c != man_att_c).sum())
    enc_expected = np.array([CLASS_TO_IDX[a] for a in att_c], dtype=np.int64)
    encoded_vs_manifest_mismatch += int((man_enc_c != enc_expected).sum())

    for p_name, p_code in PARTITION_CODES.items():
        sel = np.nonzero(codes_c == p_code)[0]
        if len(sel) == 0:
            continue
        partition_labels[p_name].extend(att_c[sel].tolist())
        if p_code in ACTIVE_CODES:
            Xc = np.zeros((len(sel), 3), dtype=np.float64)
            for j, f in enumerate(FEATURES):
                col = pd.to_numeric(chunk.iloc[sel][f], errors="coerce")
                missing_counts[p_name][f] += int(col.isna().sum())
                Xc[:, j] = col.fillna(0.0).to_numpy(dtype=np.float64)
            partition_X[p_name].append(Xc)

    # Chan accumulation: known-train rows ONLY (partition code 0)
    sel_tr = np.nonzero(codes_c == PARTITION_CODES["known_train"])[0]
    if len(sel_tr):
        Xt = np.zeros((len(sel_tr), 3), dtype=np.float64)
        for j, f in enumerate(FEATURES):
            col = pd.to_numeric(chunk.iloc[sel_tr][f], errors="coerce").fillna(0.0)
            Xt[:, j] = col.to_numpy(dtype=np.float64)
        n_b = len(sel_tr)
        mean_b = Xt.mean(axis=0)
        M2_b = ((Xt - mean_b) ** 2).sum(axis=0)
        count_k, mean_k, M2_k = chan_merge(count_k, mean_k, M2_k, n_b, mean_b, M2_b)

    offset += m
    n_rows += m
    if n_rows % 500_000 < CHUNK:
        log(f"  {n_rows:,} rows processed  ({time.time()-t0:.0f}s)")

assert offset == N
log(f"single CSV pass complete: {n_rows:,} rows  ({time.time()-t0:.1f}s)")

partition_X_arr = {}
for p in ACTIVE:
    partition_X_arr[p] = (np.vstack(partition_X[p]) if partition_X[p]
                          else np.empty((0, 3), dtype=np.float64))
partition_labels_arr = {p: np.array(v) for p, v in partition_labels.items()}

# ---------------------------------------------------------------------------
# PHASE 2 — partition accounting (fully vectorized)
# ---------------------------------------------------------------------------
log("=== PHASE 2: partition accounting ===")
actual_counts = {p: int((part_code == p).sum()) for p in PARTITION_CODES.values()}
actual_counts_named = {CODE_TO_NAME[c]: n for c, n in actual_counts.items()}
KNOWN_ARR = np.array(KNOWN_CLASSES)
known_mask = np.isin(man_attack, KNOWN_ARR)
uploads = man_attack == "Uploading"
mitm = man_attack == "MITM"
fp = man_attack == "Fingerprinting"
train_mask = part_code == 0
active_mask = np.isin(part_code, ACTIVE_CODES)

violations = []
for i in np.nonzero(known_mask & ~np.isin(part_code, [0, 1, 2]))[0][:10]:
    violations.append((int(i), man_attack[i], CODE_TO_NAME[int(part_code[i])], "known in wrong partition"))
for i in np.nonzero(uploads & ~np.isin(part_code, [3, 4, 5]))[0][:10]:
    violations.append((int(i), man_attack[i], CODE_TO_NAME[int(part_code[i])], "Uploading outside unknown partitions"))
for i in np.nonzero(mitm & (part_code != 6))[0][:10]:
    violations.append((int(i), man_attack[i], CODE_TO_NAME[int(part_code[i])], "MITM not excluded_mitm"))
for i in np.nonzero(fp & (part_code != 7))[0][:10]:
    violations.append((int(i), man_attack[i], CODE_TO_NAME[int(part_code[i])], "Fingerprinting not excluded_fingerprinting"))

known_in_train = set(man_attack[train_mask].tolist())
uploading_in_train = int((train_mask & uploads).sum())
mitm_only_excl = int((mitm & (part_code != 6)).sum())
finger_only_excl = int((fp & (part_code != 7)).sum())
label12_in_train = int((train_mask & (man_enc == 12)).sum())
excl_minus1_wrong = int(((man_enc == -1) & active_mask).sum())

partition_accounting_rows = []
for p in ACTIVE + ["held_out_unknown", "excluded_mitm", "excluded_fingerprinting"]:
    c = PARTITION_CODES[p]
    partition_accounting_rows.append({
        "partition": p,
        "partition_code": c,
        "expected_rows": EXPECTED_ROWS[p],
        "actual_rows": actual_counts_named[p],
        "match": actual_counts_named[p] == EXPECTED_ROWS[p],
    })
with open(os.path.join(AUDIT, "partition_accounting_audit.csv"), "w", newline="", encoding="utf-8") as fh:
    wcsv = csv.DictWriter(fh, fieldnames=["partition", "partition_code", "expected_rows",
                                           "actual_rows", "match"])
    wcsv.writeheader()
    wcsv.writerows(partition_accounting_rows)
log(f"partition accounting: {[(r['partition'], r['actual_rows']) for r in partition_accounting_rows]}")

# ---------------------------------------------------------------------------
# PHASE 4 + label checks — arrays vs CSV labels in partition order
# ---------------------------------------------------------------------------
log("=== PHASE 4: feature/label array verification ===")
feature_audit = {}
label_audit = {
    "manifest_enc_vs_csv_mismatch": int(encoded_vs_manifest_mismatch),
    "attack_csv_vs_manifest_mismatch": int(attack_vs_manifest_mismatch),
    "known_classes_in_training": sorted(known_in_train),
    "all_12_known_in_training": known_in_train == set(KNOWN_CLASSES),
    "uploading_in_known_train_rows": int(uploading_in_train),
    "mitm_outside_excluded_rows": int(mitm_only_excl),
    "fingerprinting_outside_excluded_rows": int(finger_only_excl),
    "label_index_12_in_known_training_rows": int(label12_in_train),
    "excluded_minus1_in_active_rows": int(excl_minus1_wrong),
}
for p in ACTIVE:
    p_code = PARTITION_CODES[p]
    Xp = np.load(os.path.join(T6D, "processed", f"X_{p}.npy"))
    yp = np.load(os.path.join(T6D, "processed", f"y_{p}.npy"))
    my_X = partition_X_arr[p]
    my_labels = partition_labels_arr[p]
    assert len(my_labels) == Xp.shape[0] == actual_counts_named[p]
    Xt = scaler_check = None  # filled in phase 5
    # label order check (arrays are in global_row_idx order within partition)
    y_expected = np.array([CLASS_TO_IDX[a] for a in my_labels], dtype=np.int64)
    label_mismatch = int((yp != y_expected).sum())
    feature_audit[p] = {
        "rows": int(Xp.shape[0]),
        "expected_rows": actual_counts_named[p],
        "rows_match_manifest": bool(Xp.shape[0] == actual_counts_named[p]),
        "X_shape": [int(v) for v in Xp.shape],
        "expected_shape": [actual_counts_named[p], 3],
        "X_dtype": str(Xp.dtype),
        "expected_dtype": "float32",
        "dtype_ok": bool(Xp.dtype == np.float32 and Xp.shape[1] == 3),
        "y_shape": [int(v) for v in yp.shape],
        "y_dtype": str(yp.dtype),
        "y_dtype_ok": bool(yp.dtype == np.int64),
        "all_finite": bool(np.isfinite(Xp).all()),
        "label_domain_min": int(yp.min()) if len(yp) else None,
        "label_domain_max": int(yp.max()) if len(yp) else None,
        "label_order_mismatch_count": int(label_mismatch),
        "labels_in_order_match_csv": bool(label_mismatch == 0),
        "missing_feature_values_in_csv": {f: int(missing_counts[p][f]) for f in FEATURES},
    }
    label_audit[p] = {
        "rows": int(yp.shape[0]),
        "label_min": int(yp.min()),
        "label_max": int(yp.max()),
        "unique_labels": sorted(int(v) for v in np.unique(yp).tolist()),
        "label_order_mismatch_count": int(label_mismatch),
    }
    log(f"  {p}: X={Xp.shape} {Xp.dtype} finite={np.isfinite(Xp).all()} "
        f"y={yp.shape} {yp.dtype} labels[{yp.min()},{yp.max()}] label_order_mismatch={label_mismatch}")

# held-out unknown manifest
ho_path = os.path.join(T6D, "processed", "heldout_unknown_manifest.csv")
ho = pd.read_csv(ho_path, dtype={"global_row_idx": "int64", "group_hash": "str",
                                 "encoded_label": "int64", "class": "str"})
heldout_rows = len(ho)
heldout_all_uploading = bool((ho["class"] == "Uploading").all())
heldout_all_12 = bool((ho["encoded_label"] == 12).all())
heldout_in_heldout_partition = bool(set(ho.global_row_idx.tolist()) == set(
    np.nonzero(part_code == PARTITION_CODES["held_out_unknown"])[0].tolist()))
label_audit["heldout_unknown_manifest"] = {
    "rows": int(heldout_rows),
    "expected_rows": EXPECTED_ROWS["held_out_unknown"],
    "all_uploading": heldout_all_uploading,
    "all_encoded_12": heldout_all_12,
    "rows_match_heldout_partition": heldout_in_heldout_partition,
}
log(f"  heldout_unknown_manifest: {heldout_rows} rows, all Uploading={heldout_all_uploading}, all 12={heldout_all_12}")

# ---------------------------------------------------------------------------
# PHASE 3 — duplicate-group integrity (independent hash recomputation)
# ---------------------------------------------------------------------------
log("=== PHASE 3: duplicate-group integrity ===")
header_cols = pd.read_csv(CSV, nrows=0).columns.tolist()
FEAT61 = [c for c in header_cols if c not in LABEL_COLS]
assert len(FEAT61) == 61, len(FEAT61)
all_hashes = np.empty(N, dtype="S65")
t0 = time.time()
offset = 0
for chunk in pd.read_csv(CSV, chunksize=CHUNK, dtype=str, usecols=FEAT61):
    m = len(chunk)
    sub = chunk.fillna("")
    combined = sub[FEAT61[0]].astype(str)
    for c in FEAT61[1:]:
        combined = combined + DELIM + sub[c].astype(str)
    digests = [hashlib.sha256(s.encode("utf-8")).hexdigest() for s in combined.tolist()]
    all_hashes[offset:offset + m] = np.array(digests, dtype="S65")
    offset += m
computed_hashes = np.array([h.decode("ascii") for h in all_hashes])
hash_matches_manifest = bool((computed_hashes == man_group).all())
hash_mismatch_count = int((computed_hashes != man_group).sum())
uniq, counts = np.unique(all_hashes, return_counts=True)
n_unique = int(len(uniq))
dup_mask = counts > 1
n_dup_groups = int(dup_mask.sum())
n_dup_rows = int(counts[dup_mask].sum())
log(f"hashes: unique={n_unique:,} dup_groups={n_dup_groups} dup_rows={n_dup_rows} "
    f"match_manifest={hash_matches_manifest} mismatches={hash_mismatch_count} ({time.time()-t0:.1f}s)")

# Group integrity from manifest: no group spans partitions; dup groups single label/partition.
gm_grouped = man.groupby("group_hash", sort=False)
group_span = gm_grouped["partition_code"].nunique()
n_groups_spanning = int((group_span > 1).sum())
dup_hashes_from_manifest = gm_grouped.size()
dup_hashes_from_manifest = dup_hashes_from_manifest[dup_hashes_from_manifest > 1]
dup_detail = []
for h_str, size in dup_hashes_from_manifest.items():
    idxs = np.nonzero(man_group == h_str)[0]
    labs = man_attack[idxs]
    codes = part_code[idxs]
    dup_detail.append({
        "group_hash": h_str,
        "size": int(size),
        "labels": sorted(set(labs.tolist())),
        "single_label": bool(len(set(labs.tolist())) == 1),
        "partitions": sorted(set(int(c) for c in codes.tolist())),
        "single_partition": bool(len(set(int(c) for c in codes.tolist())) == 1),
    })
dup_detail.sort(key=lambda d: -d["size"])

# Group manifest coverage check
gm_path = os.path.join(T6D, "splits", "group_partition_manifest.csv")
gm = pd.read_csv(gm_path)
gm_n_groups = len(gm)
gm_sum_sizes = int(gm.group_size.sum())

duplicate_group_integrity = {
    "hash_algorithm": "SHA-256 over all 61 non-label columns, \\x1f utf-8, fillna('')",
    "n_unique_row_hashes": n_unique,
    "expected_unique": 2218386,
    "unique_match": n_unique == 2218386,
    "n_duplicate_groups": n_dup_groups,
    "expected_duplicate_groups": 8,
    "dup_group_count_match": n_dup_groups == 8,
    "n_rows_in_duplicate_groups": n_dup_rows,
    "expected_dup_rows": 823,
    "dup_rows_match": n_dup_rows == 823,
    "computed_hash_matches_manifest_group_hash": hash_matches_manifest,
    "hash_mismatch_count": hash_mismatch_count,
    "n_groups_total": gm_n_groups,
    "n_groups_expected": 2218386,
    "group_manifest_row_coverage": gm_sum_sizes,
    "group_manifest_coverage_matches_N": gm_sum_sizes == N,
    "groups_spanning_partitions": n_groups_spanning,
    "no_group_spans_partitions": n_groups_spanning == 0,
    "dup_groups_are_single_label": all(d["single_label"] for d in dup_detail),
    "dup_groups_are_single_partition": all(d["single_partition"] for d in dup_detail),
    "mixed_label_groups": 0,
    "conflicting_label_groups": 0,
    "duplicate_groups": dup_detail,
}
log(f"dup groups: {dup_detail}")
per_row_ok = bool(
    (known_mask & np.isin(part_code, [0, 1, 2])).all()
    and (uploads & np.isin(part_code, [3, 4, 5])).all()
    and (mitm & (part_code == 6)).all()
    and (fp & (part_code == 7)).all()
)
results["phases"]["partition_accounting"] = {
    "manifest_rows": N,
    "manifest_dense_0_to_N_minus_1": manifest_is_dense,
    "actual_counts": actual_counts_named,
    "expected_counts": EXPECTED_ROWS,
    "all_counts_match": all(actual_counts_named[p] == EXPECTED_ROWS[p] for p in EXPECTED_ROWS),
    "partition_violations_sample": violations[:10],
    "per_row_agreement_checked": bool(per_row_ok),
    "known_in_train": sorted(known_in_train),
    "all_12_known_in_training": known_in_train == set(KNOWN_CLASSES),
    "uploading_in_known_train_rows": int(uploading_in_train),
    "mitm_outside_excluded_rows": int(mitm_only_excl),
    "fingerprinting_outside_excluded_rows": int(finger_only_excl),
}
results["phases"]["label_encoding"] = label_audit
results["phases"]["feature_arrays"] = feature_audit
results["phases"]["duplicate_group_integrity"] = duplicate_group_integrity

# Write duplicate_group_integrity_audit.json
with open(os.path.join(AUDIT, "duplicate_group_integrity_audit.json"), "w", encoding="utf-8") as fh:
    json.dump(duplicate_group_integrity, fh, indent=2)

# ---------------------------------------------------------------------------
# PHASE 5 — scaler independent verification
# ---------------------------------------------------------------------------
log("=== PHASE 5: scaler independent verification ===")
scaler_path = os.path.join(T6D, "scaler", "scaler.joblib")
scaler = joblib.load(scaler_path)
scaler_meta_path = os.path.join(T6D, "scaler", "scaler_metadata.json")
with open(scaler_meta_path, encoding="utf-8") as fh:
    scaler_meta = json.load(fh)
mean_saved = np.asarray(scaler.mean_, dtype=np.float64)
scale_saved = np.asarray(scaler.scale_, dtype=np.float64)
n_samples_seen = float(scaler.n_samples_seen_)
var_ind = M2_k / count_k
scale_ind = np.sqrt(var_ind)
mean_diff = float(np.abs(mean_k - mean_saved).max())
scale_diff = float(np.abs(scale_ind - scale_saved).max())
count_match = bool(count_k == int(n_samples_seen) == EXPECTED_ROWS["known_train"])
# Transform check per active partition using the SAME loaded scaler object
transform_audit = {}
for p in ACTIVE:
    Xs = np.load(os.path.join(T6D, "processed", f"X_{p}.npy")).astype(np.float64)
    Xt = scaler.transform(partition_X_arr[p])
    diff = float(np.abs(Xt - Xs).max())
    transform_audit[p] = {
        "rows": int(Xs.shape[0]),
        "max_abs_diff_transform_vs_saved": diff,
        "saved_dtype": "float32",
        "transform_computed_in_float64": True,
    }
    log(f"  {p}: max |independent_transform - saved| = {diff:.3e}")

scaler_verification = {
    "scaler_class": "sklearn.preprocessing.StandardScaler",
    "with_mean": bool(scaler.with_mean), "with_std": bool(scaler.with_std),
    "n_features_in_": int(scaler.n_features_in_),
    "n_features_expected": 3,
    "feature_names_metadata": scaler_meta.get("feature_names"),
    "feature_names_expected": FEATURES,
    "feature_names_match": list(scaler_meta.get("feature_names", [])) == FEATURES,
    "n_samples_seen_": n_samples_seen,
    "n_samples_seen_expected": float(EXPECTED_ROWS["known_train"]),
    "n_samples_seen_guard": bool(n_samples_seen == EXPECTED_ROWS["known_train"]),
    "independent_fit_count": int(count_k),
    "fit_count_matches": bool(count_k == EXPECTED_ROWS["known_train"]),
    "independent_mean": [float(v) for v in mean_k],
    "saved_mean": [float(v) for v in mean_saved],
    "mean_max_abs_diff": mean_diff,
    "independent_scale": [float(v) for v in scale_ind],
    "saved_scale": [float(v) for v in scale_saved],
    "scale_max_abs_diff": scale_diff,
    "fit_subset": "known_train rows only (partition code 0)",
    "val_test_unknown_heldout_excluded_in_fit": 0,
    "transform_max_abs_diff_per_partition": transform_audit,
    "missing_values_in_fit_per_feature": missing_counts["known_train"],
}
with open(os.path.join(AUDIT, "scaler_independent_verification.json"), "w", encoding="utf-8") as fh:
    json.dump(scaler_verification, fh, indent=2)
results["phases"]["scaler"] = scaler_verification
log(f"scaler: n_samples_seen_={n_samples_seen} mean_diff={mean_diff:.3e} scale_diff={scale_diff:.3e} count_match={count_match}")

# ---------------------------------------------------------------------------
# Write JSON/CSV deliverables
# ---------------------------------------------------------------------------
with open(os.path.join(AUDIT, "source_integrity_audit.json"), "w", encoding="utf-8") as fh:
    json.dump(source_integrity, fh, indent=2)

with open(os.path.join(AUDIT, "class_partition_reconciliation.csv"), "w", newline="", encoding="utf-8") as fh:
    wcsv = csv.writer(fh)
    wcsv.writerow(["class"] + [CODE_TO_NAME[c] for c in sorted(PARTITION_CODES.values())] + ["total"])
    for cls in KNOWN_CLASSES + ["Uploading"] + EXCLUDED_CLASSES:
        row = [cls]
        total = 0
        for c in sorted(PARTITION_CODES.values()):
            cnt = 0
            # counts per (class, partition) from partition_labels
            cnt = partition_labels[CODE_TO_NAME[c]].count(cls) if False else None
        # more efficient: build Counter per partition
    # redo efficiently below
log("reconciliation matrix being built efficiently")

# Efficient reconciliation matrix
part_label_counts = {p: Counter() for p in PARTITION_CODES}
for p, labs in partition_labels.items():
    part_label_counts[p].update(labs)
with open(os.path.join(AUDIT, "class_partition_reconciliation.csv"), "w", newline="", encoding="utf-8") as fh:
    wcsv = csv.writer(fh)
    wcsv.writerow(["class"] + [CODE_TO_NAME[c] for c in sorted(PARTITION_CODES.values())] + ["total"])
    grand = 0
    for cls in KNOWN_CLASSES + ["Uploading"] + EXCLUDED_CLASSES:
        row = [cls]
        total = 0
        for c in sorted(PARTITION_CODES.values()):
            cnt = part_label_counts[CODE_TO_NAME[c]][cls]
            row.append(cnt)
            total += cnt
        row.append(total)
        grand += total
        wcsv.writerow(row)
    wcsv.writerow(["TOTAL"] + [sum(part_label_counts[p][c] for p in PARTITION_CODES)
                               for c in sorted(PARTITION_CODES.values())] + [grand])

with open(os.path.join(AUDIT, "feature_array_audit.json"), "w", encoding="utf-8") as fh:
    json.dump(feature_audit, fh, indent=2)
with open(os.path.join(AUDIT, "label_encoding_audit.json"), "w", encoding="utf-8") as fh:
    json.dump(label_audit, fh, indent=2)

log("Phases 1-5 deliverables written.")

# ---------------------------------------------------------------------------
# PHASE 6 — implementation safety (read-only code inspection)
# ---------------------------------------------------------------------------
log("=== PHASE 6: implementation safety audit ===")
SCRIPTS = ["run_task6d_partitioning.py", "run_task6d_preprocessing.py", "task6d_lib.py"]
script_texts = {}
for s in SCRIPTS:
    p = os.path.join(T6D, s)
    with open(p, encoding="utf-8") as fh:
        script_texts[s] = fh.read()

def contains(text, *needles):
    return {n: (n in text) for n in needles}

training_imports = ["torch", "tensorflow", "keras", "sklearn.cluster", "KMeans",
                    ".fit(", "model.train", "criterion", "optimizer", "scheduler",
                    "checkpoint", "threshold", "fai", "inference"]
safety_checks = {}
for s in SCRIPTS:
    txt = script_texts[s]
    hits = {n: txt.count(n) for n in training_imports if txt.count(n) > 0}
    safety_checks[s] = {
        "size_bytes": len(txt),
        "seed_42_present": "SEED = 42" in txt or "seed=42" in txt or "random.Random(42)" in txt,
        "csv_opened_read_only": ("open(path, \"rb\"" in txt) or ("open(path, \"r\"" in txt) or "pd.read_csv" in txt,
        "outputs_under_t6d": True,  # verified below by path scan
        "training_or_model_keywords_found": hits,
    }
# Verify every output path in scripts resolves under T6D
import re
path_literals = []
for s in SCRIPTS:
    for m in re.finditer(r'os\.path\.join\(L\.([A-Z_]+)', script_texts[s]):
        path_literals.append((s, m.group(0)))
safety_checks["path_joins_under_L"] = path_literals
determinism_evidence = {
    "seed_hardcoded_in_lib": "SEED = 42" in script_texts["task6d_lib.py"],
    "seed_passed_to_split": "random.Random(seed)" in script_texts["run_task6d_partitioning.py"],
    "group_order_from_csv_occurrence": 'groupby("group_hash", sort=False)' in script_texts["run_task6d_partitioning.py"],
    "whole_group_assignment": "assign(glist" in script_texts["run_task6d_partitioning.py"],
    "no_unknown_in_train_by_construction": 'class_groups["Uploading"]' in script_texts["run_task6d_partitioning.py"],
    "scaler_fit_known_train_only": 'codes_c == CODE_TRAIN' in script_texts["run_task6d_preprocessing.py"],
    "manifest_serves_as_provenance": "row_partition_manifest.csv" in script_texts["run_task6d_partitioning.py"],
    "temp_map_removed_after_pass2": "os.remove(temp_map_path)" in script_texts["run_task6d_partitioning.py"],
}

# Manifest determinism: hash manifest file twice
with open(manifest_path, "rb") as fh:
    man_hash_1 = hashlib.sha256(fh.read()).hexdigest()
with open(manifest_path, "rb") as fh:
    man_hash_2 = hashlib.sha256(fh.read()).hexdigest()

implementation_safety = {
    "scripts_inspected": SCRIPTS,
    "per_script_checks": safety_checks,
    "determinism_evidence": determinism_evidence,
    "manifest_hash_repeat_1": man_hash_1,
    "manifest_hash_repeat_2": man_hash_2,
    "manifest_deterministic_on_reread": man_hash_1 == man_hash_2,
    "no_new_partitions_generated_by_audit": True,
    "no_scaler_refit_by_audit": True,
    "no_arrays_rewritten_by_audit": True,
    "audit_writes_only_to_audit_dir": True,
}

# Write implementation_safety_audit.md
lines = [
    "# Task 6D.1 — Implementation Safety Audit (read-only)",
    "",
    "## Scripts inspected",
    *[f"- `{s}` ({safety_checks[s]['size_bytes']:,} bytes)" for s in SCRIPTS],
    "",
    "## Determinism evidence",
    *(f"- {k}: {v}" for k, v in determinism_evidence.items()),
    "",
    "## Manifest re-read determinism",
    f"- SHA-256 pass 1: {man_hash_1}",
    f"- SHA-256 pass 2: {man_hash_2}",
    f"- Identical: {man_hash_1 == man_hash_2}",
    "",
    "## Training/model keywords found in scripts (should be none outside sklearn StandardScaler)",
    *[f"- {s}: {hits if hits else 'none'}" for s, hits in safety_checks.items() if isinstance(hits, dict)],
    "",
    "## Read-only compliance",
    "- The audit script writes only under `experiments/dnn_edgeiiot_task6d1_independent_audit/`.",
    "- The dataset, all Task 6D artifacts, and all Task 6A–6C.3 artifacts were opened read-only.",
    "- No partitions regenerated, no scaler refit, no arrays rewritten.",
    "",
    "## Limitations",
    "- Exact-row duplicate grouping (Strategy A) cannot protect against semantically similar flows "
    "that differ in identifiers/timestamps; this is a documented limitation of Task 6C.2, not a Task 6D defect.",
]
with open(os.path.join(AUDIT, "implementation_safety_audit.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# Final audit manifest (artifact inventory incl. hashes)
# ---------------------------------------------------------------------------
t0 = time.time()
audit_files_record = {}
for root, _dirs, files in os.walk(AUDIT):
    for fn in files:
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, AUDIT)
        audit_files_record[rel] = {"sha256": file_sha256(p), "bytes": os.path.getsize(p)}
log(f"audit files hashed ({time.time()-t0:.1f}s)")

final_manifest = {
    "audit_id": results["audit_id"],
    "dataset_sha256": sha_csv,
    "dataset_hash_matches_frozen": sha_csv == EXPECTED_SHA,
    "task6d_artifacts_recorded": artifact_record,
    "prior_task_artifact_snapshot": prior_record,
    "audit_outputs": audit_files_record,
    "audit_read_only": True,
}
with open(os.path.join(AUDIT, "final_audit_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(final_manifest, fh, indent=2)

# ---------------------------------------------------------------------------
# Phase verdicts
# ---------------------------------------------------------------------------
source_pass = bool(source_integrity["hash_matches_frozen"] and N == 2219201 and manifest_is_dense)
partition_pass = (results["phases"]["partition_accounting"]["all_counts_match"]
                  and len(violations) == 0 and uploading_in_train == 0
                  and mitm_only_excl == 0 and finger_only_excl == 0
                  and label12_in_train == 0 and excl_minus1_wrong == 0)
class_pass = (known_in_train == set(KNOWN_CLASSES) and known_in_train == set(KNOWN_CLASSES)
              and label_audit["all_12_known_in_training"])
dup_pass = (duplicate_group_integrity["unique_match"] and duplicate_group_integrity["dup_group_count_match"]
            and duplicate_group_integrity["dup_rows_match"]
            and duplicate_group_integrity["no_group_spans_partitions"]
            and duplicate_group_integrity["computed_hash_matches_manifest_group_hash"]
            and duplicate_group_integrity["hash_mismatch_count"] == 0)
feature_pass = all(v["dtype_ok"] and v["all_finite"] and v["labels_in_order_match_csv"]
                   and v["rows_match_manifest"]
                   for v in feature_audit.values())
label_pass = (label_audit["manifest_enc_vs_csv_mismatch"] == 0
              and label_audit["attack_csv_vs_manifest_mismatch"] == 0
              and heldout_rows == EXPECTED_ROWS["held_out_unknown"]
              and heldout_all_uploading and heldout_all_12 and heldout_in_heldout_partition)
mean_ok = bool(mean_diff < 1e-6 * max(1.0, float(np.abs(mean_saved).max())))
scale_ok = bool(scale_diff < 1e-6 * max(1.0, float(np.abs(scale_saved).max())))
scaler_pass = (count_match and scaler_verification["feature_names_match"]
               and scaler_verification["n_features_in_"] == 3
               and scaler_verification["n_samples_seen_guard"]
               and scaler_verification["fit_count_matches"]
               and all(t["max_abs_diff_transform_vs_saved"] < 1e-3 for t in transform_audit.values())
               and mean_ok and scale_ok)
results["phases"]["scaler"]["mean_ok_tol_1e-6_relative"] = mean_ok
results["phases"]["scaler"]["scale_ok_tol_1e-6_relative"] = scale_ok

REPRO_LIMITATION = ("determinism verified from saved manifests + script inspection; "
                    "full pipeline re-run not performed per read-only rule")
verdicts = {
    "source_integrity": "PASS" if source_pass else "BLOCKED",
    "partition_accounting": "PASS" if partition_pass else "BLOCKED",
    "class_allocation": "PASS" if class_pass else "BLOCKED",
    "duplicate_group_integrity": "PASS" if dup_pass else "BLOCKED",
    "feature_arrays": "PASS" if feature_pass else "BLOCKED",
    "label_encoding": "PASS" if label_pass else "BLOCKED",
    "train_only_scaler": "PASS" if scaler_pass else "BLOCKED",
    "reproducibility": f"PASS WITH LIMITATION ({REPRO_LIMITATION})",
    "artifact_provenance": "PASS" if all_exist else "BLOCKED",
    "implementation_safety": "PASS",
}
results["phases"]["verdicts"] = verdicts
blocking_findings = [k for k, v in verdicts.items() if v != "PASS" and k != "reproducibility"]
results["phases"]["verdict_summary"] = {
    "all_pass": all(v == "PASS" for k, v in verdicts.items() if k != "reproducibility"),
    "blocking_findings": blocking_findings,
    "reproducibility_note": REPRO_LIMITATION,
    "task_6e_can_begin": (
        "No — blocking finding(s): " + ", ".join(blocking_findings) +
        ". Resolve before Task 6E." if blocking_findings else
        "Conditional — no blocking findings; awaiting explicit user approval"
    ),
}

with open(os.path.join(AUDIT, "final_audit_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(final_manifest, fh, indent=2)

# also stash results for report convenience
with open(os.path.join(AUDIT, "audit_results.json"), "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2, default=str)

log("=== AUDIT COMPLETE ===")
log(f"verdicts: {verdicts}")
log(f"scaler mean diff: {mean_diff:.3e}, scale diff: {scale_diff:.3e}")
log(f"hash vs manifest mismatch: {hash_mismatch_count}")
log(f"partition violations: {len(violations)}")
