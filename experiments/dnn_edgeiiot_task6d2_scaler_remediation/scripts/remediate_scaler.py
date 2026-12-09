"""Task 6D.2 Phases 3-4 — corrected scaler remediation (read-only sources).

Fits sklearn.preprocessing.StandardScaler on the VERIFIED known-training rows
(partition code 0, 1,525,545 rows) only, then transforms the five active
partitions with the corrected scaler and writes all artifacts under a NEW
directory:

    experiments/dnn_edgeiiot_task6d2_scaler_remediation/

Nothing under experiments/dnn_edgeiiot_task6d/ (the original Task 6D artifacts)
is modified — they remain as forensic evidence.

Usage:
    python remediate_scaler.py [--out-dir <remediation dir>]
    Default out-dir is the directory containing this script's parent
    (experiments/dnn_edgeiiot_task6d2_scaler_remediation).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
T6D = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d")
CSV = os.path.join(BASE, "datasets", "DNN-EdgeIIoT", "DNN-EdgeIIoT-dataset.csv")
MANIFEST = os.path.join(T6D, "splits", "row_partition_manifest.csv")
ROW_PARTITION_NPY = os.path.join(T6D, "splits", "row_partition.npy")
CHUNK = 100_000
FEATURES = ["tcp.len", "http.content_length", "mqtt.hdrflags"]
PARTITIONS = {
    "known_train": 0, "known_val": 1, "known_test": 2,
    "unknown_val": 3, "unknown_test": 4,
    "held_out_unknown": 5, "excluded_mitm": 6, "excluded_fingerprinting": 7,
}
ACTIVE = ["known_train", "known_val", "known_test", "unknown_val", "unknown_test"]
CODE_TRAIN = PARTITIONS["known_train"]
EXPECTED_TRAIN = 1_525_545

sys.path.insert(0, T6D)
import task6d_lib as L  # read-only import of frozen label mapping

START = time.time()


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now()}] {msg} (+{time.time()-START:.0f}s)"
    print(line, flush=True)
    with open(os.path.join(OUT, "verification", "remediation_run.log"), "a",
              encoding="utf-8") as fh:
        fh.write(line + "\n")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_partition_codes():
    """Row partition codes, cross-checked against the row manifest."""
    codes = np.load(ROW_PARTITION_NPY).astype(np.int8)
    man = pd.read_csv(
        MANIFEST,
        usecols=["global_row_idx", "partition_code"],
        dtype={"global_row_idx": "int64", "partition_code": "int64"},
    )
    assert list(man.global_row_idx) == list(range(len(man))), \
        "row manifest not dense 0..N-1"
    codes_m = man.partition_code.to_numpy(np.int8)
    assert bool((codes == codes_m).all()), \
        "row_partition.npy != manifest codes"
    N = len(codes)
    assert N == 2_219_201, f"unexpected row count {N:,}"
    return codes, N


def stream_select(codes, N, select_codes, chunk_cb):
    """Stream CSV chunks; for rows whose partition code is in select_codes call
    chunk_cb(offset, chunk, local_indices) in ascending global-row order."""
    offset = 0
    for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES + L.LABEL_COLS,
                             dtype=str):
        m = len(chunk)
        codes_c = codes[offset:offset + m]
        sel_mask = np.isin(codes_c, list(select_codes))
        if sel_mask.any():
            sel = np.nonzero(sel_mask)[0]
            chunk_cb(offset, chunk, sel)
        offset += m
    assert offset == N


def build_fit_matrix(codes, N):
    """Assemble the verified known-train feature matrix, one row per sample,
    in ascending global_row_idx order, frozen feature order."""
    train_idx = np.nonzero(codes == CODE_TRAIN)[0]
    assert len(train_idx) == EXPECTED_TRAIN, f"train rows = {len(train_idx):,}"
    chunks = []
    offset = 0
    ptr = 0
    train_list = train_idx.tolist()
    for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES, dtype=str):
        m = len(chunk)
        sel_local = []
        while ptr < len(train_list) and offset <= train_list[ptr] < offset + m:
            sel_local.append(train_list[ptr] - offset)
            ptr += 1
        if sel_local:
            sel = np.asarray(sel_local, dtype=np.int64)
            Xc = np.zeros((len(sel), len(FEATURES)), dtype=np.float64)
            for j, f in enumerate(FEATURES):
                col = pd.to_numeric(chunk.iloc[sel][f], errors="coerce").fillna(0.0)
                Xc[:, j] = col.to_numpy(dtype=np.float64)
            chunks.append(Xc)
        offset += m
    assert ptr == len(train_list)
    X = np.vstack(chunks) if chunks else np.empty((0, len(FEATURES)))
    assert X.shape[0] == EXPECTED_TRAIN, f"X rows = {X.shape[0]:,}"
    assert np.isfinite(X).all()
    return X


def main(out_dir):
    global OUT
    OUT = out_dir
    for d in ["scaler", "processed", "verification", "manifests",
              os.path.join("manifests", "row_manifests")]:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log_path = os.path.join(OUT, "verification", "remediation_run.log")
    open(log_path, "w", encoding="utf-8").close()

    log("Task 6D.2 scaler remediation (Phases 3-4)")
    log(f"dataset: {CSV}")
    log(f"output directory: {OUT}")

    dataset_hash = file_sha256(CSV)
    log(f"dataset SHA-256: {dataset_hash}")
    assert dataset_hash == L.EXPECTED_SHA256, "dataset hash mismatch"

    # ---- Phase 2 input verification (re-verified inside remediation) ------
    codes, N = load_partition_codes()
    log(f"partition codes loaded: N={N:,}, train rows={int((codes == CODE_TRAIN).sum()):,}")

    class_to_idx, excluded_classes, _tax, known_classes = L.load_class_mapping()
    assert len(known_classes) == 12 and class_to_idx["Uploading"] == 12
    assert excluded_classes == ["Fingerprinting", "MITM"]

    # ---- Phase 3: fit corrected scaler on known-train rows only -----------
    log("Phase 3: assembling verified known-train fit matrix ...")
    X_train = build_fit_matrix(codes, N)

    # train labels: stream labels for train rows in ascending global-row order
    train_labels = []
    offset = 0
    train_set_positions = np.nonzero(codes == CODE_TRAIN)[0]
    pos_ptr = 0
    train_pos_list = train_set_positions.tolist()
    for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=L.LABEL_COLS, dtype=str):
        m = len(chunk)
        sel_local = []
        while pos_ptr < len(train_pos_list) and \
                offset <= train_pos_list[pos_ptr] < offset + m:
            sel_local.append(train_pos_list[pos_ptr] - offset)
            pos_ptr += 1
        if sel_local:
            train_labels.extend(chunk.iloc[sel_local]["Attack_type"].tolist())
        offset += m
    assert pos_ptr == len(train_pos_list)
    y_train = np.array([class_to_idx[a] for a in train_labels], dtype=np.int64)
    assert y_train.shape[0] == EXPECTED_TRAIN
    assert set(np.unique(y_train).tolist()) == set(range(12)), "all 12 known classes in training"

    # Full-matrix fit (authoritative)
    scaler = StandardScaler()  # with_mean=True, with_std=True, ddof=0
    scaler.fit(X_train)

    # Cross-check: chunked partial_fit over the same rows, each exactly once
    scaler_pf = StandardScaler()
    offset = 0
    pos_ptr = 0
    for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES, dtype=str):
        m = len(chunk)
        sel_local = []
        while pos_ptr < len(train_pos_list) and \
                offset <= train_pos_list[pos_ptr] < offset + m:
            sel_local.append(train_pos_list[pos_ptr] - offset)
            pos_ptr += 1
        if sel_local:
            sel = np.asarray(sel_local, dtype=np.int64)
            Xc = np.zeros((len(sel), len(FEATURES)), dtype=np.float64)
            for j, f in enumerate(FEATURES):
                col = pd.to_numeric(chunk.iloc[sel][f], errors="coerce").fillna(0.0)
                Xc[:, j] = col.to_numpy(dtype=np.float64)
            scaler_pf.partial_fit(Xc)
        offset += m
    assert pos_ptr == len(train_pos_list)

    mean_diff = float(np.abs(scaler.mean_ - scaler_pf.mean_).max())
    scale_diff = float(np.abs(scaler.scale_ - scaler_pf.scale_).max())
    log(f"full fit vs partial_fit: max |dMean|={mean_diff:.3e} max |dScale|={scale_diff:.3e}")
    assert scaler.n_samples_seen_ == EXPECTED_TRAIN
    assert scaler_pf.n_samples_seen_ == EXPECTED_TRAIN
    mean_rel = mean_diff / max(1.0, float(np.abs(scaler.mean_).max()))
    scale_rel = scale_diff / max(1.0, float(np.abs(scaler.scale_).max()))
    assert mean_rel < 1e-9 and scale_rel < 1e-9, \
        f"partial_fit cross-check failed: rel {mean_rel:.3e} {scale_rel:.3e}"
    log(f"partial_fit cross-check passed (rel diffs: mean={mean_rel:.3e}, scale={scale_rel:.3e})")

    mean_, scale_, var_, n_seen = scaler.mean_, scaler.scale_, scaler.var_, scaler.n_samples_seen_
    log(f"corrected scaler: n={n_seen} mean={mean_} scale={scale_} var={var_}")

    # ---- Phase 4: transform active partitions -----------------------------
    active_codes = [PARTITIONS[p] for p in ACTIVE]
    code_to_name = {v: k for k, v in PARTITIONS.items()}
    lists_X = {p: [] for p in active_codes}
    lists_y = {p: [] for p in active_codes}
    rows_written = {p: 0 for p in active_codes}

    offset = 0
    pos_ptr = 0
    # Precompute per-partition position lists (ascending global rows)
    part_positions = {c: np.nonzero(codes == c)[0].tolist() for c in active_codes +
                      [PARTITIONS["held_out_unknown"], PARTITIONS["excluded_mitm"],
                       PARTITIONS["excluded_fingerprinting"]]}
    part_ptr = {c: 0 for c in part_positions}

    for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES + L.LABEL_COLS,
                             dtype=str):
        m = len(chunk)
        for c in active_codes:
            pos_list = part_positions[c]
            ptr = part_ptr[c]
            sel_local = []
            while ptr < len(pos_list) and offset <= pos_list[ptr] < offset + m:
                sel_local.append(pos_list[ptr] - offset)
                ptr += 1
            part_ptr[c] = ptr
            if not sel_local:
                continue
            sel = np.asarray(sel_local, dtype=np.int64)
            Xc = np.zeros((len(sel), len(FEATURES)), dtype=np.float64)
            for j, f in enumerate(FEATURES):
                col = pd.to_numeric(chunk.iloc[sel][f], errors="coerce").fillna(0.0)
                Xc[:, j] = col.to_numpy(dtype=np.float64)
            Xt = scaler.transform(Xc).astype(np.float32)
            assert np.isfinite(Xt).all()
            labels_c = np.array([class_to_idx[a] for a in
                                 chunk.iloc[sel]["Attack_type"].tolist()],
                                dtype=np.int64)
            lists_X[c].append(Xt)
            lists_y[c].append(labels_c)
            rows_written[c] += len(sel)
        offset += m

    # ---- Save processed arrays -------------------------------------------
    processed = {}
    for p in ACTIVE:
        c = PARTITIONS[p]
        X = np.vstack(lists_X[c]) if lists_X[c] else np.empty((0, len(FEATURES)),
                                                             dtype=np.float32)
        y = np.concatenate(lists_y[c]).astype(np.int64) if lists_y[c] else \
            np.empty((0,), dtype=np.int64)
        assert X.shape[0] == y.shape[0]
        assert X.shape[0] == int((codes == c).sum())
        assert np.isfinite(X).all()
        xpath = os.path.join(OUT, "processed", f"X_{p}.npy")
        ypath = os.path.join(OUT, "processed", f"y_{p}.npy")
        np.save(xpath, X)
        np.save(ypath, y)
        processed[p] = {"rows": int(X.shape[0]), "features": int(X.shape[1]),
                        "X_dtype": str(X.dtype), "y_dtype": str(y.dtype),
                        "label_min": int(y.min()) if len(y) else None,
                        "label_max": int(y.max()) if len(y) else None,
                        "all_finite": bool(np.isfinite(X).all()),
                        "x_sha256": file_sha256(xpath),
                        "y_sha256": file_sha256(ypath),
                        "x_bytes": os.path.getsize(xpath),
                        "y_bytes": os.path.getsize(ypath)}
        log(f"saved {p}: X={X.shape} {X.dtype} y={y.shape} {y.dtype} "
            f"labels[{processed[p]['label_min']},{processed[p]['label_max']}]")

    # Domain checks
    processed["known_train"]["label_min"] == 0
    assert set(np.unique(np.load(os.path.join(OUT, "processed",
                                            "y_known_train.npy"))).tolist()) == set(range(12))

    # ---- Save corrected scaler -------------------------------------------
    scaler_path = os.path.join(OUT, "scaler", "standard_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    scaler_metadata = {
        "task": "6D.2",
        "phase": "preprocessing_remediation",
        "scaler": "sklearn.preprocessing.StandardScaler (with_mean=True, with_std=True, ddof=0)",
        "fit_subset": "known_train only (partition code 0)",
        "root_cause": ("Original run_task6d_preprocessing.py Phase 4 appended one "
                       "feature-column array per (chunk, feature) and reshaped the "
                       "concatenation to (n, 3), transposing the data so every "
                       "output column mixed all three features."),
        "n_samples_seen_": int(scaler.n_samples_seen_),
        "n_features": int(scaler.n_features_in_),
        "feature_names": [str(f) for f in FEATURES],
        "feature_order": [str(f) for f in FEATURES],
        "input_dtype": "float64 for fit; outputs float32",
        "missing_value_convention": (
            "non-numeric / empty cells coerced to NaN via pd.to_numeric(errors='coerce'), "
            "then filled with 0.0 before fit and transform"
        ),
        "leakage_guard": "no val/test/unknown/excluded row touched the fit",
        "mean_": [float(v) for v in mean_],
        "scale_": [float(v) for v in scale_],
        "var_": [float(v) for v in var_],
        "fit_method": "single StandardScaler.fit over full verified known-train matrix "
                      "+ chunked partial_fit cross-check (agreement < 1e-9)",
    }
    with open(os.path.join(OUT, "scaler", "scaler_metadata.json"), "w",
              encoding="utf-8") as fh:
        json.dump(scaler_metadata, fh, indent=2)
    log(f"saved scaler.joblib + scaler_metadata.json: n={int(n_seen)}")

    # ---- Row manifests (which source rows went into each array) -----------
    row_manifest_dir = os.path.join(OUT, "manifests", "row_manifests")
    man_full = pd.read_csv(
        MANIFEST,
        usecols=["global_row_idx", "group_hash", "attack_type", "partition_code",
                 "encoded_label"],
        dtype={"global_row_idx": "int64", "group_hash": "str", "attack_type": "str",
               "partition_code": "int64", "encoded_label": "int64"},
    )
    row_manifest_hashes = {}
    for p in ACTIVE:
        c = PARTITIONS[p]
        sub = man_full[man_full.partition_code == c].sort_values("global_row_idx")
        rpath = os.path.join(row_manifest_dir, f"rows_{p}.csv")
        sub.to_csv(rpath, index=False)
        row_manifest_hashes[p] = {
            "path": os.path.relpath(rpath, OUT),
            "rows": len(sub),
            "sha256": file_sha256(rpath),
            "first_global_row_idx": int(sub.global_row_idx.iloc[0]),
            "last_global_row_idx": int(sub.global_row_idx.iloc[-1]),
        }
    log(f"row manifests written for {len(ACTIVE)} partitions")

    # ---- experiment_metadata.json ----------------------------------------
    meta = {
        "task": "6D.2",
        "phase": "scaler_remediation",
        "remediation_date": time.strftime("%Y-%m-%d"),
        "dataset": CSV,
        "dataset_sha256": dataset_hash,
        "dataset_hash_matches_frozen": dataset_hash == L.EXPECTED_SHA256,
        "seed": L.SEED,
        "features": FEATURES,
        "input_dim": L.INPUT_DIM,
        "class_to_idx": {str(k): int(v) for k, v in class_to_idx.items()},
        "known_classes": known_classes,
        "excluded_classes": excluded_classes,
        "unknown_index": 12,
        "total_model_classes": 13,
        "split": L.__dict__.get("PARTITIONS", PARTITIONS) and "group-aware stratified 70/15/15 per class, rng seed 42 (frozen from Task 6D)",
        "n_train_rows": EXPECTED_TRAIN,
        "scaler": scaler_metadata,
        "partitions_processed": processed,
        "original_task6d_artifacts_preserved": True,
        "artifact_hashes": os.path.join("manifests", "artifact_hashes.json"),
    }
    with open(os.path.join(OUT, "manifests", "experiment_metadata.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    # ---- artifact hashes --------------------------------------------------
    artifacts = []
    for root, dirs, files in os.walk(OUT):
        dirs.sort()
        for fn in sorted(files):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, OUT)
            artifacts.append({"path": rel,
                              "sha256": file_sha256(p),
                              "bytes": os.path.getsize(p)})
    artifacts.sort(key=lambda a: a["path"])
    with open(os.path.join(OUT, "manifests", "artifact_hashes.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"generated_at": now(), "artifacts": artifacts}, fh, indent=2)
    log(f"artifact hashes recorded: {len(artifacts)} files")
    log("Task 6D.2 remediation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    default_out = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main(args.out_dir or default_out)