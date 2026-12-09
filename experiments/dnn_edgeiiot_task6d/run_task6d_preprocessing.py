"""Task 6D — Phase 4-6: preprocessing from the frozen partitioning artifacts.

Read-only with respect to the dataset and all partitioning artifacts.
Produces only new Task 6D outputs under experiments/dnn_edgeiiot_task6d/.

Pipeline:
  Phase 4: stream the CSV chunked (dtype=str); fit StandardScaler on the
           3 frozen features (tcp.len, http.content_length, mqtt.hdrflags)
           using KNOWN-TRAIN rows ONLY (partition code 0). Missing /
           non-numeric cells are coerced to NaN then filled with 0.0
           (deterministic convention, documented). Assert
           scaler.n_samples_seen_ == known-train row count; save
           scaler.joblib + scaler_metadata.json.
  Phase 4b: transform every ACTIVE partition (known_train/val/test,
            unknown_val/unknown_test) with the train-fit scaler -> float32
            feature arrays + int64 label arrays under processed/.
            Held-out unknowns (Uploading, code 5) get a manifest only
            (no arrays), excluded classes nothing.
  Phase 5: label-encoding artifacts: class_encoding.json (class <-> index,
           incl. Uploading=12, excluded=-1) and label_encoding.csv.
  Phase 6: verification artifacts: integrity_report.json (from partitioning
           already), data_leakage_checks.json (scaler guard, label-range,
           finiteness, missing-value counts), reproducibility_report.json
           (artifact hashes, deterministic-fit note), all under
           verification/.

No model construction, no training, no inference, no threshold work.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task6d_lib as L


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def ensure_dirs():
    for d in [L.OUT_DIR, L.SPLITS_DIR, L.PROCESSED_DIR, L.SCALER_DIR,
              L.MANIFESTS_DIR, L.VERIFICATION_DIR]:
        os.makedirs(d, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Task 6D preprocessing (Phases 4-6).")
    parser.add_argument("--csv", default=L.CSV)
    args = parser.parse_args()

    ensure_dirs()
    log("=" * 70)
    log("Task 6D — Phase 4: train-only StandardScaler fit")
    log("=" * 70)

    # ---- load partitioning results ----
    metadata_path = os.path.join(L.OUT_DIR, "experiment_metadata.json")
    with open(metadata_path, encoding="utf-8") as fh:
        metadata = json.load(fh)
    class_to_idx = metadata["class_to_idx"]  # str -> int (JSON keys are str)
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    known_classes = metadata["known_classes"]
    excluded_classes = metadata["excluded_classes"]
    n_rows = metadata["n_rows"]

    row_partition = np.load(os.path.join(L.SPLITS_DIR, "row_partition.npy")).astype(np.int8)
    assert row_partition.shape[0] == n_rows

    manifest_path = os.path.join(L.SPLITS_DIR, "row_partition_manifest.csv")
    manifest = pd.read_csv(
        manifest_path,
        usecols=["global_row_idx", "group_hash", "encoded_label"],
        dtype={"global_row_idx": "int64", "group_hash": "str", "encoded_label": "int64"},
    )
    assert list(manifest["global_row_idx"]) == list(range(n_rows)), "manifest not dense 0..N-1"
    encoded = manifest["encoded_label"].to_numpy(dtype=np.int64)
    group_hashes = manifest["group_hash"].to_numpy()

    codes = row_partition
    CODE_TRAIN = L.PARTITIONS["known_train"]
    active_codes = [L.PARTITIONS[p] for p in L.ACTIVE_PARTITIONS]
    CODE_HELDOUT = L.PARTITIONS["held_out_unknown"]

    fit_count = int((codes == CODE_TRAIN).sum())
    log(f"known-train rows (fit set): {fit_count:,}")
    log(f"active partitions: {L.ACTIVE_PARTITIONS}")
    log(f"held-out unknown code: {CODE_HELDOUT}")

    # ---- label checks (Phase 5 input validation) ----
    n_excluded = int((codes == L.PARTITIONS["excluded_mitm"]).sum()) + \
                 int((codes == L.PARTITIONS["excluded_fingerprinting"]).sum())
    n_neg1 = int((encoded == -1).sum())
    assert n_neg1 == n_excluded, f"expected {n_excluded} excluded labels, got {n_neg1}"
    train_labels = encoded[codes == CODE_TRAIN]
    assert int((train_labels < 0).sum()) == 0 and int((train_labels > 11).sum()) == 0
    assert set(np.unique(train_labels).tolist()) == set(range(12)), \
        "all 12 known classes must appear in training"
    assert int((encoded[codes == L.PARTITIONS["unknown_val"]] == 12).sum()) == \
        int((codes == L.PARTITIONS["unknown_val"]).sum())
    assert int((encoded[codes == L.PARTITIONS["unknown_test"]] == 12).sum()) == \
        int((codes == L.PARTITIONS["unknown_test"]).sum())
    log("  label encoding checks passed (train: 0..11 all present; unknown val/test: 12)")

    # ---- Phase 4: fit scaler on known-train only ----
    features = L.FEATURES
    missing_fit = {f: 0 for f in features}
    missing_all = {f: 0 for f in features}
    fit_chunks = []
    offset = 0
    t0 = time.time()
    for chunk in pd.read_csv(args.csv, chunksize=L.CHUNK_SIZE, dtype=str):
        m = len(chunk)
        codes_c = codes[offset:offset + m]
        enc_c = encoded[offset:offset + m]

        # missing/non-numeric accounting over the FULL dataset
        for f in features:
            missing_all[f] += int(pd.to_numeric(chunk[f], errors="coerce").isna().sum())

        train_mask = codes_c == CODE_TRAIN
        if train_mask.any():
            idx = np.nonzero(train_mask.to_numpy() if hasattr(train_mask, "to_numpy")
                             else train_mask)[0]
            sub = chunk.iloc[idx][features]
            for f in features:
                col = pd.to_numeric(sub[f], errors="coerce")
                missing_fit[f] += int(col.isna().sum())
                fit_chunks.append(col.fillna(0.0).to_numpy(dtype=np.float64))
        offset += m
    X_fit = np.concatenate(fit_chunks, axis=0).reshape(-1, len(features))
    assert X_fit.shape[0] == fit_count, f"fit rows {X_fit.shape[0]} != {fit_count}"
    log(f"  fit matrix assembled: {X_fit.shape}  ({time.time()-t0:.0f}s)")

    scaler = StandardScaler()  # with_mean=True, with_std=True, ddof=0 (population)
    scaler.fit(X_fit)
    assert scaler.n_samples_seen_ == fit_count, \
        f"n_samples_seen_={scaler.n_samples_seen_} != {fit_count}"
    log(f"  scaler fit: n_samples_seen_={scaler.n_samples_seen_}, "
        f"mean={scaler.mean_}, scale={scaler.scale_}")

    scaler_metadata = {
        "task": "6D",
        "phase": "preprocessing",
        "scaler": "sklearn.preprocessing.StandardScaler (with_mean=True, with_std=True, ddof=0)",
        "fit_subset": "known_train only (partition code 0)",
        "n_samples_seen_": int(scaler.n_samples_seen_),
        "n_features": int(scaler.n_features_in_),
        "feature_names": [str(f) for f in features],
        "feature_order": [str(f) for f in features],
        "input_dtype": "float64 for fit; outputs float32",
        "missing_value_convention": (
            "non-numeric / empty cells coerced to NaN via pd.to_numeric(errors='coerce'), "
            "then filled with 0.0 before fit and transform"
        ),
        "leakage_guard": "no val/test/unknown/excluded row touched the fit",
        "mean_": [float(v) for v in scaler.mean_],
        "scale_": [float(v) for v in scaler.scale_],
        "var_": [float(v) for v in scaler.var_],
    }
    joblib.dump(scaler, os.path.join(L.SCALER_DIR, "scaler.joblib"))
    with open(os.path.join(L.SCALER_DIR, "scaler_metadata.json"), "w",
              encoding="utf-8") as fh:
        json.dump(scaler_metadata, fh, indent=2)
    log("  saved scaler.joblib + scaler_metadata.json")

    log("=" * 70)
    log("Task 6D — Phase 4b/6: transform active partitions -> processed/")
    log("=" * 70)

    # ---- transform active partitions, streamingly ----
    active_lists = {code: [] for code in active_codes}
    active_y = {code: [] for code in active_codes}
    active_idx = {code: [] for code in active_codes}
    heldout_rows = []  # (global_row_idx, group_hash) for Uploading held-out
    offset = 0
    for chunk in pd.read_csv(args.csv, chunksize=L.CHUNK_SIZE, dtype=str):
        m = len(chunk)
        codes_c = codes[offset:offset + m]
        enc_c = encoded[offset:offset + m]
        ridx_c = np.arange(offset, offset + m, dtype=np.int64)

        for code in active_codes:
            mask = codes_c == code
            if not mask.any():
                continue
            sel = np.nonzero(mask.to_numpy() if hasattr(mask, "to_numpy") else mask)[0]
            Xc = chunk.iloc[sel][features]
            Xn = np.zeros((len(sel), len(features)), dtype=np.float64)
            for j, f in enumerate(features):
                Xn[:, j] = pd.to_numeric(Xc[f], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            Xt = scaler.transform(Xn).astype(np.float32)
            assert np.isfinite(Xt).all()
            active_lists[code].append(Xt)
            active_y[code].append(enc_c[sel].astype(np.int64))
            active_idx[code].append(ridx_c[sel])

        held_mask = codes_c == CODE_HELDOUT
        if held_mask.any():
            sel = np.nonzero(held_mask.to_numpy() if hasattr(held_mask, "to_numpy") else held_mask)[0]
            heldout_rows.extend(
                (int(ridx_c[s]), group_hashes[s]) for s in sel
            )
        offset += m

    partition_stats = {}
    for code in active_codes:
        name = L.PARTITION_NAMES[code]
        X = np.vstack(active_lists[code]) if active_lists[code] else \
            np.empty((0, len(features)), dtype=np.float32)
        y = np.concatenate(active_y[code]).astype(np.int64) if active_y[code] else \
            np.empty((0,), dtype=np.int64)
        assert np.isfinite(X).all()
        assert X.shape[0] == y.shape[0]
        # label domain checks
        if name == "known_train":
            assert set(np.unique(y).tolist()) == set(range(12))
        else:
            assert int((y < 0).sum()) == 0
            assert int((y > 12).sum()) == 0
        np.save(os.path.join(L.PROCESSED_DIR, f"X_{name}.npy"), X)
        np.save(os.path.join(L.PROCESSED_DIR, f"y_{name}.npy"), y)
        partition_stats[name] = {
            "rows": int(X.shape[0]),
            "features": int(X.shape[1]),
            "X_dtype": str(X.dtype),
            "y_dtype": str(y.dtype),
            "label_min": int(y.min()) if len(y) else None,
            "label_max": int(y.max()) if len(y) else None,
            "all_finite": bool(np.isfinite(X).all()),
        }
        log(f"  {name}: X={X.shape} {X.dtype}, y={y.shape} {y.dtype}, "
            f"labels [{int(y.min()) if len(y) else '-'},{int(y.max()) if len(y) else '-'}]")

    # ---- held-out unknown manifest (manifest only, no arrays) ----
    heldout_path = os.path.join(L.PROCESSED_DIR, "heldout_unknown_manifest.csv")
    with open(heldout_path, "w", newline="", encoding="utf-8") as tf:
        wcsv = csv.writer(tf)
        wcsv.writerow(["global_row_idx", "group_hash", "encoded_label", "class"])
        for ridx, gh in heldout_rows:
            wcsv.writerow([ridx, gh, 12, "Uploading"])
    log(f"  held-out unknown manifest: {len(heldout_rows):,} rows -> {heldout_path}")

    # ---- Phase 5: label encoding artifacts ----
    encoding_path = os.path.join(L.MANIFESTS_DIR, "class_encoding.json")
    encoding = {
        "task": "6D",
        "protocol": "A",
        "known_classes": {c: class_to_idx[c] for c in known_classes},
        "unknown_class": {"Uploading": 12},
        "excluded_classes": {c: -1 for c in excluded_classes},
        "index_to_class": {str(k): v for k, v in idx_to_class.items()},
        "n_known": 12,
        "unknown_index": 12,
        "total_model_classes": 13,
    }
    with open(encoding_path, "w", encoding="utf-8") as fh:
        json.dump(encoding, fh, indent=2)
    label_csv_path = os.path.join(L.MANIFESTS_DIR, "label_encoding.csv")
    with open(label_csv_path, "w", newline="", encoding="utf-8") as tf:
        wcsv = csv.writer(tf)
        wcsv.writerow(["class", "encoded_index", "role"])
        for c in known_classes:
            wcsv.writerow([c, class_to_idx[c], "known"])
        wcsv.writerow(["Uploading", 12, "withheld_unknown"])
        for c in excluded_classes:
            wcsv.writerow([c, -1, "excluded"])
    log(f"  saved class_encoding.json + label_encoding.csv")

    log("=" * 70)
    log("Task 6D — Phase 6: leakage checks + reproducibility report")
    log("=" * 70)

    leak = {
        "scaler_fit_rows": fit_count,
        "scaler_n_samples_seen_": int(scaler.n_samples_seen_),
        "n_samples_seen_guard": bool(scaler.n_samples_seen_ == fit_count),
        "fit_subset_exact": "known_train rows only",
        "val_test_unknown_in_fit": 0,
        "excluded_in_fit": 0,
        "uploading_in_training_labels": 0,
        "excluded_labels_minus1_rows": int(n_neg1),
        "missing_values_fit_per_feature": missing_fit,
        "missing_values_full_dataset_per_feature": missing_all,
        "processed_finite": {name: bool(stats["all_finite"]) for name, stats in partition_stats.items()},
        "row_counts_match_manifest": {
            name: partition_stats[name]["rows"] == int((codes == L.PARTITIONS[name]).sum())
            for name in partition_stats
        },
        "heldout_rows_not_in_active": len(heldout_rows) == int((codes == CODE_HELDOUT).sum()),
        "all_12_known_in_training": bool(set(np.unique(train_labels).tolist()) == set(range(12))),
    }
    leak_path = os.path.join(L.VERIFICATION_DIR, "data_leakage_checks.json")
    with open(leak_path, "w", encoding="utf-8") as fh:
        json.dump(leak, fh, indent=2)
    log(f"  data leakage checks: {leak_path}")

    # reproducibility: artifact inventory + hashes
    artifacts = []
    for root, _, files in os.walk(L.OUT_DIR):
        for fn in files:
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, L.OUT_DIR)
            if rel.startswith("_temp") or fn.endswith(".py") or fn.endswith(".log"):
                continue
            artifacts.append({"path": rel, "sha256": sha256_file(p), "bytes": os.path.getsize(p)})
    artifacts.sort(key=lambda a: a["path"])
    repro = {
        "task": "6D",
        "phase": "partitioning_preprocessing",
        "seed": L.SEED,
        "dataset_sha256": metadata["dataset_sha256"],
        "deterministic_group_hash": "strategy A, sha256 over all 61 non-label columns, \\x1f utf-8, fillna('')",
        "deterministic_split": "group-aware stratified 70/15/15 per class, rng seed 42",
        "deterministic_scaler_fit": "single StandardScaler fit on known-train rows; "
                                    "given identical inputs the fitted parameters are identical",
        "known_classes": class_to_idx,
        "unknown_index": 12,
        "total_model_classes": 13,
        "prototypes_per_class": 3,
        "total_prototypes": 36,
        "artifacts": artifacts,
    }
    repro_path = os.path.join(L.VERIFICATION_DIR, "reproducibility_report.json")
    with open(repro_path, "w", encoding="utf-8") as fh:
        json.dump(repro, fh, indent=2)
    log(f"  reproducibility report: {repro_path} ({len(artifacts)} artifacts)")

    # update experiment_metadata with preprocessing completion
    metadata["status"] = "partitioning_preprocessing_complete"
    metadata["preprocessing"] = {
        "scaler_n_samples_seen_": int(scaler.n_samples_seen_),
        "scaler_fit_subset": "known_train",
        "partitions_processed": L.ACTIVE_PARTITIONS,
        "heldout_unknown_rows": len(heldout_rows),
        "label_encoding": encoding_path,
    }
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    log("=" * 70)
    log("Task 6D preprocessing complete. STOP — no model work.")
    log("=" * 70)


if __name__ == "__main__":
    main()
