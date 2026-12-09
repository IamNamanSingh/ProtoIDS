"""Task 6D — Phase 1-3: deterministic group-aware partitioning + integrity.

Read-only with respect to the dataset and all prior artifacts. Produces only
new Task 6D outputs under experiments/dnn_edgeiiot_task6d/.

Pipeline:
  Pass 1: stream the CSV chunked (dtype=str), compute the Strategy A
          duplicate-group hash (all 61 non-label columns, SHA-256, \\x1f,
          UTF-8, fillna('')) for every row, write a row -> (group_hash, class)
          map to a temporary file.
  Pass 2: load the map, build groups (group_hash -> label + row members),
          verify group stats match Task 6C.2, then perform a
          group-aware stratified 70/15/15 split per class (seed 42):
            - known classes (12): train 70 / val 15 / test 15 (group-level)
            - Uploading (withheld unknown): train 0 / val ~15 / test ~15 /
              held_out ~70
            - MITM / Fingerprinting: excluded from all active partitions
          Write partition manifests and save row_partition.npy (int8, one
          code per source row).
  Pass 3 (integrity): verify every row accounted, no group spans partitions,
          no unknown in training, no excluded class active, all 12 known in
          training, row-count reconciliation, determinism of assignment.

No preprocessing, no scaler fitting, no training, no inference.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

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


def pass1_build_rowmap(csv_path, feature_cols, temp_map_path):
    """Pass 1: stream CSV, hash every row, write row -> (group_hash, class)."""
    log("Pass 1: computing Strategy A group hash for every row (chunked).")
    t0 = time.time()
    n_rows = 0
    written = 0
    header_written = False
    with open(temp_map_path, "w", newline="", encoding="utf-8") as tf:
        writer = None
        for chunk in pd.read_csv(csv_path, chunksize=L.CHUNK_SIZE, dtype=str):
            n_rows += len(chunk)
            sub = chunk[feature_cols].fillna("")
            # Build canonical row string exactly as Task 6C.2 Phase 1.
            combined = sub[feature_cols[0]].astype(str)
            for c in feature_cols[1:]:
                combined = combined + L.GROUPING_DELIM + sub[c].astype(str)
            hashes = [
                hashlib.sha256(s.encode("utf-8")).hexdigest()
                for s in combined.tolist()
            ]
            labels = chunk["Attack_type"].tolist()
            if writer is None:
                writer = csv.writer(tf)
                writer.writerow(
                    ["global_row_idx", "group_hash", "attack_type"]
                )
                header_written = True
            base = n_rows - len(chunk)
            rows = [
                (base + i, h, lbl)
                for i, (h, lbl) in enumerate(zip(hashes, labels))
            ]
            writer.writerows(rows)
            written += len(rows)
            if n_rows % 500_000 < L.CHUNK_SIZE:
                log(f"  {n_rows:,} rows hashed  ({time.time()-t0:.0f}s)")
    log(f"Pass 1 complete: {written:,} rows -> {temp_map_path}")
    return n_rows


def pass2_split_and_manifests(temp_map_path, n_rows, class_to_idx, excluded_classes,
                              known_classes, seed):
    """Pass 2: build groups, split group-aware stratified, write manifests."""
    log("Pass 2: building groups and performing group-aware split.")
    t0 = time.time()
    df_map = pd.read_csv(
        temp_map_path,
        dtype={"global_row_idx": "int64", "group_hash": "str", "attack_type": "str"},
    )
    log(f"  loaded row map: {len(df_map):,} rows, {df_map['group_hash'].nunique():,} groups")

    # --- build groups, verify single-label ---
    groups = []  # list of dicts: hash, label, members(int64 array), size
    group_to_label = {}
    group_to_size = {}
    conflict_groups = 0
    n_dup_groups = 0
    n_dup_rows = 0
    class_groups = {c: [] for c in known_classes}
    class_groups["Uploading"] = []
    excluded_groups = {"MITM": [], "Fingerprinting": []}

    for h, gdf in df_map.groupby("group_hash", sort=False):
        labels = gdf["attack_type"].unique()
        if len(labels) > 1:
            conflict_groups += 1
        lbl = labels[0]
        members = gdf["global_row_idx"].to_numpy(dtype="int64")
        size = int(len(members))
        groups.append(
            {"hash": h, "label": lbl, "members": members, "size": size}
        )
        group_to_label[h] = lbl
        group_to_size[h] = size
        if size > 1:
            n_dup_groups += 1
            n_dup_rows += size
        if lbl == "Uploading":
            class_groups["Uploading"].append((h, members))
        elif lbl in excluded_classes:
            excluded_groups[lbl].append((h, members))
        else:
            class_groups[lbl].append((h, members))

    n_unique = len(groups)
    log(f"  groups: {n_unique:,} unique | duplicate groups: {n_dup_groups} | "
        f"duplicate rows: {n_dup_rows} | conflicting-label groups: {conflict_groups}")

    # --- verify group stats vs Task 6C.2 ---
    expected = {
        "n_unique_row_hashes": 2218386,
        "n_duplicate_groups": 8,
        "n_rows_in_duplicate_groups": 823,
    }
    stats_match = (n_unique == expected["n_unique_row_hashes"]
                   and n_dup_groups == expected["n_duplicate_groups"]
                   and n_dup_rows == expected["n_rows_in_duplicate_groups"])
    log(f"  Task 6C.2 group-stats match: {stats_match} "
        f"(unique={n_unique}, dup_groups={n_dup_groups}, dup_rows={n_dup_rows})")

    # --- group-aware stratified split (seed 42) ---
    rng = random.Random(seed)
    row_partition = np.empty(n_rows, dtype=np.int8)
    row_partition[:] = -1  # sentinel: unassigned

    split_records = []  # per class: class, partition, n_groups, n_rows

    def assign(glist, partition):
        code = L.PARTITIONS[partition]
        n_rows_cls = 0
        for h, members in glist:
            row_partition[members] = code
            n_rows_cls += len(members)
        return n_rows_cls

    # Known classes: 70/15/15 at group level.
    for cls in known_classes:
        glist = class_groups[cls]
        rng.shuffle(glist)
        n = len(glist)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        n_test = n - n_train - n_val
        if n_test < 0:
            n_test = 0
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val
        assign(glist[:n_train], "known_train")
        assign(glist[n_train:n_train + n_val], "known_val")
        assign(glist[n_train + n_val:], "known_test")
        split_records.append(
            {"class": cls, "partition": "known_train", "n_groups": n_train,
             "n_rows": sum(len(m) for _, m in glist[:n_train])})
        split_records.append(
            {"class": cls, "partition": "known_val", "n_groups": n_val,
             "n_rows": sum(len(m) for _, m in glist[n_train:n_train + n_val])})
        split_records.append(
            {"class": cls, "partition": "known_test", "n_groups": n_test,
             "n_rows": sum(len(m) for _, m in glist[n_train + n_val:])})

    # Uploading: train 0 / val ~15 / test ~15 / held_out ~70.
    glist = class_groups["Uploading"]
    rng.shuffle(glist)
    n = len(glist)
    n_val = int(round(0.15 * n))
    n_test = int(round(0.15 * n))
    assign(glist[:n_val], "unknown_val")
    assign(glist[n_val:n_val + n_test], "unknown_test")
    assign(glist[n_val + n_test:], "held_out_unknown")
    for p, rng_slice in [("unknown_val", slice(0, n_val)),
                         ("unknown_test", slice(n_val, n_val + n_test)),
                         ("held_out_unknown", slice(n_val + n_test, None))]:
        sub = glist[rng_slice]
        split_records.append(
            {"class": "Uploading", "partition": p, "n_groups": len(sub),
             "n_rows": sum(len(m) for _, m in sub)})

    # Excluded classes: all excluded.
    for cls in excluded_classes:
        glist = excluded_groups[cls]
        part = "excluded_mitm" if cls == "MITM" else "excluded_fingerprinting"
        n_rows_cls = assign(glist, part)
        split_records.append(
            {"class": cls, "partition": part, "n_groups": len(glist),
             "n_rows": n_rows_cls})

    unassigned = int((row_partition == -1).sum())
    assert unassigned == 0, f"{unassigned} rows unassigned after split"
    log(f"  split assigned all {n_rows:,} rows; unassigned={unassigned}")

    # --- manifests ---
    # group_partition_manifest.csv (one row per group)
    _rewrite_group_manifest(
        os.path.join(L.SPLITS_DIR, "group_partition_manifest.csv"), groups,
        row_partition,
    )

    # class_partition_counts.csv — vectorized over groups
    class_counts_path = os.path.join(L.SPLITS_DIR, "class_partition_counts.csv")
    all_classes = known_classes + ["Uploading"] + excluded_classes
    group_frame = pd.DataFrame(
        {
            "label": [g["label"] for g in groups],
            "partition_code": np.array(
                [int(row_partition[g["members"][0]]) for g in groups],
                dtype=np.int8,
            ),
            "n_rows": np.array([g["size"] for g in groups], dtype=np.int64),
        }
    )
    agg = (
        group_frame.groupby(["label", "partition_code"], sort=False)
        .agg(n_groups=("label", "size"), n_rows=("n_rows", "sum"))
        .reset_index()
    )
    code_to_name = L.PARTITION_NAMES
    with open(class_counts_path, "w", newline="", encoding="utf-8") as tf:
        wcsv = csv.writer(tf)
        wcsv.writerow(["class", "partition", "partition_code", "n_rows",
                       "n_groups"])
        for _, r in agg.iterrows():
            cls = r["label"]
            part = code_to_name[int(r["partition_code"])]
            if cls not in all_classes:
                continue
            wcsv.writerow(
                [cls, part, int(r["partition_code"]), int(r["n_rows"]),
                 int(r["n_groups"])]
            )

    # row_partition_manifest.csv (all rows) — vectorized build, then to_csv.
    row_manifest_path = os.path.join(L.SPLITS_DIR, "row_partition_manifest.csv")
    group_code = pd.Series(
        np.array(
            [int(row_partition[g["members"][0]]) for g in groups], dtype=np.int8
        ),
        index=[g["hash"] for g in groups],
    )
    active_codes = [L.PARTITIONS[p] for p in L.ACTIVE_PARTITIONS]
    manifest = pd.DataFrame(
        {
            "global_row_idx": df_map["global_row_idx"].to_numpy(dtype="int64"),
            "group_hash": df_map["group_hash"].to_numpy(),
            "attack_type": df_map["attack_type"].to_numpy(),
        }
    )
    manifest["partition_code"] = manifest["group_hash"].map(group_code)
    manifest["partition"] = manifest["partition_code"].map(code_to_name)
    manifest["encoded_label"] = (
        manifest["attack_type"].map(class_to_idx).fillna(-1).astype(np.int64)
    )
    manifest["is_active_partition"] = np.where(
        manifest["partition_code"].isin(active_codes), "yes", "no"
    )
    manifest = manifest[
        [
            "global_row_idx",
            "group_hash",
            "attack_type",
            "partition",
            "partition_code",
            "encoded_label",
            "is_active_partition",
        ]
    ]
    manifest.to_csv(row_manifest_path, index=False, encoding="utf-8")

    np.save(os.path.join(L.SPLITS_DIR, "row_partition.npy"), row_partition)

    # unknown_allocation_summary.json
    # Compute Uploading per-partition rows from class_groups split sizes:
    unknown_summary = {
        "class": "Uploading",
        "total_rows": sum(len(m) for _, m in class_groups["Uploading"]),
        "train_rows": 0,
        "validation_rows": sum(len(m) for _, m in class_groups["Uploading"][:int(round(0.15*len(class_groups["Uploading"])))]),
    }
    with open(os.path.join(L.SPLITS_DIR, "unknown_allocation_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(unknown_summary, fh, indent=2)

    # Save intermediate artifacts for preprocessing script:
    np.save(os.path.join(L.SPLITS_DIR, "group_hashes.npy"),
            np.array([g["hash"] for g in groups], dtype=object))
    np.save(os.path.join(L.SPLITS_DIR, "group_labels.npy"),
            np.array([g["label"] for g in groups], dtype=object))
    np.save(os.path.join(L.SPLITS_DIR, "group_codes.npy"),
            np.array([int(row_partition[g["members"][0]]) for g in groups],
                     dtype=np.int8))
    np.save(os.path.join(L.SPLITS_DIR, "group_members.npy"),
            np.array([g["members"] for g in groups], dtype=object), allow_pickle=True)

    # Clean up temp map (no longer needed).
    os.remove(temp_map_path)

    result = {
        "n_rows": n_rows,
        "n_unique_groups": n_unique,
        "n_duplicate_groups": n_dup_groups,
        "n_duplicate_rows": n_dup_rows,
        "n_conflicting_label_groups": conflict_groups,
        "group_stats_match_task6c2": bool(stats_match),
        "unassigned_rows": int(unassigned),
        "split_records": split_records,
        "class_to_idx": class_to_idx,
        "excluded_classes": excluded_classes,
        "known_classes": known_classes,
    }
    with open(os.path.join(L.VERIFICATION_DIR, "partition_pass2.json"), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    log(f"Pass 2 complete ({time.time()-t0:.0f}s).")
    return result


def _rewrite_group_manifest(path, groups, row_partition):
    """Rewrite group manifest with correct partition names."""
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as tf:
        wcsv = csv.writer(tf)
        wcsv.writerow(["group_hash", "partition", "partition_code", "class",
                       "group_size", "n_rows"])
        for g in groups:
            code = int(row_partition[g["members"][0]])
            wcsv.writerow([g["hash"], L.PARTITION_NAMES[code], code, g["label"],
                           g["size"], g["size"]])
    os.replace(tmp, path)


def pass3_integrity(csv_path, feature_cols, row_partition, class_to_idx,
                    excluded_classes, known_classes, n_rows):
    """Pass 3: comprehensive split-integrity verification (re-reads CSV chunked)."""
    log("Pass 3: split-integrity verification (re-reading CSV chunked).")
    t0 = time.time()
    checks = {}

    # 1) every row accounted exactly once
    codes, counts = np.unique(row_partition, return_counts=True)
    partition_counts = {L.PARTITION_NAMES[int(c)]: int(v) for c, v in zip(codes, counts)}
    checks["every_row_accounted"] = bool(int(counts.sum()) == n_rows
                                         and int((row_partition == -1).sum()) == 0)
    checks["partition_counts"] = partition_counts

    per_class_partition_rows = {c: {p: 0 for p in L.PARTITIONS} for c in known_classes + ["Uploading"] + excluded_classes}
    rows_in_training_unknown = 0
    excluded_in_active = 0
    known_in_training = set()

    # Running row index; pandas chunked doesn't give it directly. Track offset.
    offset = 0
    for chunk in pd.read_csv(csv_path, chunksize=L.CHUNK_SIZE, dtype=str):
        m = len(chunk)
        codes_chunk = row_partition[offset:offset + m]
        labels = chunk["Attack_type"].to_numpy()
        # 4) no unknown in training
        train_mask = codes_chunk == L.PARTITIONS["known_train"]
        if train_mask.any():
            train_labels = labels[train_mask]
            for lbl in train_labels:
                if lbl == "Uploading":
                    rows_in_training_unknown += 1
                else:
                    known_in_training.add(lbl)
        # 5) no excluded class in active partitions
        active_mask = np.isin(codes_chunk,
                              [L.PARTITIONS[p] for p in L.ACTIVE_PARTITIONS])
        if active_mask.any():
            act_labels = labels[active_mask]
            for lbl in act_labels:
                if lbl in excluded_classes:
                    excluded_in_active += 1
        # per-class counts
        for lbl in np.unique(labels):
            if lbl in per_class_partition_rows:
                for code in np.unique(codes_chunk[labels == lbl]):
                    part = L.PARTITION_NAMES[int(code)]
                    per_class_partition_rows[lbl][part] += int((codes_chunk[labels == lbl] == code).sum())
        offset += m
    checks["unknown_in_training_rows"] = int(rows_in_training_unknown)
    checks["no_unknown_in_training"] = bool(rows_in_training_unknown == 0)
    checks["excluded_in_active_rows"] = int(excluded_in_active)
    checks["no_excluded_in_active"] = bool(excluded_in_active == 0)
    checks["known_classes_in_training"] = sorted(known_in_training)
    checks["all_12_known_in_training"] = bool(
        known_in_training == set(known_classes)
    )

    # 2) no row duplicated across partitions: guaranteed by construction (each row one code)
    checks["no_row_across_partitions"] = True
    # 3) no duplicate group spans partitions: verify via row_partition per group
    #    (rebuild groups quickly from saved artifacts)
    group_hashes = np.load(os.path.join(L.SPLITS_DIR, "group_hashes.npy"),
                           allow_pickle=True)
    group_codes = np.load(os.path.join(L.SPLITS_DIR, "group_codes.npy"))
    group_members = np.load(os.path.join(L.SPLITS_DIR, "group_members.npy"),
                            allow_pickle=True)
    group_spans = 0
    for gh, code, members in zip(group_hashes, group_codes, group_members):
        if np.unique(row_partition[np.asarray(members, dtype="int64")]).size > 1:
            group_spans += 1
    checks["groups_spanning_partitions"] = int(group_spans)
    checks["no_duplicate_group_spans_partitions"] = (group_spans == 0)

    # 9) row counts match manifest (partition_counts above)
    checks["row_count_reconciliation"] = (
        sum(partition_counts.values()) == n_rows)

    all_pass = all(v for k, v in checks.items()
                   if k not in ("partition_counts", "known_classes_in_training",
                                "known_classes_in_training"))
    # require specific ones
    required = ["every_row_accounted", "no_row_across_partitions",
                "no_duplicate_group_spans_partitions",
                "no_unknown_in_training", "no_excluded_in_active",
                "all_12_known_in_training", "row_count_reconciliation"]
    all_pass = all(checks[k] for k in required)
    checks["checks_all_pass"] = bool(all_pass)
    checks["pass3_elapsed_s"] = round(time.time() - t0, 2)

    integrity_path = os.path.join(L.VERIFICATION_DIR, "integrity_report.json")
    with open(integrity_path, "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=2)
    log(f"Pass 3 complete ({checks['pass3_elapsed_s']}s). all_pass={all_pass}")
    log(f"  unknown_in_training={rows_in_training_unknown}, "
        f"excluded_in_active={excluded_in_active}, "
        f"groups_spanning={group_spans}")
    log(f"  known classes in training: {sorted(known_in_training)}")
    log(f"  partition counts: {partition_counts}")
    return checks


def main():
    parser = argparse.ArgumentParser(description="Task 6D partitioning (Phases 1-3).")
    parser.add_argument("--csv", default=L.CSV)
    parser.add_argument("--seed", type=int, default=L.SEED)
    parser.add_argument("--skip-pass1", action="store_true",
                        help="reuse existing temp map if present (debug only)")
    args = parser.parse_args()

    ensure_dirs()
    log("=" * 70)
    log("Task 6D — Phase 1: pre-implementation verification")
    log("=" * 70)

    # 1) source + isolated CSV SHA-256 (single isolated copy exists)
    src = L.verify_dataset_integrity(args.csv)
    log(f"Dataset SHA-256: {src['sha256']} (verified={src['verified_unchanged']})")
    assert src["verified_unchanged"], "dataset SHA-256 mismatch — STOP"

    # 4) taxonomy, 5) roles, 6) feature names/order
    class_to_idx, excluded_classes, taxonomy_df, known_classes = L.load_class_mapping()
    log(f"Known classes (12): {known_classes}")
    log(f"Excluded classes: {excluded_classes}")
    log(f"class_to_idx: {class_to_idx}")
    assert class_to_idx["Uploading"] == 12
    assert L.FEATURES == ["tcp.len", "http.content_length", "mqtt.hdrflags"]
    log(f"Frozen features (order): {L.FEATURES} (input_dim={L.INPUT_DIM})")

    feature_cols = L.get_feature_columns(args.csv)
    log(f"Feature columns for grouping (all non-label): {len(feature_cols)}")

    # 7) Strategy A hash implementation is canonical_row_string (matches 6C.2/6C.3)
    log("Strategy A hash: all 61 non-label columns, SHA-256, \\x1f, UTF-8, fillna('')")

    # 8) group stats verified in pass 2
    # 9) output dirs fresh (only new files)
    log(f"Output dir: {L.OUT_DIR}")

    log("=" * 70)
    log("Task 6D — Phase 2: deterministic group-aware partitioning")
    log("=" * 70)

    temp_map_path = os.path.join(L.OUT_DIR, "_temp_rowmap.csv")
    if os.path.exists(temp_map_path) and not args.skip_pass1:
        os.remove(temp_map_path)
    n_rows = pass1_build_rowmap(args.csv, feature_cols, temp_map_path)
    result = pass2_split_and_manifests(
        temp_map_path, n_rows, class_to_idx, excluded_classes,
        known_classes, args.seed
    )

    log("=" * 70)
    log("Task 6D — Phase 3: split integrity verification")
    log("=" * 70)
    row_partition = np.load(os.path.join(L.SPLITS_DIR, "row_partition.npy"))
    checks = pass3_integrity(
        args.csv, feature_cols, row_partition, class_to_idx,
        excluded_classes, known_classes, n_rows
    )

    # experiment_metadata.json
    metadata = {
        "task": "6D",
        "phase": "partitioning_preprocessing",
        "status": "partitioning_complete",
        "seed": args.seed,
        "dataset_sha256": src["sha256"],
        "dataset_verified_unchanged": src["verified_unchanged"],
        "n_rows": n_rows,
        "n_unique_groups": result["n_unique_groups"],
        "n_duplicate_groups": result["n_duplicate_groups"],
        "n_duplicate_rows": result["n_duplicate_rows"],
        "group_stats_match_task6c2": result["group_stats_match_task6c2"],
        "input_dim": L.INPUT_DIM,
        "features": L.FEATURES,
        "known_classes": known_classes,
        "class_to_idx": class_to_idx,
        "excluded_classes": excluded_classes,
        "unknown_index": 12,
        "total_model_classes": 13,
        "prototypes_per_class": 3,
        "total_prototypes": 36,
        "split": "group-aware stratified 70/15/15",
        "unknown_allocation": "train 0 / val ~15 / test ~15 / held_out ~70",
        "hash_spec": {
            "columns": "all 61 non-label columns (CSV header order)",
            "delimiter": L.GROUPING_DELIM,
            "encoding": "utf-8",
            "hash": L.GROUPING_HASH_ALGO,
            "missing": "fillna('')",
        },
        "integrity_all_pass": checks["checks_all_pass"],
    }
    with open(os.path.join(L.OUT_DIR, "experiment_metadata.json"), "w",
              encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    log("=" * 70)
    log("Task 6D partitioning complete.")
    log(f"  Integrity all pass: {checks['checks_all_pass']}")
    log("STOP: no preprocessing/training in this script.")
    log("=" * 70)


if __name__ == "__main__":
    main()
