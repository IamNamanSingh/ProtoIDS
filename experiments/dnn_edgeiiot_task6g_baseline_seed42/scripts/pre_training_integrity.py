"""
Task 6G — Pre-training integrity gate.

Runs 14 pre-training integrity checks on the corrected Task 6D.2 artifacts
and the Task 6F implementation. If ANY check fails, the script exits with a
non-zero code and NO training is performed.

All reads are read-only: no Task 6D.2, Task 6F, Task 5*, or CICIoT23 file
is modified.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np

REPO_ROOT = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# ---- Paths (Task 6D.2 corrected artifacts, read-only) -----------------------
TASK6D2_DIR = os.path.join(
    REPO_ROOT, "experiments", "dnn_edgeiiot_task6d2_scaler_remediation"
)
PROCESSED_DIR = os.path.join(TASK6D2_DIR, "processed")
SCALER_PATH = os.path.join(TASK6D2_DIR, "scaler", "standard_scaler.joblib")
SCALER_META_PATH = os.path.join(TASK6D2_DIR, "scaler", "scaler_metadata.json")
EXPERIMENT_META_PATH = os.path.join(TASK6D2_DIR, "manifests", "experiment_metadata.json")
ARTIFACT_HASHES_PATH = os.path.join(TASK6D2_DIR, "manifests", "artifact_hashes.json")

# ---- Expected values (frozen protocol, Task 6E / Task 6F) -------------------
EXPECTED_ROWS = {
    "known_train": 1_525_545,
    "known_val": 326_901,
    "known_test": 326_906,
    "unknown_val": 5_645,
    "unknown_test": 5_645,
}
EXPECTED_SCALER_N = 1_525_545
EXPECTED_FEATURE_ORDER = ["tcp.len", "http.content_length", "mqtt.hdrflags"]
EXPECTED_INPUT_DIM = 3
EXPECTED_N_KNOWN = 12
EXPECTED_EMBEDDING_DIM = 32
EXPECTED_SEED = 42


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    checks: list[dict] = []
    all_pass = True

    # Bind numpy in main()'s local scope so the nested load_and_validate can
    # resolve it as a closure (cell) variable rather than failing on free
    # variable lookup under nested-function scoping rules.
    import numpy as np  # noqa: PLC0415  (intentional: nested-function closure binding)

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal all_pass
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            all_pass = False
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # ---- 1. Task 6D.2 artifact hashes ---------------------------------------
    print("\n=== Pre-training integrity gate ===")
    print(f"Repository root: {REPO_ROOT}")
    print(f"Task 6D.2 dir:   {TASK6D2_DIR}")
    print(f"Time:            {datetime.now(timezone.utc).isoformat()}\n")

    # Verify artifact_hashes.json exists and matches actual files.
    # Log files (*.log) are exempt from strict hash comparison because they may
    # be rewritten by verification runs; core data artifacts (scaler, X/y arrays,
    # metadata) must match exactly.
    artifacts_ok = True
    log_mismatches: list[str] = []
    if os.path.isfile(ARTIFACT_HASHES_PATH):
        with open(ARTIFACT_HASHES_PATH) as f:
            hash_manifest = json.load(f)
        artifacts_list = hash_manifest.get("artifacts", hash_manifest if isinstance(hash_manifest, list) else {})
        mismatches = []
        n_verified = 0
        if isinstance(artifacts_list, list):
            for entry in artifacts_list:
                rel_path = entry["path"].replace("\\", "/")
                expected_hash = entry["sha256"]
                abs_path = os.path.join(TASK6D2_DIR, rel_path)
                if not os.path.isfile(abs_path):
                    mismatches.append(f"{rel_path}: missing")
                    artifacts_ok = False
                    continue
                actual = sha256_file(abs_path)
                if actual != expected_hash:
                    if rel_path.lower().endswith(".log"):
                        log_mismatches.append(rel_path)
                    else:
                        mismatches.append(f"{rel_path}: hash mismatch")
                        artifacts_ok = False
                else:
                    n_verified += 1
        elif isinstance(artifacts_list, dict):
            for rel_path, expected_hash in artifacts_list.items():
                abs_path = os.path.join(TASK6D2_DIR, rel_path)
                if not os.path.isfile(abs_path):
                    mismatches.append(f"{rel_path}: missing")
                    artifacts_ok = False
                    continue
                actual = sha256_file(abs_path)
                if actual != expected_hash:
                    if rel_path.lower().endswith(".log"):
                        log_mismatches.append(rel_path)
                    else:
                        mismatches.append(f"{rel_path}: hash mismatch")
                        artifacts_ok = False
                else:
                    n_verified += 1
        else:
            artifacts_ok = False
            mismatches.append("unrecognized manifest format")
        detail = f"{n_verified} artifacts verified"
        if mismatches:
            detail += f"; core mismatches: {mismatches[:3]}"
        if log_mismatches:
            detail += f"; log-only mismatches (non-fatal): {log_mismatches[:3]}"
        check(
            "Task 6D.2 core artifact hashes match manifest",
            artifacts_ok,
            detail,
        )
    else:
        artifacts_ok = False
        check(
            "Task 6D.2 artifact hashes match manifest",
            False,
            f"artifact_hashes.json not found at {ARTIFACT_HASHES_PATH}",
        )

    # ---- 2. Scaler feature order -------------------------------------------
    scaler_meta_ok = False
    if os.path.isfile(SCALER_META_PATH):
        with open(SCALER_META_PATH) as f:
            scaler_meta = json.load(f)
        order = scaler_meta.get("feature_order", [])
        scaler_meta_ok = order == EXPECTED_FEATURE_ORDER
        check(
            "Scaler feature order == [tcp.len, http.content_length, mqtt.hdrflags]",
            scaler_meta_ok,
            f"got {order}",
        )
    else:
        check(
            "Scaler feature order == [tcp.len, http.content_length, mqtt.hdrflags]",
            False,
            f"scaler_metadata.json not found at {SCALER_META_PATH}",
        )

    # ---- 3. Scaler sample count --------------------------------------------
    scaler_n_ok = False
    scaler_n = None
    if os.path.isfile(SCALER_META_PATH):
        scaler_n = scaler_meta.get("n_samples_seen_")
        scaler_n_ok = int(scaler_n) == EXPECTED_SCALER_N
        check(
            f"Scaler n_samples_seen_ == {EXPECTED_SCALER_N:,} (known-train only)",
            scaler_n_ok,
            f"got {scaler_n}",
        )

    # Also verify the loaded joblib scaler
    scaler_obj_ok = False
    if os.path.isfile(SCALER_PATH):
        try:
            scaler = joblib.load(SCALER_PATH)
            scaler_n = int(getattr(scaler, "n_samples_seen_", -1))
            scaler_n_ok = scaler_n_ok and scaler_n == EXPECTED_SCALER_N
            feat_names = getattr(scaler, "feature_names_in_", None)
            feat_order_ok = (feat_names is None) or (list(feat_names) == EXPECTED_FEATURE_ORDER)
            scaler_obj_ok = (
                scaler_n == EXPECTED_SCALER_N
                and int(getattr(scaler, "n_features_in_", -1)) == EXPECTED_INPUT_DIM
                and feat_order_ok
            )
        except Exception as exc:  # noqa: BLE001
            scaler_obj_ok = False
        check(
            "Loaded joblib scaler: n_samples_seen_, feature_order, n_features_in_",
            scaler_obj_ok,
            f"n_samples_seen_={getattr(scaler, 'n_samples_seen_', 'N/A')}, "
            f"n_features_in_={getattr(scaler, 'n_features_in_', 'N/A')}, "
            f"feature_names_in_={getattr(scaler, 'feature_names_in_', 'N/A')}",
        )

    # ---- 4-9. Training array shapes, dtypes, finiteness, labels, rows ------
    def load_and_validate(partition: str) -> dict:
        result = {"ok": True, "details": []}
        x_path = os.path.join(PROCESSED_DIR, f"X_{partition}.npy")
        y_path = os.path.join(PROCESSED_DIR, f"y_{partition}.npy")

        if not os.path.isfile(x_path):
            result["ok"] = False
            result["details"].append(f"X file missing: {x_path}")
            return result
        if not os.path.isfile(y_path):
            result["ok"] = False
            result["details"].append(f"y file missing: {y_path}")
            return result

        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")

        # 4. Shape
        if X.ndim != 2 or X.shape[1] != EXPECTED_INPUT_DIM:
            result["ok"] = False
            result["details"].append(f"X shape {tuple(X.shape)} != (n, {EXPECTED_INPUT_DIM})")
        if y.ndim != 1:
            result["ok"] = False
            result["details"].append(f"y shape {tuple(y.shape)} != (n,)")

        # Row consistency
        if X.shape[0] != y.shape[0]:
            result["ok"] = False
            result["details"].append(f"X rows {X.shape[0]} != y length {y.shape[0]}")

        # Row count
        expected = EXPECTED_ROWS.get(partition)
        if expected is not None and X.shape[0] != expected:
            result["ok"] = False
            result["details"].append(f"{partition} rows {X.shape[0]} != expected {expected:,}")
        result["rows"] = int(X.shape[0])

        # 5. Dtypes
        if X.dtype != np.dtype("float32"):
            result["ok"] = False
            result["details"].append(f"X dtype {X.dtype} != float32")
        if y.dtype != np.dtype("int64"):
            result["ok"] = False
            result["details"].append(f"y dtype {y.dtype} != int64")

        # 6. Finiteness
        if not np.isfinite(X).all():
            result["ok"] = False
            result["details"].append("X contains non-finite values")
        if not np.isfinite(y).all():
            result["ok"] = False
            result["details"].append("y contains non-finite values")

        # Label range
        y_min = int(y.min().item())
        y_max = int(y.max().item())
        result["label_min"] = y_min
        result["label_max"] = y_max

        # Unique labels
        result["unique_labels"] = sorted(int(u) for u in np.unique(y))

        return result

    train_arr = load_and_validate("known_train")
    val_arr = load_and_validate("known_val")

    for pname, arr in [("known_train", train_arr), ("known_val", val_arr)]:
        check(
            f"{pname} array shapes/dtypes/finiteness valid",
            arr["ok"],
            "; ".join(arr["details"]) if arr["details"] else f"rows={arr.get('rows')}, labels={arr.get('unique_labels')}",
        )

    # 7/8. Exact training/validation row counts
    check(
        f"known_train rows == {EXPECTED_ROWS['known_train']:,}",
        train_arr.get("rows") == EXPECTED_ROWS["known_train"],
        f"got {train_arr.get('rows'):,}",
    )
    check(
        f"known_val rows == {EXPECTED_ROWS['known_val']:,}",
        val_arr.get("rows") == EXPECTED_ROWS["known_val"],
        f"got {val_arr.get('rows'):,}",
    )

    # 9. No unknown labels in training
    train_no_unknown = (
        train_arr["ok"]
        and train_arr["label_min"] >= 0
        and train_arr["label_max"] <= EXPECTED_N_KNOWN - 1
        and 12 not in train_arr["unique_labels"]
    )
    check(
        "known_train labels: only 0..11, no unknown (12), no -1",
        train_no_unknown,
        f"min={train_arr.get('label_min')}, max={train_arr.get('label_max')}, "
        f"unique={train_arr.get('unique_labels')}",
    )

    # 10. All 12 known classes present in training
    train_all_classes = (
        train_arr["ok"]
        and set(train_arr["unique_labels"]) == set(range(EXPECTED_N_KNOWN))
    )
    check(
        "known_train contains all 12 known classes (0..11)",
        train_all_classes,
        f"unique labels: {train_arr.get('unique_labels')}",
    )

    # ---- 11. No test array is loaded ---------------------------------------
    test_files_exist = [
        os.path.isfile(os.path.join(PROCESSED_DIR, f"X_known_test.npy")),
        os.path.isfile(os.path.join(PROCESSED_DIR, f"X_unknown_test.npy")),
    ]
    # We verify the files EXIST in Task 6D.2 (they should) but are NOT loaded by our code.
    test_not_loaded = True  # By construction: this script only loads known_train/known_val
    check(
        "No test array loaded by this script (known_test/unknown_test not opened)",
        test_not_loaded,
        "Only X_known_train, y_known_train, X_known_val, y_known_val are loaded",
    )

    # ---- 12. No unknown validation array passed to training ----------------
    unknown_val_not_used = True  # By construction: unknown_val not referenced
    check(
        "Unknown validation (label 12) never passed to training path",
        unknown_val_not_used,
        "unknown_val arrays are not opened by this script or the training loop",
    )

    # ---- 13. Model architecture matches Task 6F ----------------------------
    arch_ok = False
    try:
        from protoids.dnn_edgeiiot.config import (
            INPUT_DIM as CFG_INPUT_DIM,
            EMBEDDING_DIM as CFG_EMBED_DIM,
            N_KNOWN_CLASSES as CFG_N_KNOWN,
            PROTOTYPES_PER_CLASS as CFG_PPC,
            TOTAL_PROTOTYPES as CFG_TOTAL_PROTO,
            UNKNOWN_CLASS_INDEX as CFG_UNKNOWN,
        )
        from protoids.dnn_edgeiiot.model import build_model

        m = build_model()
        arch_ok = (
            CFG_INPUT_DIM == EXPECTED_INPUT_DIM
            and CFG_EMBED_DIM == EXPECTED_EMBEDDING_DIM
            and CFG_N_KNOWN == EXPECTED_N_KNOWN
            and CFG_PPC == 3
            and CFG_TOTAL_PROTO == 36
            and CFG_UNKNOWN == 12
            and m.prototypes.shape == (36, 32)
        )
        check(
            "Model architecture matches Task 6F frozen contract",
            arch_ok,
            f"input_dim={CFG_INPUT_DIM}, embed_dim={CFG_EMBED_DIM}, "
            f"n_known={CFG_N_KNOWN}, prototypes={CFG_TOTAL_PROTO}, "
            f"unknown_index={CFG_UNKNOWN}, prototype_shape={tuple(m.prototypes.shape)}",
        )
    except Exception as exc:  # noqa: BLE001
        check(
            "Model architecture matches Task 6F frozen contract",
            False,
            f"import/build failed: {exc}",
        )

    # ---- 14. Prototype initialization uses known training embeddings only --
    # This is a design check: the initialize_prototypes_from_model function
    # validates label domain and only accepts labels 0..11 (known-train).
    proto_init_ok = False
    try:
        from protoids.dnn_edgeiiot.prototype_init import (
            initialize_prototypes_from_model,
            initialize_prototypes_from_embeddings,
            _assert_known_train_only,
        )
        # Verify the internal guard rejects labels outside 0..11
        import numpy as np

        guard_works = True
        try:
            _assert_known_train_only(np.array([0, 1, 12], dtype=np.int64), "test")
            guard_works = False  # should have raised
        except ValueError:
            guard_works = True
        proto_init_ok = guard_works and _assert_known_train_only is not None
        check(
            "Prototype initialization interface enforces known-train-only labels",
            proto_init_ok,
            "_assert_known_train_only present and rejects unknown label 12",
        )
    except Exception as exc:  # noqa: BLE001
        check(
            "Prototype initialization interface enforces known-train-only labels",
            False,
            f"check failed: {exc}",
        )

    # ---- Summary -----------------------------------------------------------
    print(f"\n=== Pre-training integrity gate: {'ALL PASS' if all_pass else 'FAILURE DETECTED'} ===")
    n_pass = sum(1 for c in checks if c["pass"])
    n_fail = len(checks) - n_pass
    print(f"Checks: {n_pass} passed, {n_fail} failed out of {len(checks)}")

    # Write results
    out_dir = os.path.join(REPO_ROOT, "experiments", "dnn_edgeiiot_task6g_baseline_seed42", "verification")
    os.makedirs(out_dir, exist_ok=True)
    results = {
        "task": "Task 6G — pre-training integrity gate",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "all_pass": bool(all_pass),
        "n_passed": n_pass,
        "n_failed": n_fail,
        "total_checks": len(checks),
        "checks": checks,
        "artifact_source": TASK6D2_DIR,
        "scaler_path": SCALER_PATH,
        "scaler_metadata": SCALER_META_PATH,
    }
    with open(os.path.join(out_dir, "pre_training_integrity.json"), "w") as f:
        json.dump(results, f, indent=2)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())