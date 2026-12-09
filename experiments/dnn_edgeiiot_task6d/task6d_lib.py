"""Shared constants and helpers for Task 6D (DNN-EdgeIIoT deterministic partitioning + preprocessing).

All values are frozen by Tasks 6A-6C.3. This module is read-only with respect to
the dataset and all prior artifacts; it only defines configuration.
"""

import hashlib
import json
import os

# ---------------------------------------------------------------------------
# Project / dataset paths
# ---------------------------------------------------------------------------
BASE = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
CSV = os.path.join(BASE, "datasets", "DNN-EdgeIIoT", "DNN-EdgeIIoT-dataset.csv")
EXPECTED_SHA256 = (
    "1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7"
)
TAXONOMY_CSV = os.path.join(
    BASE, "experiments", "dnn_edgeiiot_protocol_verification",
    "verified_class_taxonomy.csv",
)

OUT_DIR = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d")
SPLITS_DIR = os.path.join(OUT_DIR, "splits")
PROCESSED_DIR = os.path.join(OUT_DIR, "processed")
SCALER_DIR = os.path.join(OUT_DIR, "scaler")
MANIFESTS_DIR = os.path.join(OUT_DIR, "manifests")
VERIFICATION_DIR = os.path.join(OUT_DIR, "verification")

# ---------------------------------------------------------------------------
# Frozen protocol (Task 6C / 6C.1; 6C.1 authoritative where they differ)
# ---------------------------------------------------------------------------
LABEL_COLS = ["Attack_label", "Attack_type"]
# Model input features, IN THIS ORDER (frozen, input_dim = 3).
FEATURES = ["tcp.len", "http.content_length", "mqtt.hdrflags"]
INPUT_DIM = 3

SEED = 42
CHUNK_SIZE = 100_000

# Strategy A duplicate-grouping hash (Task 6C.2 / 6C.3 authoritative).
# All 61 non-label columns, CSV header order, SHA-256, dtype=str, \x1f delim,
# UTF-8, fillna(''). Identifiers/timestamps/IPs/ports ARE included.
GROUPING_DELIM = "\x1f"
GROUPING_HASH_ALGO = "sha256"

# Partition codes (int8) for the row_partition array.
PARTITIONS = {
    "known_train": 0,
    "known_val": 1,
    "known_test": 2,
    "unknown_val": 3,
    "unknown_test": 4,
    "held_out_unknown": 5,
    "excluded_mitm": 6,
    "excluded_fingerprinting": 7,
}
PARTITION_NAMES = {v: k for k, v in PARTITIONS.items()}

# Partitions that get processed feature/label arrays (active).
ACTIVE_PARTITIONS = [
    "known_train",
    "known_val",
    "known_test",
    "unknown_val",
    "unknown_test",
]

# ---------------------------------------------------------------------------
# Hashing (exact reproduction of Task 6C.2 Phase 1, verified by 6C.3)
# ---------------------------------------------------------------------------


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_dataset_integrity(csv_path=CSV):
    """Verify SHA-256 of the isolated dataset against the frozen expected value."""
    actual = file_sha256(csv_path)
    ok = actual == EXPECTED_SHA256
    return {
        "path": csv_path,
        "sha256": actual,
        "expected": EXPECTED_SHA256,
        "verified_unchanged": ok,
    }


def canonical_row_string(values, cols):
    """Build the exact canonical string used for the grouping hash.

    Matches Task 6C.2 Phase 1: dtype=str text, fillna(''), columns joined with
    \x1f in CSV header order, UTF-8 bytes -> SHA-256 hex digest.
    """
    parts = []
    for c in cols:
        v = values[c]
        if v is None or (isinstance(v, float) and v != v):  # NaN
            parts.append("")
        else:
            parts.append(str(v))
    return GROUPING_DELIM.join(parts)


def hash_row(values, cols):
    return hashlib.sha256(
        canonical_row_string(values, cols).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Column / taxonomy resolution
# ---------------------------------------------------------------------------


def get_feature_columns(csv_path=CSV):
    """Return all non-label columns in CSV header order (61 columns)."""
    import pandas as pd

    header = pd.read_csv(csv_path, nrows=0)
    return [c for c in header.columns if c not in LABEL_COLS]


def load_class_mapping(taxonomy_csv=TAXONOMY_CSV):
    """Build the deterministic label -> index mapping from the frozen taxonomy.

    Protocol A (authoritative per Task 6C.1):
      - 12 known classes -> indices 0..11 (alphabetical, deterministic)
      - Uploading (withheld unknown) -> index 12
      - MITM / Fingerprinting -> excluded (no training index)
    Returns (class_to_idx, excluded_classes, taxonomy_df, known_class_list).
    """
    import pandas as pd

    df = pd.read_csv(taxonomy_csv, encoding="utf-8")
    # Summary/correction footer rows are not classes; keep only real labels.
    df = df[df["exact_label"].notna() & df["exact_label"].astype(str).str.len().gt(0)].copy()
    # Known for Protocol A: task6c_protocol_a_known == yes (12 classes).
    known = df[df["task6c_protocol_a_known"].astype(str).str.lower() == "yes"]
    known_classes = sorted(known["exact_label"].tolist())
    assert len(known_classes) == 12, f"expected 12 known classes, got {len(known_classes)}"
    # Withheld unknown for Protocol A: Uploading -> unknown class index 12.
    uploading = df[df["exact_label"] == "Uploading"]
    assert len(uploading) == 1
    # Excluded classes: proposed_role marks them "excluded (both protocols)".
    excluded = df[df["proposed_role"].astype(str).str.contains("excluded", case=False, na=False)]
    excluded_classes = sorted(excluded["exact_label"].tolist())
    assert excluded_classes == ["Fingerprinting", "MITM"], excluded_classes

    class_to_idx = {name: i for i, name in enumerate(known_classes)}
    class_to_idx["Uploading"] = 12  # unknown index
    return class_to_idx, excluded_classes, df, known_classes


def encode_label(attack_type, class_to_idx):
    """Map an Attack_type string to its encoded index; -1 for excluded classes."""
    return class_to_idx.get(attack_type, -1)
