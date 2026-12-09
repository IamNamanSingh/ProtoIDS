"""
DNN-EdgeIIoT data-loading interfaces (Task 6F Phase 5).

Loads the corrected Task 6D.2 arrays by explicit path and partition name. This
module is the gate that enforces data-boundary safety:

- Training: known_train only (labels 0..11).
- Validation: known_val for supervised validation; unknown_val via a separate,
  isolated interface (never in supervised loss or prototype fitting).
- Test: NO loader. Test arrays are never opened or loaded by any code path here.

No implicit loading of every .npy file, no globbing that could accidentally load
test arrays. All loads are explicit, validated, and partition-scoped.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

from .config import (
    ARRAY_X_DTYPE,
    ARRAY_Y_DTYPE,
    EMBEDDING_DIM,
    EXCLUDED_CLASS_INDICES,
    INPUT_DIM,
    MAX_LABEL,
    N_KNOWN_CLASSES,
    TASK6D2_PROCESSED_DIR,
    UNKNOWN_CLASS_INDEX,
    VALID_TRAIN_LABELS,
)
from .loss import check_label_domain

Partition = Literal["known_train", "known_val", "unknown_val"]

# Ordered list of active (non-test) partitions this module is allowed to load.
# "known_test" and "unknown_test" are intentionally ABSENT.
ACTIVE_PARTITIONS = ("known_train", "known_val", "unknown_val")

# Expected rows per partition (verified by Task 6E Phase 2 partition accounting).
EXPECTED_ROWS = {
    "known_train": 1_525_545,
    "known_val": 326_901,
    "known_test": 326_906,
    "unknown_val": 5_645,
    "unknown_test": 5_645,
}

# Expected label domain per partition.
LABEL_DOMAIN = {
    "known_train": (0, N_KNOWN_CLASSES - 1),   # 0..11
    "known_val": (0, N_KNOWN_CLASSES - 1),     # 0..11
    "unknown_val": (UNKNOWN_CLASS_INDEX, UNKNOWN_CLASS_INDEX),  # 12 only
    "unknown_test": (UNKNOWN_CLASS_INDEX, UNKNOWN_CLASS_INDEX),
    "known_test": (0, N_KNOWN_CLASSES - 1),
}


@dataclass(frozen=True)
class PartitionSpec:
    name: Partition
    x_path: str
    y_path: str
    expected_rows: int
    label_min: int
    label_max: int
    allow_unknown: bool = False
    strict_row_count: bool = True


def _partition_paths(arrays_dir: str, partition: str) -> tuple[str, str]:
    """Explicit path construction -- no globbing."""
    x_path = os.path.join(arrays_dir, f"X_{partition}.npy")
    y_path = os.path.join(arrays_dir, f"y_{partition}.npy")
    return x_path, y_path


def build_partition_spec(
    arrays_dir: str, partition: Partition, strict_row_count: bool = True
) -> PartitionSpec:
    """Build an explicit, validated PartitionSpec for one active partition."""
    if partition not in ACTIVE_PARTITIONS:
        raise ValueError(
            f"partition '{partition}' is not an active Task 6F partition. "
            f"Active partitions: {ACTIVE_PARTITIONS}. Test partitions "
            f"('known_test', 'unknown_test') are intentionally not loadable here."
        )
    x_path, y_path = _partition_paths(arrays_dir, partition)
    expected_rows = EXPECTED_ROWS[partition]
    label_min, label_max = LABEL_DOMAIN[partition]
    return PartitionSpec(
        name=partition,
        x_path=x_path,
        y_path=y_path,
        expected_rows=expected_rows,
        label_min=label_min,
        label_max=label_max,
        allow_unknown=(partition == "unknown_val"),
        strict_row_count=strict_row_count,
    )


class DnnEdgeIIoTDataset(Dataset):
    """
    Memory-efficient wrapper over a single Task 6D.2 corrected .npy pair.

    Uses ``np.load(mmap_mode='r')`` so the full dataset is not copied into RAM.
    Row order is preserved exactly as stored.

    Validation performed at construction:
    - Files exist.
    - X shape (n, 3), dtype float32, all finite.
    - y shape (n,), dtype int64, all finite.
    - n rows consistent between X and y.
    - Label domain matches the partition's expected domain.
    """

    def __init__(self, spec: PartitionSpec, arrays_dir: str | None = None):
        self.spec = spec
        self.arrays_dir = arrays_dir

        if not os.path.isfile(spec.x_path):
            raise FileNotFoundError(f"Feature array not found: {spec.x_path}")
        if not os.path.isfile(spec.y_path):
            raise FileNotFoundError(f"Label array not found: {spec.y_path}")

        # mmap_mode='r' avoids loading the whole array into RAM.
        self.X = np.load(spec.x_path, mmap_mode="r")
        self.y = np.load(spec.y_path, mmap_mode="r")

        self._validate()

    def _row_count_expected(self) -> bool:
        """Row-count enforcement is relaxed for synthetic/test arrays."""
        return bool(self.spec.strict_row_count)

    def _validate(self) -> None:
        X = self.X
        y = self.y

        # --- Shape / dtype -------------------------------------------------
        if X.ndim != 2 or X.shape[1] != INPUT_DIM:
            raise ValueError(
                f"[{self.spec.name}] X must have shape (n, {INPUT_DIM}), "
                f"got {tuple(X.shape)} (features must be {INPUT_DIM}: "
                f"tcp.len, http.content_length, mqtt.hdrflags)"
            )
        if X.dtype != np.dtype(ARRAY_X_DTYPE):
            raise ValueError(
                f"[{self.spec.name}] X dtype must be {ARRAY_X_DTYPE}, "
                f"got {X.dtype}"
            )
        if y.ndim != 1:
            raise ValueError(
                f"[{self.spec.name}] y must be 1-D (n,), got shape {tuple(y.shape)}"
            )
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"[{self.spec.name}] X rows ({X.shape[0]}) != y length ({y.shape[0]})"
            )
        if self._row_count_expected() and X.shape[0] != self.spec.expected_rows:
            raise ValueError(
                f"[{self.spec.name}] expected {self.spec.expected_rows} rows "
                f"(Task 6E Phase 2), got {X.shape[0]}"
            )
        if y.dtype != np.dtype(ARRAY_Y_DTYPE):
            raise ValueError(
                f"[{self.spec.name}] y dtype must be {ARRAY_Y_DTYPE}, got {y.dtype}"
            )

        # --- Finiteness ----------------------------------------------------
        if not np.isfinite(X).all():
            raise ValueError(f"[{self.spec.name}] X contains non-finite values")
        if not np.isfinite(y).all():
            raise ValueError(f"[{self.spec.name}] y contains non-finite values")

        # --- Label domain --------------------------------------------------
        y_min = int(y.min().item())
        y_max = int(y.max().item())
        if y_min < self.spec.label_min or y_max > self.spec.label_max:
            raise ValueError(
                f"[{self.spec.name}] labels must be in "
                f"[{self.spec.label_min}, {self.spec.label_max}], got "
                f"min={y_min}, max={y_max}"
            )

        # Training partitions must not contain the unknown index or -1.
        if not self.spec.allow_unknown:
            for bad in EXCLUDED_CLASS_INDICES:
                if bad in (y_min, y_max) or np.any(y == bad):
                    raise ValueError(
                        f"[{self.spec.name}] excluded label {bad} found; "
                        f"active training/validation arrays must not contain it"
                    )
            if UNKNOWN_CLASS_INDEX in (y_min, y_max) or np.any(y == UNKNOWN_CLASS_INDEX):
                raise ValueError(
                    f"[{self.spec.name}] unknown label {UNKNOWN_CLASS_INDEX} found; "
                    f"supervised arrays must contain only known labels 0..11"
                )

        # Training loader must reject labels outside 0..11 explicitly.
        # check_label_domain requires a torch.Tensor; materialize a writable
        # copy of y for the check (the memmap itself stays untouched).
        if self.spec.name == "known_train":
            check_label_domain(
                torch.as_tensor(np.array(y, dtype=ARRAY_Y_DTYPE)),
                context=f"[{self.spec.name}] training label domain",
            )

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        # .copy() -> writable contiguous row so torch.as_tensor shares memory safely
        # without the non-writable-NumPy-array warning.
        x = torch.as_tensor(np.array(self.X[idx], dtype=np.float32), dtype=torch.float32)
        y = torch.as_tensor(int(self.y[idx]), dtype=torch.long)
        return x, y

    def get_input_dim(self) -> int:
        return INPUT_DIM

    def get_label_domain(self) -> tuple[int, int]:
        return self.spec.label_min, self.spec.label_max

    def n_samples(self) -> int:
        return int(self.X.shape[0])


def known_train_dataset(arrays_dir: str = TASK6D2_PROCESSED_DIR) -> DnnEdgeIIoTDataset:
    """Known-training dataset (labels 0..11). Supervised training only."""
    return DnnEdgeIIoTDataset(build_partition_spec(arrays_dir, "known_train"))


def known_val_dataset(arrays_dir: str = TASK6D2_PROCESSED_DIR) -> DnnEdgeIIoTDataset:
    """Known-validation dataset (labels 0..11). Supervised validation only."""
    return DnnEdgeIIoTDataset(build_partition_spec(arrays_dir, "known_val"))


def unknown_val_dataset(arrays_dir: str = TASK6D2_PROCESSED_DIR) -> DnnEdgeIIoTDataset:
    """
    Unknown-validation dataset (label 12 only).

    SEPARATE interface: this dataset must never be passed to training, prototype
    initialization, or any supervised loss. It is for open-set sanity reporting
    only after training.
    """
    return DnnEdgeIIoTDataset(build_partition_spec(arrays_dir, "unknown_val"))


def known_train_loader(
    arrays_dir: str = TASK6D2_PROCESSED_DIR,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """DataLoader for known_train (supervised training)."""
    ds = known_train_dataset(arrays_dir)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=False,
    )


def known_val_loader(
    arrays_dir: str = TASK6D2_PROCESSED_DIR,
    batch_size: int = 256,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """DataLoader for known_val (supervised validation / model selection)."""
    ds = known_val_dataset(arrays_dir)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=False,
    )


def unknown_val_loader(
    arrays_dir: str = TASK6D2_PROCESSED_DIR,
    batch_size: int = 256,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    DataLoader for unknown_val (open-set sanity reporting only).

    Never pass this to training, prototype initialization, or supervised loss.
    """
    ds = unknown_val_dataset(arrays_dir)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=False,
    )


def assert_no_test_loader(loader_name: str = "<caller>") -> None:
    """
    Assertion helper: confirms no test DataLoader is being constructed by Task 6F.
    Call sites that must never touch test data invoke this as a guard.
    """
    raise RuntimeError(
        f"{loader_name}: Task 6F does not construct a test DataLoader. "
        f"Test arrays must not be loaded or opened by any Task 6F execution path."
    )


__all__ = [
    "PartitionSpec",
    "DnnEdgeIIoTDataset",
    "known_train_dataset",
    "known_val_dataset",
    "unknown_val_dataset",
    "known_train_loader",
    "known_val_loader",
    "unknown_val_loader",
    "build_partition_spec",
    "ACTIVE_PARTITIONS",
    "EXPECTED_ROWS",
    "assert_no_test_loader",
]
