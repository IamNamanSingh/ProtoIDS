"""
Unit tests for the DNN-EdgeIIoT data-loading interfaces (Task 6F Phase 5).

Synthetic .npy arrays in a temp directory. No real Task 6D.2 arrays are opened
for training/inference, and test arrays are never loaded.

Covers:
- correct feature dimension (3)
- correct dtypes (float32 X, int64 y)
- correct label ranges
- unknown labels rejected by the training loader
- unknown validation kept separate (separate interface)
- test partitions cannot be loaded (no test loader)
- no globbing / implicit loading
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from protoids.dnn_edgeiiot.dataset import (  # noqa: E402
    DnnEdgeIIoTDataset,
    PartitionSpec,
    build_partition_spec,
    known_train_dataset,
    known_val_dataset,
    unknown_val_dataset,
    known_train_loader,
    known_val_loader,
    unknown_val_loader,
    ACTIVE_PARTITIONS,
    assert_no_test_loader,
)
from protoids.dnn_edgeiiot.config import (  # noqa: E402
    INPUT_DIM, N_KNOWN_CLASSES, UNKNOWN_CLASS_INDEX,
)


def _write_pair(d, partition, n_rows, x_dtype="float32", y_dtype="int64", x_value=0.5, y_value=0):
    x = np.full((n_rows, INPUT_DIM), x_value, dtype=x_dtype)
    y = np.full((n_rows,), y_value, dtype=y_dtype)
    xp = os.path.join(d, f"X_{partition}.npy")
    yp = os.path.join(d, f"y_{partition}.npy")
    np.save(xp, x)
    np.save(yp, y)
    return xp, yp


class TestDnnEdgeIIoTDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dnn_edgeiiot_test_")
        # known_train: 10 rows, labels 0..11
        _write_pair(self.tmp, "known_train", 10, y_value=3)
        # known_val: 5 rows
        _write_pair(self.tmp, "known_val", 5, y_value=7)
        # unknown_val: 3 rows, label 12
        _write_pair(self.tmp, "unknown_val", 3, y_value=UNKNOWN_CLASS_INDEX)

    def test_correct_feature_dimension(self):
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        self.assertEqual(ds.get_input_dim(), INPUT_DIM)
        self.assertEqual(ds.X.shape[1], INPUT_DIM)

    def test_correct_dtypes(self):
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        self.assertEqual(ds.X.dtype, np.dtype("float32"))
        self.assertEqual(ds.y.dtype, np.dtype("int64"))

    def test_row_order_preserved(self):
        x_val = np.arange(30, dtype=np.float32).reshape(10, 3)
        y_val = np.arange(10, dtype=np.int64)
        np.save(os.path.join(self.tmp, "X_known_train.npy"), x_val)
        np.save(os.path.join(self.tmp, "y_known_train.npy"), y_val)
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        self.assertTrue(np.array_equal(ds.X[:], x_val))
        self.assertTrue(np.array_equal(ds.y[:], y_val))

    def test_label_range_known_train(self):
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        lo, hi = ds.get_label_domain()
        self.assertEqual(lo, 0)
        self.assertEqual(hi, N_KNOWN_CLASSES - 1)

    def test_training_loader_rejects_unknown_label(self):
        # unknown label 12 in a "known_train"-named array must be rejected.
        _write_pair(self.tmp, "known_train", 4, y_value=UNKNOWN_CLASS_INDEX)
        with self.assertRaises(ValueError):
            DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))

    def test_training_loader_rejects_negative_label(self):
        _write_pair(self.tmp, "known_train", 4, y_value=-1)
        with self.assertRaises(ValueError):
            DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))

    def test_unknown_validation_kept_separate(self):
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "unknown_val", strict_row_count=False))
        self.assertEqual(int(ds.y.min().item()), UNKNOWN_CLASS_INDEX)
        self.assertEqual(int(ds.y.max().item()), UNKNOWN_CLASS_INDEX)
        self.assertTrue(ds.spec.allow_unknown)

    def test_unknown_val_not_passed_to_training_by_interface(self):
        # The known-train loader domain-check excludes unknown; unknown_val uses
        # a distinct constructor path. There is no shared loader that blends them.
        train_ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        unk_ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "unknown_val", strict_row_count=False))
        self.assertNotEqual(train_ds.spec.name, unk_ds.spec.name)
        self.assertFalse(train_ds.spec.allow_unknown)
        self.assertTrue(unk_ds.spec.allow_unknown)

    def test_missing_file_raises(self):
        os.remove(os.path.join(self.tmp, "X_known_train.npy"))
        with self.assertRaises(FileNotFoundError):
            DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))

    def test_wrong_feature_dim_rejected(self):
        np.save(os.path.join(self.tmp, "X_known_train.npy"), np.zeros((5, 4), dtype=np.float32))
        np.save(os.path.join(self.tmp, "y_known_train.npy"), np.zeros((5,), dtype=np.int64))
        with self.assertRaises(ValueError):
            DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))

    def test_row_count_mismatch_rejected(self):
        np.save(os.path.join(self.tmp, "X_known_train.npy"), np.zeros((5, 3), dtype=np.float32))
        np.save(os.path.join(self.tmp, "y_known_train.npy"), np.zeros((9,), dtype=np.int64))
        with self.assertRaises(ValueError):
            DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))

    def test_non_finite_rejected(self):
        x = np.zeros((5, 3), dtype=np.float32)
        x[0, 0] = np.nan
        np.save(os.path.join(self.tmp, "X_known_train.npy"), x)
        np.save(os.path.join(self.tmp, "y_known_train.npy"), np.zeros((5,), dtype=np.int64))
        with self.assertRaises(ValueError):
            DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))

    def test_active_partitions_excludes_test(self):
        self.assertIn("known_train", ACTIVE_PARTITIONS)
        self.assertIn("known_val", ACTIVE_PARTITIONS)
        self.assertIn("unknown_val", ACTIVE_PARTITIONS)
        self.assertNotIn("known_test", ACTIVE_PARTITIONS)
        self.assertNotIn("unknown_test", ACTIVE_PARTITIONS)

    def test_test_partition_cannot_be_loaded(self):
        with self.assertRaises(ValueError):
            build_partition_spec(self.tmp, "known_test")
        with self.assertRaises(ValueError):
            build_partition_spec(self.tmp, "unknown_test")

    def test_no_test_loader_function(self):
        import protoids.dnn_edgeiiot.dataset as dsmod
        self.assertFalse(hasattr(dsmod, "known_test_loader"))
        self.assertFalse(hasattr(dsmod, "unknown_test_loader"))
        self.assertFalse(hasattr(dsmod, "test_loader"))

    def test_assert_no_test_loader_raises(self):
        with self.assertRaises(RuntimeError):
            assert_no_test_loader("some_caller")

    def test_dataset_len_and_getitem(self):
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        self.assertEqual(len(ds), 10)
        x, y = ds[0]
        self.assertEqual(tuple(x.shape), (INPUT_DIM,))
        self.assertEqual(x.dtype, torch.float32)
        self.assertIsInstance(y.item(), int)

    def test_mmap_avoids_full_ram_copy(self):
        # Construction should not raise; mmap_mode='r' is used internally.
        ds = DnnEdgeIIoTDataset(build_partition_spec(self.tmp, "known_train", strict_row_count=False))
        self.assertIsNotNone(ds.X)
        self.assertIsInstance(ds.X, np.memmap)


if __name__ == "__main__":
    unittest.main()
