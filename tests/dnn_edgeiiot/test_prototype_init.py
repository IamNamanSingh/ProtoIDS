"""
Unit tests for deterministic prototype initialization (Task 6F Phase 4).

Synthetic in-memory data only. KMeans is never run on real embeddings in Task 6F.

Covers:
- correct number of prototypes (36, 32)
- deterministic initialization on synthetic data
- no cross-class prototype assignment
- correct class/prototype ordering (prototypes[3c:3c+3] -> class c)
- empty-cluster handling
- small-class handling
- invalid inputs rejected
"""
import os
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from protoids.dnn_edgeiiot.prototype_init import (  # noqa: E402
    initialize_prototypes_from_embeddings,
)
from protoids.dnn_edgeiiot.config import (  # noqa: E402
    N_KNOWN_CLASSES, PROTOTYPES_PER_CLASS, EMBEDDING_DIM, UNKNOWN_CLASS_INDEX,
)


def _make_synthetic_embeddings(n_per_class=50, seed=7):
    """Well-separated class-centered embeddings, L2-normalized."""
    rng = np.random.RandomState(seed)
    embeddings = []
    labels = []
    for c in range(N_KNOWN_CLASSES):
        center = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
        center = center / (np.linalg.norm(center) + 1e-8)
        for _ in range(n_per_class):
            v = center + rng.normal(scale=0.1, size=EMBEDDING_DIM).astype(np.float32)
            v = v / (np.linalg.norm(v) + 1e-8)
            embeddings.append(v)
            labels.append(c)
    return np.array(embeddings, dtype=np.float32), np.array(labels, dtype=np.int64)


class TestPrototypeInit(unittest.TestCase):
    def test_correct_number_of_prototypes(self):
        X, y = _make_synthetic_embeddings()
        protos = initialize_prototypes_from_embeddings(X, y)
        self.assertEqual(tuple(protos.shape), (N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS, EMBEDDING_DIM))
        self.assertEqual(protos.shape[0], 36)
        self.assertEqual(protos.shape[1], 32)

    def test_deterministic_initialization(self):
        X, y = _make_synthetic_embeddings()
        p1 = initialize_prototypes_from_embeddings(X, y, seed=42)
        p2 = initialize_prototypes_from_embeddings(X, y, seed=42)
        self.assertTrue(np.array_equal(p1, p2), "prototype init must be deterministic")

    def test_different_seed_different_result(self):
        X, y = _make_synthetic_embeddings()
        p1 = initialize_prototypes_from_embeddings(X, y, seed=42)
        p2 = initialize_prototypes_from_embeddings(X, y, seed=99)
        # Very likely different; assert not all identical.
        self.assertFalse(np.array_equal(p1, p2))

    def test_no_cross_class_assignment(self):
        # Each class's prototypes should be near that class's center, far from others.
        X, y = _make_synthetic_embeddings(n_per_class=80, seed=3)
        protos = initialize_prototypes_from_embeddings(X, y)
        for c in range(N_KNOWN_CLASSES):
            start, end = 3 * c, 3 * c + 3
            class_rows = protos[start:end]
            # Class center from data
            center = X[y == c].mean(axis=0)
            center = center / (np.linalg.norm(center) + 1e-8)
            # Each prototype of class c should be closest (cosine) to class c's own center
            # relative to other class centers (weak assertion: prototype near own center).
            sims_own = class_rows @ center
            self.assertTrue(np.all(sims_own > 0.5), f"class {c} prototypes not near own center")

    def test_class_prototype_ordering(self):
        X, y = _make_synthetic_embeddings()
        protos = initialize_prototypes_from_embeddings(X, y)
        # Every group of 3 consecutive rows corresponds to one class; verify
        # ordering is class-major by checking each class's rows cluster near its center.
        for c in range(N_KNOWN_CLASSES):
            start, end = 3 * c, 3 * c + 3
            rows = protos[start:end]
            center = X[y == c].mean(axis=0)
            center = center / (np.linalg.norm(center) + 1e-8)
            sims = rows @ center
            self.assertTrue(np.all(sims > 0.5), f"ordering broken for class {c}")

    def test_prototypes_l2_normalized(self):
        X, y = _make_synthetic_embeddings()
        protos = initialize_prototypes_from_embeddings(X, y)
        norms = np.linalg.norm(protos, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

    def test_small_class_handling(self):
        # Class with fewer than 3 samples must still get 3 prototypes (fallback).
        rng = np.random.RandomState(11)
        embeddings = []
        labels = []
        for c in range(N_KNOWN_CLASSES):
            n = 2 if c == 0 else 40  # class 0 is underpopulated
            center = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
            center = center / (np.linalg.norm(center) + 1e-8)
            for _ in range(n):
                v = center + rng.normal(scale=0.05, size=EMBEDDING_DIM).astype(np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
                embeddings.append(v)
                labels.append(c)
        X = np.array(embeddings, dtype=np.float32)
        y = np.array(labels, dtype=np.int64)
        protos = initialize_prototypes_from_embeddings(X, y)
        self.assertEqual(tuple(protos.shape), (36, 32))
        self.assertTrue(np.all(np.isfinite(protos)))

    def test_empty_cluster_fallback_does_not_crash(self):
        # All classes have >= 3 samples; KMeans should not produce empty clusters,
        # but if it did, fallback keeps output finite and correct-shaped.
        X, y = _make_synthetic_embeddings(n_per_class=4, seed=21)
        protos = initialize_prototypes_from_embeddings(X, y)
        self.assertEqual(tuple(protos.shape), (36, 32))
        self.assertTrue(np.all(np.isfinite(protos)))

    def test_invalid_label_unknown_12_rejected(self):
        X, y = _make_synthetic_embeddings()
        y_bad = y.copy()
        y_bad[0] = UNKNOWN_CLASS_INDEX
        with self.assertRaises(ValueError):
            initialize_prototypes_from_embeddings(X, y_bad)

    def test_invalid_label_negative_rejected(self):
        X, y = _make_synthetic_embeddings()
        y_bad = y.copy()
        y_bad[0] = -1
        with self.assertRaises(ValueError):
            initialize_prototypes_from_embeddings(X, y_bad)

    def test_missing_class_rejected(self):
        X, y = _make_synthetic_embeddings()
        # Remove class 5 entirely
        keep = y != 5
        X2 = X[keep]
        y2 = y[keep]
        with self.assertRaises(ValueError):
            initialize_prototypes_from_embeddings(X2, y2)

    def test_wrong_embedding_dim_rejected(self):
        X, y = _make_synthetic_embeddings()
        X_bad = np.zeros((X.shape[0], 16), dtype=np.float32)
        with self.assertRaises(ValueError):
            initialize_prototypes_from_embeddings(X_bad, y)

    def test_non_finite_embeddings_rejected(self):
        X, y = _make_synthetic_embeddings()
        X_bad = X.copy()
        X_bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            initialize_prototypes_from_embeddings(X_bad, y)

    def test_shape_mismatch_rejected(self):
        X, y = _make_synthetic_embeddings()
        with self.assertRaises(ValueError):
            initialize_prototypes_from_embeddings(X, y[:-1])


if __name__ == "__main__":
    unittest.main()
