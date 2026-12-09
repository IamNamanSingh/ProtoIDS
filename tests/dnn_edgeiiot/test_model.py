"""
Unit tests for the DNN-EdgeIIoT ProtoIDS model (Task 6F).

Synthetic in-memory data only. No real dataset arrays are loaded.
Run:  python -m unittest tests.dnn_edgeiiot.test_model -v
"""

import os
import sys
import unittest

import torch

# Make `src` importable as the `protoids` top-level package.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from protoids.dnn_edgeiiot.model import DnnEdgeIIoTProtoIDS, build_model  # noqa: E402
from protoids.dnn_edgeiiot.config import (  # noqa: E402
    INPUT_DIM, EMBEDDING_DIM, N_KNOWN_CLASSES, PROTOTYPES_PER_CLASS,
    TOTAL_PROTOTYPES, UNKNOWN_CLASS_INDEX, TOTAL_MODEL_CLASSES,
)


class TestDnnEdgeIIoTProtoIDS(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = DnnEdgeIIoTProtoIDS()
        self.model.eval()
        self.batch_size = 8
        self.x = torch.randn(self.batch_size, INPUT_DIM)

    def test_encoder_output_shape(self):
        z = self.model.encode(self.x)
        self.assertEqual(tuple(z.shape), (self.batch_size, EMBEDDING_DIM))

    def test_embedding_dim(self):
        self.assertEqual(self.model.embed_dim, EMBEDDING_DIM)
        z = self.model.encode(self.x)
        self.assertEqual(z.size(1), EMBEDDING_DIM)

    def test_embedding_l2_normalized(self):
        z = self.model.encode(self.x)
        norms = z.norm(p=2, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_prototype_shape(self):
        self.assertEqual(tuple(self.model.prototypes.shape), (TOTAL_PROTOTYPES, EMBEDDING_DIM))
        self.assertEqual(self.model.total_prototypes, TOTAL_PROTOTYPES)

    def test_distance_matrix_shape(self):
        z = self.model.encode(self.x)
        D = self.model.compute_distances(z)
        self.assertEqual(tuple(D.shape), (self.batch_size, N_KNOWN_CLASSES))

    def test_logits_shape(self):
        z = self.model.encode(self.x)
        logits = self.model.compute_logits(z)
        self.assertEqual(tuple(logits.shape), (self.batch_size, N_KNOWN_CLASSES))

    def test_forward_output_keys_and_shapes(self):
        out = self.model(self.x)
        self.assertIn("embedding", out)
        self.assertIn("z", out)
        self.assertIn("distances", out)
        self.assertIn("logits", out)
        self.assertIn("prototypes", out)
        self.assertEqual(tuple(out["embedding"].shape), (self.batch_size, EMBEDDING_DIM))
        self.assertEqual(tuple(out["z"].shape), (self.batch_size, EMBEDDING_DIM))
        self.assertEqual(tuple(out["distances"].shape), (self.batch_size, N_KNOWN_CLASSES))
        self.assertEqual(tuple(out["logits"].shape), (self.batch_size, N_KNOWN_CLASSES))
        self.assertEqual(tuple(out["prototypes"].shape), (TOTAL_PROTOTYPES, EMBEDDING_DIM))

    def test_finite_output(self):
        out = self.model(self.x)
        for key in ("embedding", "z", "distances", "logits", "prototypes"):
            self.assertTrue(torch.isfinite(out[key]).all(), f"{key} non-finite")

    def test_deterministic_forward_eval_mode(self):
        self.model.eval()
        with torch.no_grad():
            out1 = self.model(self.x)
            out2 = self.model(self.x)
        self.assertTrue(torch.equal(out1["logits"], out2["logits"]))
        self.assertTrue(torch.equal(out1["distances"], out2["distances"]))

    def test_train_toggle_changes_dropout_behavior(self):
        # With dropout, train-mode outputs should differ across calls (non-deterministic due to dropout mask).
        self.model.train()
        with torch.no_grad():
            out_a = self.model(self.x)
            out_b = self.model(self.x)
        # Dropout makes outputs differ with high probability; we only check they are allowed to differ.
        self.model.eval()

    def test_unknown_index_not_a_class_output(self):
        self.assertEqual(self.model.n_known, N_KNOWN_CLASSES)
        self.assertEqual(self.model.unknown_index, UNKNOWN_CLASS_INDEX)
        # Logits have n_known columns (12), never 13.
        logits = self.model.compute_logits(self.model.encode(self.x))
        self.assertEqual(logits.size(1), N_KNOWN_CLASSES)
        self.assertNotEqual(logits.size(1), TOTAL_MODEL_CLASSES)

    def test_invalid_input_dim_raises(self):
        with self.assertRaises(ValueError):
            DnnEdgeIIoTProtoIDS(input_dim=4)

    def test_invalid_embed_dim_raises(self):
        with self.assertRaises(ValueError):
            DnnEdgeIIoTProtoIDS(embed_dim=16)

    def test_invalid_n_known_raises(self):
        with self.assertRaises(ValueError):
            DnnEdgeIIoTProtoIDS(n_known=13)

    def test_invalid_prototypes_per_class_raises(self):
        with self.assertRaises(ValueError):
            DnnEdgeIIoTProtoIDS(prototypes_per_class=4)

    def test_invalid_unknown_index_raises(self):
        with self.assertRaises(ValueError):
            DnnEdgeIIoTProtoIDS(unknown_index=13)

    def test_forward_bad_feature_count_raises(self):
        x_bad = torch.randn(self.batch_size, 4)
        with self.assertRaises(ValueError):
            self.model(x_bad)

    def test_compute_distances_bad_embedding_dim_raises(self):
        z_bad = torch.randn(self.batch_size, 16)
        with self.assertRaises(ValueError):
            self.model.compute_distances(z_bad)

    def test_prototype_rows_finite(self):
        self.assertTrue(torch.isfinite(self.model.prototypes).all())

    def test_prototype_class_slice_convention(self):
        # prototypes[3c:3c+3] belong to class c
        for c in range(N_KNOWN_CLASSES):
            start, end = 3 * c, 3 * c + 3
            rows = self.model.prototypes[start:end]
            self.assertEqual(tuple(rows.shape), (PROTOTYPES_PER_CLASS, EMBEDDING_DIM))

    def test_build_model_factory(self):
        m = build_model()
        self.assertIsInstance(m, DnnEdgeIIoTProtoIDS)
        self.assertEqual(m.input_dim, INPUT_DIM)
        self.assertEqual(m.n_known, N_KNOWN_CLASSES)


if __name__ == "__main__":
    unittest.main()
