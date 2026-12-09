"""
Unit tests for the DNN-EdgeIIoT ProtoIDS training objective (Task 6F Phase 3).

Synthetic in-memory data only. Covers the audit requirements:
- known labels accepted
- unknown index 12 rejected
- negative labels rejected
- labels >= 13 rejected
- non-finite loss rejected
- gradient flow to model parameters
- gradient flow to prototypes
"""
import os
import sys
import unittest

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from protoids.dnn_edgeiiot.model import DnnEdgeIIoTProtoIDS  # noqa: E402
from protoids.dnn_edgeiiot.loss import (  # noqa: E402
    classification_loss,
    compactness_loss,
    total_loss,
    check_label_domain,
    COMPACTNESS_COEFF,
    LOGIT_SCALE,
)
from protoids.dnn_edgeiiot.config import N_KNOWN_CLASSES, UNKNOWN_CLASS_INDEX  # noqa: E402


class TestProtoIDSLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = DnnEdgeIIoTProtoIDS()
        self.model.eval()
        self.batch_size = 6
        self.x = torch.randn(self.batch_size, 3, requires_grad=False)
        self.z = self.model.encode(self.x)
        self.logits = self.model.compute_logits(self.z)
        self.y = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)

    def test_known_labels_accepted(self):
        loss = classification_loss(self.model, self.logits, self.y)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.item()), 0.0)

    def test_compactness_known_labels_accepted(self):
        loss = compactness_loss(self.model, self.z, self.y)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.item()), 0.0)

    def test_total_loss_structure(self):
        comps = total_loss(self.model, self.logits, self.z, self.y)
        self.assertIn("class_loss", comps)
        self.assertIn("compact_loss", comps)
        self.assertIn("loss", comps)
        self.assertTrue(torch.isfinite(comps["loss"]))
        expected = comps["class_loss"] + COMPACTNESS_COEFF * comps["compact_loss"]
        self.assertTrue(torch.allclose(comps["loss"], expected))

    def test_unknown_index_12_rejected(self):
        y_bad = torch.tensor([0, 1, 2, 3, 4, UNKNOWN_CLASS_INDEX], dtype=torch.long)
        with self.assertRaises(ValueError):
            classification_loss(self.model, self.logits, y_bad)
        with self.assertRaises(ValueError):
            compactness_loss(self.model, self.z, y_bad)
        with self.assertRaises(ValueError):
            total_loss(self.model, self.logits, self.z, y_bad)

    def test_negative_labels_rejected(self):
        y_bad = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.long)
        with self.assertRaises(ValueError):
            classification_loss(self.model, self.logits, y_bad)
        with self.assertRaises(ValueError):
            compactness_loss(self.model, self.z, y_bad)

    def test_labels_ge_13_rejected(self):
        y_bad = torch.tensor([0, 1, 2, 3, 4, 13], dtype=torch.long)
        with self.assertRaises(ValueError):
            classification_loss(self.model, self.logits, y_bad)
        with self.assertRaises(ValueError):
            compactness_loss(self.model, self.z, y_bad)

    def test_label_domain_check_standalone(self):
        check_label_domain(torch.tensor([0, 11], dtype=torch.long), context="ok")
        with self.assertRaises(ValueError):
            check_label_domain(torch.tensor([12], dtype=torch.long), context="unknown")
        with self.assertRaises(ValueError):
            check_label_domain(torch.tensor([-5], dtype=torch.long), context="negative")
        with self.assertRaises(ValueError):
            check_label_domain(torch.tensor([100], dtype=torch.long), context="ge13")

    def test_non_finite_loss_rejected(self):
        # Force logits to non-finite by injecting NaN into a copy of the model's
        # forward output path is not supported directly; instead verify total_loss
        # rejects non-finite by monkeypatching is finite. Simpler: check that
        # _require_finite logic is present by testing a directly-built NaN case.
        # We construct logits with NaN and confirm total_loss raises.
        bad_logits = torch.full_like(self.logits, float("nan"))
        with self.assertRaises(ValueError):
            total_loss(self.model, bad_logits, self.z, self.y)

    def test_gradient_flow_to_model_parameters(self):
        model = DnnEdgeIIoTProtoIDS()
        model.train()
        x = torch.randn(4, 3)
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out = model(x)
        comps = total_loss(model, out["logits"], out["z"], y)
        comps["loss"].backward()

        param_grads = 0
        proto_grad = None
        for name, p in model.named_parameters():
            if p.grad is not None:
                param_grads += 1
                if name == "prototypes":
                    proto_grad = p.grad
        # At least some encoder params receive gradients.
        self.assertGreater(param_grads, 0)
        # Prototypes receive gradients through compactness + classification.
        self.assertIsNotNone(proto_grad)
        self.assertTrue(torch.isfinite(proto_grad).all())

    def test_gradient_flow_to_prototypes_explicit(self):
        model = DnnEdgeIIoTProtoIDS()
        model.train()
        x = torch.randn(4, 3)
        y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        out = model(x)
        comps = total_loss(model, out["logits"], out["z"], y)
        comps["loss"].backward()
        self.assertIsNotNone(model.prototypes.grad)
        grad_norm = model.prototypes.grad.norm().item()
        self.assertGreater(grad_norm, 0.0, "prototype gradient should be non-zero")
        self.assertTrue(torch.isfinite(model.prototypes.grad).all())

    def test_gradients_zeroed_between_steps(self):
        model = DnnEdgeIIoTProtoIDS()
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        x = torch.randn(4, 3)
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out = model(x)
        comps = total_loss(model, out["logits"], out["z"], y)
        comps["loss"].backward()
        g_before = model.prototypes.grad.clone()
        optimizer.step()
        optimizer.zero_grad()
        self.assertIsNone(model.prototypes.grad)


if __name__ == "__main__":
    unittest.main()
