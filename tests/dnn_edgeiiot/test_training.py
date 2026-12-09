"""
Unit tests for the DNN-EdgeIIoT training pipeline interface (Task 6F Phase 6).

Synthetic in-memory data only. The training loop is defined but never executed
on real data in Task 6F.

Covers:
- one synthetic training batch (train_epoch)
- one synthetic validation batch (validate_known)
- optimizer step works
- scheduler step works
- deterministic seeding
"""
import os
import sys
import unittest

import torch
from torch.utils.data import TensorDataset, DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from protoids.dnn_edgeiiot.model import DnnEdgeIIoTProtoIDS  # noqa: E402
from protoids.dnn_edgeiiot.train import set_seed, train_epoch, validate_known  # noqa: E402
from protoids.dnn_edgeiiot.config import EMBEDDING_DIM, N_KNOWN_CLASSES  # noqa: E402


def _synthetic_loader(n_samples=16, seed=0):
    torch.manual_seed(seed)
    X = torch.randn(n_samples, 3)
    y = torch.tensor([i % N_KNOWN_CLASSES for i in range(n_samples)], dtype=torch.long)
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=8, shuffle=False)


class TestTrainingPipeline(unittest.TestCase):
    def test_one_synthetic_training_batch(self):
        model = DnnEdgeIIoTProtoIDS()
        model.train()
        loader = _synthetic_loader(n_samples=16, seed=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        device = torch.device("cpu")

        metrics = train_epoch(model, loader, optimizer, device)
        self.assertIn("train_loss", metrics)
        self.assertIn("train_class_loss", metrics)
        self.assertIn("train_compact_loss", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["train_loss"])))

    def test_one_synthetic_validation_batch(self):
        model = DnnEdgeIIoTProtoIDS()
        model.eval()
        loader = _synthetic_loader(n_samples=16, seed=1)
        device = torch.device("cpu")

        metrics = validate_known(model, loader, device)
        self.assertIn("val_loss", metrics)
        self.assertIn("val_known_accuracy", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["val_loss"])))
        self.assertGreaterEqual(metrics["val_known_accuracy"], 0.0)
        self.assertLessEqual(metrics["val_known_accuracy"], 1.0)

    def test_optimizer_step_works(self):
        model = DnnEdgeIIoTProtoIDS()
        model.train()
        loader = _synthetic_loader(n_samples=8, seed=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        device = torch.device("cpu")
        params_before = [p.clone().detach() for p in model.parameters()]

        train_epoch(model, loader, optimizer, device)
        optimizer.step()

        changed = any(
            not torch.equal(before, p.detach())
            for before, p in zip(params_before, model.parameters())
        )
        self.assertTrue(changed, "optimizer step should change parameters")

    def test_scheduler_step_works(self):
        model = DnnEdgeIIoTProtoIDS()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )
        lr_before = float(optimizer.param_groups[0]["lr"])
        scheduler.step(0.5)
        # Step should not raise; lr tracked.
        self.assertIsInstance(float(optimizer.param_groups[0]["lr"]), float)

    def test_set_seed_determinism(self):
        set_seed(42)
        a = torch.randn(4)
        set_seed(42)
        b = torch.randn(4)
        self.assertTrue(torch.equal(a, b))

    def test_check_label_domain_rejects_unknown_in_training(self):
        from protoids.dnn_edgeiiot.loss import check_label_domain
        with self.assertRaises(ValueError):
            check_label_domain(
                torch.tensor([0, 1, 2, 12], dtype=torch.long), context="training"
            )


if __name__ == "__main__":
    unittest.main()
