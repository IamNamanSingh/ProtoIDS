"""
Unit tests for checkpoint save/load and compatibility (Task 6F Phase 7).

Temporary synthetic checkpoints only. No real training checkpoint is created.
Covers:
- save/load round trip
- resume restores state (model, optimizer, scheduler, RNG, epoch, best_val_loss)
- incompatible checkpoint rejected (wrong dims, class count, feature order, missing keys)
- never silently reshapes or partially loads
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

from protoids.dnn_edgeiiot.model import DnnEdgeIIoTProtoIDS  # noqa: E402
from protoids.dnn_edgeiiot.checkpoint import (  # noqa: E402
    build_default_config,
    save_checkpoint,
    load_checkpoint,
    validate_checkpoint,
    CheckpointCompatibilityError,
    best_checkpoint_path,
)
from protoids.dnn_edgeiiot.config import EMBEDDING_DIM, N_KNOWN_CLASSES  # noqa: E402


def _make_training_objects():
    model = DnnEdgeIIoTProtoIDS()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    return model, optimizer, scheduler


class TestCheckpoint(unittest.TestCase):
    def test_save_load_round_trip(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_test_")
        path = os.path.join(tmp, "test.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()
        history = {"train_loss": [0.5], "val_loss": [0.4]}

        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=7,
            best_val_loss=0.38,
            config=config,
            training_history=history,
        )
        self.assertTrue(os.path.isfile(path))

        loaded = load_checkpoint(path, require_restore=False)
        self.assertEqual(loaded["start_epoch"], 8)
        self.assertAlmostEqual(loaded["best_val_loss"], 0.38)
        self.assertIsInstance(loaded["config"].input_dim, int)
        self.assertEqual(loaded["config"].input_dim, 3)

    def test_round_trip_restores_model_state(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_rt_")
        path = os.path.join(tmp, "rt.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        save_checkpoint(
            path, model=model, optimizer=optimizer, scheduler=scheduler,
            epoch=3, best_val_loss=0.25, config=config, training_history={},
        )

        model2 = DnnEdgeIIoTProtoIDS()
        loaded = load_checkpoint(
            path, model=model2, optimizer=optimizer, scheduler=scheduler,
            device="cpu", require_restore=True,
        )
        self.assertEqual(loaded["start_epoch"], 4)
        # Prototypes must match exactly after restore.
        self.assertTrue(torch.equal(model.prototypes, model2.prototypes))

    def test_resume_restores_rng_state(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_rng_")
        path = os.path.join(tmp, "rng.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        # Advance RNG before saving so we can detect restore.
        torch.randn(5)
        np.random.rand(5)

        save_checkpoint(
            path, model=model, optimizer=optimizer, scheduler=scheduler,
            epoch=1, best_val_loss=0.1, config=config, training_history={},
        )

        # Perturb global RNG, then load checkpoint should restore saved state.
        torch.manual_seed(123)
        _ = torch.randn(5)

        load_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler,
                        device="cpu", require_restore=True)

        # After restore, torch RNG should equal the state at save time.
        # Drawing, then restoring the same saved state, then drawing again
        # must yield identical draws.
        a = torch.randn(4)
        load_checkpoint(path, require_restore=True)  # restore RNG again
        b = torch.randn(4)
        self.assertTrue(torch.equal(a, b))

    def test_incompatible_wrong_input_dim_rejected(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_bad_")
        path = os.path.join(tmp, "bad.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler,
                        epoch=0, best_val_loss=0.0, config=config, training_history={})

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["config"]["input_dim"] = 4  # violate frozen contract
        torch.save(ckpt, path)

        model2 = DnnEdgeIIoTProtoIDS()
        with self.assertRaises(CheckpointCompatibilityError):
            load_checkpoint(path, model=model2, optimizer=optimizer, scheduler=scheduler,
                            device="cpu", require_restore=True)

    def test_incompatible_wrong_embed_dim_rejected(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_bad2_")
        path = os.path.join(tmp, "bad2.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler,
                        epoch=0, best_val_loss=0.0, config=config, training_history={})
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["config"]["embed_dim"] = 16
        torch.save(ckpt, path)

        model2 = DnnEdgeIIoTProtoIDS()
        with self.assertRaises(CheckpointCompatibilityError):
            load_checkpoint(path, model=model2, optimizer=optimizer, scheduler=scheduler,
                            device="cpu", require_restore=True)

    def test_incompatible_wrong_class_count_rejected(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_bad3_")
        path = os.path.join(tmp, "bad3.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler,
                        epoch=0, best_val_loss=0.0, config=config, training_history={})
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["config"]["n_known"] = 13
        torch.save(ckpt, path)

        model2 = DnnEdgeIIoTProtoIDS()
        with self.assertRaises(CheckpointCompatibilityError):
            load_checkpoint(path, model=model2, optimizer=optimizer, scheduler=scheduler,
                            device="cpu", require_restore=True)

    def test_incompatible_wrong_feature_order_rejected(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_bad4_")
        path = os.path.join(tmp, "bad4.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler,
                        epoch=0, best_val_loss=0.0, config=config, training_history={})
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["config"]["feature_order"] = ["a", "b", "c"]
        torch.save(ckpt, path)

        model2 = DnnEdgeIIoTProtoIDS()
        with self.assertRaises(CheckpointCompatibilityError):
            load_checkpoint(path, model=model2, optimizer=optimizer, scheduler=scheduler,
                            device="cpu", require_restore=True)

    def test_missing_required_key_rejected(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_bad5_")
        path = os.path.join(tmp, "bad5.pth")
        model, optimizer, scheduler = _make_training_objects()
        config = build_default_config()

        save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler,
                        epoch=0, best_val_loss=0.0, config=config, training_history={})
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        del ckpt["rng"]
        torch.save(ckpt, path)

        model2 = DnnEdgeIIoTProtoIDS()
        with self.assertRaises(CheckpointCompatibilityError):
            load_checkpoint(path, model=model2, optimizer=optimizer, scheduler=scheduler,
                            device="cpu", require_restore=True)

    def test_best_checkpoint_path(self):
        tmp = tempfile.mkdtemp(prefix="ckpt_best_")
        self.assertTrue(best_checkpoint_path(tmp).endswith("best_model.pth"))


if __name__ == "__main__":
    unittest.main()
