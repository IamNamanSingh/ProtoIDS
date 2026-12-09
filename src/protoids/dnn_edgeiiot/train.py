"""
Training pipeline for DNN-EdgeIIoT ProtoIDS (Task 6F Phase 6).

This module defines the training loop but does NOT execute it. No training run
is triggered by importing or running this module.

Design (Task 6E Phase 6 training protocol design):

- Known-train-only training loader; known_val for supervised validation and
  best-checkpoint selection (known-val loss only).
- Unknown validation is isolated: never in supervised loss, never in
  prototype fitting, never in checkpoint selection.
- Test set is never opened.
- Adam(lr=0.001), ReduceLROnPlateau(mode='min', factor=0.5, patience=10).
- Loss = cross_entropy(logits, y) + 0.1 * compactness(z, y) over known classes.
- Unknown label 12 raises ValueError if passed into the supervised loss.
- Checkpoint: model + optimizer + scheduler + RNG + epoch + best_val_loss + config.
- Best checkpoint selected on known validation loss only.
- No automatic threshold calibration in the training loop.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
import time
from dataclasses import asdict
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .checkpoint import (
    build_default_config,
    save_checkpoint,
    save_checkpoint_atomic,
    best_checkpoint_path,
    CheckpointConfig,
)
from .progress_report import ProgressReporter
from .config import (
    BATCH_SIZE,
    COMPACTNESS_COEFF,
    EARLY_STOPPING_ENABLED,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    LOGIT_SCALE,
    MAX_EPOCHS,
    SEED,
)
from .dataset import known_train_loader, known_val_loader
from .loss import check_label_domain, total_loss
from .model import DnnEdgeIIoTProtoIDS


def set_seed(seed: int = SEED) -> None:
    """Deterministic seeding for Python, NumPy, and PyTorch (CPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _known_mask(labels: torch.Tensor, unknown_index: int) -> torch.Tensor:
    return labels != unknown_index


def train_epoch(
    model: DnnEdgeIIoTProtoIDS,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_compact: float = COMPACTNESS_COEFF,
) -> dict[str, float]:
    """One supervised training epoch over known_train (labels 0..11 only)."""
    model.train()
    running_loss = 0.0
    running_class = 0.0
    running_compact = 0.0
    n_batches = 0

    for batch_X, batch_y in loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # Supervised domain: reject unknown label before any loss computation.
        check_label_domain(batch_y, context="train_epoch")

        outputs = model(batch_X)
        components = total_loss(
            model,
            logits=outputs["logits"],
            z=outputs["z"],
            y=batch_y,
            lambda_compact=lambda_compact,
        )

        optimizer.zero_grad()
        components["loss"].backward()
        optimizer.step()

        running_loss += float(components["loss"].item())
        running_class += float(components["class_loss"].item())
        running_compact += float(components["compact_loss"].item())
        n_batches += 1

    if n_batches == 0:
        raise ValueError("train_epoch: loader yielded no batches")

    return {
        "train_loss": running_loss / n_batches,
        "train_class_loss": running_class / n_batches,
        "train_compact_loss": running_compact / n_batches,
    }


def validate_known(
    model: DnnEdgeIIoTProtoIDS,
    loader: DataLoader,
    device: torch.device,
    lambda_compact: float = COMPACTNESS_COEFF,
) -> dict[str, float]:
    """
    Known-validation loop (known_val only, labels 0..11).

    Unknown-val samples are intentionally NOT passed here. Returns loss and
    known-class accuracy used for model selection and monitoring.
    """
    model.eval()
    running_loss = 0.0
    running_class = 0.0
    running_compact = 0.0
    n_loss_batches = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            check_label_domain(batch_y, context="validate_known")

            outputs = model(batch_X)
            components = total_loss(
                model,
                logits=outputs["logits"],
                z=outputs["z"],
                y=batch_y,
                lambda_compact=lambda_compact,
            )

            running_loss += float(components["loss"].item())
            running_class += float(components["class_loss"].item())
            running_compact += float(components["compact_loss"].item())
            n_loss_batches += 1

            # Known-class accuracy: argmin distance -> nearest known class.
            distances = outputs["distances"]  # (batch, n_known)
            preds = torch.argmin(distances, dim=1)
            correct += int((preds == batch_y).sum().item())
            total += int(batch_y.size(0))

    if n_loss_batches == 0:
        raise ValueError("validate_known: loader yielded no batches")

    return {
        "val_loss": running_loss / n_loss_batches,
        "val_class_loss": running_class / n_loss_batches,
        "val_compact_loss": running_compact / n_loss_batches,
        "val_known_accuracy": (correct / total) if total > 0 else 0.0,
    }


def fit(
    model: DnnEdgeIIoTProtoIDS,
    *,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device = torch.device("cpu"),
    num_epochs: int = MAX_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    lambda_compact: float = COMPACTNESS_COEFF,
    checkpoint_dir: str | None = None,
    start_epoch: int = 0,
    best_val_loss: float = math.inf,
    optimizer: optim.Optimizer | None = None,
    scheduler: optim.lr_scheduler.LRScheduler | None = None,
    config: CheckpointConfig | None = None,
    training_history: dict | None = None,
    save_every_epoch: bool = False,
    verbose: bool = True,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    early_stopping_enabled: bool = EARLY_STOPPING_ENABLED,
    progress_reporter: ProgressReporter | None = None,
) -> dict:
    """
    Run the supervised training loop.

    This function is defined for a future explicitly authorized training run.
    Calling it is permitted by the module but Task 6F itself does NOT invoke
    it (no real training occurs in this task).

    Returns the final training history dict.
    """
    set_seed(SEED)
    model = model.to(device)

    if config is None:
        config = build_default_config()
    if training_history is None:
        training_history = {
            "train_loss": [], "train_class_loss": [], "train_compact_loss": [],
            "val_loss": [], "val_class_loss": [], "val_compact_loss": [],
            "val_known_accuracy": [], "learning_rates": [],
            "epoch_times": [], "epochs": [],
        }

    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    if scheduler is None:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )

    best_val_loss = float(best_val_loss)
    best_model_path = best_checkpoint_path(checkpoint_dir) if checkpoint_dir else None
    epochs_since_improvement = 0
    best_epoch = start_epoch - 1 if start_epoch > 0 else -1
    fit_start_time = time.time()

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()

        train_metrics = train_epoch(
            model, train_loader, optimizer, device, lambda_compact
        )
        val_metrics = validate_known(model, val_loader, device, lambda_compact)

        scheduler.step(val_metrics["val_loss"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        epoch_duration = time.time() - epoch_start

        history_entry = {
            "epochs": epoch,
            **train_metrics,
            **val_metrics,
            "learning_rate": current_lr,
            "epoch_seconds": epoch_duration,
        }
        for key, value in history_entry.items():
            training_history.setdefault(key, []).append(value)

        if verbose and (epoch % 10 == 0 or epoch == num_epochs - 1):
            print(
                f"Epoch {epoch:3d} | "
                f"Train Loss: {train_metrics['train_loss']:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Val Known Acc: {val_metrics['val_known_accuracy']:.4f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_duration:.1f}s"
            )

        # Best-checkpoint selection on known validation loss ONLY.
        is_new_best = val_metrics["val_loss"] < best_val_loss
        if is_new_best:
            best_val_loss = val_metrics["val_loss"]
            best_epoch = epoch
            epochs_since_improvement = 0
            if best_model_path is not None:
                save_checkpoint_atomic(
                    best_model_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    config=config,
                    training_history={k: list(v) for k, v in training_history.items()},
                )
                if verbose:
                    print(f"  --> Saved best checkpoint (val_loss={best_val_loss:.4f})")
        else:
            epochs_since_improvement += 1

        # Latest-full checkpoint saved after every completed epoch (atomic).
        latest_checkpoint_status = "not saved (no checkpoint directory)"
        if checkpoint_dir is not None:
            latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
            save_checkpoint_atomic(
                latest_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                config=config,
                training_history={k: list(v) for k, v in training_history.items()},
            )
            if is_new_best:
                latest_checkpoint_status = "saved and verified (new best)"
            else:
                latest_checkpoint_status = "saved and verified"

        # Periodic progress reporting (after checkpoint save and verification).
        # Report generation never interrupts training; failures are logged only.
        if progress_reporter is not None and progress_reporter.should_report(epoch):
            total_elapsed = time.time() - fit_start_time
            warnings: list[str] = []
            if best_model_path is None:
                best_checkpoint_status = "not saved (no checkpoint directory)"
            elif is_new_best:
                best_checkpoint_status = "saved and verified (new best)"
            else:
                best_checkpoint_status = "saved and verified (unchanged)"
            try:
                progress_reporter.generate(
                    epoch=epoch,
                    train_loss=train_metrics["train_loss"],
                    val_loss=val_metrics["val_loss"],
                    val_known_accuracy=val_metrics["val_known_accuracy"],
                    learning_rate=current_lr,
                    best_val_loss=best_val_loss,
                    best_epoch=best_epoch,
                    epoch_seconds=epoch_duration,
                    total_elapsed_seconds=total_elapsed,
                    latest_checkpoint_status=latest_checkpoint_status,
                    best_checkpoint_status=best_checkpoint_status,
                    warnings=warnings,
                )
            except Exception as exc:  # noqa: BLE001 -- reporting never breaks training
                print(
                    f"[WARNING] Progress report generation failed for epoch "
                    f"{epoch + 1}: {exc}"
                )

        # Optional early stopping (disabled by default).
        if early_stopping_enabled and epochs_since_improvement >= early_stopping_patience:
            if verbose:
                print(
                    f"  --> Early stopping at epoch {epoch} "
                    f"(no val_loss improvement for {early_stopping_patience} epochs)"
                )
            break

    return training_history


def resolve_resume_state(
    checkpoint_path: str,
    model: DnnEdgeIIoTProtoIDS,
    optimizer: optim.Optimizer | None,
    scheduler: optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
) -> dict:
    """
    Validate and load a checkpoint for resume. Rejects incompatible checkpoints
    before restoring any state (see checkpoint.load_checkpoint).
    """
    from .checkpoint import load_checkpoint

    return load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        require_restore=True,
    )


__all__ = [
    "set_seed",
    "train_epoch",
    "validate_known",
    "fit",
    "resolve_resume_state",
]
