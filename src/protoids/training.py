"""
ProtoIDS Training Module
Implements the training loop with classification and compactness losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import random
import time
import json
import os
from typing import Dict, Tuple, Optional
from .protoids_model import ProtoIDS


def _validate_labels(labels, num_classes, fn_name):
    """
    Validate that all labels are valid known-class indices in [0, num_classes - 1].

    Raises a descriptive ValueError if any label is out of range (for example,
    if the unknown-class label reaches a known-class loss function). Labels are
    never silently filtered or remapped.

    Args:
        labels: 1-D tensor of integer class labels
        num_classes: Number of known classes (valid labels are 0 .. num_classes-1)
        fn_name: Name of the calling function, used in the error message

    Returns:
        None when all labels are valid
    """
    if labels.numel() == 0:
        return
    min_label = int(labels.min().item())
    max_label = int(labels.max().item())
    if min_label < 0 or max_label >= num_classes:
        raise ValueError(
            f"{fn_name}: labels must be known-class indices in [0, {num_classes - 1}], "
            f"got min={min_label}, max={max_label}. "
            f"Unknown-class label ({num_classes}) must be excluded before calling this "
            f"loss. Do not silently filter or remap labels."
        )


def compactness_loss(embeddings, labels, prototype_layer, num_classes):
    """
    Compute compactness loss: encourage embeddings to be close to their class's nearest prototype.

    Args:
        embeddings: Normalized embeddings (batch_size, embedding_dim)
        labels: Ground truth labels (batch_size,)
        prototype_layer: PrototypeLayer instance
        num_classes: Number of classes

    Returns:
        loss: Compactness loss scalar
    """
    # Get minimum distances to prototypes of each class
    _, min_distances_per_class = prototype_layer(embeddings)  # (batch_size, num_classes)

    # Reject invalid labels (e.g. unknown-class index) before indexing.
    _validate_labels(labels, num_classes, 'compactness_loss')

    # For each sample, get the distance to its true class's nearest prototype
    batch_size = embeddings.size(0)
    true_class_distances = min_distances_per_class[
        torch.arange(batch_size), labels
    ]  # Shape: (batch_size,)

    # Compactness loss is the mean of these distances
    loss = torch.mean(true_class_distances)

    return loss


def classification_loss(distances_per_class, labels, weighting=None):
    """
    Compute classification loss based on distances to class prototypes.

    We convert distances to similarities and use cross-entropy loss.
    Smaller distance -> larger similarity -> higher probability.

    Args:
        distances_per_class: Minimum distances to prototypes of each class (batch_size, num_classes)
        labels: Ground truth labels (batch_size,)
        weighting: Optional class weights for weighted loss

    Returns:
        loss: Classification loss scalar
    """
    # Convert distances to similarities (using negative distance so smaller distance = larger similarity)
    # Scale distances to produce sharp logits for CrossEntropy (cosine distance ∈[0,2] too small otherwise)
    # This is the critical fix: without scale, softmax is near-uniform and model never learns
    similarities = -16.0 * distances_per_class  # Shape: (batch_size, num_classes)

    # Reject invalid labels (e.g. unknown-class index) before CrossEntropy.
    _validate_labels(labels, distances_per_class.size(1), 'classification_loss')

    # Cross-entropy loss expects raw logits, which similarities can serve as
    loss_fn = nn.CrossEntropyLoss(weight=weighting)
    loss = loss_fn(similarities, labels)

    return loss


def train_protoids(model, train_loader, val_loader, device, num_epochs=100,
                   learning_rate=0.001, lambda_compact=0.1,
                   class_weights=None, verbose=True, checkpoint_dir=None,
                   start_epoch=0, best_val_loss=float('inf'),
                   optimizer=None, scheduler=None):
    """
    Train the ProtoIDS model.

    Args:
        model: ProtoIDS model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: Device to train on ('cpu' or 'cuda')
        num_epochs: Number of training epochs (total, including already-completed)
        learning_rate: Learning rate for optimizer
        lambda_compact: Weight for compactness loss (default: 0.1)
        class_weights: Optional tensor of class weights for weighted loss
        verbose: Whether to print training progress
        checkpoint_dir: Directory to save checkpoints (if None, no checkpoint saved)
        start_epoch: Epoch to begin training from (default: 0). Used when resuming
            from a checkpoint; training runs for epochs [start_epoch, num_epochs).
        best_val_loss: Best validation loss seen before resume (default: inf).
            Used when resuming so the best-metric checkpoint comparison is correct.
        optimizer: Optional pre-created optimizer (used when resuming; if None,
            a fresh Adam optimizer is created).
        scheduler: Optional pre-created LR scheduler (used when resuming; if None,
            a fresh ReduceLROnPlateau scheduler is created).

    Returns:
        training_history: Dictionary containing training and validation metrics
    """
    model = model.to(device)

    # Optimizer (created unless a pre-configured one is supplied for resume)
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Learning rate scheduler (created unless a pre-configured one is supplied)
    if scheduler is None:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )

    # Tracking variables
    if start_epoch > 0:
        # Resuming: extend existing history rather than starting fresh
        training_history = {
            'train_loss': [],
            'train_class_loss': [],
            'train_compact_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_macro_f1': [],
            'val_unknown_count': [],
            'learning_rates': [],
            'epoch_times': [],
            'peak_memory_mb': [] if device.type == 'cuda' else None,
        }
    else:
        training_history = {
            'train_loss': [],
            'train_class_loss': [],
            'train_compact_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_macro_f1': [],
            'val_unknown_count': [],
            'learning_rates': [],
            'epoch_times': [],
            'peak_memory_mb': [] if device.type == 'cuda' else None,
        }

    # best_val_loss is the passed-in parameter; when resuming it carries the
    # best value from the checkpoint so checkpoint comparisons remain correct.

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        # Training phase
        model.train()
        train_loss = 0.0
        train_class_loss = 0.0
        train_compact_loss = 0.0
        num_train_batches = 0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            # Forward pass
            embedding, normalized_embedding, distances, min_distances_per_class = model(batch_X)

            # Compute losses
            class_loss = classification_loss(min_distances_per_class, batch_y, class_weights)
            compact_loss = compactness_loss(normalized_embedding, batch_y,
                                            model.prototype_layer, model.num_classes)
            loss = class_loss + lambda_compact * compact_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Accumulate losses
            train_loss += loss.item()
            train_class_loss += class_loss.item()
            train_compact_loss += compact_loss.item()
            num_train_batches += 1

        # Average training losses
        avg_train_loss = train_loss / num_train_batches
        avg_train_class_loss = train_class_loss / num_train_batches
        avg_train_compact_loss = train_compact_loss / num_train_batches

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_class_loss = 0.0
        val_compact_loss = 0.0
        all_val_preds = []
        all_val_labels = []
        num_val_batches = 0
        num_val_batches_with_loss = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                # Forward pass
                embedding, normalized_embedding, distances, min_distances_per_class = model(batch_X)

                # Determine known samples in this batch. When unknown_class_index
                # is None there is no unknown class, so every sample is known.
                unknown_class_index = model.unknown_class_index
                if unknown_class_index is not None:
                    known_mask = batch_y != unknown_class_index
                else:
                    known_mask = torch.ones(batch_y.size(0), dtype=torch.bool, device=batch_y.device)
                if known_mask.any():
                    # Compute losses only on known samples
                    class_loss = classification_loss(min_distances_per_class[known_mask], batch_y[known_mask], class_weights)
                    compact_loss = compactness_loss(normalized_embedding[known_mask], batch_y[known_mask],
                                                    model.prototype_layer, model.num_classes)
                    loss = class_loss + lambda_compact * compact_loss

                    # Accumulate losses
                    val_loss += loss.item()
                    val_class_loss += class_loss.item()
                    val_compact_loss += compact_loss.item()
                    num_val_batches_with_loss += 1
                else:
                    # No known samples in this batch: set loss to zero (so we don't have undefined variables)
                    loss = torch.tensor(0.0, device=device)
                    class_loss = torch.tensor(0.0, device=device)
                    compact_loss = torch.tensor(0.0, device=device)

                # Still count batch for num_val_batches (for averaging later if needed, but we'll use num_val_batches_with_loss for loss averaging)
                num_val_batches += 1

                # Get predictions for metrics
                predicted_classes, _ = model.predict_class(normalized_embedding)
                all_val_preds.append(predicted_classes.cpu())
                all_val_labels.append(batch_y.cpu())

        # Average validation losses
        avg_val_loss = val_loss / num_val_batches_with_loss if num_val_batches_with_loss > 0 else 0.0
        avg_val_class_loss = val_class_loss / num_val_batches_with_loss if num_val_batches_with_loss > 0 else 0.0
        avg_val_compact_loss = val_compact_loss / num_val_batches_with_loss if num_val_batches_with_loss > 0 else 0.0

        # Compute validation metrics
        val_unknown_count = 0
        if len(all_val_preds) > 0:
            val_preds = torch.cat(all_val_preds)
            val_labels = torch.cat(all_val_labels)

            # Closed-set accuracy on known validation samples only. Unknown
            # samples (label == unknown_class_index) are excluded because
            # predict_class can never return unknown_class_index, so including
            # them would deflate the reported accuracy. Unknown samples are
            # counted and reported separately.
            unknown_class_index = model.unknown_class_index
            if unknown_class_index is not None:
                known_mask = val_labels != unknown_class_index
                known_preds = val_preds[known_mask]
                known_labels = val_labels[known_mask]
                val_unknown_count = int((~known_mask).sum().item())
            else:
                known_preds = val_preds
                known_labels = val_labels

            if known_labels.numel() > 0:
                val_accuracy = (known_preds == known_labels).float().mean().item()
            else:
                val_accuracy = 0.0

            # Compute macro F1 on known validation samples only
            from sklearn.metrics import f1_score
            val_macro_f1 = f1_score(
                known_labels.numpy(), known_preds.numpy(),
                average='macro', zero_division=0
            )
        else:
            val_accuracy = 0.0
            val_macro_f1 = 0.0

        # Update learning rate
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        epoch_end = time.time()
        epoch_duration = epoch_end - epoch_start

        # Peak memory
        peak_mem = None
        if device.type == 'cuda':
            peak_mem = torch.cuda.max_memory_allocated(device) / 1024 / 1024  # MB
            # Reset peak memory stats for next epoch
            torch.cuda.reset_peak_memory_stats(device)

        # Store history
        training_history['train_loss'].append(avg_train_loss)
        training_history['train_class_loss'].append(avg_train_class_loss)
        training_history['train_compact_loss'].append(avg_train_compact_loss)
        training_history['val_loss'].append(avg_val_loss)
        training_history['val_accuracy'].append(val_accuracy)
        training_history['val_macro_f1'].append(val_macro_f1)
        training_history['val_unknown_count'].append(val_unknown_count)
        training_history['learning_rates'].append(current_lr)
        training_history['epoch_times'].append(epoch_duration)
        if device.type == 'cuda':
            training_history['peak_memory_mb'].append(peak_mem)

        # Print progress
        if verbose and (epoch % 10 == 0 or epoch == num_epochs - 1):
            mem_str = f' | Peak Mem: {peak_mem:.1f} MB' if peak_mem is not None else ''
            print(f'Epoch {epoch:3d} | '
                  f'Train Loss: {avg_train_loss:.4f} (Class: {avg_train_class_loss:.4f}, '
                  f'Compact: {avg_train_compact_loss:.4f}) | '
                  f'Val Loss: {avg_val_loss:.4f} | '
                  f'Val Acc: {val_accuracy:.4f} | '
                  f'Val Macro F1: {val_macro_f1:.4f} | '
                  f'LR: {current_lr:.6f} | '
                  f'Epoch Time: {epoch_duration:.1f}s{mem_str}')

        # Save best model checkpoint with full resume state
        if checkpoint_dir is not None and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
            os.makedirs(checkpoint_dir, exist_ok=True)
            _save_checkpoint(checkpoint_path, epoch, model, optimizer, scheduler,
                             avg_val_loss, best_val_loss, learning_rate,
                             lambda_compact, training_history)
            if verbose:
                print(f"  --> Saved best model checkpoint to {checkpoint_path}")

        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            _save_checkpoint(os.path.join(checkpoint_dir, 'last.pth'), epoch, model,
                             optimizer, scheduler, avg_val_loss, best_val_loss,
                             learning_rate, lambda_compact, training_history)

    return training_history


def _save_checkpoint(path, epoch, model, optimizer, scheduler, val_loss,
                     best_val_loss, learning_rate, lambda_compact, training_history):
    tmp = path + '.tmp'
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_loss': val_loss,
        'best_val_loss': best_val_loss,
        'protoids_args': {
            'input_dim': model.input_dim,
            'num_classes': model.num_classes,
            'embedding_dim': model.embedding_dim,
            'num_prototypes_per_class': model.num_prototypes_per_class,
            'dropout_rate': model.dropout_rate,
            'unknown_class_index': model.unknown_class_index
        },
        'rng_state': {
            'torch': torch.get_rng_state(),
            'numpy': np.random.get_state(),
            'python': random.getstate(),
        },
        'training_config': {
            'learning_rate': learning_rate,
            'lambda_compact': lambda_compact,
        },
        'training_history': training_history,
    }, tmp)
    os.replace(tmp, path)


def _legacy_checkpoint_only():
    if False:
        pass


def load_checkpoint_for_resume(checkpoint_or_path, model, optimizer, scheduler, device):
    """
    Load a training checkpoint and restore model, optimizer, scheduler, and RNG
    state for safe resume of training.

    Args:
        checkpoint_or_path: Path to the checkpoint file, or an already-loaded
            checkpoint dict (to avoid re-loading when config checking already
            read it).
        model: ProtoIDS model to load weights into
        optimizer: Optimizer to load state into
        scheduler: LR scheduler to load state into
        device: Device to map tensors to

    Returns:
        resume_state: Dict with
            - start_epoch: epoch to begin training from (saved epoch + 1)
            - best_val_loss: best validation loss seen so far
            - protoids_args: model construction config from the checkpoint
            - training_history: history accumulated up to the saved epoch
    """
    if isinstance(checkpoint_or_path, dict):
        checkpoint = checkpoint_or_path
    else:
        # weights_only=False is required because the checkpoint contains numpy
        # RNG state and other pickled objects (not just tensors).
        checkpoint = torch.load(checkpoint_or_path, map_location=device, weights_only=False)

    required_keys = [
        'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
        'epoch', 'protoids_args', 'rng_state'
    ]
    missing = [k for k in required_keys if k not in checkpoint]
    if missing:
        source = checkpoint_or_path if isinstance(checkpoint_or_path, str) else '<in-memory dict>'
        raise ValueError(
            f"Checkpoint {source} is missing keys required for resume: {missing}"
        )

    # Restore model, optimizer, scheduler state
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # Restore RNG states for reproducibility
    rng = checkpoint['rng_state']
    if 'torch' in rng:
        torch.set_rng_state(rng['torch'].cpu() if torch.is_tensor(rng['torch']) else rng['torch'])
    if 'numpy' in rng:
        np.random.set_state(rng['numpy'])
    if 'python' in rng:
        random.setstate(rng['python'])

    start_epoch = int(checkpoint['epoch']) + 1
    best_val_loss = float(checkpoint.get('best_val_loss', checkpoint.get('val_loss', float('inf'))))
    protoids_args = checkpoint['protoids_args']
    training_history = checkpoint.get('training_history', None)

    return {
        'start_epoch': start_epoch,
        'best_val_loss': best_val_loss,
        'protoids_args': protoids_args,
        'training_history': training_history,
    }