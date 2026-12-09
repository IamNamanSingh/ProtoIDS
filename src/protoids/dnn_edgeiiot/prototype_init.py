"""
Deterministic prototype initialization interface for DNN-EdgeIIoT ProtoIDS
(Task 6F Phase 4).

This module specifies HOW prototypes would be initialized during a future,
explicitly authorized training run. It does NOT execute KMeans on real
embeddings in Task 6F. Tests exercise it only with synthetic in-memory data.

Design (from Task 6E Phase 5 prototype initialization design):

- Encode known-training samples using the initialized encoder (eval mode).
- Deterministic KMeans with three clusters per known class (seed 42,
  sklearn KMeans(init='k-means++', n_init=10, random_state=42)).
- Exactly three prototypes for every known class.
- Class-major ordering: prototypes[3*c : 3*c + 3] belong to class c.
- L2-normalize all 36 prototypes per the cosine-distance convention.
- Validate finite values.

Safeguards (all enforced):

1. No validation samples.
2. No unknown samples (label 12).
3. No test samples.
4. No excluded classes (MITM / Fingerprinting, label -1).
5. No use of the held-out unknown manifest.
6. No fitting on transformed validation/test data.

Empty-cluster / small-class handling:
- A class with fewer than 3 samples: prototypes drawn deterministically from
  that class's embeddings (rows 0, 1, 2 cycling if needed) via a RandomState(42)
  choice with replacement, so initialization always succeeds and is logged.
- An empty KMeans cluster: deterministic fallback to a random row from that
  class's embeddings (RandomState(42)), logged.

This function must be called with known-train data only during an authorized
training run; it is not invoked by any Task 6F training or test path.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans

from .model import DnnEdgeIIoTProtoIDS
from .config import (
    EMBEDDING_DIM,
    N_KNOWN_CLASSES,
    PROTOTYPES_PER_CLASS,
    SEED,
    UNKNOWN_CLASS_INDEX,
    prototype_slice_for_class,
)

logger = logging.getLogger(__name__)


def _assert_known_train_only(labels: np.ndarray, context: str) -> None:
    """Reject any non-known-train label: unknown (12), excluded (-1), etc."""
    if labels.size == 0:
        raise ValueError(f"{context}: labels array is empty; cannot initialize prototypes")
    unique = np.unique(labels)
    bad = [int(u) for u in unique if int(u) < 0 or int(u) >= N_KNOWN_CLASSES]
    if bad:
        raise ValueError(
            f"{context}: labels contain indices outside the known-class domain "
            f"[0, {N_KNOWN_CLASSES - 1}]: {sorted(bad)}. Only known-train labels "
            f"(0..11) may initialize prototypes. Unknown ({UNKNOWN_CLASS_INDEX}), "
            f"excluded (-1), and any other index are rejected."
        )
    missing = [c for c in range(N_KNOWN_CLASSES) if c not in unique]
    if missing:
        raise ValueError(
            f"{context}: known-train labels must cover all {N_KNOWN_CLASSES} known "
            f"classes; missing classes: {missing}. Prototype initialization requires "
            f"at least one sample per known class."
        )


def _class_embeddings(
    embeddings: np.ndarray, labels: np.ndarray, class_index: int
) -> np.ndarray:
    """Return the embeddings belonging to one known class."""
    mask = labels == class_index
    return embeddings[mask]


def _fallback_prototypes(class_embeddings: np.ndarray, n_needed: int) -> np.ndarray:
    """
    Deterministic fallback prototypes for an empty/underpopulated class.

    Draws ``n_needed`` rows (with replacement if the class is tiny) using a
    fixed RandomState(42) so the result is reproducible and logged. Rows are
    then L2-normalized by the caller.
    """
    rng = np.random.RandomState(SEED)
    n_rows = class_embeddings.shape[0]
    indices = rng.choice(n_rows, size=n_needed, replace=True)
    return class_embeddings[indices].astype(np.float32, copy=False)


def initialize_prototypes_from_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int = SEED,
) -> np.ndarray:
    """
    Initialize the (36, 32) prototype matrix from known-train embeddings.

    Parameters
    ----------
    embeddings : np.ndarray of shape (n_samples, embed_dim), L2-normalized
        encoder outputs for known-train samples only.
    labels : np.ndarray of shape (n_samples,), int64 labels in 0..11 only.
    seed : int
        Deterministic seed (42).

    Returns
    -------
    prototypes : np.ndarray of shape (total_prototypes, embed_dim) = (36, 32),
        float32, L2-normalized rows, class-major ordered.

    Raises
    ------
    ValueError
        If labels fall outside the known domain, a class has no samples, shapes
        are wrong, or values are non-finite.
    """
    if embeddings.ndim != 2:
        raise ValueError(
            f"embeddings must be 2-D (n_samples, embed_dim), got {embeddings.ndim}-D"
        )
    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"embeddings must have {EMBEDDING_DIM} columns, got {embeddings.shape[1]}"
        )
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError(
            f"labels must be 1-D with length == embeddings rows "
            f"({embeddings.shape[0]}), got {labels.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings contain non-finite values")
    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.int64)

    _assert_known_train_only(labels, "initialize_prototypes_from_embeddings")

    prototypes = np.zeros(
        (N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS, EMBEDDING_DIM), dtype=np.float32
    )

    for class_index in range(N_KNOWN_CLASSES):
        class_embeddings = _class_embeddings(embeddings, labels, class_index)
        n_rows = class_embeddings.shape[0]

        if n_rows == 0:
            # Should be unreachable due to _assert_known_train_only, but guard anyway.
            raise ValueError(
                f"class {class_index} has zero samples; cannot initialize "
                f"{PROTOTYPES_PER_CLASS} prototypes."
            )

        start, end = prototype_slice_for_class(class_index)

        if n_rows < PROTOTYPES_PER_CLASS:
            # Underpopulated class: deterministic fallback with replacement, logged.
            logger.warning(
                "class %d has %d sample(s) < %d prototypes; using deterministic "
                "fallback (RandomState %d) with replacement",
                class_index, n_rows, PROTOTYPES_PER_CLASS, seed,
            )
            centers = _fallback_prototypes(class_embeddings, PROTOTYPES_PER_CLASS)
        else:
            try:
                kmeans = KMeans(
                    n_clusters=PROTOTYPES_PER_CLASS,
                    init="k-means++",
                    n_init=10,
                    random_state=seed,
                )
                kmeans.fit(class_embeddings)
                centers = kmeans.cluster_centers_.astype(np.float32, copy=False)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "KMeans failed for class %d (%s); using deterministic fallback",
                    class_index, exc,
                )
                centers = _fallback_prototypes(class_embeddings, PROTOTYPES_PER_CLASS)

        # Validate cluster centers are finite before assigning.
        if not np.isfinite(centers).all():
            logger.warning(
                "class %d produced non-finite cluster centers; replacing with "
                "deterministic fallback", class_index
            )
            centers = _fallback_prototypes(class_embeddings, PROTOTYPES_PER_CLASS)

        prototypes[start:end] = centers

    # L2-normalize all prototype rows per the cosine-distance convention.
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    prototypes = (prototypes / norms).astype(np.float32, copy=False)

    if prototypes.shape != (N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS, EMBEDDING_DIM):
        raise ValueError(
            f"resulting prototype shape {prototypes.shape} != expected "
            f"{(N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS, EMBEDDING_DIM)}"
        )
    if not np.isfinite(prototypes).all():
        raise ValueError("final prototypes contain non-finite values")

    return prototypes


def initialize_prototypes_from_model(
    model: DnnEdgeIIoTProtoIDS,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
    batch_size: int = 10000,
) -> np.ndarray:
    """
    Encode known-train samples with the model (eval mode, no grad) and
    initialize prototypes. The model is NOT modified in place; the caller
    assigns the returned matrix to ``model.prototypes.data`` during an
    authorized run.

    This is the interface invoked by a future training run. Task 6F tests call
    it with synthetic data only.

    Parameters
    ----------
    model : DnnEdgeIIoTProtoIDS
    X_train : np.ndarray of shape (n_samples, 3), float32 known-train features.
    y_train : np.ndarray of shape (n_samples,), int64 labels 0..11.
    seed : int
    batch_size : int
        Encoding batch size (no inference on real data occurs in Task 6F).

    Returns
    -------
    prototypes : np.ndarray of shape (36, 32).
    """
    model.eval()
    device = next(model.parameters()).device

    if X_train.ndim != 2 or X_train.shape[1] != 3:
        raise ValueError(
            f"X_train must be (n_samples, 3), got {tuple(X_train.shape)}"
        )
    if y_train.ndim != 1 or y_train.shape[0] != X_train.shape[0]:
        raise ValueError(
            f"y_train length {y_train.shape[0]} != X_train rows {X_train.shape[0]}"
        )

    embeddings_list = []
    with torch.no_grad():
        for start in range(0, X_train.shape[0], batch_size):
            xb = torch.as_tensor(
                X_train[start : start + batch_size], dtype=torch.float32, device=device
            )
            zb = model.encode(xb)
            embeddings_list.append(zb.cpu().numpy())
    embeddings = np.concatenate(embeddings_list, axis=0).astype(np.float32, copy=False)

    return initialize_prototypes_from_embeddings(embeddings, y_train, seed=seed)


__all__ = [
    "initialize_prototypes_from_embeddings",
    "initialize_prototypes_from_model",
]
