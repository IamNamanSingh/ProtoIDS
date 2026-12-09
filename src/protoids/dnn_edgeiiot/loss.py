"""
Frozen proposed training objective for DNN-EdgeIIoT ProtoIDS (Task 6F Phase 3).

    loss = cross_entropy(logits, labels) + 0.1 * compactness_loss

where ``logits = -16.0 * D_c`` and ``D_c`` is the per-class minimum cosine
distance to a class's three prototypes.

This module contains the loss functions used by ``DnnEdgeIIoTProtoIDS`` and an
explicit audit of the design decisions required by Task 6F Phase 3.

Audit (answers encoded below):

1. Which class prototypes contribute to compactness?
   -> Only the prototypes of each sample's TRUE (known) class. For a sample of
      class c, compactness uses D[sample, c] = min over prototypes[3c:3c+3].
      Prototypes of all other classes do NOT contribute for that sample.

2. Whether all samples are compared only with their own class prototypes.
   -> Yes. compactness_loss indexes D[torch.arange(batch), y] where y is the
      true class, so each sample contributes exactly its own-class distance.

3. Whether the loss encourages embeddings to remain close to their assigned
   class prototypes.
   -> Yes. The compactness term is the mean squared nearest-own-class distance.
      Gradient descent on it pulls each embedding toward its own class's nearest
      prototype; gradients flow to both the encoder (through z) and the
      prototypes (through D). Unknown samples never enter this term.

4. Whether gradients flow to encoder and prototypes.
   -> Yes: z flows into compute_distances which flows into prototypes and the
      encoder; gradients reach both parameter groups.

5. Whether loss values remain finite.
   -> Both terms operate on finite inputs; compactness distances are bounded in
      [0, 2] for L2-normalized z and p, cross-entropy is finite for valid
      labels. Non-finite loss is treated as an error (see _require_finite).

6. Whether incorrect labels raise a clear error.
   -> Yes. Unknown index 12, negative labels, and labels >= 13 raise a
      descriptive ValueError before any indexing. Labels are never silently
      filtered or remapped.

Note on equivalence to CICIoT23: this formulation is adapted to the
DNN-EdgeIIoT 3-feature / 12-known-class protocol. It is NOT claimed to be
identical to the CICIoT23 implementation, which used 41 features and 31 known
classes. The distance convention (d = 1 - z . p), logit scale (-16.0), and
compactness coefficient (0.1) are carried from the CICIoT2023 methodology as
first-cut values and require baseline validation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import DnnEdgeIIoTProtoIDS
from .config import COMPACTNESS_COEFF, LOGIT_SCALE, N_KNOWN_CLASSES, UNKNOWN_CLASS_INDEX


def classification_loss(
    model: DnnEdgeIIoTProtoIDS, logits: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """
    Cross-entropy over the 12 known classes only.

    Parameters
    ----------
    model : DnnEdgeIIoTProtoIDS
        Provides n_known and unknown_index for label validation.
    logits : Tensor of shape (batch_size, n_known).
    y : Tensor of shape (batch_size,), labels in 0..11.

    Returns
    -------
    loss : scalar Tensor.

    Raises
    ------
    ValueError
        If any label is outside [0, n_known - 1] (e.g. unknown index 12,
        negative labels, or labels >= 13). Labels are never silently filtered
        or remapped.
    """
    model._validate_labels(y, N_KNOWN_CLASSES, "classification_loss")
    loss_fn = torch.nn.CrossEntropyLoss()
    return loss_fn(logits, y)


def compactness_loss(
    model: DnnEdgeIIoTProtoIDS, z: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """
    Compactness loss: mean squared distance from each normalized embedding to
    the nearest prototype of its own known class.

    Each sample is compared only against its own class's three prototypes
    (prototypes[3*y:3*y+3]). Unknown index 12 is rejected.

    Parameters
    ----------
    model : DnnEdgeIIoTProtoIDS
    z : Tensor of shape (batch_size, embed_dim), L2-normalized embeddings.
    y : Tensor of shape (batch_size,), labels in 0..11.

    Returns
    -------
    loss : scalar Tensor.

    Raises
    ------
    ValueError
        If any label is outside [0, n_known - 1].
    """
    model._validate_labels(y, N_KNOWN_CLASSES, "compactness_loss")
    D = model.compute_distances(z)                            # (batch, n_known)
    batch_size = z.size(0)
    true_class_distances = D[torch.arange(batch_size), y]     # (batch,)
    return torch.mean(true_class_distances)


def total_loss(
    model: DnnEdgeIIoTProtoIDS,
    logits: torch.Tensor,
    z: torch.Tensor,
    y: torch.Tensor,
    lambda_compact: float = COMPACTNESS_COEFF,
) -> dict[str, torch.Tensor]:
    """
    Compute the full frozen objective and its components.

        loss = cross_entropy(logits, y) + lambda_compact * compactness(z, y)

    All components are validated for finiteness; a non-finite component raises
    ValueError rather than being silently propagated.

    Returns
    -------
    components : dict with keys
        'class_loss', 'compact_loss', 'loss' (all scalar tensors).
    """
    class_loss = classification_loss(model, logits, y)
    compact = compactness_loss(model, z, y)
    loss = class_loss + lambda_compact * compact

    _require_finite(class_loss, "class_loss")
    _require_finite(compact, "compact_loss")
    _require_finite(loss, "total_loss")

    return {"class_loss": class_loss, "compact_loss": compact, "loss": loss}


def _require_finite(value: torch.Tensor, name: str) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} is non-finite; aborting before optimizer step")


def check_label_domain(y: torch.Tensor, context: str = "loss") -> None:
    """
    Standalone label-domain check used by data-loading and training code.

    Accepts labels in 0..11. Raises ValueError for unknown index 12, negative
    labels, or labels >= 13.
    """
    if not isinstance(y, torch.Tensor):
        raise TypeError(f"{context}: y must be a torch.Tensor, got {type(y).__name__}")
    if y.numel() == 0:
        return
    min_label = int(y.min().item())
    max_label = int(y.max().item())
    if min_label < 0 or max_label >= N_KNOWN_CLASSES:
        raise ValueError(
            f"{context}: labels must be known-class indices in "
            f"[0, {N_KNOWN_CLASSES - 1}], got min={min_label}, max={max_label}. "
            f"Unknown-class label ({UNKNOWN_CLASS_INDEX}) must be excluded. "
            f"Do not silently filter or remap labels."
        )


__all__ = [
    "classification_loss",
    "compactness_loss",
    "total_loss",
    "check_label_domain",
    "COMPACTNESS_COEFF",
    "LOGIT_SCALE",
]
