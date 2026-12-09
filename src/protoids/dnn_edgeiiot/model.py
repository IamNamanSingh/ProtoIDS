"""
DNN-EdgeIIoT ProtoIDS model architecture (Task 6F).

A separate DNN-EdgeIIoT implementation namespace -- distinct from the CICIoT23
``src/protoids`` package -- adapted to the frozen 3-feature, 12-known-class
protocol verified by Task 6E.

Architecture (from the Task 6E architecture compatibility audit):
    Input (3) -> Linear(3, 128) -> BatchNorm1d(128) -> ReLU -> Dropout(0.2)
        -> Linear(128, 64) -> ReLU -> Linear(64, 32) -> L2-normalize -> embedding (32)

Prototype layer:
    36 learnable prototypes (12 known classes x 3 prototypes/class), each 32-D.
    Convention: prototypes[3*c : 3*c + 3] belong to known class c (c in 0..11).
    No prototype is created for unknown index 12.

Distance (cosine distance, z and p L2-normalized):
    d(z, p) = 1 - z . p
    Class distance D_c = min over the 3 prototypes of class c.
    Distance matrix: (batch_size, 12).

Classification logits:
    logits = -LAMBDA_SCALE * D_c   (shape: batch_size, 12)
    Cross-entropy over the 12 known classes only; unknown index 12 is masked.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    COMPACTNESS_COEFF,
    EMBEDDING_DIM,
    EXCLUDED_CLASS_INDICES,
    FEATURE_NAMES,
    INPUT_DIM,
    LABEL_SCALE,
    LOGIT_SCALE,
    N_KNOWN_CLASSES,
    PROTOTYPE_MATRIX_SHAPE,
    PROTOTYPES_PER_CLASS,
    SEED,
    TOTAL_MODEL_CLASSES,
    TOTAL_PROTOTYPES,
    UNKNOWN_CLASS_INDEX,
    prototype_slice_for_class,
)


class DnnEdgeIIoTProtoIDS(nn.Module):
    """
    ProtoIDS model for the DNN-EdgeIIoT open-set intrusion detection protocol.

    Parameters
    ----------
    input_dim : int
        Must be 3 (frozen feature order tcp.len, http.content_length, mqtt.hdrflags).
    embed_dim : int
        Embedding dimension. Must be 32.
    n_known : int
        Number of trainable known classes. Must be 12.
    prototypes_per_class : int
        Must be 3.
    lambda_scale : float
        Logit scale applied to class distances (logits = -lambda_scale * D_c).
    lambda_compact : float
        Compactness loss coefficient.
    unknown_index : int
        Index reserved for the open-set unknown class (12). Not a CE output,
        and never assigned a prototype.
    dropout_rate : float
        Encoder dropout rate (0.2).
    seed : int
        Deterministic seed for parameter initialization (42).
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        embed_dim: int = EMBEDDING_DIM,
        n_known: int = N_KNOWN_CLASSES,
        prototypes_per_class: int = PROTOTYPES_PER_CLASS,
        lambda_scale: float = LOGIT_SCALE,
        lambda_compact: float = COMPACTNESS_COEFF,
        unknown_index: int = UNKNOWN_CLASS_INDEX,
        dropout_rate: float = 0.2,
        seed: int = 42,
    ) -> None:
        super().__init__()

        # ----- Validate the frozen contract ---------------------------------
        if input_dim != INPUT_DIM:
            raise ValueError(
                f"input_dim must be {INPUT_DIM} (frozen feature order "
                f"{FEATURE_NAMES}), got {input_dim}"
            )
        if embed_dim != EMBEDDING_DIM:
            raise ValueError(
                f"embed_dim must be {EMBEDDING_DIM}, got {embed_dim}"
            )
        if n_known != N_KNOWN_CLASSES:
            raise ValueError(
                f"n_known must be {N_KNOWN_CLASSES} (frozen protocol), got {n_known}"
            )
        if prototypes_per_class != PROTOTYPES_PER_CLASS:
            raise ValueError(
                f"prototypes_per_class must be {PROTOTYPES_PER_CLASS}, "
                f"got {prototypes_per_class}"
            )
        if unknown_index != UNKNOWN_CLASS_INDEX:
            raise ValueError(
                f"unknown_index must be {UNKNOWN_CLASS_INDEX} (Uploading), "
                f"got {unknown_index}"
            )
        if unknown_index >= TOTAL_MODEL_CLASSES:
            raise ValueError(
                f"unknown_index ({unknown_index}) must be < total_model_classes "
                f"({TOTAL_MODEL_CLASSES})"
            )

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.n_known = n_known
        self.prototypes_per_class = prototypes_per_class
        self.lambda_scale = float(lambda_scale)
        self.lambda_compact = float(lambda_compact)
        self.unknown_index = unknown_index
        self.dropout_rate = float(dropout_rate)
        self.seed = int(seed)

        self.total_prototypes = n_known * prototypes_per_class
        if self.total_prototypes != TOTAL_PROTOTYPES:
            # 36 prototypes for the 12 known classes; unknown index 12 gets none.
            # (A value of 39 would wrongly include the unknown class.)
            raise ValueError(
                f"total_prototypes ({self.total_prototypes}) must equal "
                f"{TOTAL_PROTOTYPES} = n_known * {prototypes_per_class}; "
                f"unknown index 12 receives no prototype."
            )

        # ----- Encoder ------------------------------------------------------
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
        )

        # ----- Prototype layer ----------------------------------------------
        # Shape (36, 32): prototypes[3*c : 3*c + 3] -> class c.
        self.prototypes = nn.Parameter(
            torch.Tensor(self.total_prototypes, embed_dim)
        )

        self._rng = torch.Generator()
        self._rng.manual_seed(seed)
        self.reset_parameters()

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def reset_parameters(self) -> None:
        """Deterministically initialize encoder + prototypes (seed 42).

        Prototypes are initialized with small random values and are later
        replaced by KMeans cluster centers during prototype initialization
        (see prototype_init.initialize_prototypes). This is only a safe
        default so the module constructs with finite values.
        """
        nn.init.kaiming_uniform_(self.encoder[0].weight, a=0.0, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.encoder[0].bias)
        nn.init.ones_(self.encoder[1].weight)
        nn.init.zeros_(self.encoder[1].bias)
        nn.init.kaiming_uniform_(self.encoder[4].weight, a=0.0, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.encoder[4].bias)
        nn.init.kaiming_uniform_(self.encoder[6].weight, a=1.0, mode="fan_in", nonlinearity="linear")
        nn.init.zeros_(self.encoder[6].bias)

        nn.init.normal_(self.prototypes, mean=0.0, std=0.1, generator=self._rng)

    # ------------------------------------------------------------------ #
    # Core interfaces
    # ------------------------------------------------------------------ #
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map input features to an L2-normalized embedding.

        Parameters
        ----------
        x : Tensor of shape (batch_size, input_dim)

        Returns
        -------
        z : Tensor of shape (batch_size, embed_dim), L2-normalized rows.
        """
        self._validate_input(x)
        embedding = self.encoder(x)
        z = F.normalize(embedding, p=2, dim=1)
        return z

    def compute_distances(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute per-class cosine distances to prototypes.

        Parameters
        ----------
        z : Tensor of shape (batch_size, embed_dim), L2-normalized embeddings.

        Returns
        -------
        D : Tensor of shape (batch_size, n_known) where D[i, c] = min over
            the 3 prototypes of class c of d(z_i, p) = 1 - z_i . p.
        """
        self._validate_embedding(z)
        self._validate_prototypes()

        prototypes_norm = F.normalize(self.prototypes, p=2, dim=1)
        cosine_sim = torch.matmul(z, prototypes_norm.t())  # (batch, total_prototypes)
        distances = 1.0 - cosine_sim                      # cosine distance

        # Reshape to (batch, n_known, prototypes_per_class) and take min per class.
        distances_reshaped = distances.view(
            -1, self.n_known, self.prototypes_per_class
        )
        D, _ = torch.min(distances_reshaped, dim=2)       # (batch, n_known)
        return D

    def compute_logits(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute classification logits from normalized embeddings.

        logits = -lambda_scale * D_c, shape (batch_size, n_known).

        Parameters
        ----------
        z : Tensor of shape (batch_size, embed_dim).

        Returns
        -------
        logits : Tensor of shape (batch_size, n_known).
        """
        D = self.compute_distances(z)
        logits = -self.lambda_scale * D
        return logits

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass.

        Parameters
        ----------
        x : Tensor of shape (batch_size, input_dim)

        Returns
        -------
        outputs : dict with keys
            'embedding'      : raw encoder output (batch, embed_dim)
            'z'              : L2-normalized embedding (batch, embed_dim)
            'distances'      : per-class distances D_c (batch, n_known)
            'logits'         : classification logits -lambda_scale * D_c (batch, n_known)
            'prototypes'     : prototype matrix (total_prototypes, embed_dim)
        """
        z = self.encode(x)
        raw_embedding = self.encoder(x)
        distances = self.compute_distances(z)
        logits = self.compute_logits(z)

        return {
            "embedding": raw_embedding,
            "z": z,
            "distances": distances,
            "logits": logits,
            "prototypes": self.prototypes,
        }

    # ------------------------------------------------------------------ #
    # Losses
    # ------------------------------------------------------------------ #
    def classification_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Cross-entropy over the 12 known classes only.

        Unknown index 12 raises ValueError -- it is never a CE target.

        Parameters
        ----------
        logits : Tensor of shape (batch_size, n_known).
        y : Tensor of shape (batch_size,), labels in 0..11.

        Returns
        -------
        loss : scalar Tensor.
        """
        self._validate_labels(y, self.n_known, "classification_loss")
        loss_fn = nn.CrossEntropyLoss()
        return loss_fn(logits, y)

    def compactness_loss(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compactness loss: mean squared distance from each normalized embedding
        to the nearest prototype of its own (known) class.

        Every sample is compared only against its own class's prototypes.
        Unknown index 12 raises ValueError.

        Parameters
        ----------
        z : Tensor of shape (batch_size, embed_dim), L2-normalized.
        y : Tensor of shape (batch_size,), labels in 0..11.

        Returns
        -------
        loss : scalar Tensor.
        """
        self._validate_labels(y, self.n_known, "compactness_loss")
        D = self.compute_distances(z)                    # (batch, n_known)
        batch_size = z.size(0)
        true_class_distances = D[torch.arange(batch_size), y]  # (batch,)
        return torch.mean(true_class_distances)

    # ------------------------------------------------------------------ #
    # Validation helpers
    # ------------------------------------------------------------------ #
    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dim() != 2:
            raise ValueError(f"x must have shape (batch, {self.input_dim}), got {tuple(x.shape)}")
        if x.size(1) != self.input_dim:
            raise ValueError(
                f"x must have {self.input_dim} features (frozen order {FEATURE_NAMES}), "
                f"got {x.size(1)}"
            )
        if not torch.isfinite(x).all():
            raise ValueError("x contains non-finite values")

    def _validate_embedding(self, z: torch.Tensor) -> None:
        if not isinstance(z, torch.Tensor):
            raise TypeError(f"z must be a torch.Tensor, got {type(z).__name__}")
        if z.dim() != 2:
            raise ValueError(f"z must have shape (batch, {self.embed_dim}), got {tuple(z.shape)}")
        if z.size(1) != self.embed_dim:
            raise ValueError(
                f"z must have {self.embed_dim} embedding dims, got {z.size(1)}"
            )
        if not torch.isfinite(z).all():
            raise ValueError("z contains non-finite values")

    def _validate_prototypes(self) -> None:
        if self.prototypes.shape != PROTOTYPE_MATRIX_SHAPE:
            raise ValueError(
                f"prototype tensor must have shape {PROTOTYPE_MATRIX_SHAPE}, "
                f"got {tuple(self.prototypes.shape)}. Do not silently reshape."
            )
        if not torch.isfinite(self.prototypes).all():
            raise ValueError("prototype tensor contains non-finite values")

    def _validate_labels(self, y: torch.Tensor, n_known: int, fn_name: str) -> None:
        """Reject labels outside the known-class domain [0, n_known - 1].

        Unknown index 12 and any negative / >= 13 labels raise ValueError.
        Labels are never silently filtered or remapped.
        """
        if not isinstance(y, torch.Tensor):
            raise TypeError(f"{fn_name}: y must be a torch.Tensor, got {type(y).__name__}")
        if y.numel() == 0:
            return
        min_label = int(y.min().item())
        max_label = int(y.max().item())
        if min_label < 0 or max_label >= n_known:
            raise ValueError(
                f"{fn_name}: labels must be known-class indices in [0, {n_known - 1}], "
                f"got min={min_label}, max={max_label}. Unknown-class label "
                f"({UNKNOWN_CLASS_INDEX}) must be excluded before calling this "
                f"loss. Do not silently filter or remap labels."
            )

    def prototype_for_class(self, class_index: int) -> torch.Tensor:
        """Return the 3 prototype rows owned by class_index (read-only view)."""
        start, end = prototype_slice_for_class(class_index)
        return self.prototypes[start:end]

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, embed_dim={self.embed_dim}, "
            f"n_known={self.n_known}, prototypes_per_class={self.prototypes_per_class}, "
            f"total_prototypes={self.total_prototypes}, unknown_index={self.unknown_index}, "
            f"lambda_scale={self.lambda_scale}, lambda_compact={self.lambda_compact}, "
            f"dropout_rate={self.dropout_rate}, seed={self.seed}"
        )


def build_model(
    input_dim: int = INPUT_DIM,
    embed_dim: int = EMBEDDING_DIM,
    n_known: int = N_KNOWN_CLASSES,
    prototypes_per_class: int = PROTOTYPES_PER_CLASS,
    lambda_scale: float = LOGIT_SCALE,
    lambda_compact: float = COMPACTNESS_COEFF,
    unknown_index: int = UNKNOWN_CLASS_INDEX,
    dropout_rate: float = 0.2,
    seed: int = SEED,
) -> DnnEdgeIIoTProtoIDS:
    """Factory that builds a DnnEdgeIIoTProtoIDS with the frozen contract."""
    return DnnEdgeIIoTProtoIDS(
        input_dim=input_dim,
        embed_dim=embed_dim,
        n_known=n_known,
        prototypes_per_class=prototypes_per_class,
        lambda_scale=lambda_scale,
        lambda_compact=lambda_compact,
        unknown_index=unknown_index,
        dropout_rate=dropout_rate,
        seed=seed,
    )
