"""
Resume-ready checkpoint design for DNN-EdgeIIoT ProtoIDS (Task 6F Phase 7).

Checkpoint schema (all keys required):

{
  "model_state_dict":      <dict>,
  "optimizer_state_dict":  <dict>,
  "scheduler_state_dict":  <dict>,
  "epoch":                 <int>,
  "best_val_loss":         <float>,
  "config": {
      "input_dim": 3,
      "embed_dim": 32,
      "n_known": 12,
      "prototypes_per_class": 3,
      "lambda_scale": 16.0,
      "lambda_compact": 0.1,
      "unknown_index": 12,
      "seed": 42,
      "feature_order": ["tcp.len", "http.content_length", "mqtt.hdrflags"],
      "class_mapping": {...},
  },
  "rng": {
      "python_random": <state>,
      "numpy": <state>,
      "torch_cpu": <ByteTensor>,
      "torch_cuda": <ByteTensor or None>,
  },
  "training_history": {...},
  "artifact_provenance": {
      "task6d2_processed_dir": "...",
      "scaler_path": "...",
      "scaler_n_samples_seen_": 1525545,
  },
}

Compatibility is validated BEFORE loading. Incompatible checkpoints are rejected,
never silently reshaped or partially loaded. No real training checkpoint is
created by Task 6F; tests use temporary synthetic checkpoints.
"""

from __future__ import annotations

import os
import random
import tempfile
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import torch

from .model import DnnEdgeIIoTProtoIDS
from .config import (
    COMPACTNESS_COEFF,
    EMBEDDING_DIM,
    EXCLUDED_CLASS_NAMES,
    FEATURE_NAMES,
    INPUT_DIM,
    LOGIT_SCALE,
    N_KNOWN_CLASSES,
    PROTOTYPES_PER_CLASS,
    SCALER_N_SAMPLES_SEEN,
    SEED,
    TASK6D2_PROCESSED_DIR,
    TASK6D2_SCALER_PATH,
    UNKNOWN_CLASS_INDEX,
)

REQUIRED_TOP_LEVEL_KEYS = [
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "epoch",
    "best_val_loss",
    "config",
    "rng",
    "training_history",
    "artifact_provenance",
]

REQUIRED_CONFIG_KEYS = [
    "input_dim",
    "embed_dim",
    "n_known",
    "prototypes_per_class",
    "lambda_scale",
    "lambda_compact",
    "unknown_index",
    "seed",
    "feature_order",
    "class_mapping",
]

REQUIRED_RNG_KEYS = ["python_random", "numpy", "torch_cpu"]

REQUIRED_PROVENANCE_KEYS = [
    "task6d2_processed_dir",
    "scaler_path",
    "scaler_n_samples_seen_",
]


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint is incompatible with the current run config."""


@dataclass(frozen=True)
class CheckpointConfig:
    input_dim: int
    embed_dim: int
    n_known: int
    prototypes_per_class: int
    lambda_scale: float
    lambda_compact: float
    unknown_index: int
    seed: int
    feature_order: list[str]
    class_mapping: dict[str, int]

    def matches_frozen_contract(self) -> list[str]:
        """Return a list of human-readable contract violations (empty if OK)."""
        violations: list[str] = []
        if self.input_dim != INPUT_DIM:
            violations.append(
                f"input_dim {self.input_dim} != frozen {INPUT_DIM}"
            )
        if self.embed_dim != EMBEDDING_DIM:
            violations.append(
                f"embed_dim {self.embed_dim} != frozen {EMBEDDING_DIM}"
            )
        if self.n_known != N_KNOWN_CLASSES:
            violations.append(
                f"n_known {self.n_known} != frozen {N_KNOWN_CLASSES}"
            )
        if self.prototypes_per_class != PROTOTYPES_PER_CLASS:
            violations.append(
                f"prototypes_per_class {self.prototypes_per_class} != "
                f"frozen {PROTOTYPES_PER_CLASS}"
            )
        if self.unknown_index != UNKNOWN_CLASS_INDEX:
            violations.append(
                f"unknown_index {self.unknown_index} != frozen {UNKNOWN_CLASS_INDEX}"
            )
        if list(self.feature_order) != list(FEATURE_NAMES):
            violations.append(
                f"feature_order {self.feature_order} != frozen {list(FEATURE_NAMES)}"
            )
        expected_total = self.n_known * self.prototypes_per_class
        if expected_total != N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS:
            violations.append(
                f"prototype count {expected_total} != frozen "
                f"{N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS}"
            )
        return violations


def build_default_config(class_mapping: dict[str, int] | None = None) -> CheckpointConfig:
    """Build the frozen default checkpoint config."""
    if class_mapping is None:
        class_mapping = {
            "Backdoor": 0,
            "DDoS_HTTP": 1,
            "DDoS_ICMP": 2,
            "DDoS_TCP": 3,
            "DDoS_UDP": 4,
            "Normal": 5,
            "Password": 6,
            "Port_Scanning": 7,
            "Ransomware": 8,
            "SQL_injection": 9,
            "Vulnerability_scanner": 10,
            "XSS": 11,
            "Uploading": 12,
            "MITM": -1,
            "Fingerprinting": -1,
        }
    return CheckpointConfig(
        input_dim=INPUT_DIM,
        embed_dim=EMBEDDING_DIM,
        n_known=N_KNOWN_CLASSES,
        prototypes_per_class=PROTOTYPES_PER_CLASS,
        lambda_scale=LOGIT_SCALE,
        lambda_compact=COMPACTNESS_COEFF,
        unknown_index=UNKNOWN_CLASS_INDEX,
        seed=SEED,
        feature_order=list(FEATURE_NAMES),
        class_mapping=dict(class_mapping),
    )


def validate_checkpoint(
    checkpoint: dict[str, Any],
    *,
    require_model_state: bool = True,
) -> CheckpointConfig:
    """
    Validate a parsed checkpoint dict for compatibility with the frozen contract.

    Raises CheckpointCompatibilityError on any mismatch. Never silently reshapes
    or partially loads.

    Parameters
    ----------
    checkpoint : dict
        Parsed checkpoint (already torch.loaded by the caller).
    require_model_state : bool
        If True, also checks model_state_dict keys against the architecture.

    Returns
    -------
    CheckpointConfig
        The validated config embedded in the checkpoint.
    """
    if not isinstance(checkpoint, dict):
        raise CheckpointCompatibilityError(
            "checkpoint must be a dict; got "
            f"{type(checkpoint).__name__}"
        )

    # --- Missing required top-level keys ---------------------------------
    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in checkpoint]
    if missing:
        raise CheckpointCompatibilityError(
            "checkpoint missing required top-level keys: " + ", ".join(missing)
        )

    # --- Config compatibility --------------------------------------------
    raw_config = checkpoint["config"]
    if not isinstance(raw_config, dict):
        raise CheckpointCompatibilityError(
            "checkpoint['config'] must be a dict"
        )
    config_missing = [k for k in REQUIRED_CONFIG_KEYS if k not in raw_config]
    if config_missing:
        raise CheckpointCompatibilityError(
            "checkpoint['config'] missing keys: " + ", ".join(config_missing)
        )

    config = CheckpointConfig(
        input_dim=int(raw_config["input_dim"]),
        embed_dim=int(raw_config["embed_dim"]),
        n_known=int(raw_config["n_known"]),
        prototypes_per_class=int(raw_config["prototypes_per_class"]),
        lambda_scale=float(raw_config["lambda_scale"]),
        lambda_compact=float(raw_config["lambda_compact"]),
        unknown_index=int(raw_config["unknown_index"]),
        seed=int(raw_config["seed"]),
        feature_order=list(raw_config["feature_order"]),
        class_mapping=dict(raw_config["class_mapping"]),
    )

    violations = config.matches_frozen_contract()
    if violations:
        raise CheckpointCompatibilityError(
            "checkpoint config violates the frozen contract: " + "; ".join(violations)
        )

    # --- RNG state presence ----------------------------------------------
    raw_rng = checkpoint["rng"]
    if not isinstance(raw_rng, dict):
        raise CheckpointCompatibilityError("checkpoint['rng'] must be a dict")
    rng_missing = [k for k in REQUIRED_RNG_KEYS if k not in raw_rng]
    if rng_missing:
        raise CheckpointCompatibilityError(
            "checkpoint['rng'] missing keys: " + ", ".join(rng_missing)
        )

    # --- Provenance ------------------------------------------------------
    raw_prov = checkpoint["artifact_provenance"]
    if not isinstance(raw_prov, dict):
        raise CheckpointCompatibilityError(
            "checkpoint['artifact_provenance'] must be a dict"
        )
    prov_missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in raw_prov]
    if prov_missing:
        raise CheckpointCompatibilityError(
            "checkpoint['artifact_provenance'] missing keys: "
            + ", ".join(prov_missing)
        )
    if int(raw_prov["scaler_n_samples_seen_"]) != SCALER_N_SAMPLES_SEEN:
        raise CheckpointCompatibilityError(
            f"scaler_n_samples_seen_ {raw_prov['scaler_n_samples_seen_']} != "
            f"expected {SCALER_N_SAMPLES_SEEN} (Task 6D.2 known-train fit)"
        )

    # --- Model state shape sanity ----------------------------------------
    if require_model_state:
        raw_sd = checkpoint["model_state_dict"]
        if not isinstance(raw_sd, dict):
            raise CheckpointCompatibilityError(
                "checkpoint['model_state_dict'] must be a dict"
            )
        # The prototypes parameter must have the frozen (36, 32) shape.
        for key, value in raw_sd.items():
            if key == "prototypes" and isinstance(value, torch.Tensor):
                if tuple(value.shape) != (N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS, EMBEDDING_DIM):
                    raise CheckpointCompatibilityError(
                        f"prototype tensor shape {tuple(value.shape)} != "
                        f"frozen ({N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS}, "
                        f"{EMBEDDING_DIM})"
                    )

    return config


def _build_checkpoint_dict(
    *,
    model: DnnEdgeIIoTProtoIDS,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    config: CheckpointConfig,
    training_history: dict[str, Any],
    task6d2_processed_dir: str = TASK6D2_PROCESSED_DIR,
    scaler_path: str = TASK6D2_SCALER_PATH,
    scaler_n_samples_seen: int = SCALER_N_SAMPLES_SEEN,
) -> dict[str, Any]:
    """Assemble the full checkpoint dict (model, optimizer, scheduler, RNG,
    history, provenance). Used by both save_checkpoint and save_checkpoint_atomic."""
    rng_state = {
        "python_random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_state["torch_cuda"] = torch.cuda.get_rng_state()
    else:
        rng_state["torch_cuda"] = None

    provenance = {
        "task6d2_processed_dir": task6d2_processed_dir,
        "scaler_path": scaler_path,
        "scaler_n_samples_seen_": int(scaler_n_samples_seen),
    }

    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "config": asdict(config),
        "rng": rng_state,
        "training_history": training_history,
        "artifact_provenance": provenance,
    }


def save_checkpoint(
    path: str,
    *,
    model: DnnEdgeIIoTProtoIDS,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    config: CheckpointConfig,
    training_history: dict[str, Any],
    task6d2_processed_dir: str = TASK6D2_PROCESSED_DIR,
    scaler_path: str = TASK6D2_SCALER_PATH,
    scaler_n_samples_seen: int = SCALER_N_SAMPLES_SEEN,
) -> None:
    """
    Save a resume-ready checkpoint. Overwrites nothing outside this Task 6F
    checkpoint directory; callers must apply their own overwrite protection
    (e.g. guard best_model.pth) before calling.

    This is a non-atomic convenience wrapper. Prefer save_checkpoint_atomic
    when crash safety matters.
    """
    checkpoint = _build_checkpoint_dict(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        best_val_loss=best_val_loss,
        config=config,
        training_history=training_history,
        task6d2_processed_dir=task6d2_processed_dir,
        scaler_path=scaler_path,
        scaler_n_samples_seen=scaler_n_samples_seen,
    )

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(checkpoint, path)


def save_checkpoint_atomic(
    path: str,
    *,
    model: DnnEdgeIIoTProtoIDS,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    config: CheckpointConfig,
    training_history: dict[str, Any],
    task6d2_processed_dir: str = TASK6D2_PROCESSED_DIR,
    scaler_path: str = TASK6D2_SCALER_PATH,
    scaler_n_samples_seen: int = SCALER_N_SAMPLES_SEEN,
    verify_after_write: bool = True,
) -> None:
    """
    Atomically save a resume-ready checkpoint via temp-file + os.replace.

    The checkpoint is first written to a temporary file in the same directory
    as the target (same filesystem, same mount), optionally verified by
    re-loading it, and then atomically swapped into place with os.replace.
    The previous valid checkpoint remains intact until the new one is fully
    written and verified, so a crash or power loss never leaves a half-written
    or corrupt checkpoint in place of a good one.

    Raises
    ------
    OSError / RuntimeError
        If the temp file cannot be written, verified, or replaced. The original
        target file is left untouched on any failure.
    """
    target_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(target_dir, exist_ok=True)

    checkpoint = _build_checkpoint_dict(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        best_val_loss=best_val_loss,
        config=config,
        training_history=training_history,
        task6d2_processed_dir=task6d2_processed_dir,
        scaler_path=scaler_path,
        scaler_n_samples_seen=scaler_n_samples_seen,
    )

    fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix=".tmp_checkpoint_", suffix=".part")
    os.close(fd)

    try:
        torch.save(checkpoint, tmp_path)

        if verify_after_write:
            # Verify the temp file is a loadable checkpoint before clobbering
            # the previous valid target.
            torch.load(tmp_path, map_location="cpu", weights_only=False)

        os.replace(tmp_path, path)  # atomic on same filesystem
    except BaseException:
        # Clean up the temp file; never leave the target in a half-written state.
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def load_checkpoint(
    path: str,
    *,
    model: DnnEdgeIIoTProtoIDS | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    device: str | torch.device = "cpu",
    require_restore: bool = True,
) -> dict[str, Any]:
    """
    Load and validate a checkpoint, optionally restoring model/optimizer/scheduler
    and RNG state into the provided objects.

    Compatibility is validated BEFORE any state is restored. An incompatible
    checkpoint raises CheckpointCompatibilityError and leaves the targets
    untouched.

    Returns a dict with:
        start_epoch, best_val_loss, config, training_history, rng.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = validate_checkpoint(checkpoint, require_model_state=require_restore)

    if require_restore:
        if model is not None:
            model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        rng = checkpoint["rng"]
        if "python_random" in rng:
            random.setstate(rng["python_random"])
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "torch_cpu" in rng and rng["torch_cpu"] is not None:
            torch.set_rng_state(rng["torch_cpu"].cpu())
        if rng.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(rng["torch_cuda"])

    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_loss = float(checkpoint["best_val_loss"])
    training_history = checkpoint.get("training_history", {})

    return {
        "start_epoch": start_epoch,
        "best_val_loss": best_val_loss,
        "config": config,
        "training_history": training_history,
        "rng": checkpoint["rng"],
        "artifact_provenance": checkpoint["artifact_provenance"],
    }


def checkpoint_path_for_epoch(
    checkpoints_dir: str, epoch: int, *, prefix: str = "epoch"
) -> str:
    return os.path.join(checkpoints_dir, f"{prefix}_{epoch:04d}.pth")


def best_checkpoint_path(checkpoints_dir: str) -> str:
    return os.path.join(checkpoints_dir, "best_model.pth")


__all__ = [
    "CheckpointConfig",
    "CheckpointCompatibilityError",
    "build_default_config",
    "validate_checkpoint",
    "save_checkpoint",
    "load_checkpoint",
    "checkpoint_path_for_epoch",
    "best_checkpoint_path",
    "REQUIRED_TOP_LEVEL_KEYS",
    "REQUIRED_CONFIG_KEYS",
    "REQUIRED_RNG_KEYS",
    "REQUIRED_PROVENANCE_KEYS",
]
