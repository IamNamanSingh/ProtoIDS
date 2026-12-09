"""
Task 6G — Controlled baseline training run for DNN-EdgeIIoT ProtoIDS.

Executes exactly ONE training run:

1. Builds the DnnEdgeIIoTProtoIDS model (frozen Task 6F contract, seed 42).
2. Encodes all known-train samples with the initialized encoder (eval mode,
   no grad), in batches.
3. Initializes 36 prototypes via KMeans k=3 per known class on known-train
   embeddings only (seed 42, sklearn KMeans init='k-means++', n_init=10).
4. Assigns KMeans cluster centers to model.prototypes.data.
5. Calls train.fit() on known_train (1,525,545 rows) with known_val
   (326,901 rows) validation, max 100 epochs, Adam(lr=0.001),
   ReduceLROnPlateau(min, factor=0.5, patience=10), loss = CE + 0.1*compactness.
6. Saves best_model.pth (best known-val loss) and latest_checkpoint.pth
   (final epoch state) under checkpoints/.

Safety boundaries (all respected, read-only on source data):
- Training on known_train only (labels 0..11). Unknown index 12 never enters
  the supervised loss (raises ValueError if it does).
- Validation on known_val only. unknown_val is never loaded.
- Test arrays are never opened.
- No threshold calibration. No open-set evaluation. No test-set access.
- No hyperparameter tuning — all values are frozen Task 6F contract constants.
- Checkpoint overwrite protection: existing best_model.pth blocks re-run.
- All Task 5*, Task 6A-6F, and CICIoT23 files are read-only.

Outputs under experiments/dnn_edgeiiot_task6g_baseline_seed42/:
  checkpoints/best_model.pth
  checkpoints/latest_checkpoint.pth
  logs/training_log.txt
  prototype_init/initial_prototypes.npy + metadata
  verification/training_run.json (+ hash manifest)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

REPO_ROOT = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# ---- Directories (Task 6G experiment tree, nothing existing is modified) ----
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 6G baseline training run")
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Experiment directory (default: experiments/dnn_edgeiiot_task6g_baseline_seed42)",
    )
    return parser.parse_args()


def resolve_experiment_dir(cli_dir: str | None) -> str:
    """Resolve the experiment directory: CLI arg > env var > default."""
    env_dir = os.environ.get("TASK6G_EXPERIMENT_DIR")
    if cli_dir is not None:
        return os.path.abspath(cli_dir)
    if env_dir is not None:
        return os.path.abspath(env_dir)
    return os.path.join(REPO_ROOT, "experiments", "dnn_edgeiiot_task6g_baseline_seed42")


_ARGS = parse_args()
TASK6G_DIR = resolve_experiment_dir(_ARGS.experiment_dir)
SCRIPTS_DIR = os.path.join(TASK6G_DIR, "scripts")
CHECKPOINTS_DIR = os.path.join(TASK6G_DIR, "checkpoints")
LOGS_DIR = os.path.join(TASK6G_DIR, "logs")
PROTOTYPE_INIT_DIR = os.path.join(TASK6G_DIR, "prototype_init")
VERIFICATION_DIR = os.path.join(TASK6G_DIR, "verification")
PROGRESS_REPORT_DIR = os.path.join(TASK6G_DIR, "progress_reports")
for d in (CHECKPOINTS_DIR, LOGS_DIR, PROTOTYPE_INIT_DIR, VERIFICATION_DIR, PROGRESS_REPORT_DIR):
    os.makedirs(d, exist_ok=True)

LOG_PATH = os.path.join(LOGS_DIR, "training_log.txt")

# ---- Frozen Task 6F contract (imported, not redefined) ----
from protoids.dnn_edgeiiot.config import (
    BATCH_SIZE,
    COMPACTNESS_LAMBDA,
    EMBEDDING_DIM,
    LEARNING_RATE,
    LOGIT_SCALE,
    MAX_EPOCHS,
    N_KNOWN_CLASSES,
    PROTOTYPES_PER_CLASS,
    SEED,
    TASK6D2_PROCESSED_DIR,
    TOTAL_PROTOTYPES,
    UNKNOWN_CLASS_INDEX,
)
from protoids.dnn_edgeiiot.checkpoint import (
    build_default_config,
    save_checkpoint,
    save_checkpoint_atomic,
    best_checkpoint_path,
)
from protoids.dnn_edgeiiot.dataset import (
    known_train_loader,
    known_val_loader,
)
from protoids.dnn_edgeiiot.model import build_model
from protoids.dnn_edgeiiot.prototype_init import (
    initialize_prototypes_from_embeddings,
)
from protoids.dnn_edgeiiot.train import fit, set_seed
from protoids.dnn_edgeiiot.progress_report import ProgressReporter


def log(msg: str) -> None:
    """Print to stdout and append to the training log file."""
    ts = datetime.now(timezone.utc).isoformat()
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    overall_start = time.time()
    log("=" * 72)
    log("Task 6G — DNN-EdgeIIoT ProtoIDS baseline training run")
    log(f"Seed: {SEED} | Max epochs: {MAX_EPOCHS} | Batch size: {BATCH_SIZE}")
    log(f"LR: {LEARNING_RATE} | Compactness lambda: {COMPACTNESS_LAMBDA}")
    log(f"Logit scale: {LOGIT_SCALE}")
    log(f"Data source (read-only): {TASK6D2_PROCESSED_DIR}")
    log(f"Checkpoints dir: {CHECKPOINTS_DIR}")
    log("=" * 72)

    # ---- Overwrite protection: refuse if best_model.pth already exists ----
    best_model_path = best_checkpoint_path(CHECKPOINTS_DIR)
    latest_path = os.path.join(CHECKPOINTS_DIR, "latest_checkpoint.pth")
    if os.path.isfile(best_model_path):
        log(f"ABORT: {best_model_path} already exists — will not overwrite.")
        log("Run is not re-executable without explicit removal of existing checkpoints.")
        return 2
    if os.path.isfile(latest_path):
        log(f"ABORT: {latest_path} already exists — will not overwrite.")
        return 2

    # ---- Deterministic seed ----
    set_seed(SEED)
    log(f"Seed set to {SEED} (Python, NumPy, PyTorch CPU).")

    # ---- Build model (frozen contract, deterministic init seed 42) ----
    model = build_model()
    log(
        f"Model built: input_dim=3, embed_dim=32, n_known=12, "
        f"prototypes={TOTAL_PROTOTYPES}, unknown_index={UNKNOWN_CLASS_INDEX}"
    )

    # ---- Load known-train arrays for prototype initialization ----
    X_path = os.path.join(TASK6D2_PROCESSED_DIR, "X_known_train.npy")
    y_path = os.path.join(TASK6D2_PROCESSED_DIR, "y_known_train.npy")
    log(f"Loading known-train arrays: {X_path}")
    X_train = np.load(X_path)  # full load (≈18 MB float32), needed for encoding
    y_train = np.load(y_path)
    log(f"  X_train shape={tuple(X_train.shape)} dtype={X_train.dtype}")
    log(f"  y_train shape={tuple(y_train.shape)} dtype={y_train.dtype}")
    log(f"  y min={int(y_train.min())} max={int(y_train.max())} "
        f"unique={sorted(int(u) for u in np.unique(y_train))}")

    # ---- Encode known-train embeddings (encoder eval mode, no grad) ----
    log("Encoding known-train embeddings with initialized encoder (batch 10000)...")
    encode_start = time.time()
    model.eval()
    device = next(model.parameters()).device
    batch_size = 10000
    embeddings_list = []
    with torch.no_grad():
        for start in range(0, X_train.shape[0], batch_size):
            end = min(start + batch_size, X_train.shape[0])
            xb = torch.as_tensor(
                X_train[start:end], dtype=torch.float32, device=device
            )
            zb = model.encode(xb)
            embeddings_list.append(zb.cpu().numpy())
    embeddings = np.concatenate(embeddings_list, axis=0).astype(np.float32, copy=False)
    encode_elapsed = time.time() - encode_start
    log(f"  Embeddings shape={tuple(embeddings.shape)} encoded in {encode_elapsed:.1f}s")
    log(f"  Finite: {bool(np.isfinite(embeddings).all())}")

    # ---- KMeans prototype initialization (k=3/class, known-train only) ----
    log("Running KMeans k=3 per known class on known-train embeddings (seed 42)...")
    kmeans_start = time.time()
    prototypes = initialize_prototypes_from_embeddings(
        embeddings, y_train, seed=SEED
    )
    kmeans_elapsed = time.time() - kmeans_start
    log(f"  Prototypes shape={tuple(prototypes.shape)} in {kmeans_elapsed:.1f}s")
    log(f"  Finite: {bool(np.isfinite(prototypes).all())}")
    log(f"  Class-major convention: prototypes[3c:3c+3] -> class c (c in 0..11)")

    # ---- Assign initialized prototypes to model ----
    model.prototypes.data = torch.from_numpy(prototypes).to(device)
    log("KMeans cluster centers assigned to model.prototypes.data.")

    # ---- Save initial prototypes for provenance ----
    init_proto_path = os.path.join(PROTOTYPE_INIT_DIR, "initial_prototypes.npy")
    np.save(init_proto_path, prototypes)
    log(f"Initial prototypes saved to {init_proto_path}")

    init_meta = {
        "task": "Task 6G — prototype initialization",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": "KMeans k=3 per known class on known-train embeddings",
        "sklearn_kmeans": "init='k-means++', n_init=10, random_state=42",
        "seed": SEED,
        "source_partition": "known_train",
        "source_rows": int(X_train.shape[0]),
        "embedding_shape": list(embeddings.shape),
        "prototype_shape": list(prototypes.shape),
        "prototype_dtype": str(prototypes.dtype),
        "all_finite": bool(np.isfinite(prototypes).all()),
        "class_major_convention": "prototypes[3c:3c+3] -> class c",
        "n_known_classes": N_KNOWN_CLASSES,
        "prototypes_per_class": PROTOTYPES_PER_CLASS,
        "total_prototypes": TOTAL_PROTOTYPES,
        "unknown_index": UNKNOWN_CLASS_INDEX,
        "encoder_init_seed": SEED,
    }
    with open(os.path.join(PROTOTYPE_INIT_DIR, "prototype_init_metadata.json"), "w") as f:
        json.dump(init_meta, f, indent=2)

    # ---- Build DataLoaders (known_train / known_val only) ----
    log("Building DataLoaders: known_train (shuffle=True), known_val (shuffle=False)...")
    train_loader = known_train_loader(
        arrays_dir=TASK6D2_PROCESSED_DIR,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = known_val_loader(
        arrays_dir=TASK6D2_PROCESSED_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    log(f"  known_train: {len(train_loader.dataset)} samples, "
        f"{len(train_loader)} batches")
    log(f"  known_val:   {len(val_loader.dataset)} samples, {len(val_loader)} batches")

    # ---- Optimizer + scheduler (frozen contract) ----
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    config = build_default_config()
    log(f"Optimizer: Adam(lr={LEARNING_RATE})")
    log(f"Scheduler: ReduceLROnPlateau(mode=min, factor=0.5, patience=10)")
    log(f"Loss: CE + {COMPACTNESS_LAMBDA} * compactness (known classes 0..11 only)")

    # ---- Progress reporting setup (Task 6G-T) ----
    progress_report_dir = os.path.join(TASK6G_DIR, "progress_reports")
    progress_reporter = ProgressReporter(
        report_dir=progress_report_dir,
        report_every=10,
        max_epochs=MAX_EPOCHS,
    )
    log(f"Progress reports will be written to: {progress_report_dir}")

    # ---- Training run ----
    log("Starting train.fit(...) — known_train only, known_val validation, max 100 epochs.")
    log("Early stopping: DISABLED. Best checkpoint on known-val loss only.")
    log("Progress report after every 10 completed epochs.")
    train_start = time.time()
    history = fit(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=MAX_EPOCHS,
        learning_rate=LEARNING_RATE,
        lambda_compact=COMPACTNESS_LAMBDA,
        checkpoint_dir=CHECKPOINTS_DIR,
        start_epoch=0,
        best_val_loss=math.inf,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        save_every_epoch=False,
        verbose=True,
        early_stopping_enabled=False,
        progress_reporter=progress_reporter,
    )
    train_elapsed = time.time() - train_start
    log(f"Training completed in {train_elapsed:.1f}s ({train_elapsed/60:.1f} min).")

    # ---- Post-training summary (written defensively: metadata is produced
    #      even if later post-training steps such as hashing or prototype
    #      saving fail; never fabricate metadata for a run that did not occur).
    n_epochs_completed = len(history["epochs"])
    last_epoch = history["epochs"][-1] if history["epochs"] else -1
    best_val_loss = float(min(history["val_loss"])) if history["val_loss"] else math.inf
    best_epoch = int(history["epochs"][int(np.argmin(history["val_loss"]))]) \
        if history["val_loss"] else -1

    log(f"Epochs completed: {n_epochs_completed} (last epoch index: {last_epoch})")
    log(f"Best val_loss: {best_val_loss:.6f} at epoch {best_epoch}")
    log(f"Latest checkpoint saved by fit() during training: {latest_path}")
    log(f"Best checkpoint saved by fit() during training: {best_model_path}")

    # ---- Save final prototypes after training ----
    final_proto_path = os.path.join(CHECKPOINTS_DIR, "final_prototypes.npy")
    final_protos = model.prototypes.detach().cpu().numpy().astype(np.float32, copy=False)
    np.save(final_proto_path, final_protos)
    log(f"Final (post-training) prototypes saved: {final_proto_path}")

    # ---- Hash manifest for all outputs ----
    manifest = {}
    for rel in [
        os.path.join("checkpoints", "best_model.pth"),
        os.path.join("checkpoints", "latest_checkpoint.pth"),
        os.path.join("prototype_init", "initial_prototypes.npy"),
        os.path.join("checkpoints", "final_prototypes.npy"),
    ]:
        abs_path = os.path.join(TASK6G_DIR, rel)
        if os.path.isfile(abs_path):
            manifest[rel] = sha256_file(abs_path)
    manifest_path = os.path.join(VERIFICATION_DIR, "output_hashes.json")
    with open(manifest_path, "w") as f:
        json.dump({"task": "Task 6G — baseline training run outputs",
                   "generated_utc": datetime.now(timezone.utc).isoformat(),
                   "hashes": manifest}, f, indent=2)
    log(f"Output hash manifest written: {manifest_path}")

    # ---- Training run summary JSON ----
    overall_elapsed = time.time() - overall_start
    run_summary = {
        "task": "Task 6G — DNN-EdgeIIoT ProtoIDS baseline training run",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "epochs_completed": n_epochs_completed,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "compactness_lambda": COMPACTNESS_LAMBDA,
        "logit_scale": LOGIT_SCALE,
        "early_stopping_enabled": False,
        "train_rows": int(X_train.shape[0]),
        "val_rows": len(val_loader.dataset),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "last_epoch": last_epoch,
        "train_elapsed_seconds": train_elapsed,
        "overall_elapsed_seconds": overall_elapsed,
        "data_source": TASK6D2_PROCESSED_DIR,
        "checkpoints_dir": CHECKPOINTS_DIR,
        "best_model_path": best_model_path,
        "latest_checkpoint_path": latest_path,
        "initial_prototypes_path": init_proto_path,
        "final_prototypes_path": final_proto_path,
        "final_train_loss": float(history["train_loss"][-1]) if history["train_loss"] else None,
        "final_val_loss": float(history["val_loss"][-1]) if history["val_loss"] else None,
        "final_val_known_accuracy": float(history["val_known_accuracy"][-1]) if history["val_known_accuracy"] else None,
    }
    with open(os.path.join(VERIFICATION_DIR, "training_run.json"), "w") as f:
        json.dump(run_summary, f, indent=2)

    log("=" * 72)
    log("Task 6G baseline training run COMPLETE.")
    log(f"Best val_loss: {best_val_loss:.6f} (epoch {best_epoch})")
    log(f"Final val known accuracy: {run_summary['final_val_known_accuracy']:.4f}")
    log(f"Total elapsed: {overall_elapsed:.1f}s ({overall_elapsed/60:.1f} min)")
    log("NO test-set arrays were opened. NO unknown validation was used in loss.")
    log("STOPPED — awaiting explicit user approval before Task 6H/6I or any")
    log("unknown-validation / threshold / test-set work.")
    log("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())

