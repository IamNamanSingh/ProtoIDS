"""
DNN-EdgeIIoT ProtoIDS implementation package (Task 6F).

A separate implementation namespace distinct from the CICIoT23 ``src/protoids``
package, adapted to the frozen 3-feature, 12-known-class DNN-EdgeIIoT protocol
verified by Task 6E.

Task 6F is implementation and synthetic testing only: no actual model
training, no real-data inference, no KMeans on real embeddings, no prototype
fitting on real data, no threshold calibration, no FAR/KRR computation, no
test-array loading.
"""

from .config import (
    INPUT_DIM,
    EMBEDDING_DIM,
    N_KNOWN_CLASSES,
    UNKNOWN_CLASS_INDEX,
    PROTOTYPES_PER_CLASS,
    TOTAL_PROTOTYPES,
    LOGIT_SCALE,
    COMPACTNESS_COEFF,
    SEED,
    FEATURE_NAMES,
    TASK6D2_PROCESSED_DIR,
    TASK6D2_SCALER_PATH,
    SCALER_N_SAMPLES_SEEN,
)
from .model import DnnEdgeIIoTProtoIDS, build_model
from .loss import classification_loss, compactness_loss, total_loss, check_label_domain
from .prototype_init import (
    initialize_prototypes_from_embeddings,
    initialize_prototypes_from_model,
)
from .dataset import (
    DnnEdgeIIoTDataset,
    PartitionSpec,
    known_train_dataset,
    known_val_dataset,
    unknown_val_dataset,
    known_train_loader,
    known_val_loader,
    unknown_val_loader,
    ACTIVE_PARTITIONS,
)
from .checkpoint import (
    CheckpointConfig,
    CheckpointCompatibilityError,
    build_default_config,
    validate_checkpoint,
    save_checkpoint,
    load_checkpoint,
)
from .train import set_seed, train_epoch, validate_known, fit, resolve_resume_state

__all__ = [
    "INPUT_DIM", "EMBEDDING_DIM", "N_KNOWN_CLASSES", "UNKNOWN_CLASS_INDEX",
    "PROTOTYPES_PER_CLASS", "TOTAL_PROTOTYPES", "LOGIT_SCALE",
    "COMPACTNESS_COEFF", "SEED", "FEATURE_NAMES",
    "TASK6D2_PROCESSED_DIR", "TASK6D2_SCALER_PATH", "SCALER_N_SAMPLES_SEEN",
    "DnnEdgeIIoTProtoIDS", "build_model",
    "classification_loss", "compactness_loss", "total_loss", "check_label_domain",
    "initialize_prototypes_from_embeddings", "initialize_prototypes_from_model",
    "DnnEdgeIIoTDataset", "PartitionSpec",
    "known_train_dataset", "known_val_dataset", "unknown_val_dataset",
    "known_train_loader", "known_val_loader", "unknown_val_loader",
    "ACTIVE_PARTITIONS",
    "CheckpointConfig", "CheckpointCompatibilityError",
    "build_default_config", "validate_checkpoint", "save_checkpoint", "load_checkpoint",
    "set_seed", "train_epoch", "validate_known", "fit", "resolve_resume_state",
]
