"""
Frozen configuration for the DNN-EdgeIIoT ProtoIDS implementation (Task 6F).

These constants encode the Task 6E verified model input/label contract and the
Task 6E training protocol design. They are deliberately NOT part of the CICIoT23
namespace; this package is a separate DNN-EdgeIIoT implementation.

All values here are first-cut proposed defaults carried forward from the
CICIoT2023 methodology (per Task 6E limitations L-2 / L-3). They are NOT
validated on DNN-EdgeIIoT and must not be silently tuned. Any departure from
these values requires explicit approval.
"""

import os

# ---------------------------------------------------------------------------
# Authoritative data location (Task 6D.2 corrected artifacts, read-only).
# ---------------------------------------------------------------------------
TASK6D2_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "..",
        "experiments", "dnn_edgeiiot_task6d2_scaler_remediation",
    )
)
TASK6D2_PROCESSED_DIR = os.path.join(TASK6D2_DIR, "processed")
TASK6D2_SCALER_DIR = os.path.join(TASK6D2_DIR, "scaler")
TASK6D2_SCALER_PATH = os.path.join(TASK6D2_SCALER_DIR, "standard_scaler.joblib")
TASK6D2_SCALER_METADATA_PATH = os.path.join(
    TASK6D2_SCALER_DIR, "scaler_metadata.json"
)

# Scaler guard value verified by Task 6E Phase 1 artifact integrity (PASS).
SCALER_N_SAMPLES_SEEN = 1_525_545

# ---------------------------------------------------------------------------
# Model input / label contract (frozen by Task 6E Phase 3).
# ---------------------------------------------------------------------------
INPUT_DIM = 3
FEATURE_NAMES = ("tcp.len", "http.content_length", "mqtt.hdrflags")
FEATURE_ORDER = ("tcp.len", "http.content_length", "mqtt.hdrflags")
ARRAY_X_DTYPE = "float32"
ARRAY_Y_DTYPE = "int64"

EMBEDDING_DIM = 32
N_KNOWN_CLASSES = 12
KNOWN_CLASS_INDICES = tuple(range(0, 12))  # 0..11
UNKNOWN_CLASS_INDEX = 12
UNKNOWN_CLASS_NAME = "Uploading"
TOTAL_MODEL_CLASSES = 13  # 12 trainable known + unknown index (not a CE output)

EXCLUDED_CLASS_INDICES = (-1,)  # MITM, Fingerprinting excluded from model
EXCLUDED_CLASS_NAMES = ("MITM", "Fingerprinting")

PROTOTYPES_PER_CLASS = 3
TOTAL_PROTOTYPES = N_KNOWN_CLASSES * PROTOTYPES_PER_CLASS  # 36
PROTOTYPE_MATRIX_SHAPE = (TOTAL_PROTOTYPES, EMBEDDING_DIM)  # (36, 32)

# Prototype row-major convention: prototypes[3*c : 3*c + 3] belong to class c.
def prototype_slice_for_class(class_index: int):
    """Return (start, end) row indices of the prototypes owned by class_index."""
    if class_index < 0 or class_index >= N_KNOWN_CLASSES:
        raise ValueError(f"class_index must be in [0, {N_KNOWN_CLASSES - 1}], got {class_index}")
    return class_index * PROTOTYPES_PER_CLASS, class_index * PROTOTYPES_PER_CLASS + PROTOTYPES_PER_CLASS

LABEL_SCALE = 16.0  # lambda_scale: logits = -16.0 * D_c
COMPACTNESS_COEFF = 0.1  # lambda_compact

# ---------------------------------------------------------------------------
# Training protocol (first-cut defaults, per Task 6E Phase 6).
# ---------------------------------------------------------------------------
SEED = 42
LEARNING_RATE = 0.001
LOGIT_SCALE = 16.0
COMPACTNESS_LAMBDA = 0.1
MAX_EPOCHS = 100
BATCH_SIZE = 256
DROPOUT_RATE = 0.2
SCHEDULER_MODE = "min"
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 10
EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_ENABLED = False  # opt-in; disabled by default per first-cut design

VALIDATION_SOURCE = "known_val only"  # known_val supervises model selection
UNKNOWN_VALIDATION_ROLE = "sanity/reporting only; never in loss"

MAX_LABEL = N_KNOWN_CLASSES - 1  # 11
VALID_TRAIN_LABELS = tuple(range(0, N_KNOWN_CLASSES))  # 0..11

# ---------------------------------------------------------------------------
# Directory layout (new, nothing under existing experiment/task dirs modified).
# ---------------------------------------------------------------------------
TASK6F_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "..",
        "experiments", "dnn_edgeiiot_task6f_implementation",
    )
)
TASK6F_CHECKPOINTS_DIR = os.path.join(TASK6F_DIR, "checkpoints")
TASK6F_LOGS_DIR = os.path.join(TASK6F_DIR, "logs")
TASK6F_PROTOTYPE_INIT_DIR = os.path.join(TASK6F_DIR, "prototype_init")
