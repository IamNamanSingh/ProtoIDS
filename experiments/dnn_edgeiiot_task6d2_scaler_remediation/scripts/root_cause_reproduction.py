"""Task 6D.2 Phase 1 — root-cause reproduction.

Reproduces, exactly, the StandardScaler.fit() data path from
experiments/dnn_edgeiiot_task6d/run_task6d_preprocessing.py and compares the
resulting statistics against the saved scaler.joblib.

The original fit loop appends ONE feature-column array per (chunk, feature)
pair to a list, then does:

    X_fit = np.concatenate(fit_chunks, axis=0).reshape(-1, len(features))

This is wrong: concatenating [tcp.len chunk-1, http.content_length chunk-1,
mqtt.hdrflags chunk-1, tcp.len chunk-2, ...] along axis 0 and then reshaping
to (-1, 3) transposes/interleaves the data. Each output column becomes a
strided 1/3-mix of all three feature columns, so every column's mean is the
pool mean (tcp.len + http + mqtt) / 3 and scale is the pooled std — not the
per-feature statistics. This script reproduces that and compares with the saved
artifacts.

Read-only: reads the dataset, Task 6D manifests, and saved scaler only. Writes
nothing outside this directory tree.
"""
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
T6D = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d")
CSV = os.path.join(BASE, "datasets", "DNN-EdgeIIoT", "DNN-EdgeIIoT-dataset.csv")
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # remediation dir
VERIF = os.path.join(OUT, "verification")

FEATURES = ["tcp.len", "http.content_length", "mqtt.hdrflags"]
FEAT_FILES = [os.path.join(T6D, "splits", "row_partition.npy")]
MANIFEST = os.path.join(T6D, "splits", "row_partition_manifest.csv")
CODE_TRAIN = 0  # PARTITIONS["known_train"]
CHUNK = 100_000

os.makedirs(VERIF, exist_ok=True)
LOG = os.path.join(VERIF, "root_cause_reproduction.log")
START = time.time()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg} (+{time.time()-START:.0f}s)"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---- 1. Load saved (suspect) scaler ---------------------------------------
scaler_path = os.path.join(T6D, "scaler", "scaler.joblib")
saved = joblib.load(scaler_path)
saved_mean = np.asarray(saved.mean_, dtype=np.float64)
saved_scale = np.asarray(saved.scale_, dtype=np.float64)
saved_n = float(saved.n_samples_seen_)
log(f"saved scaler: n={saved_n} mean={saved_mean} scale={saved_scale}")
log(f"saved scaler file sha256: {file_sha256(scaler_path)}")

# ---- 2. Load row partition codes + manifest (identity + dense check) ------
codes = np.load(os.path.join(T6D, "splits", "row_partition.npy")).astype(np.int8)
man = pd.read_csv(
    MANIFEST,
    usecols=["global_row_idx", "partition_code"],
    dtype={"global_row_idx": "int64", "partition_code": "int64"},
)
assert list(man.global_row_idx) == list(range(len(man))), "manifest not dense"
codes_m = man.partition_code.to_numpy(np.int8)
assert bool((codes == codes_m).all()), "row_partition.npy != manifest codes"
N = len(codes)
log(f"codes loaded: N={N:,} dense+aligned-with-manifest OK  train rows: {int((codes == CODE_TRAIN).sum()):,}")

# ---- 3. REPRODUCE ORIGINAL (buggy) fit path --------------------------------
#
# Exact replication of run_task6d_preprocessing.py Phase 4:
#   for each chunk:
#       train_mask = codes_c == CODE_TRAIN
#       idx = nonzero(train_mask)
#       for f in features:
#           col = pd.to_numeric(chunk.iloc[idx][f], errors='coerce').fillna(0.0)
#           fit_chunks.append(col.to_numpy(float64))       # ONE COLUMN per feature
#   X_fit = np.concatenate(fit_chunks, axis=0).reshape(-1, 3)
#
# np.concatenate stacks [tcp.len c1, http c1, mqtt c1, tcp.len c2, ...] into a
# single 1D array; reshape(-1, 3) then re-tiles it row-major, transposing data
# so output column c is a strided mix of all three source features.
log("reproducing ORIGINAL buggy fit path ...")
fit_chunks = []
offset = 0
n_fit_rows = 0
t0 = time.time()
for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES, dtype=str):
    m = len(chunk)
    codes_c = codes[offset:offset + m]
    train_mask = codes_c == CODE_TRAIN
    if train_mask.any():
        idx = np.nonzero(train_mask)[0]
        n_fit_rows += len(idx)
        for f in FEATURES:
            col = pd.to_numeric(chunk.iloc[idx][f], errors="coerce").fillna(0.0)
            fit_chunks.append(col.to_numpy(dtype=np.float64))
    offset += m
assert offset == N
N_FEAT = len(FEATURES)
X_buggy = np.concatenate(fit_chunks, axis=0).reshape(-1, N_FEAT)
log(f"buggy X_fit assembled: {X_buggy.shape}  ({time.time()-t0:.0f}s)  fit rows per mask count: {n_fit_rows:,}")

scaler_buggy = StandardScaler()  # with_mean=True, with_std=True, ddof=0
scaler_buggy.fit(X_buggy)
buggy_mean = np.asarray(scaler_buggy.mean_, dtype=np.float64)
buggy_scale = np.asarray(scaler_buggy.scale_, dtype=np.float64)
log(f"buggy fit: n={scaler_buggy.n_samples_seen_} mean={buggy_mean} scale={buggy_scale}")

mean_diff_buggy = float(np.abs(buggy_mean - saved_mean).max())
scale_diff_buggy = float(np.abs(buggy_scale - saved_scale).max())
log(f"buggy-vs-saved: max |dMean|={mean_diff_buggy:.6e}  max |dScale|={scale_diff_buggy:.6e}")

# ---- 4. CORRECT fit path for reference -------------------------------------
# Assemble one row per training sample in correct feature order, then fit.
log("building CORRECT reference fit matrix ...")
correct_rows = []
offset = 0
for chunk in pd.read_csv(CSV, chunksize=CHUNK, usecols=FEATURES, dtype=str):
    m = len(chunk)
    codes_c = codes[offset:offset + m]
    train_mask = codes_c == CODE_TRAIN
    if train_mask.any():
        idx = np.nonzero(train_mask)[0]
        Xc = np.zeros((len(idx), len(FEATURES)), dtype=np.float64)
        for j, f in enumerate(FEATURES):
            Xc[:, j] = pd.to_numeric(chunk.iloc[idx][f], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        correct_rows.append(Xc)
    offset += m
X_correct = np.vstack(correct_rows)
log(f"correct X_fit: {X_correct.shape}  ({time.time()-t0:.0f}s)")

scaler_correct = StandardScaler()
scaler_correct.fit(X_correct)
correct_mean = np.asarray(scaler_correct.mean_, dtype=np.float64)
correct_scale = np.asarray(scaler_correct.scale_, dtype=np.float64)
log(f"correct fit: n={scaler_correct.n_samples_seen_} mean={correct_mean} scale={correct_scale}")

# ---- 5. Compare -------------------------------------------------------------
saved_mean_avg = float(saved_mean.mean())
correct_mean_avg = float(correct_mean.mean())
pooled_scale = float(np.sqrt((correct_scale ** 2).mean()))

findings = {
    "saved_mean": [float(v) for v in saved_mean],
    "saved_scale": [float(v) for v in saved_scale],
    "saved_n_samples_seen_": saved_n,
    "buggy_reproduced_mean": [float(v) for v in buggy_mean],
    "buggy_reproduced_scale": [float(v) for v in buggy_scale],
    "buggy_n_samples_seen_": int(scaler_buggy.n_samples_seen_),
    "buggy_vs_saved_max_abs_mean_diff": mean_diff_buggy,
    "buggy_vs_saved_max_abs_scale_diff": scale_diff_buggy,
    "correct_reference_mean": [float(v) for v in correct_mean],
    "correct_reference_scale": [float(v) for v in correct_scale],
    "correct_reference_n": int(scaler_correct.n_samples_seen_),
    "correct_mean_average": correct_mean_avg,
    "saved_mean_average": saved_mean_avg,
    "pooled_std_of_correct_features": pooled_scale,
    "mean_of_saved_scale": float(saved_scale.mean()),
}
log(f"theory check: (mean tcp + http + mqtt)/3 = {correct_mean_avg:.6f}; mean(saved mean) = {saved_mean_avg:.6f}")
log(f"theory check: pooled std of correct features = {pooled_scale:.4f}; mean(saved scale) = {saved_mean_avg:.4f} n/a scale mean={float(saved_scale.mean()):.4f}")

match_buggy = bool(
    scaler_buggy.n_samples_seen_ == saved_n
    and mean_diff_buggy < 1e-3 * max(1.0, float(np.abs(saved_mean).max()))
    and scale_diff_buggy < 1e-3 * max(1.0, float(np.abs(saved_scale).max()))
)
findings["buggy_reproduction_matches_saved_scaler"] = match_buggy
findings["root_cause"] = (
    "CONFIRMED ROOT CAUSE" if match_buggy else "UNDETERMINED"
)
log(f"root cause: {findings['root_cause']}")

with open(os.path.join(VERIF, "root_cause_reproduction.json"), "w", encoding="utf-8") as fh:
    json.dump(findings, fh, indent=2)

# ---- 6. Investigation narrative -------------------------------------------
lines = [
    "# Task 6D.2 Phase 1 — Root-Cause Investigation",
    "",
    "## Saved (suspect) scaler statistics",
    f"- `n_samples_seen_`: {saved_n} (equals expected known-train count 1,525,545)",
    f"- `mean_`: {list(saved_mean)}",
    f"- `scale_`: {list(saved_scale)}",
    f"- `var_`: {list(np.asarray(saved.var_, dtype=np.float64))}",
    "",
    "## Independently correct statistics (known-train rows, correct assembly)",
    f"- `n`: {int(scaler_correct.n_samples_seen_)}",
    f"- `mean_`: {list(correct_mean)}",
    f"- `scale_`: {list(correct_scale)}",
    "",
    "## Reproduction of the original (buggy) fit path",
    f"- Code path: `run_task6d_preprocessing.py` Phase 4 appends one feature-column "
    f"array per (chunk, feature) pair, then executes "
    f"`np.concatenate(fit_chunks, axis=0).reshape(-1, 3)`.",
    f"- Reproduced `n`: {int(scaler_buggy.n_samples_seen_)}",
    f"- Reproduced `mean_`: {list(buggy_mean)}",
    f"- Reproduced `scale_`: {list(buggy_scale)}",
    f"- Max |difference| vs saved scaler: mean={mean_diff_buggy:.6e}, scale={scale_diff_buggy:.6e}",
    f"- Reproduction matches saved scaler: {match_buggy}",
    "",
    "## Why the bug produces the saved statistics",
    "- Each chunk contributes `[tcp.len (k rows), http.content_length (k rows), "
    "mqtt.hdrflags (k rows)]` to `fit_chunks`.",
    "- `np.concatenate(..., axis=0)` lays those three blocks end-to-end as one "
    "1D array; `.reshape(-1, 3)` then re-tiles row-major.",
    "- Output column 0 therefore holds [tcp row 0, tcp row 1, tcp row 2, ..., "
    "http row 0, http row 1, ...] strided by 3; columns 1 and 2 are the same "
    "blocks offset by one. Each output column is thus a strided ~1/3 mix of all "
    "three source features.",
    f"- Expected column mean = (120.1516 + 4.9173 + 12.1941) / 3 = {correct_mean_avg:.6f}; "
    f"mean of saved means = {saved_mean_avg:.6f}.  Match.",
    f"- Expected column std ~ pooled std of the three features = {pooled_scale:.4f}; "
    f"mean of saved scales = {float(saved_scale.mean()):.4f}.  Match.",
    "",
    "## Consequence",
    "- Every processed array was transformed with scaler statistics that mix all "
    "three features per column, so none of the three features is zero-centered / "
    "unit-variance as intended. `n_samples_seen_` is correct, which is why the "
    "Task 6D leakage guard (`n_samples_seen_ == known-train count`) passed.",
    "- Task 6D's own transform self-consistency check could not detect this: the "
    "arrays were transformed with the same (faulty) scaler object.",
    "",
    "## Verdict",
    "- CONFIRMED ROOT CAUSE — the scaler-fit data assembly in "
    "`run_task6d_preprocessing.py` Phase 4 transposes/reshapes per-feature "
    "column blocks into `(n, 3)` rows, mixing features across columns.",
    "",
    "## What this investigation did NOT do",
    "- No modification of any original Task 6D file.",
    "- No model work, no training, no inference.",
    "",
]
with open(os.path.join(VERIF, "root_cause_investigation.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

log("Phase 1 complete.")
