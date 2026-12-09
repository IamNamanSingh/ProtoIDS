import json
import os
import numpy as np
import joblib

BASE = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
T6D = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d")
OUT = os.path.join(BASE, "experiments", "dnn_edgeiiot_task6d2_scaler_remediation")
ACTIVE = ["known_train", "known_val", "known_test", "unknown_val", "unknown_test"]

suspect = joblib.load(os.path.join(T6D, "scaler", "scaler.joblib"))
corrected = joblib.load(os.path.join(OUT, "scaler", "standard_scaler.joblib"))

comp = {
    "task": "6D.2",
    "phase": "original_vs_corrected_comparison",
    "comparison_date": __import__("time").strftime("%Y-%m-%d"),
    "original_dir": T6D,
    "corrected_dir": OUT,
    "notes": "Original Task 6D artifacts are preserved under the original dir as forensic evidence; corrected artifacts were regenerated fresh under OUT.",
    "scaler": {
        "suspect": {
            "n_samples_seen_": float(suspect.n_samples_seen_),
            "mean_": [float(v) for v in suspect.mean_],
            "scale_": [float(v) for v in suspect.scale_],
            "var_": [float(v) for v in suspect.var_],
        },
        "corrected": {
            "n_samples_seen_": float(corrected.n_samples_seen_),
            "mean_": [float(v) for v in corrected.mean_],
            "scale_": [float(v) for v in corrected.scale_],
            "var_": [float(v) for v in corrected.var_],
        },
        "delta_mean_abs": [float(v) for v in np.abs(suspect.mean_ - corrected.mean_)],
        "delta_scale_abs": [float(v) for v in np.abs(suspect.scale_ - corrected.scale_)],
        "delta_mean_rel": [float(v) for v in np.abs(suspect.mean_ - corrected.mean_) / np.maximum(1.0, np.abs(corrected.mean_))],
        "delta_scale_rel": [float(v) for v in np.abs(suspect.scale_ - corrected.scale_) / np.maximum(1.0, np.abs(corrected.scale_))],
        "n_samples_seen_matches": bool(suspect.n_samples_seen_ == corrected.n_samples_seen_),
        "suspect_stats_correct": False,  # confirmed wrong in Phase 1
    },
    "feature_names": ["tcp.len", "http.content_length", "mqtt.hdrflags"],
    "partitions": {},
}

for p in ACTIVE:
    Xo = np.load(os.path.join(T6D, "processed", f"X_{p}.npy"))
    yo = np.load(os.path.join(T6D, "processed", f"y_{p}.npy"))
    Xc = np.load(os.path.join(OUT, "processed", f"X_{p}.npy"))
    yc = np.load(os.path.join(OUT, "processed", f"y_{p}.npy"))
    max_diff = float(np.abs(Xc - Xo).max()) if len(Xo) else 0.0
    label_dist_o = {int(k): int(v) for k, v in zip(*np.unique(yo, return_counts=True))} if len(yo) else {}
    label_dist_c = {int(k): int(v) for k, v in zip(*np.unique(yc, return_counts=True))} if len(yc) else {}
    comp["partitions"][p] = {
        "suspect_rows": int(Xo.shape[0]),
        "corrected_rows": int(Xc.shape[0]),
        "rows_match": bool(Xo.shape[0] == Xc.shape[0]),
        "suspect_X_shape": [int(v) for v in Xo.shape],
        "corrected_X_shape": [int(v) for v in Xc.shape],
        "suspect_X_dtype": str(Xo.dtype),
        "corrected_X_dtype": str(Xc.dtype),
        "suspect_y_dtype": str(yo.dtype),
        "corrected_y_dtype": str(yc.dtype),
        "suspect_all_finite": bool(np.isfinite(Xo).all()),
        "corrected_all_finite": bool(np.isfinite(Xc).all()),
        "label_distribution_suspect": label_dist_o,
        "label_distribution_corrected": label_dist_c,
        "label_distributions_match": bool(label_dist_o == label_dist_c),
        "max_abs_diff_corrected_vs_suspect": max_diff,
        "suspect_feature_mean": [float(v) for v in Xo.mean(axis=0)] if len(Xo) else [None]*3,
        "corrected_feature_mean": [float(v) for v in Xc.mean(axis=0)] if len(Xc) else [None]*3,
        "suspect_feature_std": [float(v) for v in Xo.std(axis=0)] if len(Xo) else [None]*3,
        "corrected_feature_std": [float(v) for v in Xc.std(axis=0)] if len(Xc) else [None]*3,
        "train_features_zero_mean_unit_var": bool(
            np.allclose(Xc.astype(np.float64).mean(axis=0), 0.0, atol=1e-6)
            and np.allclose(Xc.astype(np.float64).std(axis=0), 1.0, atol=1e-6)
        ) if p == "known_train" else None,
    }

verdict = (
    comp["scaler"]["n_samples_seen_matches"]
    and all(v["rows_match"] for v in comp["partitions"].values())
    and all(v["label_distributions_match"] for v in comp["partitions"].values())
    and all(v["corrected_all_finite"] for v in comp["partitions"].values())
    and comp["partitions"]["known_train"]["train_features_zero_mean_unit_var"]
)
comp["verdict"] = "PASS" if verdict else "BLOCKED"

with open(os.path.join(OUT, "verification", "original_vs_corrected_comparison.json"),
          "w", encoding="utf-8") as fh:
    json.dump(comp, fh, indent=2)

print(json.dumps({"verdict": comp["verdict"],
                  "scaler_delta_mean_rel": comp["scaler"]["delta_mean_rel"],
                  "scaler_delta_scale_rel": comp["scaler"]["delta_scale_rel"],
                  "max_abs_diffs": {p: v["max_abs_diff_corrected_vs_suspect"] for p, v in comp["partitions"].items()},
                  "train_zero_mean_unit_var": comp["partitions"]["known_train"]["train_features_zero_mean_unit_var"]}, indent=2))
