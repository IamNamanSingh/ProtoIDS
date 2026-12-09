"""Task 6G-X9 Step 7 — Write analysis_metadata.json and output_hashes.json.

Read-only.  Manifests every Task 6G-X9 Stage-2 output file with SHA-256 so the
audit is fully reproducible from experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv.
"""

import os
import json
import datetime
import hashlib
import platform
import sys
import pandas as pd

OUT_DIR = "experiments/dnn_edgeiiot_task6g_pcap_stage2"
STAGE1_FLOWS = "experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv"
STAGE1_SUMMARY = "experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_summary.json"
REPRO_JSON = os.path.join(OUT_DIR, "independent_stage1_reproduction.json")
MANIFEST = "datasets/DNN-EdgeIIoT-original-pcap-stage1/download_manifest.json"

OUTPUT_FILES = [
    "feature_dictionary.csv",
    "feature_leakage_audit.csv",
    "feature_set_definitions.json",
    "stage2_feature_matrix.csv",
    "separability_results.csv",
    "separability_summary.json",
    "correlation_results.csv",
    "distribution_summaries.json",
    "segment_stability_results.csv",
    "segment_drift_summary.csv",
    "cohens_d_plot_setA.png",
    "cohens_d_plot_setB.png",
    "overlap_plot_setA.png",
    "overlap_plot_setB.png",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Input integrity hashes.
    input_hashes = {}
    for p in [STAGE1_FLOWS, STAGE1_SUMMARY, REPRO_JSON, MANIFEST]:
        input_hashes[p] = sha256_file(p) if os.path.exists(p) else None

    with open(REPRO_JSON) as fh:
        repro = json.load(fh)
    with open(STAGE1_SUMMARY) as fh:
        x8_summary = json.load(fh)

    # Output hashes.
    output_hashes = {}
    for name in OUTPUT_FILES:
        p = os.path.join(OUT_DIR, name)
        output_hashes[name] = sha256_file(p) if os.path.exists(p) else None

    # Set definitions for metadata.
    with open(os.path.join(OUT_DIR, "feature_set_definitions.json")) as fh:
        set_def = json.load(fh)

    metadata = {
        "task": "6G-X9",
        "stage": "Stage 2 — feature engineering + independent separability audit",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "generated_by": "Claude Code (assistant), user-authorized bounded execution",
        "platform": platform.platform(),
        "python": sys.version,
        "packages": {"pandas": pd.__version__},
        "inputs": {
            "stage1_flows_csv": STAGE1_FLOWS,
            "stage1_flows_sha256": input_hashes[STAGE1_FLOWS],
            "stage1_flows_rows": int(repro["n_flows"]),
            "stage1_classes": repro["class_counts"],
            "stage1_features": repro["n_features"],
            "x8_separability_summary": STAGE1_SUMMARY,
            "x8_sha256": input_hashes[STAGE1_SUMMARY],
            "independent_reproduction": REPRO_JSON,
            "reproduction_decision": repro["comparison_to_x8"]["reproduction_decision"],
            "download_manifest": MANIFEST,
            "manifest_sha256": input_hashes[MANIFEST],
        },
        "decisions": {
            "constant_features_excluded_from_set_a": repro["data_quality"]["constant_features"],
            "n_constant_features": repro["data_quality"]["n_constant_features"],
            "leakage_screening": "all 39 Stage-1 features leakage-safe (behavioural flow aggregates; no identifiers/seqs/ports/IPs/timestamps/capture IDs)",
            "set_A": {
                "n_features": set_def["set_A"]["n_features"],
                "basis": "all non-constant behavioural Stage-1 features",
            },
            "set_B": {
                "n_features_materialized": set_def["set_B"]["n_features_materialized"],
                "derived_not_materialized": set_def["set_B"]["derived_not_materialized"],
                "derived_not_materialized_reason": set_def["set_B"]["derived_not_materialized_reason"],
            },
            "set_C": {
                "available": False,
                "reason": set_def["set_C"]["reason"],
            },
            "screening_thresholds": {
                "cohen_d_abs": 0.5,
                "mi_bits": 0.01,
                "exact_vector_overlap": 0.90,
            },
        },
        "prohibited_operations_not_performed": [
            "no model training",
            "no model inference",
            "no scaler fitting",
            "no threshold calibration",
            "no test-set access",
            "no unknown-class data used",
            "no consolidation / no consolidated-CSV modification",
            "no source changes (Stage 1 scripts and files untouched)",
            "no commits to Git",
        ],
        "outputs": output_hashes,
    }
    with open(os.path.join(OUT_DIR, "analysis_metadata.json"), "w") as fh:
        json.dump(metadata, fh, indent=2)

    manifest = {
        "generated_at_utc": metadata["generated_at_utc"],
        "total_files": len(OUTPUT_FILES),
        "files": {name: output_hashes[name] for name in OUTPUT_FILES},
    }
    with open(os.path.join(OUT_DIR, "output_hashes.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"Wrote analysis_metadata.json")
    print(f"Wrote output_hashes.json ({len(OUTPUT_FILES)} files hashed)")


if __name__ == "__main__":
    main()
