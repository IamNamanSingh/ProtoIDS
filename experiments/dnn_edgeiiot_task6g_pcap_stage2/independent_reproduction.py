"""Task 6G-X9 Step 3 — Independent reproduction of Task 6G-X8 Stage 1 findings.

Read-only.  Recomputes from experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv
(an input only -- never regenerated or overwritten) and compares against
separability_summary.json from X8.

Methodology mirrors X8 exactly for comparability:
  - Cohen's d with pooled standard deviation (Ransomware vs Normal; Backdoor vs Normal)
  - Mutual information in bits via KBinsDiscretizer(n_bins=10, strategy='quantile')
    + mutual_info_classif(discrete_features=True), binary attack-vs-Normal target
  - Exact-vector overlap: fraction of attack-class flow vectors that exactly match
    any Normal flow vector (features rounded to 6 decimals to absorb float noise)
  - All-three-gates: |d|>0.5 AND MI>0.01 bits AND exact-vector overlap<90%

Outputs:
  experiments/dnn_edgeiiot_task6g_pcap_stage2/independent_stage1_reproduction.json
"""

import os
import json
import datetime
import math
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import KBinsDiscretizer

STAGE1_FLOWS = "experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv"
STAGE1_SUMMARY = "experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_summary.json"
OUT_DIR = "experiments/dnn_edgeiiot_task6g_pcap_stage2"
OUT_PATH = os.path.join(OUT_DIR, "independent_stage1_reproduction.json")

COHEN_D_THRESHOLD = 0.5
MI_THRESHOLD = 0.01
OVERLAP_THRESHOLD = 0.90
N_BINS = 10


def cohens_d(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0, float(np.mean(x)) - float(np.mean(y))
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    pooled = math.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return 0.0, mx - my
    return (mx - my) / pooled, mx - my


def mi_bits(x, y, n_bins=N_BINS):
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=int)
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return 0.0
    try:
        est = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
        xb = est.fit_transform(x)
        return float(mutual_info_classif(xb, y, discrete_features=True, random_state=42)[0])
    except Exception:
        return 0.0


def exact_vector_overlap(df_attack, df_normal, feature_cols, decimals=6):
    a = df_attack[feature_cols].round(decimals)
    b = df_normal[feature_cols].round(decimals)
    b_set = set(map(tuple, b.values))
    matches = a.apply(lambda r: tuple(r) in b_set, axis=1)
    return float(matches.mean()), int(matches.sum()), len(df_attack)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(STAGE1_FLOWS)
    feature_cols = [c for c in df.columns if c != "class"]

    classes = sorted(df["class"].unique())
    class_counts = {c: int((df["class"] == c).sum()) for c in classes}
    n_flows = int(len(df))

    # Missing / infinite audit.
    missing = int(df[feature_cols].isna().sum().sum())
    inf_count = int(np.isinf(df[feature_cols].replace([np.inf, -np.inf], np.nan)).sum().sum())
    constant_features = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]

    # SHA-256 of the input flow CSV (integrity of the input we rely on).
    sha_flow_csv = None
    with open(STAGE1_FLOWS, "rb") as f:
        sha_flow_csv = __import__("hashlib").sha256(f.read()).hexdigest()

    # Per-class feature stats (mean/std) for context.
    class_stats = {}
    for c in classes:
        sub = df[df["class"] == c][feature_cols]
        class_stats[c] = {
            "n": int(len(sub)),
            "feature_means": {k: float(v) for k, v in sub.mean().items()},
            "feature_stds": {k: float(v) for k, v in sub.std().items()},
        }

    ransom = df[df["class"] == "Ransomware"]
    backdoor = df[df["class"] == "Backdoor"]
    normal = df[df["class"] == "Heart_Rate_Normal"]

    records = []
    for feat in feature_cols:
        rec = {"feature": feat}
        if len(ransom) and len(normal):
            d, ddiff = cohens_d(ransom[feat].values, normal[feat].values)
            rec["cohens_d_ransom_vs_normal"] = d
            rec["cohens_d_abs_ransom_vs_normal"] = abs(d)
            rec["mean_diff_ransom_vs_normal"] = ddiff
            X = np.concatenate([ransom[feat].values, normal[feat].values]).reshape(-1, 1)
            y = np.concatenate([np.ones(len(ransom), dtype=int), np.zeros(len(normal), dtype=int)])
            rec["mi_bits_ransomware_vs_normal"] = mi_bits(X, y)
        if len(backdoor) and len(normal):
            d, ddiff = cohens_d(backdoor[feat].values, normal[feat].values)
            rec["cohens_d_backdoor_vs_normal"] = d
            rec["cohens_d_abs_backdoor_vs_normal"] = abs(d)
            rec["mean_diff_backdoor_vs_normal"] = ddiff
            X = np.concatenate([backdoor[feat].values, normal[feat].values]).reshape(-1, 1)
            y = np.concatenate([np.ones(len(backdoor), dtype=int), np.zeros(len(normal), dtype=int)])
            rec["mi_bits_backdoor_vs_normal"] = mi_bits(X, y)
        records.append(rec)

    res = pd.DataFrame(records)

    # Exact-vector overlap.
    overlap = {}
    if len(ransom) and len(normal):
        frac, n_match, n_total = exact_vector_overlap(ransom, normal, feature_cols)
        overlap["ransomware_vs_normal"] = {
            "overlap_fraction": frac, "matches": n_match, "attack_rows": n_total,
        }
    if len(backdoor) and len(normal):
        frac, n_match, n_total = exact_vector_overlap(backdoor, normal, feature_cols)
        overlap["backdoor_vs_normal"] = {
            "overlap_fraction": frac, "matches": n_match, "attack_rows": n_total,
        }

    # All-three-gates (Ransomware vs Normal).
    def passes(rec):
        return (rec.get("cohens_d_abs_ransom_vs_normal", 0.0) > COHEN_D_THRESHOLD
                and rec.get("mi_bits_ransomware_vs_normal", 0.0) > MI_THRESHOLD)

    res["passes_ransom_gate"] = res.apply(passes, axis=1)
    passing = res[res["passes_ransom_gate"]].sort_values(
        "cohens_d_abs_ransom_vs_normal", ascending=False)

    # Compare against X8 separability_summary.json.
    x8 = json.load(open(STAGE1_SUMMARY))
    comparison = {
        "class_counts_match": class_counts == x8.get("class_counts"),
        "class_counts_independent": class_counts,
        "class_counts_x8": x8.get("class_counts"),
        "n_features": int(len(feature_cols)),
        "n_features_x8": x8.get("n_features"),
        "leakage_screening_pass": (len([c for c in feature_cols
                                        if any(bad in c
                                               for bad in ["tcp.seq", "tcp.ack",
                                                           "ip.src_host", "ip.dst_host",
                                                           "frame.time", "mqtt.msgtype",
                                                           "mqtt.topic_len"])]) == 0),
        "missing_values_independent": missing,
        "infinite_values_independent": inf_count,
        "constant_features_independent": constant_features,
        "cohen_d": {
            "n_abs_above_threshold_independent": int(
                (res["cohens_d_abs_ransom_vs_normal"] > COHEN_D_THRESHOLD).sum()),
            "max_abs_independent": float(res["cohens_d_abs_ransom_vs_normal"].max()),
            "n_abs_above_threshold_x8": x8.get("cohen_d_ransom_vs_normal", {}).get("n_above_threshold"),
            "max_abs_x8": x8.get("cohen_d_ransom_vs_normal", {}).get("max_abs"),
        },
        "mutual_information": {
            "n_above_threshold_independent": int(
                (res["mi_bits_ransomware_vs_normal"] > MI_THRESHOLD).sum()),
            "max_bits_independent": float(res["mi_bits_ransomware_vs_normal"].max()),
            "n_above_threshold_x8": x8.get("mi_ransom_vs_normal", {}).get("n_above_threshold"),
            "max_bits_x8": x8.get("mi_ransom_vs_normal", {}).get("max_bits"),
        },
        "exact_vector_overlap": {
            "ransomware_vs_normal_independent": overlap.get("ransomware_vs_normal"),
            "ransomware_vs_normal_x8": x8.get("exact_vector_overlap", {}).get("ransomware_vs_normal"),
            "backdoor_vs_normal_independent": overlap.get("backdoor_vs_normal"),
            "backdoor_vs_normal_x8": x8.get("exact_vector_overlap", {}).get("backdoor_vs_normal"),
        },
        "all_three_gates": {
            "n_passing_independent": int(len(passing)),
            "n_passing_x8": x8.get("n_features_passing_all_gates"),
            "passing_features_independent": passing[["feature", "cohens_d_ransom_vs_normal",
                                                     "mi_bits_ransomware_vs_normal"]].to_dict("records"),
        },
        "stage1_gate_pass_independent": bool(
            len(passing) > 0
            and overlap.get("ransomware_vs_normal", {}).get("overlap_fraction", 1.0) < OVERLAP_THRESHOLD
        ),
        "stage1_gate_pass_x8": x8.get("stage1_gate_pass"),
        "reproduction_decision": None,  # set below
    }

    # Overall reproduction decision: agree on gate pass/fail and within tolerance.
    d_match = abs(comparison["cohen_d"]["max_abs_independent"] - comparison["cohen_d"]["max_abs_x8"]) < 1e-6
    mi_match = abs(comparison["mutual_information"]["max_bits_independent"]
                   - comparison["mutual_information"]["max_bits_x8"]) < 1e-6
    ov_indep = comparison["exact_vector_overlap"]["ransomware_vs_normal_independent"]["overlap_fraction"]
    ov_x8 = comparison["exact_vector_overlap"]["ransomware_vs_normal_x8"]["overlap_fraction"]
    ov_match = abs(ov_indep - ov_x8) < 1e-9
    gate_match = (comparison["stage1_gate_pass_independent"] == comparison["stage1_gate_pass_x8"])
    counts_match = comparison["class_counts_match"]
    n_feat_match = (comparison["n_features"] == comparison["n_features_x8"])
    n_pass_match = (comparison["all_three_gates"]["n_passing_independent"]
                    == comparison["all_three_gates"]["n_passing_x8"])

    comparison["reproduction_decision"] = (
        "AGREE" if (counts_match and n_feat_match and d_match and mi_match and ov_match
                    and gate_match and n_pass_match) else "DISCREPANCY"
    )
    comparison["checks"] = {
        "class_counts": counts_match,
        "n_features": n_feat_match,
        "cohens_d_max": d_match,
        "mi_max": mi_match,
        "overlap_match": ov_match,
        "gate_pass_match": gate_match,
        "n_passing_all_gates": n_pass_match,
    }

    summary = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "input_file": STAGE1_FLOWS,
        "input_sha256": sha_flow_csv,
        "n_flows": n_flows,
        "class_counts": class_counts,
        "classes": classes,
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "data_quality": {
            "missing_values": missing,
            "infinite_values": inf_count,
            "constant_features": constant_features,
            "n_constant_features": len(constant_features),
        },
        "results_per_feature": res.to_dict("records"),
        "exact_vector_overlap": overlap,
        "n_features_passing_all_gates": int(len(passing)),
        "stage1_gate_pass": bool(comparison["stage1_gate_pass_independent"]),
        "comparison_to_x8": comparison,
    }
    with open(OUT_PATH, "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Independent reproduction complete -> {OUT_PATH}")
    print(f"  flows={n_flows} classes={class_counts} features={len(feature_cols)}")
    print(f"  missing={missing} infinite={inf_count} constant={len(constant_features)}")
    print(f"  Cohen's d: indep max|d|={comparison['cohen_d']['max_abs_independent']:.6f} "
          f"(x8 {comparison['cohen_d']['max_abs_x8']}) match={d_match}")
    print(f"  MI: indep max={comparison['mutual_information']['max_bits_independent']:.6f} "
          f"(x8 {comparison['mutual_information']['max_bits_x8']}) match={mi_match}")
    print(f"  overlap: indep={ov_indep:.6f} (x8 {ov_x8}) match={ov_match}")
    print(f"  gates pass: indep={len(passing)} (x8 {x8.get('n_features_passing_all_gates')}) match={n_pass_match}")
    print(f"  stage1 gate: indep={comparison['stage1_gate_pass_independent']} "
          f"(x8 {comparison['stage1_gate_pass_x8']}) match={gate_match}")
    print(f"  OVERALL REPRODUCTION: {comparison['reproduction_decision']}")


if __name__ == "__main__":
    main()
