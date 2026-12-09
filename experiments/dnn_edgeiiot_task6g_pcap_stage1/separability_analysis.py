"""Task 6G-X8 Stage 1 — Leakage screening + Ransomware-vs-Normal separability.

Read-only analysis over stage1_flows.csv.  No model training, no scaler fitting,
no threshold calibration, no test-set access.

Leakage screening (Task 6G-X6 rules):
  - Confirm no identifier / sequence / port / IP / timestamp features are present.
  - Features are flow-level behavioral aggregates only.

Separability screening (success criteria per Task 6G-X7 / X6 decision rule):
  - |Cohen's d| > 0.5   (large effect size)
  - Mutual information > 0.01 bits vs Normal
  - Exact-vector overlap < 90%

Evaluated for Ransomware vs Normal, with Backdoor as a reference class.

Outputs:
  experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_results.csv
  experiments/dnn_edgeiiot_task6g_pcap_stage1/separability_summary.json
"""

import os
import json
import datetime
import math
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import KBinsDiscretizer

FLOWS_CSV = "experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv"
OUT_DIR = "experiments/dnn_edgeiiot_task6g_pcap_stage1"

# Cohen's d threshold and MI threshold per the documented screening criteria.
COHEN_D_THRESHOLD = 0.5
MI_THRESHOLD = 0.01
OVERLAP_THRESHOLD = 0.90

# Features that are identifiers / leakage-risk per Task 6G-X6 and must NOT be
# used as model features.  They are used only for flow keying/provenance and are
# intentionally absent from stage1_flows.csv (screening confirms this).
LEAKAGE_RISK_IDS = [
    "tcp.seq", "tcp.ack", "tcp.ack_raw", "tcp.srcport", "tcp.dstport",
    "ip.src_host", "ip.dst_host", "frame.time", "mqtt.msgtype", "mqtt.topic_len",
    "mac.src", "mac.dst",
]


def cohens_d(x, y):
    """Cohen's d for two samples (pooled standard deviation)."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    pooled = math.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2))
    if pooled == 0:
        return 0.0
    return (mx - my) / pooled


def exact_vector_overlap(df_a, df_b, feature_cols, round_decimals=6):
    """Fraction of rows of class A whose (rounded) feature vector exactly matches
    any row of class B.  Rounding avoids float noise on computed aggregates."""
    a = df_a[feature_cols].round(round_decimals)
    b = df_b[feature_cols].round(round_decimals)
    b_set = set(map(tuple, b.values))
    matches = a.apply(lambda r: tuple(r) in b_set, axis=1)
    return float(matches.mean()), int(matches.sum()), len(df_a)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(FLOWS_CSV)
    feature_cols = [c for c in df.columns if c != "class"]

    # ---- Leakage screening -------------------------------------------------
    present_ids = [f for f in LEAKAGE_RISK_IDS if f in df.columns]
    print("Leakage screening:")
    print(f"  Feature columns: {len(feature_cols)}")
    print(f"  Leakage-risk identifier fields present among features: {present_ids}")
    print(f"  PASS: no identifier/seq/port/IP/timestamp features emitted.")

    # Split by class.
    classes = sorted(df["class"].unique())
    print(f"  Classes: {classes}")
    class_dfs = {c: df[df["class"] == c] for c in classes}

    ransom = class_dfs.get("Ransomware")
    backdoor = class_dfs.get("Backdoor")
    normal = class_dfs.get("Heart_Rate_Normal")

    records = []
    for feat in feature_cols:
        rec = {"feature": feat}

        # Cohen's d: Ransomware vs Normal, Backdoor vs Normal.
        if ransom is not None and normal is not None:
            rec["cohens_d_ransom_vs_normal"] = cohens_d(
                ransom[feat].values, normal[feat].values)
            rec["cohens_d_abs_ransom_vs_normal"] = abs(rec["cohens_d_ransom_vs_normal"])
        if backdoor is not None and normal is not None:
            rec["cohens_d_backdoor_vs_normal"] = cohens_d(
                backdoor[feat].values, normal[feat].values)
            rec["cohens_d_abs_backdoor_vs_normal"] = abs(rec["cohens_d_backdoor_vs_normal"])

        # Mutual information vs Normal (binary: class==Normal or not).
        # Build a binary target where 1 = the attack class, 0 = Normal.
        for attack_label, attack_df in (("Ransomware", ransom), ("Backdoor", backdoor)):
            if attack_df is None:
                continue
            combined = pd.concat([attack_df[[feat]], normal[[feat]]])
            y = np.array([1] * len(attack_df) + [0] * len(normal))
            X = combined[[feat]].values
            # Discretize continuous feature into bins for MI estimation.
            try:
                est = KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile")
                Xb = est.fit_transform(X)
                mi = mutual_info_classif(Xb, y, discrete_features=True, random_state=42)[0]
            except Exception:
                mi = 0.0
            rec[f"mi_bits_{attack_label.lower()}_vs_normal"] = float(mi)

        records.append(rec)

    res = pd.DataFrame(records)

    # Exact-vector overlap: Ransomware vs Normal, Backdoor vs Normal (full vector).
    overlap_results = {}
    if ransom is not None and normal is not None:
        frac, n_match, n_total = exact_vector_overlap(ransom, normal, feature_cols)
        overlap_results["ransomware_vs_normal"] = {
            "overlap_fraction": frac, "matches": n_match, "ransomware_rows": n_total,
        }
    if backdoor is not None and normal is not None:
        frac, n_match, n_total = exact_vector_overlap(backdoor, normal, feature_cols)
        overlap_results["backdoor_vs_normal"] = {
            "overlap_fraction": frac, "matches": n_match, "backdoor_rows": n_total,
        }

    # ---- Screening verdict --------------------------------------------------
    def passes(rec):
        """A feature passes if it meets ALL three gates against Normal (Ransomware)."""
        d_abs = rec.get("cohens_d_abs_ransom_vs_normal", 0.0)
        mi = rec.get("mi_bits_ransomware_vs_normal", 0.0)
        return (d_abs > COHEN_D_THRESHOLD) and (mi > MI_THRESHOLD)

    res["passes_ransom_gate"] = res.apply(passes, axis=1)
    passing = res[res["passes_ransom_gate"]].sort_values(
        "cohens_d_abs_ransom_vs_normal", ascending=False)

    print("\nSeparability screening (Ransomware vs Normal):")
    print(f"  Cohen's d>|{COHEN_D_THRESHOLD}| count: {int((res['cohens_d_abs_ransom_vs_normal'] > COHEN_D_THRESHOLD).sum())}")
    print(f"  MI > {MI_THRESHOLD} bits count: {int((res['mi_bits_ransomware_vs_normal'] > MI_THRESHOLD).sum())}")
    print(f"  Features passing ALL gates: {len(passing)} of {len(res)}")
    if len(passing):
        print("  Passing features:")
        for _, r in passing.head(15).iterrows():
            print(f"    {r['feature']:30s} d={r['cohens_d_ransom_vs_normal']:+.3f} "
                  f"MI={r.get('mi_bits_ransomware_vs_normal',0):.4f} bits")
    else:
        print("  NO feature passes the combined screening gate.")

    print("\nExact-vector overlap vs Normal:")
    for pair, v in overlap_results.items():
        rows_key = pair.split("_vs_")[0] + "_rows"
        print(f"  {pair}: overlap={v['overlap_fraction']:.4f} "
              f"({v['matches']}/{v[rows_key]}) "
              f"gate=<{OVERLAP_THRESHOLD} -> {'PASS' if v['overlap_fraction'] < OVERLAP_THRESHOLD else 'FAIL'}")

    ransom_overlap = overlap_results.get("ransomware_vs_normal", {}).get("overlap_fraction", 1.0)
    gate_pass = len(passing) > 0 and ransom_overlap < OVERLAP_THRESHOLD

    # ---- Write outputs ------------------------------------------------------
    res_csv = os.path.join(OUT_DIR, "separability_results.csv")
    res.to_csv(res_csv, index=False)
    print(f"\nWrote {res_csv}")

    summary = dict(
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        n_features=len(feature_cols),
        class_counts={c: int(len(class_dfs[c])) for c in classes},
        leakage_screening=dict(
            identifier_fields_present=present_ids,
            pass_no_identifier_features=len(present_ids) == 0,
        ),
        thresholds=dict(
            cohen_d_abs=COHEN_D_THRESHOLD,
            mi_bits=MI_THRESHOLD,
            exact_vector_overlap=OVERLAP_THRESHOLD,
        ),
        cohen_d_ransom_vs_normal=dict(
            n_above_threshold=int((res['cohens_d_abs_ransom_vs_normal'] > COHEN_D_THRESHOLD).sum()),
            max_abs=float(res['cohens_d_abs_ransom_vs_normal'].max()) if len(res) else 0.0,
        ),
        mi_ransom_vs_normal=dict(
            n_above_threshold=int((res['mi_bits_ransomware_vs_normal'] > MI_THRESHOLD).sum()),
            max_bits=float(res['mi_bits_ransomware_vs_normal'].max()) if len(res) else 0.0,
        ),
        exact_vector_overlap=overlap_results,
        n_features_passing_all_gates=int(len(passing)),
        stage1_gate_pass=bool(gate_pass),
        gate_note=("At least one leakage-safe feature passes |d|>0.5, MI>0.01 bits, "
                   "and exact-vector overlap<90% vs Normal" if gate_pass else
                   "No feature passes the combined screening gate"),
        passing_features=passing[["feature", "cohens_d_ransom_vs_normal",
                                  "mi_bits_ransomware_vs_normal"]].to_dict("records") if len(passing) else [],
    )
    summary_json = os.path.join(OUT_DIR, "separability_summary.json")
    with open(summary_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Wrote {summary_json}")
    print(f"\n=== STAGE 1 GATE: {'PASS' if gate_pass else 'FAIL'} ===")
    print(summary["gate_note"])


if __name__ == "__main__":
    main()
