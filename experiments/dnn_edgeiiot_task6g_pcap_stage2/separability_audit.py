"""Task 6G-X9 Step 6 — Statistical separability audit for feature Sets A and B.

Read-only statistical audit over experiments/dnn_edgeiiot_task6g_pcap_stage2/stage2_feature_matrix.csv
(Set A base + Set B derived features + class label).  No model training, no scaler fitting,
no threshold calibration, no test-set access, no unknown data.

Outputs (all new, in experiments/dnn_edgeiiot_task6g_pcap_stage2/):
  separability_results.csv           per-feature: Cohen's d, MI bits, exact-vector overlap
                                     vs Normal (Ransomware primary, Backdoor reference),
                                     per feature set (A / B), gate pass/fail.
  separability_summary.json          aggregate gate counts, max |d|, max MI, max overlap,
                                     gate verdict per set.
  correlation_results.csv            feature pairs with |Pearson r| > 0.90 within a set
                                     (redundancy screen).
  distribution_summaries.json        per-feature per-class distribution summaries
                                     (n, mean, std, min, p25, median, p75, max).
  segment_stability_results.csv      temporal-segment stability (4 segments by PCAP row order
                                     within each class; segment means + per-segment Cohen's d
                                     Ransomware vs Normal + segment drift).
  cohens_d_plot.png / overlap_plot.png figures (if matplotlib available).

Screening gates (Task 6G-X8 criteria): |Cohen's d| > 0.5, MI > 0.01 bits,
exact-vector overlap < 90%.
"""

import os
import json
import datetime
import math
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import KBinsDiscretizer

MATRIX = "experiments/dnn_edgeiiot_task6g_pcap_stage2/stage2_feature_matrix.csv"
SET_DEF = "experiments/dnn_edgeiiot_task6g_pcap_stage2/feature_set_definitions.json"
OUT_DIR = "experiments/dnn_edgeiiot_task6g_pcap_stage2"

COHEN_D_THRESHOLD = 0.5
MI_THRESHOLD = 0.01
OVERLAP_THRESHOLD = 0.90
CORR_THRESHOLD = 0.90
N_SEGMENTS = 4

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:  # pragma: no cover - environment dependent
    HAS_MPL = False


def cohens_d(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0, 0.0
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    pooled = math.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2))
    if pooled == 0 or not np.isfinite(pooled):
        return 0.0, mx - my
    return (mx - my) / pooled, mx - my


def mi_bits(x, y):
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=int)
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return 0.0
    try:
        est = KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile")
        xb = est.fit_transform(x)
        return float(mutual_info_classif(xb, y, discrete_features=True, random_state=42)[0])
    except Exception:
        return 0.0


def exact_vector_overlap(df_a, df_b, feature_cols, decimals=6):
    a = df_a[feature_cols].round(decimals)
    b = df_b[feature_cols].round(decimals)
    b_set = set(map(tuple, b.values))
    matches = a.apply(lambda r: tuple(r) in b_set, axis=1)
    return float(matches.mean()), int(matches.sum()), len(df_a)


def passes_gate(d_abs, mi, overlap):
    return (d_abs > COHEN_D_THRESHOLD) and (mi > MI_THRESHOLD) and (overlap < OVERLAP_THRESHOLD)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(MATRIX)
    with open(SET_DEF) as fh:
        set_def = json.load(fh)

    classes = sorted(df["class"].unique())
    normal_name = "Heart_Rate_Normal"
    attack_name = "Ransomware"
    reference_name = "Backdoor"
    normal = df[df["class"] == normal_name]
    ransom = df[df["class"] == attack_name]
    backdoor = df[df["class"] == reference_name]

    all_feature_cols = [c for c in df.columns if c != "class"]
    set_a = set_def["set_A"]["features_materialized"] if "features_materialized" in set_def["set_A"] \
        else set_def["set_A"]["features"]
    set_b = set_def["set_B"]["features_materialized"]

    set_cols = {"A": set_a, "B": set_b}
    verifier_names = ["A", "B"]

    # ---- Per-feature per-set screening ---------------------------------------
    records = []
    for set_name in verifier_names:
        cols = set_cols[set_name]
        for feat in cols:
            rec = {"feature_set": set_name, "feature": feat}
            if len(ransom) and len(normal):
                d, ddiff = cohens_d(ransom[feat].values, normal[feat].values)
                rec["cohens_d_ransom_vs_normal"] = d
                rec["cohens_d_abs_ransom_vs_normal"] = abs(d)
                rec["mean_diff_ransom_vs_normal"] = ddiff
                X = np.concatenate([ransom[feat].values, normal[feat].values]).reshape(-1, 1)
                y = np.concatenate([np.ones(len(ransom), int), np.zeros(len(normal), int)])
                rec["mi_bits_ransomware_vs_normal"] = mi_bits(X, y)
                ov_frac, ov_match, ov_total = exact_vector_overlap(ransom, normal, cols)
                rec["overlap_ransomware_vs_normal"] = ov_frac
                rec["overlap_matches"] = ov_match
                rec["overlap_attack_rows"] = ov_total
                rec["passes_all_gates_ransom_vs_normal"] = passes_gate(
                    abs(d), rec["mi_bits_ransomware_vs_normal"], ov_frac)
            if len(backdoor) and len(normal):
                d, ddiff = cohens_d(backdoor[feat].values, normal[feat].values)
                rec["cohens_d_backdoor_vs_normal"] = d
                rec["cohens_d_abs_backdoor_vs_normal"] = abs(d)
                rec["mean_diff_backdoor_vs_normal"] = ddiff
                X = np.concatenate([backdoor[feat].values, normal[feat].values]).reshape(-1, 1)
                y = np.concatenate([np.ones(len(backdoor), int), np.zeros(len(normal), int)])
                rec["mi_bits_backdoor_vs_normal"] = mi_bits(X, y)
                ov_frac, ov_match, ov_total = exact_vector_overlap(backdoor, normal, cols)
                rec["overlap_backdoor_vs_normal"] = ov_frac
                rec["overlap_matches_backdoor"] = ov_match
                rec["overlap_attack_rows_backdoor"] = ov_total
            records.append(rec)
    results_df = pd.DataFrame(records)
    results_path = os.path.join(OUT_DIR, "separability_results.csv")
    results_df.to_csv(results_path, index=False)

    # ---- Summary per set -----------------------------------------------------
    summary_sets = {}
    for set_name in verifier_names:
        sub = results_df[results_df["feature_set"] == set_name]
        r_col = "cohens_d_abs_ransom_vs_normal"
        mi_col = "mi_bits_ransomware_vs_normal"
        ov_col = "overlap_ransomware_vs_normal"
        gate_col = "passes_all_gates_ransom_vs_normal"
        n_pass = int(sub[gate_col].sum()) if gate_col in sub else 0
        summary_sets[set_name] = {
            "name": set_def[f"set_{set_name}"]["name"],
            "n_features": int(sub["feature"].nunique()),
            "n_passing_all_gates": n_pass,
            "gate_pass_rate": float(n_pass / len(sub)) if len(sub) else 0.0,
            "cohen_d": {
                "n_above_threshold": int((sub[r_col] > COHEN_D_THRESHOLD).sum()),
                "max_abs": float(sub[r_col].max()) if len(sub) else 0.0,
                "mean_abs": float(sub[r_col].mean()) if len(sub) else 0.0,
            },
            "mutual_information": {
                "n_above_threshold": int((sub[mi_col] > MI_THRESHOLD).sum()),
                "max_bits": float(sub[mi_col].max()) if len(sub) else 0.0,
            },
            "exact_vector_overlap": {
                "ransomware_vs_normal": {
                    "max_overlap": float(sub[ov_col].max()) if len(sub) else 0.0,
                    "min_overlap": float(sub[ov_col].min()) if len(sub) else 0.0,
                    "mean_overlap": float(sub[ov_col].mean()) if len(sub) else 0.0,
                },
            },
            "passing_features": (
                sub[sub[gate_col]]
                .sort_values(r_col, ascending=False)[
                    ["feature", "cohens_d_ransom_vs_normal", "mi_bits_ransomware_vs_normal",
                     "overlap_ransomware_vs_normal"]
                ].to_dict("records")
            ),
        }
        # verdict heuristics
        summary_sets[set_name]["verdict_note"] = (
            f"At least one feature passes all three gates vs Normal ({n_pass} features)"
            if n_pass > 0 else "No feature passes all three gates vs Normal"
        )

    # ---- Correlation / redundancy screen -------------------------------------
    corr_records = []
    for set_name in verifier_names:
        cols = set_cols[set_name]
        corr = df[cols].corr(method="pearson").abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        for col in corr.columns:
            for row in corr.index:
                if row == col:
                    continue
                v = upper.loc[row, col]
                if pd.notna(v) and v > CORR_THRESHOLD:
                    corr_records.append({
                        "feature_set": set_name, "feature_1": row, "feature_2": col,
                        "abs_pearson_r": float(v),
                    })
    corr_df = pd.DataFrame(corr_records)
    corr_path = os.path.join(OUT_DIR, "correlation_results.csv")
    corr_df.to_csv(corr_path, index=False)

    # ---- Distribution summaries (per feature per class) ----------------------
    dist = {}
    for feat in all_feature_cols:
        dist[feat] = {}
        for c in classes:
            s = df.loc[df["class"] == c, feat].astype(float)
            q = s.quantile([0.25, 0.5, 0.75])
            dist[feat][c] = {
                "n": int(len(s)),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                "min": float(s.min()),
                "p25": float(q.iloc[0]),
                "median": float(q.iloc[1]),
                "p75": float(q.iloc[2]),
                "max": float(s.max()),
            }
    dist_path = os.path.join(OUT_DIR, "distribution_summaries.json")
    with open(dist_path, "w") as fh:
        json.dump({"generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   "distributions": dist}, fh, indent=2)

    # ---- Segment stability (by PCAP row order within class) ------------------
    seg_records = []
    for c in classes:
        sub = df[df["class"] == c].reset_index(drop=True)
        n = len(sub)
        seg_edges = np.array_split(np.arange(n), N_SEGMENTS)
        for seg_idx, idx in enumerate(seg_edges):
            if len(idx) == 0:
                continue
            seg_df = sub.iloc[idx]
            for feat in all_feature_cols:
                s = seg_df[feat].astype(float)
                seg_records.append({
                    "class": c, "segment": int(seg_idx), "segment_n": int(len(s)),
                    "feature": feat, "segment_mean": float(s.mean()),
                    "segment_std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                })
    seg_df_all = pd.DataFrame(seg_records)

    # Per-segment Cohen's d Ransomware vs Normal (captures whether separation
    # holds in each temporal segment).
    seg_sep = []
    ransom_seg_idx = np.array_split(np.arange(len(ransom)), N_SEGMENTS)
    normal_seg_idx = np.array_split(np.arange(len(normal)), N_SEGMENTS)
    for s in range(N_SEGMENTS):
        r_idx, n_idx = ransom_seg_idx[s], normal_seg_idx[s]
        if len(r_idx) == 0 or len(n_idx) == 0:
            continue
        r_seg = ransom.iloc[r_idx]; n_seg = normal.iloc[n_idx]
        for feat in all_feature_cols:
            d, _ = cohens_d(r_seg[feat].values, n_seg[feat].values)
            seg_sep.append({
                "segment": int(s), "feature": feat,
                "cohens_d_ransom_vs_normal_segment": d,
                "cohens_d_abs_segment": abs(d),
                "ransom_n": int(len(r_idx)), "normal_n": int(len(n_idx)),
            })
    seg_sep_df = pd.DataFrame(seg_sep)
    seg_path = os.path.join(OUT_DIR, "segment_stability_results.csv")
    combined = seg_df_all.merge(seg_sep_df, on=["segment", "feature"], how="outer")
    combined.to_csv(seg_path, index=False)

    # Segment drift: (max segment mean - min segment mean) / overall std
    drift_records = []
    overall_std = {}
    for feat in all_feature_cols:
        for c in classes:
            s = df.loc[df["class"] == c, feat].astype(float)
            overall_std[(feat, c)] = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    for feat in all_feature_cols:
        for c in classes:
            sub = combined[(combined["feature"] == feat) & (combined["class"] == c)]
            seg_means = sub.groupby("segment")["segment_mean"].first() if "segment_mean" in sub else pd.Series(dtype=float)
            if len(seg_means) < 2:
                continue
            drift = (float(seg_means.max()) - float(seg_means.min())) / (overall_std[(feat, c)] + 1e-12)
            drift_records.append({
                "class": c, "feature": feat, "segment_drift": drift,
                "min_segment_mean": float(seg_means.min()),
                "max_segment_mean": float(seg_means.max()),
                "overall_std": overall_std[(feat, c)],
            })
    drift_path = os.path.join(OUT_DIR, "segment_drift_summary.csv")
    pd.DataFrame(drift_records).to_csv(drift_path, index=False)

    # ---- Figures -------------------------------------------------------------
    figures = []
    if HAS_MPL:
        # Figure 1: max |Cohen's d| per feature for Ransomware vs Normal, both sets.
        for set_name in verifier_names:
            sub = results_df[results_df["feature_set"] == set_name].sort_values(
                "cohens_d_abs_ransom_vs_normal", ascending=False)
            top = sub.head(18)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(top["feature"][::-1], top["cohens_d_abs_ransom_vs_normal"][::-1],
                    color=["#1f77b4" if v > COHEN_D_THRESHOLD else "#9ecae1" for v in
                           top["cohens_d_abs_ransom_vs_normal"][::-1]])
            ax.axvline(COHEN_D_THRESHOLD, color="red", linestyle="--", linewidth=1)
            ax.set_xlabel("|Cohen's d| (Ransomware vs Normal)")
            ax.set_title(f"Set {set_name} — top features by |Cohen's d| vs Normal "
                         f"(passing gate: {int(top['passes_all_gates_ransom_vs_normal'].sum())}/{len(top)})")
            ax.invert_yaxis()
            fig.tight_layout()
            fig_path = os.path.join(OUT_DIR, f"cohens_d_plot_set{set_name}.png")
            fig.savefig(fig_path, dpi=120)
            plt.close(fig)
            figures.append(fig_path)

        # Figure 2: exact-vector overlap vs Normal per feature (both sets).
        for set_name in verifier_names:
            sub = results_df[results_df["feature_set"] == set_name].sort_values("overlap_ransomware_vs_normal")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(range(len(sub)), sub["overlap_ransomware_vs_normal"],
                   color=["#d62728" if v >= OVERLAP_THRESHOLD else "#2ca02c" for v in sub["overlap_ransomware_vs_normal"]])
            ax.axhline(OVERLAP_THRESHOLD, color="red", linestyle="--", linewidth=1)
            ax.set_xticks(range(len(sub)))
            ax.set_xticklabels(sub["feature"], rotation=90, fontsize=6)
            ax.set_ylabel("Exact-vector overlap vs Normal")
            ax.set_title(f"Set {set_name} — exact-vector overlap (red line = 0.90 fail threshold)")
            fig.tight_layout()
            fig_path = os.path.join(OUT_DIR, f"overlap_plot_set{set_name}.png")
            fig.savefig(fig_path, dpi=120)
            plt.close(fig)
            figures.append(fig_path)

    # ---- Overall summary JSON ------------------------------------------------
    summary = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "input_file": MATRIX,
        "classes": classes,
        "thresholds": dict(
            cohen_d_abs=COHEN_D_THRESHOLD,
            mi_bits=MI_THRESHOLD,
            exact_vector_overlap=OVERLAP_THRESHOLD,
            corr_redundancy=CORR_THRESHOLD,
        ),
        "sets": summary_sets,
        "correlation": {
            "n_redundant_pairs_set_A": int((corr_df["feature_set"] == "A").sum()),
            "n_redundant_pairs_set_B": int((corr_df["feature_set"] == "B").sum()),
            "top_pairs": corr_df.sort_values("abs_pearson_r", ascending=False).head(10).to_dict("records"),
        },
        "segment_stability": {
            "n_segments": N_SEGMENTS,
            "drift_mean_abs_features": float(np.mean([abs(r["segment_drift"]) for r in drift_records])) if drift_records else 0.0,
            "drift_high_features": [r for r in drift_records if r["segment_drift"] > 1.0][:10],
        },
        "figures": figures,
        "outputs": {
            "separability_results": results_path,
            "separability_summary": os.path.join(OUT_DIR, "separability_summary.json"),
            "correlation_results": corr_path,
            "distribution_summaries": dist_path,
            "segment_stability": seg_path,
            "segment_drift": drift_path,
        },
    }
    with open(os.path.join(OUT_DIR, "separability_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Wrote {results_path} ({len(results_df)} feature-set rows)")
    print(f"Wrote {corr_path} ({len(corr_df)} redundant pairs)")
    print(f"Wrote {dist_path}")
    print(f"Wrote {seg_path}")
    print(f"Wrote {drift_path}")
    for set_name in verifier_names:
        s = summary_sets[set_name]
        print(f"\nSet {set_name} ({s['name']}): {s['n_features']} features, "
              f"{s['n_passing_all_gates']} pass all gates ({s['gate_pass_rate']:.1%})")
        print(f"  Cohen's d: n>|{COHEN_D_THRESHOLD}|={s['cohen_d']['n_above_threshold']}, "
              f"max|d|={s['cohen_d']['max_abs']:.4f}")
        print(f"  MI: n>{MI_THRESHOLD} bits={s['mutual_information']['n_above_threshold']}, "
              f"max={s['mutual_information']['max_bits']:.4f} bits")
        print(f"  Overlap: range [{s['exact_vector_overlap']['ransomware_vs_normal']['min_overlap']:.4f}, "
              f"{s['exact_vector_overlap']['ransomware_vs_normal']['max_overlap']:.4f}]")
        print(f"  Verdict: {s['verdict_note']}")
    print(f"Figures: {figures}")


if __name__ == "__main__":
    main()
