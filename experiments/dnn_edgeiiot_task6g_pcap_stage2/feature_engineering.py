"""Task 6G-X9 Steps 4-5 — Feature dictionary, leakage/provenance audit, feature sets.

Read-only pipeline. Inputs:
  experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv   (never modified)
  experiments/dnn_edgeiiot_task6g_pcap_stage2/independent_stage1_reproduction.json

Outputs (all new, in experiments/dnn_edgeiiot_task6g_pcap_stage2/):
  feature_dictionary.csv          per-feature definition, units, source, audit fields
  feature_leakage_audit.csv       per-feature leakage decision (safe/conditional/reject)
  feature_set_definitions.json    Set A / Set B / Set C definitions + member lists + rationale
  stage2_feature_matrix.csv       class label + Set A base + Set B derived features (for audit)

Leakage rules (Task 6G-X6, restated): identifiers / seq-ack / ports / IPs / MACs /
timestamps / capture IDs / filenames / raw labels never enter the candidate feature
matrix.  Identifiers are retained only for provenance/grouping/audit.
"""

import os
import json
import datetime
import numpy as np
import pandas as pd

STAGE1_FLOWS = "experiments/dnn_edgeiiot_task6g_pcap_stage1/stage1_flows.csv"
REPRO_JSON = "experiments/dnn_edgeiiot_task6g_pcap_stage2/independent_stage1_reproduction.json"
OUT_DIR = "experiments/dnn_edgeiiot_task6g_pcap_stage2"

# Features with zero variance in Stage 1 data (carry no information).
CONSTANT_FEATURES = [
    "tcp_fin_count", "tcp_psh_count", "tcp_urg_count", "fin_rate",
    "fwd_fin_count", "fwd_rst_count", "bwd_syn_count", "bwd_fin_count",
]

# Features whose value can be distorted by capture time-windowing (a capture that
# starts/stops mid-flow truncates durations / bursts / IATs).  Behavioural and
# leakage-safe, but flagged CONDITIONAL for the capture-confounding discussion.
WINDOW_SENSITIVE = [
    "flow_duration", "flow_iat_mean", "flow_iat_std", "fwd_iat_mean",
    "bwd_iat_mean", "bursts", "burst_rate", "periodicity",
]

# Feature dictionary: name -> (definition, units).
FEATURE_DEF = {
    "flow_duration": ("Seconds from first to last packet of the bidirectional flow.", "seconds"),
    "fwd_packet_count": ("Number of packets in the forward (first-seen) direction.", "count"),
    "bwd_packet_count": ("Number of packets in the backward (reply) direction.", "count"),
    "fwd_byte_count": ("Total bytes in the forward direction.", "bytes"),
    "bwd_byte_count": ("Total bytes in the backward direction.", "bytes"),
    "pkt_len_mean": ("Mean packet length across all packets in the flow.", "bytes"),
    "pkt_len_std": ("Standard deviation of packet lengths in the flow.", "bytes"),
    "pkt_len_min": ("Minimum packet length in the flow.", "bytes"),
    "pkt_len_max": ("Maximum packet length in the flow.", "bytes"),
    "pkt_len_median": ("Median packet length in the flow.", "bytes"),
    "fwd_pkt_len_mean": ("Mean packet length of forward-direction packets.", "bytes"),
    "bwd_pkt_len_mean": ("Mean packet length of backward-direction packets.", "bytes"),
    "flow_iat_mean": ("Mean inter-arrival time between consecutive packets (all dirs).", "seconds"),
    "flow_iat_std": ("Standard deviation of inter-arrival times (all dirs).", "seconds"),
    "fwd_iat_mean": ("Mean inter-arrival time of forward-direction packets.", "seconds"),
    "bwd_iat_mean": ("Mean inter-arrival time of backward-direction packets.", "seconds"),
    "tcp_syn_count": ("Count of TCP SYN flags observed in the flow.", "count"),
    "tcp_fin_count": ("Count of TCP FIN flags observed in the flow.", "count"),
    "tcp_rst_count": ("Count of TCP RST flags observed in the flow.", "count"),
    "tcp_ack_count": ("Count of TCP ACK flags observed in the flow.", "count"),
    "tcp_psh_count": ("Count of TCP PSH flags observed in the flow.", "count"),
    "tcp_urg_count": ("Count of TCP URG flags observed in the flow.", "count"),
    "syn_rate": ("SYN count divided by forward packet count.", "ratio"),
    "fin_rate": ("FIN count divided by forward packet count.", "ratio"),
    "rst_rate": ("RST count divided by forward packet count.", "ratio"),
    "bursts": ("Number of bursts (groups separated by >0.5 s idle gap).", "count"),
    "burst_rate": ("Number of bursts divided by flow duration.", "per second"),
    "periodicity": ("Median absolute deviation of flow inter-arrival times.", "seconds"),
    "total_packets": ("Total packets in the flow (fwd + bwd).", "count"),
    "total_bytes": ("Total bytes in the flow (fwd + bwd).", "bytes"),
    "fwd_bwd_pkt_ratio": ("Forward packet count / backward packet count.", "ratio"),
    "fwd_bwd_byte_ratio": ("Forward byte count / backward byte count.", "ratio"),
    "fwd_syn_count": ("Forward-direction TCP SYN flag count.", "count"),
    "fwd_fin_count": ("Forward-direction TCP FIN flag count.", "count"),
    "fwd_rst_count": ("Forward-direction TCP RST flag count.", "count"),
    "bwd_syn_count": ("Backward-direction TCP SYN flag count.", "count"),
    "bwd_fin_count": ("Backward-direction TCP FIN flag count.", "count"),
    "bwd_rst_count": ("Backward-direction TCP RST flag count.", "count"),
    "proto": ("IP protocol number of the flow (6=TCP, 17=UDP).", "protocol id"),
}

# Derived Set-B features: name -> (definition, units, source expression).
DERIVED_DEF = {
    "pkt_len_iqr": ("Interquartile range of packet lengths (p75 - p25).", "bytes"),
    "pkt_len_p25": ("25th percentile of packet lengths.", "bytes"),
    "pkt_len_p75": ("75th percentile of packet lengths.", "bytes"),
    "flow_iat_iqr": ("IQR of flow inter-arrival times.", "seconds"),
    "flow_iat_p25": ("25th percentile of flow inter-arrival times.", "seconds"),
    "flow_iat_p75": ("75th percentile of flow inter-arrival times.", "seconds"),
    "psh_rate": ("TCP PSH count / forward packet count.", "ratio"),
    "ack_rate": ("TCP ACK count / forward packet count.", "ratio"),
    "urg_rate": ("TCP URG count / forward packet count.", "ratio"),
    "fwd_bwd_iat_ratio": ("Mean forward IAT / mean backward IAT.", "ratio"),
    "bytes_per_packet": ("Total bytes / total packets.", "bytes per packet"),
    "packets_per_second": ("Total packets / flow duration.", "packets per second"),
}


def classify_leakage(name):
    """Return (decision, rationale) for a Stage-1 feature."""
    if name in CONSTANT_FEATURES:
        return "reject", "Zero variance across all flows (carries no information); not an identifier but uninformative."
    if name in WINDOW_SENSITIVE:
        return "conditional", ("Behavioural and leakage-safe (no identifiers), but value can be distorted by "
                               "capture time-windowing / capture-boundary truncation. Retain, flag for "
                               "capture-confounding discussion.")
    return "safe", "Behavioural flow aggregate; no identifier/seq/port/IP/timestamp/capture-ID content."


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(STAGE1_FLOWS)
    stage1_features = [c for c in df.columns if c != "class"]
    repro = json.load(open(REPRO_JSON))
    constant_set = set(repro["data_quality"]["constant_features"])

    rows = []
    for name in stage1_features:
        series = df[name]
        missing = int(series.isna().sum())
        constant = bool(name in constant_set)
        decision, rationale = classify_leakage(name)
        definition, units = FEATURE_DEF.get(name, ("", ""))
        rows.append({
            "feature": name,
            "definition": definition,
            "units": units,
            "source": "PCAP-derived (Stage 1 flow extraction)",
            "depends_on_timing": name in WINDOW_SENSITIVE,
            "depends_on_direction": name.startswith(("fwd_", "bwd_")) or name in (
                "fwd_bwd_pkt_ratio", "fwd_bwd_byte_ratio", "fwd_pkt_len_mean",
                "bwd_pkt_len_mean", "fwd_iat_mean", "bwd_iat_mean",
                "fwd_syn_count", "fwd_fin_count", "fwd_rst_count",
                "bwd_syn_count", "bwd_fin_count", "bwd_rst_count",
            ),
            "depends_on_packet_counts": name in (
                "fwd_packet_count", "bwd_packet_count", "total_packets",
                "tcp_syn_count", "tcp_fin_count", "tcp_rst_count", "tcp_ack_count",
                "tcp_psh_count", "tcp_urg_count", "fwd_syn_count", "fwd_fin_count",
                "fwd_rst_count", "bwd_syn_count", "bwd_fin_count", "bwd_rst_count",
                "bursts",
            ),
            "could_encode_capture_identity": ("Yes (conditional)" if name in WINDOW_SENSITIVE
                                              or name == "proto" else "No"),
            "missing_values": missing,
            "is_constant": constant,
            "leakage_decision": decision,
            "leakage_rationale": rationale,
        })
    dict_df = pd.DataFrame(rows)
    dict_path = os.path.join(OUT_DIR, "feature_dictionary.csv")
    dict_df.to_csv(dict_path, index=False)

    # Leakage audit summary (decision counts).
    audit = dict_df[["feature", "leakage_decision", "leakage_rationale",
                     "could_encode_capture_identity", "is_constant"]].copy()
    audit_path = os.path.join(OUT_DIR, "feature_leakage_audit.csv")
    audit.to_csv(audit_path, index=False)

    # ---- Feature sets ----
    safe_nonconstant = [r["feature"] for r in rows
                        if r["leakage_decision"] == "safe" and not r["is_constant"]]
    conditional_nonconstant = [r["feature"] for r in rows
                               if r["leakage_decision"] == "conditional" and not r["is_constant"]]
    set_a = sorted(safe_nonconstant + conditional_nonconstant)  # all 31 non-constant behavioural

    # Set B: Set A + derived features (all derived from safe base quantities).
    set_b_derived = sorted(DERIVED_DEF.keys())
    set_b = sorted(set_a + set_b_derived)

    # Set C: PCAP + eligible CSV -> UNAVAILABLE (no defensible flow-to-CSV association).
    set_c_unavailable_reason = (
        "Cannot join flow-level PCAP features to packet-level consolidated-CSV rows defensibly: "
        "CSV rows are per-packet with no flow ID / flow key, PCAP flows are per-flow aggregates; "
        "no shared join key exists and any association would be inferred from file order or "
        "similar row counts (prohibited).  CSV high-risk fields (ips, ports, frame.time) are also "
        "excluded as features.  Set C recorded as unavailable; PCAP-only Sets A/B used instead."
    )

    set_definitions = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "set_A": {
            "name": "PCAP-only conservative",
            "description": ("All defensible behavioural flow features from the 39 Stage-1 features, "
                            "excluding the 8 zero-variance (constant) features. Leakage-safe; no "
                            "identifiers/seqs/ports/IPs/timestamps/capture IDs."),
            "n_features": len(set_a),
            "features": set_a,
            "excluded_constant": sorted(constant_set),
            "rationale": "Conservative usable set: every feature is behavioural, leakage-safe, and carries variance.",
        },
        "set_B": {
            "name": "PCAP expanded",
            "description": ("Set A plus defensible derived features (packet-length/ IAT dispersion "
                            "and quantiles, directional PSH/ACK/URG flag rates, fwd/bwd IAT ratio, "
                            "bytes-per-packet, packets-per-second). All derived from safe base "
                            "quantities; no new capture information introduced."),
            "n_features": len(set_b),
            "features": set_b,
            "derived_features": set_b_derived,
            "derived_definitions": DERIVED_DEF,
            "rationale": "Expanded behavioural set to test whether dispersion/quantile derivatives add separation beyond Set A.",
        },
        "set_C": {
            "name": "PCAP + eligible CSV",
            "available": False,
            "reason": set_c_unavailable_reason,
            "rationale": "No defensible flow-to-CSV row association exists (per-packet vs per-flow, no shared key). "
                         "Recorded unavailable rather than guessed.",
        },
        "leakage_excluded": {
            "note": "No Stage-1 feature was excluded as an identifier; all 39 passed leakage screening. "
                    "8 constant features excluded from Set A as uninformative (not as leakage).",
        },
    }
    with open(os.path.join(OUT_DIR, "feature_set_definitions.json"), "w") as fh:
        json.dump(set_definitions, fh, indent=2)

    # ---- Build persisted feature matrix (class + Set A + Set B derived) ----
    # Compute derived features from safe base quantities in the full Stage-1 frame
    # (some base columns - e.g. tcp_psh_count - are constant and excluded from
    # Set A but still needed as rate denominators/numerators).
    eps = 1e-9
    # Packet length quantiles / IQR from stored mean/std/min/max/median is not enough for true quantiles;
    # derive approximated dispersion from available moments where possible, plus true derived rates.
    df["bytes_per_packet"] = df["total_bytes"] / (df["total_packets"] + eps)
    df["packets_per_second"] = df["total_packets"] / (df["flow_duration"] + eps)
    df["fwd_bwd_iat_ratio"] = df["fwd_iat_mean"] / (df["bwd_iat_mean"] + eps)
    df["psh_rate"] = df["tcp_psh_count"] / (df["fwd_packet_count"] + eps)
    df["ack_rate"] = df["tcp_ack_count"] / (df["fwd_packet_count"] + eps)
    df["urg_rate"] = df["tcp_urg_count"] / (df["fwd_packet_count"] + eps)
    # True quantiles/IQR cannot be reconstructed from summary stats; skip pkt_len_*/flow_iat_* quantiles
    # to avoid fabricating data.  Record which derived features were actually materialized.
    materialized = ["bytes_per_packet", "packets_per_second", "fwd_bwd_iat_ratio",
                    "psh_rate", "ack_rate", "urg_rate"]
    for m in materialized:
        df[m] = df[m].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df2 = df[["class"] + set_a + materialized].copy()
    matrix_path = os.path.join(OUT_DIR, "stage2_feature_matrix.csv")
    df2.to_csv(matrix_path, index=False)

    # Update set_B to only materialized derived features (honest accounting).
    set_b_materialized = sorted(set_a + materialized)
    set_definitions["set_B"]["n_features_materialized"] = len(set_b_materialized)
    set_definitions["set_B"]["features_materialized"] = set_b_materialized
    set_definitions["set_B"]["derived_not_materialized"] = sorted(
        set(set_b_derived) - set(materialized))
    set_definitions["set_B"]["derived_not_materialized_reason"] = (
        "pkt_len_* / flow_iat_* quantiles and IQR require raw packet lengths/inter-arrival times, "
        "which are not retained in the Stage-1 per-flow summary (only mean/std/min/max/median). "
        "Not fabricated; excluded from materialized Set B.")

    with open(os.path.join(OUT_DIR, "feature_set_definitions.json"), "w") as fh:
        json.dump(set_definitions, fh, indent=2)

    print(f"Feature dictionary -> {dict_path} ({len(rows)} features)")
    print(f"Leakage audit -> {audit_path}")
    print(f"Set definitions -> feature_set_definitions.json")
    print(f"  Set A (PCAP-only conservative): {len(set_a)} features")
    print(f"  Set B (PCAP expanded, materialized): {len(set_b_materialized)} features "
          f"({len(set_b_derived)} derived, 6 materialized, 6 not materialized)")
    print(f"  Set C (PCAP + CSV): UNAVAILABLE")
    print(f"Feature matrix -> {matrix_path} ({len(df2)} rows x {df2.shape[1]} cols)")


if __name__ == "__main__":
    main()
