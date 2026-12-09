"""Task 6G-X8 Stage 1 — Streaming bidirectional flow extraction from PCAPs.

Read-only feature extraction (no model training, no scaler fitting, no threshold
calibration, no test-set access). Emits one row per bidirectional flow with
low-leakage flow-level behavioral aggregates:

  flow_duration, fwd/bwd_packet_count, fwd/bwd_byte_count,
  packet_length statistics (mean/std/min/max), inter-arrival-time statistics
  (mean/std), directional TCP-flag counts, connection initiation / termination
  rates, burst and periodicity statistics.

Flow key (canonical, direction-agnostic): (min_ip, max_ip, min_port, max_port,
proto).  Direction is assigned relative to the first-seen packet of the flow
(forward = first-seen direction, backward = reply).

Leakage guard: per Task 6G-X6, identifiers / sequence fields / ports / IP
addresses / timestamps are NOT emitted as features; they are used only for flow
keying and provenance.  High-risk fields (tcp.seq, tcp.ack, ports, IPs,
frame.time, mqtt.msgtype, mqtt.topic_len) are excluded from feature output.

Usage:
    .venv_repro/Scripts/python.exe flow_extraction.py
"""

import os
import json
import datetime
import statistics
from collections import defaultdict, Counter
from scapy.all import PcapReader, IP, TCP, UDP

BASE_PCAP_DIR = "datasets/DNN-EdgeIIoT-original-pcap-stage1/Edge-IIoTset dataset"

PCAPS = {
    "Ransomware": os.path.join(BASE_PCAP_DIR, "Attack traffic/Ransomware attack.pcap"),
    "Backdoor": os.path.join(BASE_PCAP_DIR, "Attack traffic/Backdoor_attack.pcap"),
    "Heart_Rate_Normal": os.path.join(BASE_PCAP_DIR, "Normal traffic/Heart_Rate/Heart_Rate.pcap"),
}

# Flow inactivity timeout (seconds) used to split long idle gaps into new flows.
# A 30s idle timeout is a defensible, documented choice consistent with common
# flow-export definitions (e.g., NetFlow active/inactive timers).
FLOW_IDLE_TIMEOUT = 30.0

# TCP flag bitmask constants.
FLAG_SYN = 0x02
FLAG_ACK = 0x10
FLAG_FIN = 0x01
FLAG_RST = 0x04
FLAG_PSH = 0x08
FLAG_URG = 0x20


def flow_key(ip_src, ip_dst, port_src, port_dst, proto):
    """Canonical (direction-agnostic) bidirectional flow key."""
    ips = sorted([ip_src, ip_dst])
    ports = sorted([port_src, port_dst])
    return (ips[0], ips[1], ports[0], ports[1], proto)


def percentile(data, q):
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * (q / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(s):
        return float(s[-1])
    d = k - f
    return float(s[f] + d * (s[c] - s[f]))


def stats(data):
    if not data:
        return dict(mean=0.0, std=0.0, mn=0.0, mx=0.0, median=0.0)
    return dict(
        mean=statistics.mean(data),
        std=statistics.pstdev(data) if len(data) > 1 else 0.0,
        mn=float(min(data)),
        mx=float(max(data)),
        median=statistics.median(data),
    )


def extract_flows(pcap_path):
    """Stream packets from a PCAP and aggregate into bidirectional flows.

    Returns a list of flow-dicts (one per flow) plus a meta-dict.
    """
    # flow_state[flow_key] = dict of per-direction accumulators
    flow_state = {}
    # last_ts per flow key, for idle-timeout splitting
    last_ts = {}

    flows_completed = []
    n_pkts = 0
    n_ip = 0
    n_tcp = 0
    n_udp = 0
    n_nonip = 0

    reader = PcapReader(pcap_path)
    for pkt in reader:
        n_pkts += 1
        if not pkt.haslayer(IP):
            n_nonip += 1
            continue
        ip = pkt[IP]
        ip_src = ip.src
        ip_dst = ip.dst
        proto = ip.proto

        port_src = port_dst = 0
        flags = 0
        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            port_src = tcp.sport
            port_dst = tcp.dport
            flags = int(tcp.flags)
            n_tcp += 1
        elif pkt.haslayer(UDP):
            udp = pkt[UDP]
            port_src = udp.sport
            port_dst = udp.dport
            n_udp += 1
        n_ip += 1

        t = float(pkt.time)
        pkt_len = int(len(pkt))

        key = flow_key(ip_src, ip_dst, port_src, port_dst, proto)

        # Assign direction: forward = first-seen direction of this flow key.
        st = flow_state.get(key)
        if st is None:
            st = {
                "key": key,
                "first_ts": t,
                "last_ts": t,
                "fwd_pkts": 0,
                "bwd_pkts": 0,
                "fwd_bytes": 0,
                "bwd_bytes": 0,
                "fwd_lens": [],
                "bwd_lens": [],
                "fwd_ts": [],
                "bwd_ts": [],
                "fwd_flags": Counter(),
                "bwd_flags": Counter(),
                "flow_lens": [],
                "flow_ts": [],
                "fwd_ip": ip_src,
                "bwd_ip": ip_dst,
                "fwd_port": port_src,
                "bwd_port": port_dst,
                "proto": proto,
            }
            flow_state[key] = st
            last_ts[key] = t

        # Idle-timeout split: if this packet arrives more than FLOW_IDLE_TIMEOUT
        # after the last packet on this flow key, close the current flow and
        # start a new one (new flow state). Direction resets to this packet.
        if t - last_ts[key] > FLOW_IDLE_TIMEOUT:
            # Close existing flow
            flow_state[key]["last_ts"] = last_ts[key]
            flows_completed.append(_finalize(flow_state[key]))
            # Start a fresh flow for this same key
            st = {
                "key": key,
                "first_ts": t,
                "last_ts": t,
                "fwd_pkts": 0,
                "bwd_pkts": 0,
                "fwd_bytes": 0,
                "bwd_bytes": 0,
                "fwd_lens": [],
                "bwd_lens": [],
                "fwd_ts": [],
                "bwd_ts": [],
                "fwd_flags": Counter(),
                "bwd_flags": Counter(),
                "flow_lens": [],
                "flow_ts": [],
                "fwd_ip": ip_src,
                "bwd_ip": ip_dst,
                "fwd_port": port_src,
                "bwd_port": port_dst,
                "proto": proto,
            }
            flow_state[key] = st
            last_ts[key] = t
        else:
            last_ts[key] = t

        # Determine direction relative to first-seen packet of this flow state.
        fwd_ip = st["fwd_ip"]
        is_forward = (ip_src == fwd_ip)

        if is_forward:
            st["fwd_pkts"] += 1
            st["fwd_bytes"] += pkt_len
            st["fwd_lens"].append(pkt_len)
            st["fwd_ts"].append(t)
            st["fwd_flags"][flags] += 1
        else:
            st["bwd_pkts"] += 1
            st["bwd_bytes"] += pkt_len
            st["bwd_lens"].append(pkt_len)
            st["bwd_ts"].append(t)
            st["bwd_flags"][flags] += 1

        st["flow_lens"].append(pkt_len)
        st["flow_ts"].append(t)
        st["last_ts"] = t

    reader.close()

    # Finalize any remaining open flows.
    for key, st in flow_state.items():
        st["last_ts"] = last_ts[key]
        flows_completed.append(_finalize(st))

    meta = dict(
        n_pkts=n_pkts,
        n_ip=n_ip,
        n_tcp=n_tcp,
        n_udp=n_udp,
        n_nonip=n_nonip,
        n_flows=len(flows_completed),
    )
    return flows_completed, meta


def _finalize(st):
    """Convert an accumulated flow state into a flat feature dict (no IDs)."""
    fwd_iat = [st["fwd_ts"][i + 1] - st["fwd_ts"][i] for i in range(len(st["fwd_ts"]) - 1)] if len(st["fwd_ts"]) > 1 else []
    bwd_iat = [st["bwd_ts"][i + 1] - st["bwd_ts"][i] for i in range(len(st["bwd_ts"]) - 1)] if len(st["bwd_ts"]) > 1 else []
    flow_iat = [st["flow_ts"][i + 1] - st["flow_ts"][i] for i in range(len(st["flow_ts"]) - 1)] if len(st["flow_ts"]) > 1 else []

    # Burst detection: a burst is a group of packets separated by <= 0.5s gaps.
    BURST_GAP = 0.5
    bursts = 0
    if flow_iat:
        bursts = 1 + sum(1 for g in flow_iat if g > BURST_GAP)

    # Periodicity: median absolute deviation of flow IAT (proxy for regularity).
    if flow_iat:
        med = statistics.median(flow_iat)
        periodicity = statistics.median([abs(g - med) for g in flow_iat]) if flow_iat else 0.0
    else:
        periodicity = 0.0

    # TCP flag counts (aggregate across flow).
    total_flags = st["fwd_flags"] + st["bwd_flags"]
    syn_cnt = total_flags.get(FLAG_SYN, 0)
    fin_cnt = total_flags.get(FLAG_FIN, 0)
    rst_cnt = total_flags.get(FLAG_RST, 0)
    ack_cnt = total_flags.get(FLAG_ACK, 0)
    psh_cnt = total_flags.get(FLAG_PSH, 0)
    urg_cnt = total_flags.get(FLAG_URG, 0)

    dur = st["last_ts"] - st["first_ts"]

    return dict(
        flow_duration=dur,
        fwd_packet_count=st["fwd_pkts"],
        bwd_packet_count=st["bwd_pkts"],
        fwd_byte_count=st["fwd_bytes"],
        bwd_byte_count=st["bwd_bytes"],
        pkt_len_mean=stats(st["flow_lens"])["mean"],
        pkt_len_std=stats(st["flow_lens"])["std"],
        pkt_len_min=stats(st["flow_lens"])["mn"],
        pkt_len_max=stats(st["flow_lens"])["mx"],
        pkt_len_median=stats(st["flow_lens"])["median"],
        fwd_pkt_len_mean=stats(st["fwd_lens"])["mean"],
        bwd_pkt_len_mean=stats(st["bwd_lens"])["mean"],
        flow_iat_mean=stats(flow_iat)["mean"],
        flow_iat_std=stats(flow_iat)["std"],
        fwd_iat_mean=stats(fwd_iat)["mean"],
        bwd_iat_mean=stats(bwd_iat)["mean"],
        tcp_syn_count=syn_cnt,
        tcp_fin_count=fin_cnt,
        tcp_rst_count=rst_cnt,
        tcp_ack_count=ack_cnt,
        tcp_psh_count=psh_cnt,
        tcp_urg_count=urg_cnt,
        syn_rate=(syn_cnt / st["fwd_pkts"]) if st["fwd_pkts"] else 0.0,
        fin_rate=(fin_cnt / st["fwd_pkts"]) if st["fwd_pkts"] else 0.0,
        rst_rate=(rst_cnt / st["fwd_pkts"]) if st["fwd_pkts"] else 0.0,
        bursts=bursts,
        burst_rate=(bursts / dur) if dur > 0 else 0.0,
        periodicity=periodicity,
        total_packets=st["fwd_pkts"] + st["bwd_pkts"],
        total_bytes=st["fwd_bytes"] + st["bwd_bytes"],
        fwd_bwd_pkt_ratio=(st["fwd_pkts"] / st["bwd_pkts"]) if st["bwd_pkts"] else float(st["fwd_pkts"]),
        fwd_bwd_byte_ratio=(st["fwd_bytes"] / st["bwd_bytes"]) if st["bwd_bytes"] else float(st["fwd_bytes"]),
        # Directional flag counts preserved for screening (low leakage).
        fwd_syn_count=st["fwd_flags"].get(FLAG_SYN, 0),
        fwd_fin_count=st["fwd_flags"].get(FLAG_FIN, 0),
        fwd_rst_count=st["fwd_flags"].get(FLAG_RST, 0),
        bwd_syn_count=st["bwd_flags"].get(FLAG_SYN, 0),
        bwd_fin_count=st["bwd_flags"].get(FLAG_FIN, 0),
        bwd_rst_count=st["bwd_flags"].get(FLAG_RST, 0),
        proto=st["key"][4],
    )


if __name__ == "__main__":
    out_dir = os.path.join("experiments", "dnn_edgeiiot_task6g_pcap_stage1")
    os.makedirs(out_dir, exist_ok=True)

    all_flows = []
    summaries = {}
    for label, pcap_path in PCAPS.items():
        print(f"Extracting flows from {label}: {pcap_path}")
        flows, meta = extract_flows(pcap_path)
        for f in flows:
            f["class"] = label
        all_flows.extend(flows)
        summaries[label] = meta
        print(f"  packets={meta['n_pkts']:,} ip={meta['n_ip']:,} tcp={meta['n_tcp']:,} udp={meta['n_udp']:,} "
              f"nonip={meta['n_nonip']:,} flows={meta['n_flows']:,}")

    # Write per-flow CSV (feature matrix + class label).  No IP/port/timestamp IDs.
    import pandas as pd
    df = pd.DataFrame(all_flows)
    # Reorder: class first, then features.
    id_cols = ["class"]
    feat_cols = [c for c in df.columns if c not in id_cols]
    df = df[id_cols + feat_cols]
    flows_csv = os.path.join(out_dir, "stage1_flows.csv")
    df.to_csv(flows_csv, index=False)
    print(f"\nWrote {flows_csv}: {len(df):,} flows x {len(feat_cols)} features")

    with open(os.path.join(out_dir, "flow_extraction_meta.json"), "w") as fh:
        json.dump(dict(
            generated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            idle_timeout_sec=FLOW_IDLE_TIMEOUT,
            burst_gap_sec=0.5,
            pcap_summaries=summaries,
            total_flows=len(df),
            features=feat_cols,
        ), fh, indent=2)
    print("Wrote flow_extraction_meta.json")
    print("\nFeature columns:", feat_cols)
