#!/usr/bin/env python3
"""
Read-only verification of Task 6B's eight recommended features against the
actual DNN-EdgeIIoT CSV. Never loads the full file into memory; chunksize
kept at 100,000 rows. No output data is produced, only summary statistics.
"""

import csv
import numpy as np
import pandas as pd

CSV_PATH = "datasets/DNN-EdgeIIoT/DNN-EdgeIIoT-dataset.csv"
FEATURES = [
    "http.content_length",
    "tcp.len",
    "udp.time_delta",
    "dns.qry.qu",
    "dns.retransmission",
    "mqtt.hdrflags",
    "mqtt.len",
    "mbtcp.len",
]
CHUNK = 100_000
UNIQUE_CAP = 25

stats = {f: {"count": 0, "zero": 0, "missing": 0, "inf": 0,
             "min": None, "max": None, "sum": 0.0,
             "unique": set(), "negative": 0} for f in FEATURES}

attack_type_counts = {}
attack_label_counts = {}
consistency_mismatches = 0

for chunk in pd.read_csv(CSV_PATH, chunksize=CHUNK, encoding="utf-8", on_bad_lines="skip"):
    for f in FEATURES:
        s = pd.to_numeric(chunk[f], errors="coerce")
        missing = int(s.isna().sum())
        finite_mask = s.notna() & ~np.isinf(s)
        finite = s[finite_mask]
        inf = int((~s.notna() == False).sum()) - int(finite_mask.sum())  # placeholder, compute below
        inf = int((chunk[f].astype(str).str.lower().isin(["inf", "-inf", "infinity"])).sum())
        inf = int(np.isinf(pd.to_numeric(chunk[f], errors="coerce")).sum()) - int((~finite_mask).sum()) + int(((s.notna()) & np.isinf(s)).sum())
        zero = int((finite == 0).sum())
        negative = int((finite < 0).sum())
        st = stats[f]
        n = int(len(finite))
        st["count"] += n
        st["zero"] += zero
        st["missing"] += int(missing)
        st["inf"] += int(np.isinf(s[s.notna()]).sum())
        st["negative"] += negative
        st["sum"] += float(finite.sum())
        cmin, cmax = float(finite.min()), float(finite.max())
        st["min"] = cmin if st["min"] is None else min(st["min"], cmin)
        st["max"] = cmax if st["max"] is None else max(st["max"], cmax)
        if len(st["unique"]) < UNIQUE_CAP:
            for v in finite.unique():
                st["unique"].add(round(float(v), 4))
                if len(st["unique"]) >= UNIQUE_CAP:
                    break

    if "Attack_label" in chunk.columns and "Attack_type" in chunk.columns:
        for k, v in chunk["Attack_label"].astype(int).value_counts().items():
            attack_label_counts[int(k)] = attack_label_counts.get(int(k), 0) + int(v)
        at = chunk["Attack_type"].astype(str)
        for k, v in at.value_counts().items():
            attack_type_counts[k] = attack_type_counts.get(k, 0) + int(v)
        is_normal = at == "Normal"
        label0 = chunk["Attack_label"].astype(int) == 0
        consistency_mismatches += int((is_normal != label0).sum())

print(f"{'Feature':<24} {'count':>9} {'zero':>9} {'zero%':>7} {'min':>10} {'max':>10} {'mean':>10} {'neg':>6} {'missing':>8} {'inf':>5}")
for f in FEATURES:
    st = stats[f]
    n = st["count"]
    mean = st["sum"] / n if n else 0.0
    zero_pct = (st["zero"] / n * 100) if n else 0.0
    print(f"{f:<24} {n:>9} {st['zero']:>9} {zero_pct:>6.1f}% {st['min']:>10.3g} {st['max']:>10.3g} {mean:>10.3g} {st['negative']:>6} {st['missing']:>8} {st['inf']:>5}")
    print(f"   unique(sampled): {sorted(st['unique'])}")

print("\n--- Attack_label ---")
for k, v in sorted(attack_label_counts.items()):
    print(f"  {k}: {v:,}")
print("--- Attack_type ---")
for k, v in sorted(attack_type_counts.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v:,}")
print(f"\nRows where Attack_label consistency with Attack_type=='Normal' violated: {consistency_mismatches:,}")
total = sum(attack_type_counts.values())
print(f"Total rows accounted: {total:,}")

with open(CSV_PATH, "r", newline="", encoding="utf-8", errors="replace") as fh:
    header = next(csv.reader(fh))
print("\nHeader position of recommended features:")
for f in FEATURES:
    print(f"  {f}: index {header.index(f)}")
