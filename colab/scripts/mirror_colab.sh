#!/usr/bin/env bash
set -uo pipefail
cd /mnt/Storage/ProtoIDS
mkdir -p colab/results colab/logs
while true; do
  ts=$(date +%H:%M:%S)
  rsync -az colab-t4:/content/ProtoIDS/experiments/results/multiseed_protoids-xiiotid/ colab/results/multiseed_protoids-xiiotid/ >/tmp/opencode/mirror.err 2>&1
  rsync -az colab-t4:/content/multiseed_k5.log colab/logs/multiseed_k5.log >>/tmp/opencode/mirror.err 2>&1
  n=$(.venv/bin/python -c "import json,os; p='colab/results/multiseed_protoids-xiiotid/cells.json'; print(len(json.load(open(p))) if os.path.exists(p) else 0)" 2>/dev/null || echo "?")
  echo "[$ts] mirror ok, colab cells=$n/36" >> colab/logs/mirror.log
  sleep 180
done
