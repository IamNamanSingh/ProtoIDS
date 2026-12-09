#!/usr/bin/env python3
"""X19 download helper: fetch a Kaggle dataset slug into a target dir, record size."""
import os, sys, json, shutil
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

REPO = Path("C:/Users/LENOVO/Desktop/workspace/Capstone Project").resolve()

def free_bytes(mount):
    st = os.statvfs(mount)
    return st.f_bavail * st.f_frsize

def main(slug, target_rel):
    target = (REPO / target_rel).resolve()
    target.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()  # uses ~/.kaggle/kaggle.json
    print(f"Downloading {slug} -> {target}")
    api.dataset_download_files(slug, path=str(target), quiet=False)
    files = list(target.rglob("*"))
    total = sum(f.stat().st_size for f in files if f.is_file())
    print(f"Files in {target}:")
    for f in sorted(files):
        if f.is_file():
            print(f"  {f.relative_to(target)}  {f.stat().st_size} bytes")
    print(f"TOTAL bytes in {target}: {total}  ({total/1024/1024:.2f} MB)")
    print(f"FREE C after: {free_bytes('C:/')/1024/1024/1024:.3f} GB  (floor 30 GB)")
    return target

if __name__ == "__main__":
    slug = sys.argv[1]
    target_rel = sys.argv[2]
    main(slug, target_rel)
