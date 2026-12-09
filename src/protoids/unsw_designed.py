import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from protoids.dataset import MemmapDataset, _split_paths, create_data_loaders

DATA_DIR = 'datasets/unsw'
CATS = ['proto', 'service', 'state']
ENDPOINTS = ['srcip', 'dstip', 'sport', 'dsport']


def build_designed(data_dir=DATA_DIR, out_dir='experiments/processed/unsw_designed', seed=42):
    train_path = os.path.join(data_dir, 'UNSW_NB15_testing-set.csv')
    test_path = os.path.join(data_dir, 'UNSW_NB15_training-set.csv')
    df_tr = pd.read_csv(train_path, encoding='utf-8-sig', low_memory=False)
    df_te = pd.read_csv(test_path, encoding='utf-8-sig', low_memory=False)
    print(f"train file (175341 expected): {len(df_tr)} rows from {train_path}")
    print(f"test  file (82332 expected):  {len(df_te)} rows from {test_path}")

    classes = sorted(set(df_tr['attack_cat'].astype(str)) | set(df_te['attack_cat'].astype(str)))
    withheld = {'DoS'}
    known_list = [c for c in classes if c not in withheld]
    label_to_int = {c: i for i, c in enumerate(known_list)}
    unknown_idx = len(known_list)

    def to_labels(y):
        out = np.full(len(y), unknown_idx, dtype=np.int64)
        for c, i in label_to_int.items():
            out[y.astype(str).values == c] = i
        return out

    y_tr_all = to_labels(df_tr['attack_cat'])
    y_te = to_labels(df_te['attack_cat'])

    feature_cols = [c for c in df_tr.columns if c not in ('id', 'attack_cat', 'label')]

    def frames(df):
        nums, cats = [], {}
        for c in feature_cols:
            if c in CATS:
                cats[c] = sorted(df_tr[c].astype(str).unique().tolist())
            else:
                nums.append(c)
        return nums, cats

    numeric_cols, categories = frames(df_tr)

    def encode(df):
        parts = []
        for c in numeric_cols:
            parts.append(pd.to_numeric(df[c], errors='coerce').fillna(0).astype(np.float64))
        for c in CATS:
            if c not in df.columns:
                continue
            vals = df[c].astype(str)
            for lvl in categories[c]:
                parts.append((vals == lvl).astype(np.float64).rename(f"{c}={lvl}"))
        X = pd.concat(parts, axis=1)
        return X

    X_tr_all = encode(df_tr)
    feature_names = X_tr_all.columns.tolist()
    X_te_all = encode(df_te).reindex(columns=feature_names, fill_value=0)

    known_mask = y_tr_all != unknown_idx
    df_known = df_tr[known_mask].copy()
    X_known_all = X_tr_all[known_mask].copy()
    y_known_raw = df_known['attack_cat'].astype(str).values
    y_known = y_tr_all[known_mask]
    print(f"known-only train rows: {len(df_known)} (expected 118473 per designed protocol)")

    key_cols = [c for c in feature_cols if c not in ENDPOINTS]
    before = len(df_known)
    keep_mask = ~df_known.duplicated(subset=key_cols, keep='first')
    df_train_pool = df_known[keep_mask].reset_index(drop=True)
    X_pool = X_known_all[keep_mask].reset_index(drop=True)
    y_pool = y_known[keep_mask]
    y_pool_raw = y_known_raw[keep_mask.values]
    print(f"after dedupe: {len(df_train_pool)} (removed {before - len(df_train_pool)})")

    X_pool_np = X_pool.to_numpy(dtype=np.float64)
    means = X_pool_np.mean(axis=0)
    stds = X_pool_np.std(axis=0)
    mins, maxs = X_pool_np.min(axis=0), X_pool_np.max(axis=0)
    constant = mins == maxs
    constant_cols = [feature_names[i] for i in range(len(feature_names)) if constant[i]]
    if constant_cols:
        print(f"constant columns dropped: {constant_cols}")
    keep = ~constant
    final_features = [feature_names[i] for i in range(len(feature_names)) if keep[i]]
    means_f = means[keep]
    stds_f = np.where(stds[keep] == 0, 1.0, stds[keep])

    def scaled(arr):
        return np.clip((arr[:, keep] - means_f) / stds_f, -5, 5).astype(np.float32)

    X_pool_s = scaled(X_pool_np)
    X_test_s = scaled(X_te_all.to_numpy(dtype=np.float64))

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    for tr_rel, va_rel in sss.split(X_pool_s, y_pool_raw):
        pass
    X_train = X_pool_s[tr_rel]
    y_train = y_pool[tr_rel]
    X_val = X_pool_s[va_rel]
    y_val = y_pool[va_rel]

    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for name, X, y in (('train', X_train, y_train), ('validation', X_val, y_val), ('test', X_test_s, y_te)):
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        feats = np.memmap(os.path.join(d, 'features.dat'), dtype='float32', mode='w+', shape=X.shape)
        labs = np.memmap(os.path.join(d, 'labels.dat'), dtype='int64', mode='w+', shape=(len(y),))
        feats[:] = X
        labs[:] = y
        feats.flush(); labs.flush()
        counts[name] = int(len(y))

    meta = {
        'dataset': 'unsw_designed', 'processed_dir': out_dir,
        'csv_path': train_path, 'test_csv_path': test_path,
        'label_column': 'attack_cat', 'input_dim': len(final_features),
        'retained_features': final_features,
        'removed_columns': ['id', 'attack_cat', 'label'] + constant_cols,
        'withheld_classes': sorted(withheld), 'known_classes': known_list,
        'label_to_int': {c: int(i) for c, i in label_to_int.items()},
        'unknown_class_index': int(unknown_idx), 'open_set': True,
        'num_classes': len(known_list) + 1, 'split_strategy': 'official_partition_designed',
        'counts': counts, 'scaler_n_samples_seen': int(len(y_train)), 'split_seed': seed,
        'note': 'Kaggle partition filenames swapped vs row counts; files used by content. '
                'Dedupe on feature columns excluding endpoints; scaler fit on deduped known-train pool.',
        'categories': categories,
    }
    with open(os.path.join(out_dir, 'split_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    scaler = StandardScaler()
    scaler.mean_ = means_f
    scaler.scale_ = stds_f
    scaler.var_ = stds_f ** 2
    scaler.n_features_in_ = len(final_features)
    scaler.n_samples_seen_ = len(y_train)
    sdir = 'experiments/results/unsw_designed_prep'
    os.makedirs(sdir, exist_ok=True)
    joblib.dump(scaler, os.path.join(sdir, 'unsw_preprocessor.joblib'))
    with open(os.path.join(sdir, 'unsw_feature_manifest.json'), 'w') as f:
        json.dump({'original_columns': df_tr.columns.tolist(),
                   'retained_columns': final_features,
                   'removed_columns': meta['removed_columns'],
                   'label_column': 'attack_cat',
                   'categorical_columns': CATS, 'categories': categories,
                   'train_file': train_path, 'test_file': test_path}, f, indent=2)
    with open(os.path.join(sdir, 'unsw_label_mapping.json'), 'w') as f:
        json.dump({"multiclass": {"label_to_int": {c: int(i) for c, i in label_to_int.items()}},
                   "classes": known_list, "withheld_classes": sorted(withheld),
                   "unknown_class_index": int(unknown_idx)}, f, indent=2)

    def make(name, n):
        ds = MemmapDataset(*_split_paths(out_dir, name), n, len(final_features),
                           unknown_class_index=unknown_idx, label_mapping=label_to_int)
        return DataLoader(ds, batch_size=256, shuffle=(name == 'train'),
                          num_workers=0, pin_memory=False)

    loaders = (make('train', counts['train']), make('validation', counts['validation']),
               make('test', counts['test']))
    print(f"input_dim={len(final_features)} counts={counts} unknown_idx={unknown_idx}")
    for name, ld in zip(('train', 'validation', 'test'), loaders):
        y = np.asarray(ld.dataset.labels)
        print(f"  {name}: unknown rows {int((y == unknown_idx).sum())}")
    print(f"scaler n_samples_seen_={scaler.n_samples_seen_} (train rows {len(y_train)})")
    return meta


if __name__ == '__main__':
    build_designed()
