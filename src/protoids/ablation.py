import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from protoids.dataset import create_loaders_from_cache
from protoids.prototype_layer import PrototypeLayer
from protoids.training import load_checkpoint_for_resume, train_protoids
import torch.optim as optim

PHASES = [
    ('P0_full', []),
    ('P1_no_dropout', ['dropout']),
    ('P2_no_bn', ['dropout', 'bn']),
    ('P3_no_fc2', ['dropout', 'bn', 'fc2']),
    ('P4_no_fc1', ['dropout', 'bn', 'fc2', 'fc1']),
    ('P5_no_l2norm', ['dropout', 'bn', 'fc2', 'fc1', 'l2norm']),
    ('P6_no_compactness', ['dropout', 'bn', 'fc2', 'fc1', 'l2norm', 'compactness']),
    ('P7_no_kmeans', ['dropout', 'bn', 'fc2', 'fc1', 'l2norm', 'compactness', 'kmeans']),
    ('P8_frozen_prototypes', ['dropout', 'bn', 'fc2', 'fc1', 'l2norm', 'compactness', 'kmeans', 'freeze_prototypes']),
]


class AblationEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=32, dropout_rate=0.2, removed=()):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.removed = frozenset(removed)
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, 64)
        self.head64 = nn.Linear(64, embedding_dim)
        self.head128 = nn.Linear(128, embedding_dim)
        self.direct = nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        if 'fc1' in self.removed:
            embedding = self.direct(x)
        else:
            x = self.fc1(x)
            if 'bn' not in self.removed:
                x = self.bn1(x)
            x = F.relu(x)
            if 'dropout' not in self.removed:
                x = self.dropout(x)
            if 'fc2' in self.removed:
                embedding = self.head128(x)
            else:
                x = self.fc2(x)
                x = F.relu(x)
                embedding = self.head64(x)
        if 'l2norm' in self.removed:
            return embedding, embedding
        return embedding, F.normalize(embedding, p=2, dim=1)


class AblationProtoIDS(nn.Module):
    def __init__(self, input_dim, num_classes, embedding_dim=32,
                 num_prototypes_per_class=5, dropout_rate=0.2,
                 unknown_class_index=None, removed=()):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.num_prototypes_per_class = num_prototypes_per_class
        self.unknown_class_index = unknown_class_index
        self.dropout_rate = dropout_rate
        self.removed = frozenset(removed)
        self.num_known_classes = num_classes - 1 if unknown_class_index is not None else num_classes
        self.encoder = AblationEncoder(input_dim, embedding_dim, dropout_rate, removed)
        self.prototype_layer = PrototypeLayer(
            num_classes=self.num_known_classes,
            embedding_dim=embedding_dim,
            num_prototypes_per_class=num_prototypes_per_class)

    def forward(self, x):
        embedding, normalized_embedding = self.encoder(x)
        _, per_class_known = self.prototype_layer(normalized_embedding)
        if self.unknown_class_index is not None:
            fill = torch.full(
                (per_class_known.size(0), 1), fill_value=1e6,
                device=per_class_known.device, dtype=per_class_known.dtype)
            idx = self.unknown_class_index
            if idx == 0:
                per_class = torch.cat([fill, per_class_known], dim=1)
            elif idx == self.num_classes:
                per_class = torch.cat([per_class_known, fill], dim=1)
            else:
                per_class = torch.cat(
                    [per_class_known[:, :idx], fill, per_class_known[:, idx:]], dim=1)
        else:
            per_class = per_class_known
        return embedding, normalized_embedding, None, per_class

    def predict_class(self, normalized_embedding):
        _, per_class_known = self.prototype_layer(normalized_embedding)
        if self.unknown_class_index is not None:
            fill = torch.full(
                (per_class_known.size(0), 1), fill_value=1e6,
                device=per_class_known.device, dtype=per_class_known.dtype)
            idx = self.unknown_class_index
            if idx == 0:
                per_class = torch.cat([fill, per_class_known], dim=1)
            elif idx == self.num_classes:
                per_class = torch.cat([per_class_known, fill], dim=1)
            else:
                per_class = torch.cat(
                    [per_class_known[:, :idx], fill, per_class_known[:, idx:]], dim=1)
        else:
            per_class = per_class_known
        return per_class.argmin(dim=1), per_class.min(dim=1).values


def enforce_determinism(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class ResidentLoader:
    def __init__(self, loader, device, seed=42):
        ds = loader.dataset
        self.device = device
        self.unknown_class_index = getattr(ds, 'unknown_class_index', None)
        xs, ys = [], []
        for xb, yb in loader:
            xs.append(xb)
            ys.append(yb)
        self.X = torch.cat(xs).to(device)
        self.y = torch.cat(ys).to(device)
        self.n = len(self.y)
        self.batch_size = loader.batch_size
        self.generator = torch.Generator(device=self.X.device).manual_seed(seed)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def reseed(self, seed):
        self.generator.manual_seed(seed)

    def __iter__(self):
        perm = torch.randperm(self.n, device=self.X.device, generator=self.generator)
        for i in range(0, self.n, self.batch_size):
            idx = perm[i:i + self.batch_size]
            yield self.X[idx], self.y[idx]

    @property
    def dataset(self):
        return _View(self)


class _View:
    def __init__(self, loader):
        self.unknown_class_index = loader.unknown_class_index

    def get_unknown_class_index(self):
        return self.unknown_class_index

    def __len__(self):
        return 0


@torch.no_grad()
def distances(model, loader, device):
    model.eval()
    ds, ps, ys = [], [], []
    for xb, yb in loader:
        _, _, _, per_class = model(xb.to(device, non_blocking=True))
        pred = per_class.argmin(dim=1)
        if model.unknown_class_index is not None:
            known = per_class.clone()
            known[:, model.unknown_class_index] = float('inf')
            d = known.min(dim=1).values
        else:
            d = per_class.min(dim=1).values
        ds.append(d.cpu().numpy())
        ps.append(pred.cpu().numpy())
        ys.append(yb.detach().cpu().numpy())
    return np.concatenate(ds), np.concatenate(ps), np.concatenate(ys)


def metric_block(dist, pred, y, unknown_idx, threshold):
    is_unknown = y == unknown_idx
    flagged = dist > threshold
    tp = int(np.sum(flagged & is_unknown))
    fp = int(np.sum(flagged & ~is_unknown))
    fn = int(np.sum(~flagged & is_unknown))
    tn = int(np.sum(~flagged & ~is_unknown))
    known = ~is_unknown
    out = {
        'known_accuracy': float(np.mean(pred[known] == y[known])) if known.any() else 0.0,
        'unknown_detection_rate': float(tp / max(tp + fn, 1)),
        'true_far_unknown_accepted': float(fn / max(fn + tp, 1)),
        'open_set_far_known_rejected': float(fp / max(fp + tn, 1)),
        'unknown_f1': float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        'threshold': float(threshold),
        'n_known': int(known.sum()),
        'n_unknown': int(is_unknown.sum()),
    }
    try:
        out['auroc'] = float(roc_auc_score(is_unknown.astype(int), dist))
        out['aupr'] = float(average_precision_score(is_unknown.astype(int), dist))
    except ValueError:
        out['auroc'] = float('nan')
        out['aupr'] = float('nan')
    return out


def run_one(cfg, data, device):
    enforce_determinism(cfg['seed'])
    for loader in data['loaders']:
        loader.reseed(cfg['seed'])
    removed = cfg['removed']
    model = AblationProtoIDS(
        input_dim=data['input_dim'], num_classes=data['num_classes'],
        embedding_dim=cfg['embedding_dim'],
        num_prototypes_per_class=cfg['num_prototypes'],
        dropout_rate=cfg['dropout_rate'],
        unknown_class_index=data['unknown_idx'],
        removed=removed).to(device)
    if 'kmeans' not in removed:
        model.eval()
        embs, labs = [], []
        with torch.no_grad():
            for xb, yb in data['loaders'][0]:
                out = model.encoder(xb.to(device))
                embs.append(out[1].detach().cpu())
                labs.append(yb.detach().cpu())
        model.prototype_layer.initialize_prototypes(torch.cat(embs), torch.cat(labs))
    if 'freeze_prototypes' in removed:
        model.prototype_layer.prototypes.requires_grad_(False)
    lam = 0.0 if 'compactness' in removed else cfg['lambda_compact']
    ckpt_dir = cfg.get('checkpoint_dir')
    start_epoch = 0
    best_val_loss = float('inf')
    optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10)
    last_path = os.path.join(ckpt_dir, 'last.pth') if ckpt_dir else None
    if last_path and os.path.isfile(last_path):
        try:
            state = load_checkpoint_for_resume(last_path, model, optimizer, scheduler, device)
            start_epoch = state['start_epoch']
            best_val_loss = state['best_val_loss']
            print(f"  resumed {cfg['name']} s{cfg['seed']} at epoch {start_epoch}", flush=True)
        except Exception as exc:
            print(f"  resume failed for {cfg['name']} ({exc}); starting fresh", flush=True)
            start_epoch = 0
            best_val_loss = float('inf')
    t0 = time.time()
    train_protoids(
        model=model, train_loader=data['loaders'][0], val_loader=data['loaders'][1],
        device=device, num_epochs=cfg['epochs'], learning_rate=cfg['learning_rate'],
        lambda_compact=lam, class_weights=None, verbose=False, checkpoint_dir=ckpt_dir,
        start_epoch=start_epoch, best_val_loss=best_val_loss,
        optimizer=optimizer, scheduler=scheduler)
    secs = time.time() - t0
    unknown_idx = data['unknown_idx']
    d_val, p_val, y_val = distances(model, data['loaders'][1], device)
    thr = float(np.percentile(d_val[y_val != unknown_idx], cfg['threshold_percentile']))
    d_te, p_te, y_te = distances(model, data['loaders'][2], device)
    sweep = {}
    for pct in (80, 85, 90, 95, 97, 99):
        t = float(np.percentile(d_val[y_val != unknown_idx], pct))
        m = metric_block(d_te, p_te, y_te, unknown_idx, t)
        sweep[str(pct)] = {k: m[k] for k in
                           ('auroc', 'aupr', 'unknown_f1', 'unknown_detection_rate',
                            'known_accuracy', 'true_far_unknown_accepted', 'threshold')}
    return {
        'validation': metric_block(d_val, p_val, y_val, unknown_idx, thr),
        'test': metric_block(d_te, p_te, y_te, unknown_idx, thr),
        'threshold_sweep': sweep,
        'train_seconds': secs,
    }


def build_jobs(phase_epochs, full_epochs):
    jobs = []
    for name, removed in PHASES:
        epochs_list = full_epochs if name == 'P0_full' else [phase_epochs]
        for ep in epochs_list:
            jobs.append({'phase': name, 'removed': list(removed), 'epochs': ep})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', action='append', required=True)
    ap.add_argument('--phases', nargs='*', default=None)
    ap.add_argument('--phase-epochs', type=int, default=25)
    ap.add_argument('--full-epochs', nargs='*', type=int, default=[10, 25, 50])
    ap.add_argument('--seeds', nargs='*', type=int, default=[42, 7, 1234])
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--dim', type=int, default=32)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='experiments/results/ablation_phase')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    protocols = {}
    for spec in args.processed:
        tag, _, path = spec.partition('=')
        protocols[tag] = path
    jobs = build_jobs(args.phase_epochs, args.full_epochs)
    if args.phases:
        jobs = [j for j in jobs if j['phase'] in args.phases]
    total = len(protocols) * len(jobs) * len(args.seeds)
    print(f"protocols={list(protocols)} jobs={len(jobs)} seeds={args.seeds} total={total}", flush=True)
    for j in jobs:
        print(f"  {j['phase']} epochs={j['epochs']} removed={j['removed']}", flush=True)

    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    cells_path = os.path.join(args.out, 'cells.json')
    cells = {}
    if args.resume and os.path.isfile(cells_path):
        cells = json.load(open(cells_path))
        print(f"resuming {len(cells)} cells", flush=True)

    for tag, path in protocols.items():
        tr, va, te, num_classes, input_dim = create_loaders_from_cache(path, batch_size=256)
        meta = json.load(open(os.path.join(path, 'split_meta.json')))
        loaders = (ResidentLoader(tr, device, 42), ResidentLoader(va, device, 42),
                   ResidentLoader(te, device, 42))
        data = {'loaders': loaders, 'num_classes': num_classes, 'input_dim': input_dim,
                'unknown_idx': meta['unknown_class_index']}
        print(f"\n=== {tag} withheld={meta['withheld_classes']} dim={input_dim} "
              f"known={len(meta['known_classes'])} ===", flush=True)
        for job, seed in itertools.product(jobs, args.seeds):
            name = f"{job['phase']}_ep{job['epochs']}_k{args.k}_e{args.dim}"
            key = f"{tag}|{name}|s{seed}"
            if key in cells:
                print(f"  {key:<54} cached", flush=True)
                continue
            cfg = {'name': name, 'phase': job['phase'], 'removed': job['removed'],
                   'epochs': job['epochs'], 'seed': seed, 'num_prototypes': args.k,
                   'embedding_dim': args.dim, 'lambda_compact': 0.1, 'dropout_rate': 0.2,
                   'learning_rate': 1e-3, 'threshold_percentile': 95.0,
                   'checkpoint_dir': os.path.join(args.out, 'checkpoints', key.replace('|', '__').replace('/', '_'))}
            try:
                rec = run_one(cfg, data, device)
            except RuntimeError as exc:
                print(f"  {key:<54} FAILED {exc}", flush=True)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                continue
            cells[key] = {'protocol': tag, 'phase': job['phase'], 'removed': job['removed'],
                          'epochs': job['epochs'], 'k': args.k, 'dim': args.dim, 'seed': seed,
                          'validation': rec['validation'], 'test': rec['test'],
                          'threshold_sweep': rec.get('threshold_sweep'),
                          'train_seconds': rec['train_seconds']}
            v = rec['validation']
            print(f"  {name:<42} s{seed:<6} val AUROC={v['auroc']:.4f} AUPR={v['aupr']:.4f} "
                  f"unkF1={v['unknown_f1']:.4f} known={v['known_accuracy']:.4f} "
                  f"({rec['train_seconds']:.0f}s)", flush=True)
            with open(cells_path, 'w') as f:
                json.dump(cells, f, indent=2)
        del loaders
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    print(f"\ndone: {len(cells)} cells -> {cells_path}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
