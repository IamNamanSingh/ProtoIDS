import json
import os
import statistics
from collections import defaultdict

ROOT = '/mnt/Storage/ProtoIDS'
OUT = os.path.join(ROOT, 'experiments/results/p3_verdict')
os.makedirs(OUT, exist_ok=True)
METRICS = ['auroc', 'aupr', 'unknown_f1', 'unknown_detection_rate', 'known_accuracy',
           'true_far_unknown_accepted', 'open_set_far_known_rejected']


def load(path):
    return json.load(open(path)) if os.path.isfile(path) else {}


def collect():
    cells = {}
    for lane in ('p3_validate_local_s1', 'p3_validate_local_s2', 'p3_validate_local_fam',
                 'p3_validate_colab'):
        src = os.path.join(ROOT, f'colab/results/{lane}/cells.json')
        if not os.path.isfile(src):
            src = os.path.join(ROOT, f'experiments/results/{lane}/cells.json')
        for k, v in load(src).items():
            cells[k] = v
    for lane in ('p3_validate_local50',):
        for k, v in load(os.path.join(ROOT, f'experiments/results/{lane}/cells.json')).items():
            cells[k] = v
    return cells


def agg(records, split, metric):
    vals = [r[split][metric] for r in records if r.get(split, {}).get(metric) is not None]
    if not vals:
        return None
    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0, len(vals))


def paired(cells, split='validation'):
    by = defaultdict(dict)
    for r in cells.values():
        if r['epochs'] != 25 or r['phase'] not in ('P0_full', 'P3_no_fc2'):
            continue
        by[(r['protocol'], r['seed'])][r['phase']] = r
    pairs = [(k, v['P0_full'], v['P3_no_fc2']) for k, v in by.items()
             if 'P0_full' in v and 'P3_no_fc2' in v]
    out = {}
    for m in METRICS:
        diffs = [p3[split][m] - p0[split][m] for _, p0, p3 in pairs]
        if not diffs:
            continue
        mean = statistics.mean(diffs)
        sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        ci = 1.96 * sd / (len(diffs) ** 0.5)
        out[m] = {'mean_diff': mean, 'sd_diff': sd, 'ci95': ci, 'n': len(diffs),
                  'verdict': 'better' if mean - ci > 0 else 'worse' if mean + ci < 0 else 'indistinguishable',
                  'diffs': [round(d, 4) for d in diffs]}
    return out, pairs


def main():
    cells = collect()
    out = []
    out.append('# P3 Validation Verdict — Simplified Encoder (X-IIoTID)')
    out.append('')
    out.append('Question: does removing dropout + BatchNorm + fc2 (P3) reliably beat the full '
               'model (P0), paired by protocol and seed, at K=5 / dim 64 / 25 epochs? '
               'Epochs 50 run as a secondary check. Threshold = 90th percentile of known-val '
               'minimum distance unless a sweep percentile is stated.')
    out.append('')
    out.append(f"Cells aggregated: **{len(cells)}**")
    out.append('')
    verdicts, pairs = paired(cells)
    out.append(f"## 1. Paired P3 − P0 (validation, 25 epochs, n={len(pairs)} protocol×seed pairs)")
    out.append('')
    out.append('| metric | P0 mean | P3 mean | paired Δ | 95% CI | verdict |')
    out.append('|---|---|---|---|---|---|')
    for m in METRICS:
        v = verdicts.get(m)
        if not v:
            continue
        p0 = [p[1]['validation'][m] for p in pairs]
        p3 = [p[2]['validation'][m] for p in pairs]
        out.append(f"| {m} | {statistics.mean(p0):.4f} | {statistics.mean(p3):.4f} | "
                   f"{v['mean_diff']:+.4f} | ±{v['ci95']:.4f} | {v['verdict']} |")
    out.append('')
    out.append('## 2. Per-protocol paired ΔAUROC (validation)')
    out.append('')
    out.append('| protocol | n | ΔAUROC mean | sd | all seeds positive? |')
    out.append('|---|---|---|---|---|')
    by_proto = defaultdict(list)
    for (proto, seed), p0, p3 in pairs:
        by_proto[proto].append(p3['validation']['auroc'] - p0['validation']['auroc'])
    for proto in sorted(by_proto):
        ds = by_proto[proto]
        out.append(f"| {proto} | {len(ds)} | {statistics.mean(ds):+.4f} | "
                   f"{statistics.stdev(ds) if len(ds)>1 else 0:.4f} | "
                   f"{'yes' if all(d > 0 for d in ds) else 'no'} |")
    out.append('')
    out.append('## 3. Epochs (P0 and P3, validation AUROC)')
    out.append('')
    out.append('| epochs | phase | n | AUROC mean±sd | AUPR | UnkF1 | Known acc |')
    out.append('|---|---|---|---|---|---|---|')
    for ep in (10, 25, 50):
        for phase in ('P0_full', 'P3_no_fc2'):
            recs = [r for r in cells.values() if r['phase'] == phase and r['epochs'] == ep]
            if not recs:
                continue
            def f(m):
                a = agg(recs, 'validation', m)
                return f"{a[0]:.3f}±{a[1]:.3f}" if a else '—'
            out.append(f"| {ep} | {phase} | {len(recs)} | {f('auroc')} | {f('aupr')} | "
                       f"{f('unknown_f1')} | {f('known_accuracy')} |")
    out.append('')
    out.append('## 4. Threshold sweep (test split, from stored cells)')
    out.append('')
    out.append('Percentiles were recorded per cell at test time. Threshold selection must use '
               'validation only in a real deployment; this table is descriptive.')
    out.append('')
    if any(r.get('threshold_sweep') for r in cells.values()):
        out.append('| pct | phase | AUROC | AUPR | UnkF1 | UnkDetect | KnownAcc | TrueFAR |')
        out.append('|---|---|---|---|---|---|---|---|')
        for phase in ('P0_full', 'P3_no_fc2'):
            for pct in ('80', '85', '90', '95', '97', '99'):
                vals = defaultdict(list)
                for r in cells.values():
                    if r['phase'] != phase or not r.get('threshold_sweep'):
                        continue
                    s = r['threshold_sweep'].get(pct)
                    if s:
                        for m in ('auroc', 'aupr', 'unknown_f1', 'unknown_detection_rate',
                                  'known_accuracy', 'true_far_unknown_accepted'):
                            if s.get(m) is not None:
                                vals[m].append(s[m])
                if vals:
                    out.append(f"| {pct} | {phase} | {statistics.mean(vals['auroc']):.3f} | "
                               f"{statistics.mean(vals['aupr']):.3f} | {statistics.mean(vals['unknown_f1']):.3f} | "
                               f"{statistics.mean(vals['unknown_detection_rate']):.3f} | "
                               f"{statistics.mean(vals['known_accuracy']):.3f} | "
                               f"{statistics.mean(vals['true_far_unknown_accepted']):.3f} |")
        out.append('')
    else:
        out.append('_No threshold sweep recorded in these cells (older cells). Run after this round._')
        out.append('')
    out.append('## 5. Recommendation')
    out.append('')
    au = verdicts.get('auroc', {})
    ap = verdicts.get('aupr', {})
    if au.get('verdict') == 'better' and ap.get('verdict') == 'better':
        out.append('**Adopt P3.** Both primary metrics improve significantly in the paired test. '
                   'Simplify `encoder.py` to one hidden layer without BatchNorm/dropout, then '
                   're-validate the K/dim choice on the simplified model before freezing.')
    elif au.get('verdict') == 'better' or ap.get('verdict') == 'better':
        out.append('**Adopt P3 (lean).** One primary metric improves significantly and none '
                   'regress significantly. Simplification is justified on parsimony plus the '
                   'positive paired result; confirm on the 50-epoch cells before freezing.')
    elif au.get('verdict') == 'worse' or ap.get('verdict') == 'worse':
        out.append('**Keep P0.** P3 regresses significantly on at least one primary metric. '
                   'The earlier s1-only result does not generalise.')
    else:
        out.append('**Indistinguishable.** P3 and P0 cannot be separated at this seed count. '
                   'Prefer P3 only on parsimony grounds, or run more seeds before deciding.')
    out.append('')
    out.append('Artifacts: `experiments/results/p3_verdict/` (this report, `paired.json`, '
               '`cells_merged.json`), mirrored to `colab/REPORT.md` sections by the main report '
               'generator.')
    out.append('')
    text = '\n'.join(out)
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as f:
        f.write(text)
    with open(os.path.join(ROOT, 'colab/REPORT.md'), 'a') as f:
        f.write('\n\n---\n\n' + text)
    with open(os.path.join(OUT, 'paired.json'), 'w') as f:
        json.dump({'paired_25ep': verdicts, 'n_pairs': len(pairs),
                   'per_protocol_auroc_diff': {p: [round(d, 4) for d in ds]
                                                for p, ds in by_proto.items()}}, f, indent=2)
    with open(os.path.join(OUT, 'cells_merged.json'), 'w') as f:
        json.dump(cells, f, indent=2)
    print(f"wrote {OUT}/REPORT.md ({len(cells)} cells, {len(pairs)} pairs)")
    print(text[:5000])


if __name__ == '__main__':
    main()
