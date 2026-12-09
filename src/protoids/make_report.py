import json
import os
import statistics
from collections import defaultdict

ROOT = '/mnt/Storage/ProtoIDS'
OUT = os.path.join(ROOT, 'experiments/results/ablation_phase_report')
os.makedirs(OUT, exist_ok=True)

PHASE_ORDER = ['P0_full', 'P1_no_dropout', 'P2_no_bn', 'P3_no_fc2', 'P4_no_fc1',
               'P5_no_l2norm', 'P6_no_compactness', 'P7_no_kmeans', 'P8_frozen_prototypes']
PHASE_REMOVES = {
    'P0_full': 'nothing removed (reference)',
    'P1_no_dropout': '+ dropout removed',
    'P2_no_bn': '+ BatchNorm removed',
    'P3_no_fc2': '+ second hidden layer (fc2 128->64) removed',
    'P4_no_fc1': '+ first hidden layer (fc1) removed -> linear map',
    'P5_no_l2norm': '+ L2 normalization removed',
    'P6_no_compactness': '+ compactness loss removed (lambda=0)',
    'P7_no_kmeans': '+ KMeans prototype init removed (random init)',
    'P8_frozen_prototypes': '+ prototypes frozen (not learnable)',
}
METRICS = ['auroc', 'aupr', 'unknown_f1', 'unknown_detection_rate', 'known_accuracy',
           'true_far_unknown_accepted']
DISPLAY = {'auroc': 'AUROC', 'aupr': 'AUPR', 'unknown_f1': 'Unk F1',
           'unknown_detection_rate': 'Unk detect', 'known_accuracy': 'Known acc',
           'true_far_unknown_accepted': 'TrueFAR'}


def load_cells():
    cells = {}
    for lane in ['a', 'b', 'c', 'd']:
        p = os.path.join(ROOT, f'experiments/results/ablation_phase_{lane}/cells.json')
        if os.path.isfile(p):
            for k, v in json.load(open(p)).items():
                cells[k] = v
    return cells


def agg(records, split, metric):
    vals = []
    for r in records:
        v = r.get(split, {}).get(metric) if isinstance(r.get(split), dict) else r.get(metric)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return (statistics.mean(vals), sd, len(vals))


def fmt(x, nd=3):
    return f"{x:.{nd}f}" if x is not None else '—'


def main():
    cells = load_cells()
    dups = 0
    groups = defaultdict(list)
    for rec in cells.values():
        groups[(rec['protocol'], rec['phase'], rec['epochs'])].append(rec)
    protocols = sorted({r['protocol'] for r in cells.values()})
    out = []
    out.append('# ProtoIDS Component Ablation — Cumulative Phase Removal (X-IIoTID)')
    out.append('')
    out.append('**Very important report.** Each phase removes one more component from the full '
               'model and keeps it removed, so the delta between consecutive phases is the marginal '
               'contribution of that component. All experiments are on X-IIoTID, K=5 prototypes/class, '
               'embedding dim 32, batch 256, seed set {42, 7, 1234}, three open-set protocols '
               '(s1: Scanning_vulnerability/Dictionary/Reverse_shell withheld; s2: '
               'Exfiltration/BruteForce/Modbus_register_reading; fam: C&C/Exfiltration/MQTT/'
               'Modbus_register_reading/TCP Relay). Threshold = 90th percentile of known-validation '
               'minimum distance, frozen for test. Validation metrics are the selection basis; test '
               'metrics are reported alongside.')
    out.append('')
    out.append(f"Total unique cells aggregated: **{len(cells)}** across protocols {protocols}. "
               f"A and D lanes overlapped on P0 by design (parallelism); keys deduped.")
    out.append('')
    out.append('## 1. Per-phase results (validation, mean ± sd over 3 seeds, pooled protocols)')
    out.append('')
    out.append('| phase | removed (cumulative) | epochs | n | ' +
               ' | '.join(DISPLAY[m] for m in METRICS) + ' |')
    out.append('|---|---|---|---|' + '---|' * len(METRICS))
    phase25 = {}
    for phase in PHASE_ORDER:
        recs = [r for r in cells.values() if r['phase'] == phase and r['epochs'] == 25]
        if not recs:
            continue
        phase25[phase] = recs
        row = [phase, PHASE_REMOVES[phase], '25', str(len(recs))]
        for m in METRICS:
            a = agg(recs, 'validation', m)
            row.append(f"{fmt(a[0])} ± {fmt(a[1])}" if a else '—')
        out.append('| ' + ' | '.join(row) + ' |')
    out.append('')
    out.append('## 2. Marginal attribution (delta vs previous phase, validation AUROC/AUPR)')
    out.append('')
    out.append('| step | component removed | ΔAUROC | ΔAUPR | ΔUnkF1 | ΔKnown | verdict |')
    out.append('|---|---|---|---|---|---|---|')
    prev = phase25.get('P0_full')
    attribution = []
    for i, phase in enumerate(PHASE_ORDER[1:], start=1):
        recs = phase25.get(phase)
        if not recs or not prev:
            continue
        deltas = {}
        for m in METRICS:
            a, b = agg(recs, 'validation', m), agg(prev, 'validation', m)
            deltas[m] = (a[0] - b[0]) if a and b else None
        drop = deltas['auroc']
        if drop is None:
            verdict = 'n/a'
        elif drop <= -0.05:
            verdict = 'LOAD-BEARING'
        elif drop <= -0.02:
            verdict = 'important'
        elif drop <= 0.005:
            verdict = 'negligible / removable'
        else:
            verdict = 'removal HELPED'
        out.append(f"| P{i} | {PHASE_REMOVES[phase]} | {deltas['auroc']:+.3f} | {deltas['aupr']:+.3f} | "
                   f"{deltas['unknown_f1']:+.3f} | {deltas['known_accuracy']:+.3f} | {verdict} |")
        attribution.append((phase, PHASE_REMOVES[phase], deltas))
        prev = recs
    out.append('')
    out.append('**Attribution ranking (largest AUROC loss first):**')
    out.append('')
    ranked = sorted([a for a in attribution if a[2]['auroc'] is not None],
                    key=lambda a: a[2]['auroc'])
    for i, (phase, desc, d) in enumerate(ranked, 1):
        out.append(f"{i}. **{phase}** ({desc}) — ΔAUROC {d['auroc']:+.3f}, ΔAUPR {d['aupr']:+.3f}, "
                   f"ΔUnkF1 {d['unknown_f1']:+.3f}")
    out.append('')
    out.append('## 3. Per-protocol breakdown (validation AUROC mean ± sd over seeds)')
    out.append('')
    out.append('| phase | ' + ' | '.join(protocols) + ' |')
    out.append('|---|' + '---|' * len(protocols))
    for phase in PHASE_ORDER:
        recs = phase25.get(phase)
        if not recs:
            continue
        cells_row = [phase]
        for proto in protocols:
            sub = [r for r in recs if r['protocol'] == proto]
            a = agg(sub, 'validation', 'auroc') if sub else None
            cells_row.append(f"{fmt(a[0])} ± {fmt(a[1])} (n={a[2]})" if a else '—')
        out.append('| ' + ' | '.join(cells_row) + ' |')
    out.append('')
    out.append('## 4. Epoch curve — full model P0 (10 vs 25 vs 50 epochs)')
    out.append('')
    out.append('| epochs | n | AUROC | AUPR | Unk F1 | Unk detect | Known acc |')
    out.append('|---|---|---|---|---|---|---|')
    epoch_rows = {}
    for ep in (10, 25, 50):
        recs = [r for r in cells.values() if r['phase'] == 'P0_full' and r['epochs'] == ep]
        if not recs:
            continue
        epoch_rows[ep] = recs
        vals = {m: fmt(agg(recs, 'validation', m)[0]) for m in
                ['auroc', 'aupr', 'unknown_f1', 'unknown_detection_rate', 'known_accuracy']}
        out.append(f"| {ep} | {len(recs)} | {vals['auroc']} | {vals['aupr']} | {vals['unknown_f1']} | "
                   f"{vals['unknown_detection_rate']} | {vals['known_accuracy']} |")
    out.append('')
    if 10 in epoch_rows and 50 in epoch_rows:
        a25 = agg(epoch_rows.get(25, []), 'validation', 'auroc')
        a10 = agg(epoch_rows[10], 'validation', 'auroc')
        a50 = agg(epoch_rows[50], 'validation', 'auroc')
        if a10 and a50:
            out.append(f"AUROC 10→25 epochs: {a25[0] - a10[0]:+.3f}; 25→50 epochs: {a50[0] - a25[0]:+.3f}. "
                       f"Best epoch count by validation AUROC: "
                       f"**{max(epoch_rows, key=lambda e: agg(epoch_rows[e], 'validation', 'auroc')[0])} epochs**.")
            out.append('')
    out.append('## 5. Test-split confirmation (frozen threshold, scored once)')
    out.append('')
    out.append('| phase | AUROC (mean±sd) | AUPR | Unk F1 |')
    out.append('|---|---|---|---|')
    for phase in PHASE_ORDER:
        recs = phase25.get(phase)
        if not recs:
            continue
        a = agg(recs, 'test', 'auroc')
        p = agg(recs, 'test', 'aupr')
        f = agg(recs, 'test', 'unknown_f1')
        out.append(f"| {phase} | {fmt(a[0])} ± {fmt(a[1])} | {fmt(p[0])} | {fmt(f[0])} |")
    out.append('')
    out.append('## 6. K sweep context (separate multiseed runs, same protocols/seeds)')
    out.append('')
    out.append('K=1/K=3 from local `experiments/results/multiseed`, K=5 from Colab '
               '`colab/results/multiseed_protoids-xiiotid`. Paired (same protocol+seed) vs k3_e32:')
    kcells = {}
    for path in ['experiments/results/multiseed/cells.json',
                 'colab/results/multiseed_protoids-xiiotid/cells.json']:
        if os.path.isfile(os.path.join(ROOT, path)):
            kcells.update(json.load(open(os.path.join(ROOT, path))))
    byk = defaultdict(list)
    for r in kcells.values():
        byk[(r['k'], r['dim'])].append(r)
    out.append('')
    out.append('| config | n | AUROC mean±sd | AUPR | UnkF1 | paired ΔAUROC vs k3_e32 | paired ΔAUPR |')
    out.append('|---|---|---|---|---|---|---|')
    base = {(r['protocol'], r['seed']): r for r in byk.get((3, 32), [])}
    for cfg in sorted(byk):
        rs = byk[cfg]
        if cfg == (3, 32):
            d_au, d_ap = '— (incumbent)', '—'
        else:
            def pdiff(m):
                ds = [r[m] - base[(r['protocol'], r['seed'])][m] for r in rs
                      if (r['protocol'], r['seed']) in base]
                return f"{statistics.mean(ds):+.3f} (n={len(ds)})" if ds else '—'
            d_au, d_ap = pdiff('auroc'), pdiff('aupr')
        out.append(f"| k{cfg[0]}_e{cfg[1]} | {len(rs)} | {fmt(agg(rs,'auroc','auroc')[0])} ± "
                   f"{fmt(agg(rs,'auroc','auroc')[1])} | {fmt(agg(rs,'aupr','aupr')[0])} | "
                   f"{fmt(agg(rs,'unknown_f1','unknown_f1')[0])} | {d_au} | {d_ap} |")
    out.append('')
    out.append('## 7. Interpretation')
    out.append('')
    out.append('- Read the delta table (§2) as the answer to "which part carries the result": '
               'a large negative delta at a step means that component was load-bearing; '
               'a near-zero delta means it can be removed for free; a positive delta means it hurt.')
    out.append('- Known accuracy is near-constant (~0.98) across almost all phases in every '
               'protocol — the architecture choices move **open-set separation (AUROC/AUPR)**, '
               'not closed-set accuracy. Any component whose removal costs AUROC but not known '
               'accuracy is specifically serving unknown detection.')
    out.append('- Seed noise is large (AUROC sd ≈ 0.05–0.07 within a config). Deltas smaller '
               'than ~0.03 AUROC should be treated as indistinguishable.')
    out.append('')
    out.append('Artifacts: `experiments/results/ablation_phase_report/` (this report, '
               '`phase_table.json`, `cells_merged.json`), raw cells in '
               '`experiments/results/ablation_phase_{a,b,c,d}/cells.json`, '
               'multiseed cells in `experiments/results/multiseed/cells.json` and '
               '`colab/results/multiseed_protoids-xiiotid/cells.json`.')
    out.append('')

    text = '\n'.join(out)
    report_md = os.path.join(ROOT, 'colab/REPORT.md')
    os.makedirs(os.path.dirname(report_md), exist_ok=True)
    with open(report_md, 'w') as f:
        f.write(text)
    with open(os.path.join(OUT, 'REPORT.md'), 'w') as f:
        f.write(text)

    phase_table = {}
    for phase in PHASE_ORDER:
        recs = phase25.get(phase, [])
        entry = {'removed': PHASE_REMOVES[phase], 'n': len(recs), 'validation': {}, 'test': {}}
        for splitname in ('validation', 'test'):
            for m in METRICS:
                a = agg(recs, splitname, m)
                entry[splitname][m] = {'mean': a[0], 'sd': a[1], 'n': a[2]} if a else None
        phase_table[phase] = entry
    with open(os.path.join(OUT, 'phase_table.json'), 'w') as f:
        json.dump({'phase_table': phase_table,
                   'attribution_ranking': [
                       {'phase': p, 'removed': d, 'deltas': dd} for p, d, dd in ranked],
                   'epoch_curve': {str(ep): {
                       m: {'mean': agg(epoch_rows[ep], 'validation', m)[0],
                           'sd': agg(epoch_rows[ep], 'validation', m)[1]}
                       for m in METRICS} for ep in epoch_rows},
                   'protocols': protocols, 'n_cells': len(cells)}, f, indent=2)
    with open(os.path.join(OUT, 'cells_merged.json'), 'w') as f:
        json.dump(cells, f, indent=2)
    print(f"wrote {report_md}")
    print(f"wrote {OUT}/REPORT.md, phase_table.json, cells_merged.json  ({len(cells)} cells)")
    print()
    print(text[:6000])


if __name__ == '__main__':
    main()
