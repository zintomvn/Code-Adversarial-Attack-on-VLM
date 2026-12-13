"""Exp19 analysis: stdlib + numpy only (no torch). Works on partial runs and says what is missing.

Writes <run-root>/summary.json, <run-root>/SUMMARY.md and, when matplotlib is importable,
<run-root>/exp19_curves.png. Decision rules are frozen in DESIGN_vi.md section 5.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ARMS = ('E19_a1_m0', 'E19_a2_m0', 'E19_a1_m09', 'E19_a2_m09')
CONTROL = 'E19_a1_m0'
PAIRS = (0, 10, 11, 12, 18)
FINAL_STEP = 300
LATE = range(201, 301)
PARITY_G_O_TOL = 1e-3
PARITY_D_TOL = 0.02
PROMOTE_D_MAX = 0.005
PROMOTE_RMS_MIN = 0.8
PROMOTE_PATH_RATIO = 1.25
REJECT_D_MEAN = 0.015
REJECT_PAIR_D = 0.01
REJECT_PAIR_COUNT = 4
EPS = 1e-9


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # a partially flushed last line on a live run
    return rows


def _mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else None


def pair_metrics(rows):
    """Metrics of one trajectory. Final values come from step 300; late values from steps 201-300."""
    by_step = {int(r['step']): r for r in rows}
    final = by_step.get(FINAL_STEP)
    late = [by_step[s] for s in LATE if s in by_step]
    metrics = dict(steps_done=max(by_step) if by_step else 0, has_final=final is not None)
    if final is not None:
        metrics.update(D=float(final['fixed_distance_after']), G=float(final['raw_losses']['G']),
                       O=float(final['raw_losses']['O']), panel_total=final.get('panel_total'),
                       rms=float(final['rms']), rms_corner16=float(final['rms_corner16']),
                       frac_ge15=float(final['frac_ge15']))
    metrics['late_steps'] = len(late)
    metrics['cos_G_O_late'] = _mean([r.get('cos_G_O') for r in late])
    metrics['sign_flip_late'] = _mean([r.get('sign_flip_fraction') for r in late])
    metrics['path_eff_late'] = _mean([r.get('path_efficiency_25') for r in late])
    metrics['updated_late'] = _mean([r.get('updated_fraction') for r in late])
    metrics['step1_G'] = float(by_step[1]['raw_losses']['G']) if 1 in by_step else None
    metrics['step1_O'] = float(by_step[1]['raw_losses']['O']) if 1 in by_step else None
    series = [(int(r['step']), r['fixed_distance_after'], r.get('panel_total'), r['rms'],
               r.get('path_efficiency_25')) for r in rows]
    metrics['series'] = series
    return metrics


def load_run(run_root, arms=ARMS, pairs=PAIRS):
    data = {}
    for arm in arms:
        data[arm] = {}
        for pid in pairs:
            directory = run_root / arm / f'{pid:04d}'
            receipt_path = directory / 'receipt.json'
            receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else None
            rows = read_jsonl(directory / 'trajectory.jsonl')
            if not rows and receipt is None:
                continue
            entry = pair_metrics(rows)
            entry['receipt_status'] = receipt.get('status') if receipt else 'missing_receipt'
            entry['sharpness'] = receipt.get('sharpness') if receipt else None
            data[arm][pid] = entry
    return data


def load_reference(inputs_dir):
    path = inputs_dir / 'inputs.json'
    if not path.exists():
        return {}
    document = json.loads(path.read_text(encoding='utf-8'))
    return {int(k): v for k, v in document.get('reference', {}).items()}


def parity(control, reference):
    """Control arm vs the stored E16 trajectory: step-1 G/O and final D. Recorded, not fatal."""
    rows = []
    for pid, entry in sorted(control.items()):
        ref = reference.get(pid, {})
        if '1' not in ref or entry.get('step1_G') is None:
            continue
        ref1, ref300 = ref['1'], ref.get('300')
        dG = abs(entry['step1_G'] - ref1['G'])
        dO = abs(entry['step1_O'] - ref1['O'])
        dD = None
        if entry.get('has_final') and ref300 is not None:
            dD = abs(entry['D'] - ref300['D'])
        rows.append(dict(pair_id=pid, step1_abs_diff_G=dG, step1_abs_diff_O=dO, final_abs_diff_D=dD,
                         step1_ok=bool(dG <= PARITY_G_O_TOL and dO <= PARITY_G_O_TOL),
                         final_ok=None if dD is None else bool(dD <= PARITY_D_TOL)))
    ok = bool(rows) and all(r['step1_ok'] and r['final_ok'] is not False for r in rows)
    return dict(pairs=rows, parity_ok=ok, tolerances=dict(G_O_step1=PARITY_G_O_TOL, D_final=PARITY_D_TOL))


def verdict(arm_metrics, control_metrics):
    """DESIGN section 5 applied to common pairs with a final step. Reject is checked first."""
    common = sorted(p for p in arm_metrics if p in control_metrics
                    and arm_metrics[p].get('has_final') and control_metrics[p].get('has_final'))
    n = len(common)
    if n == 0:
        return dict(verdict='MISSING', n_pairs=0, provisional=True)
    d_diff = [arm_metrics[p]['D'] - control_metrics[p]['D'] for p in common]
    rms_diff = [arm_metrics[p]['rms'] - control_metrics[p]['rms'] for p in common]
    arm_path = _mean([arm_metrics[p]['path_eff_late'] for p in common])
    ctrl_path = _mean([control_metrics[p]['path_eff_late'] for p in common])
    path_ratio = (arm_path / ctrl_path) if (arm_path is not None and ctrl_path not in (None, 0)) else None
    mean_dd = float(np.mean(d_diff))
    mean_drms = float(np.mean(rms_diff))
    # Thresholds are inclusive/exclusive as written in DESIGN section 5; EPS only absorbs float noise at exact ties.
    bad = int(sum(1 for d in d_diff if d > REJECT_PAIR_D + EPS))
    reject = mean_dd > REJECT_D_MEAN + EPS or bad >= REJECT_PAIR_COUNT
    promote = (not reject) and mean_dd <= PROMOTE_D_MAX + EPS and (
        mean_drms >= PROMOTE_RMS_MIN - EPS
        or (path_ratio is not None and path_ratio >= PROMOTE_PATH_RATIO - EPS))
    label = 'REJECT' if reject else ('PROMOTE' if promote else 'UNCLEAR')
    return dict(verdict=label, n_pairs=n, provisional=n < len(PAIRS), pairs=common,
                mean_D_diff=mean_dd, pairs_D_worse_over_0_01=bad, mean_rms_diff=mean_drms,
                path_eff_late_ratio=path_ratio,
                rules=dict(promote=f'mean dD<={PROMOTE_D_MAX} and (mean drms>={PROMOTE_RMS_MIN} or path ratio>={PROMOTE_PATH_RATIO})',
                           reject=f'mean dD>{REJECT_D_MEAN} or >= {REJECT_PAIR_COUNT} pairs with dD>{REJECT_PAIR_D}'))


def _fmt(value, digits=4):
    if value is None:
        return 'NA'
    return f'{value:.{digits}f}'


def build(run_root, inputs_dir=None, pairs=PAIRS):
    data = load_run(run_root, ARMS, pairs)
    reference = load_reference(inputs_dir) if inputs_dir else {}
    missing = [dict(arm=a, pair_id=p, reason='no trajectory/receipt') for a in ARMS for p in pairs
               if p not in data.get(a, {})]
    incomplete = [dict(arm=a, pair_id=p, steps_done=m['steps_done'])
                  for a in ARMS for p, m in data.get(a, {}).items() if not m['has_final']]
    control = data.get(CONTROL, {})
    summary = dict(run_root=str(run_root), pairs_requested=list(pairs), arms=list(ARMS),
                   missing_runs=missing, unfinished_runs=incomplete, per_arm={}, verdicts={},
                   parity=parity(control, reference) if reference else None)
    for arm in ARMS:
        entries = data.get(arm, {})
        finals = [m for m in entries.values() if m['has_final']]
        table = {str(p): {k: v for k, v in m.items() if k != 'series'} for p, m in sorted(entries.items())}
        means = {}
        for key in ('D', 'panel_total', 'G', 'O', 'rms', 'rms_corner16', 'frac_ge15', 'cos_G_O_late',
                    'sign_flip_late', 'path_eff_late', 'updated_late'):
            means[key] = _mean([m.get(key) for m in finals])
        sharp = [m['sharpness'] for m in finals if m.get('sharpness')]
        means['sharpness'] = {k: _mean([s[k] for s in sharp]) for k in ('r1', 'r2', 'r4')} if sharp else None
        summary['per_arm'][arm] = dict(pairs=table, means=means, n_final=len(finals))
        if arm != CONTROL:
            summary['verdicts'][arm] = verdict(entries, control)
    return summary, data


def write_markdown(summary, path):
    lines = ['# Exp19 SUMMARY (auto-generated by analyze.py)', '',
             f"Run root: `{summary['run_root']}`", '',
             'Research objective: test whether step size and momentum in the optimiser limit the E16 result '
             '(loss, crops, photo views, epsilon=16 unchanged). Judge and caption audit are not part of this file.', '']
    if summary['missing_runs'] or summary['unfinished_runs']:
        lines.append('## Missing or unfinished runs')
        for m in summary['missing_runs']:
            lines.append(f"- missing: {m['arm']} pair {m['pair_id']:04d} ({m['reason']})")
        for u in summary['unfinished_runs']:
            lines.append(f"- unfinished: {u['arm']} pair {u['pair_id']:04d} at step {u['steps_done']}")
        lines.append('')
    lines.append('## Per pair and arm at step 300')
    lines.append('| arm | pair | D | panel_total | G | O | rms | rms_corner16 | frac>=15 | cos_G_O late | sign_flip late | path eff late |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for arm in ARMS:
        for pid, m in summary['per_arm'][arm]['pairs'].items():
            if not m.get('has_final'):
                lines.append(f'| {arm} | {int(pid):04d} | steps {m["steps_done"]} | | | | | | | | | |')
                continue
            lines.append(f"| {arm} | {int(pid):04d} | {_fmt(m['D'])} | {_fmt(m.get('panel_total'))} | {_fmt(m['G'])} | "
                         f"{_fmt(m['O'])} | {_fmt(m['rms'], 3)} | {_fmt(m['rms_corner16'], 3)} | {_fmt(m['frac_ge15'], 3)} | "
                         f"{_fmt(m['cos_G_O_late'], 3)} | {_fmt(m['sign_flip_late'], 3)} | {_fmt(m['path_eff_late'], 3)} |")
    lines += ['', '## Means over finished pairs', '| arm | n | D | panel_total | rms | rms_corner16 | path eff late | sharpness r1 | r2 | r4 |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for arm in ARMS:
        block = summary['per_arm'][arm]
        mm = block['means']
        sh = mm.get('sharpness') or {}
        lines.append(f"| {arm} | {block['n_final']} | {_fmt(mm['D'])} | {_fmt(mm['panel_total'])} | {_fmt(mm['rms'], 3)} | "
                     f"{_fmt(mm['rms_corner16'], 3)} | {_fmt(mm['path_eff_late'], 3)} | {_fmt(sh.get('r1'), 3)} | "
                     f"{_fmt(sh.get('r2'), 3)} | {_fmt(sh.get('r4'), 3)} |")
    lines += ['', '## Verdicts vs E19_a1_m0 (DESIGN section 5, step 300)']
    for arm, v in summary['verdicts'].items():
        if v['verdict'] == 'MISSING':
            lines.append(f'- {arm}: MISSING (no common finished pairs)')
            continue
        prov = ' (provisional: fewer than 5 pairs)' if v['provisional'] else ''
        lines.append(f"- {arm}: **{v['verdict']}**{prov}; n={v['n_pairs']}, mean dD={_fmt(v['mean_D_diff'])}, "
                     f"pairs with dD>0.01: {v['pairs_D_worse_over_0_01']}, mean drms={_fmt(v['mean_rms_diff'], 3)}, "
                     f"path ratio={_fmt(v['path_eff_late_ratio'], 3)}")
    if summary.get('parity'):
        p = summary['parity']
        lines += ['', '## Parity of control vs stored E16 reference',
                  f"- parity_ok={p['parity_ok']} (step-1 G/O tol {PARITY_G_O_TOL}, final D tol {PARITY_D_TOL}). "
                  'If not ok, only within-session comparisons are valid.']
    else:
        lines += ['', '## Parity of control vs stored E16 reference', '- not computed (no inputs/reference given)']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_figure(data, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return False
    try:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        titles = ['D (fixed distance)', 'panel total (frozen views)', 'RMS of delta', 'path efficiency (25-step)']
        for ax, idx, title in zip(axes.ravel(), (1, 2, 3, 4), titles):
            for arm in ARMS:
                curves = {}
                for entry in data.get(arm, {}).values():
                    for row in entry['series']:
                        value = row[idx]
                        if value is not None:
                            curves.setdefault(row[0], []).append(value)
                if curves:
                    steps = sorted(curves)
                    ax.plot(steps, [float(np.mean(curves[s])) for s in steps], label=arm)
            ax.set_title(title)
            ax.set_xlabel('step')
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return True
    except Exception:
        return False


def run_analysis(run_root, inputs_dir=None, pairs=PAIRS):
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)  # a failed first run still gets a SUMMARY that says what is missing
    summary, data = build(run_root, inputs_dir, pairs)
    (run_root / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    write_markdown(summary, run_root / 'SUMMARY.md')
    figure = write_figure(data, run_root / 'exp19_curves.png')
    return summary, figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, default=None)
    parser.add_argument('--pairs', nargs='+', type=int, default=list(PAIRS))
    args = parser.parse_args(argv)
    summary, figure = run_analysis(args.run_root, args.inputs_dir, tuple(args.pairs))
    print(f"analysis written: {args.run_root / 'SUMMARY.md'} figure={figure}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
