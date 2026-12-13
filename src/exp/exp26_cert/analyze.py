"""Exp26 analysis: stdlib + numpy only (no torch). Works on partial runs and says what is missing.

Writes <run-root>/summary.json, <run-root>/SUMMARY.md (Vietnamese) and, when matplotlib is importable,
loss_curves.png, gradient_curves.png, entity_recovery.png. Decision rules: DESIGN_vi.md section 5 and
IMPLEMENTATION_SPEC.md section 11. Recovery = (adv - source) / (target - source), per entity and per edge.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ARMS = ('E26A_10V', 'E26B_10V_OT', 'E26C_10V_ERT', 'E26D_10V_CERT')
TEN_VIEW = 'E26A_10V'
OT_ARM = 'E26B_10V_OT'
ERT_ARM = 'E26C_10V_ERT'
CERT_ARM = 'E26D_10V_CERT'
PAIRS = tuple(range(20))
FINAL_STEP = 300
WINDOW = range(151, 301)          # conflict and cosine averages: steps 151..300
LATE = range(201, 301)            # last 100 steps
REFERENCE_STEPS = (1, 50, 100, 150, 200, 250, 300)
EPS = 1e-9
H1_MARGIN = 0.005
H2_MARGIN = 0.05
H3_MARGIN = 0.05
H3_D_TOLERANCE = 0.01
RECOVERY_MIN_DENOMINATOR = 0.05
CONVERGED_TOLERANCE = 0.003
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 0
MAJORITY = 0.8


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
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def _window(by_step, key, steps=WINDOW):
    return _mean([by_step[s].get(key) if key in by_step[s] else None for s in steps if s in by_step])


def _transport(by_step, key, steps=WINDOW):
    values = []
    for s in steps:
        if s in by_step and by_step[s].get('transport') is not None:
            values.append(by_step[s]['transport'].get(key))
    return _mean(values)


def recovery(adv, source, target):
    """Per item: (adv - source) / (target - source); None when the denominator is below 0.05; mean of the rest."""
    values = []
    for a, s, t in zip(adv, source, target):
        denominator = t - s
        values.append(None if denominator < RECOVERY_MIN_DENOMINATOR else (a - s) / denominator)
    kept = [v for v in values if v is not None]
    return values, (float(np.mean(kept)) if kept else None)


def pair_metrics(rows):
    by_step = {int(r['step']): r for r in rows}
    final = by_step.get(FINAL_STEP)
    metrics = dict(steps_done=max(by_step) if by_step else 0, has_final=final is not None)
    metrics['series'] = {int(s): dict(G=by_step[s]['G'], O=by_step[s]['O'], L=by_step[s].get('L'), D=by_step[s]['D'],
                                      cos_GO=by_step[s].get('cos_GO'), cos_GL=by_step[s].get('cos_GL'),
                                      cos_OL=by_step[s].get('cos_OL'))
                         for s in by_step}
    metrics['views_series'] = [(int(s), by_step[s]['views_diagnostic']['pairwise_cos_mean'],
                                by_step[s]['views_diagnostic']['coordinate_cancellation'])
                               for s in sorted(by_step) if by_step[s].get('views_diagnostic')]
    if final is not None:
        metrics.update(D=float(final['D']), G=float(final['G']), O=float(final['O']),
                       L_E=final.get('L_E'), L_R=final.get('L_R'), rms=float(final['rms']),
                       linf=float(final['linf']))
        panel = final.get('er_panel')
        metrics['er_entity'] = panel['entity_cos'] if panel else None
        metrics['er_edge'] = panel['edge_cos'] if panel else None
    metrics['D250'] = float(by_step[250]['D']) if 250 in by_step else None
    metrics['cos_OL_window'] = _window(by_step, 'cos_OL')
    metrics['cos_GO_window'] = _window(by_step, 'cos_GO')
    metrics['cos_GL_window'] = _window(by_step, 'cos_GL')
    metrics['conflict_G_window'] = _transport(by_step, 'conflict_mass_G')
    metrics['conflict_O_window'] = _transport(by_step, 'conflict_mass_O')
    metrics['entropy_window'] = _transport(by_step, 'entropy')
    late = [s for s in LATE if s in by_step and (s - 1) in by_step]
    metrics['D_rise_fraction_late'] = (float(np.mean([by_step[s]['D'] > by_step[s - 1]['D'] for s in late]))
                                       if late else None)
    metrics['loss_gain_late'] = ((by_step[200]['G'] + by_step[200]['O']) - (by_step[300]['G'] + by_step[300]['O'])
                                 if 200 in by_step and 300 in by_step else None)
    return metrics


def load_run(run_root, pairs=PAIRS):
    data = {}
    for arm in ARMS:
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
            data[arm][pid] = entry
    return data


def load_reference(inputs_dir):
    """Exp16 reference: D at the stored steps, per pair (from inputs.json)."""
    path = inputs_dir / 'inputs.json' if inputs_dir else None
    if path is None or not path.exists():
        return {}
    document = json.loads(path.read_text(encoding='utf-8'))
    return {int(k): v for k, v in document.get('reference', {}).items()}


def load_er_reference(run_root, pid):
    path = run_root / 'er' / f'{pid:04d}' / 'er_reference.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def paired_bootstrap(diffs):
    values = np.array([d for d in diffs if d is not None], dtype=float)
    if values.size == 0:
        return None
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    indices = generator.integers(0, values.size, size=(BOOTSTRAP_DRAWS, values.size))
    draws = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), low=float(np.percentile(draws, 2.5)),
                high=float(np.percentile(draws, 97.5)), n=int(values.size), label=f'n={values.size}')


def majority_count(n):
    return max(1, math.ceil(MAJORITY * n - EPS))


def _pairs_with(data, arm, pairs):
    return [p for p in pairs if p in data.get(arm, {}) and data[arm][p]['has_final']]


def verdicts(data, reference, er_refs, pairs=PAIRS):
    """H1-H3 with the DESIGN section 5 rules. Each returns verdict, n, the paired differences and intervals."""
    out = {}
    planned_pairs = len(PAIRS)
    required_pairs = majority_count(planned_pairs)
    common = _pairs_with(data, TEN_VIEW, pairs)
    d_diffs = {p: data[TEN_VIEW][p]['D'] - reference[p]['300']['D'] for p in common if p in reference
               and '300' in reference[p]}
    h1_values = list(d_diffs.values())
    h1_mean = _mean(h1_values)
    if h1_mean is None:
        h1 = 'MISSING'
    elif h1_mean <= -H1_MARGIN + EPS:
        h1 = 'PASS'
    elif h1_mean >= H1_MARGIN - EPS:
        h1 = 'FAIL'
    else:
        h1 = 'UNCLEAR'
    out['H1'] = dict(question='10 view tốt hơn Exp16 (D của E26A − D của Exp16 tại bước 300)',
                     verdict=h1, n=len(h1_values), mean_difference=h1_mean,
                     interval=paired_bootstrap(h1_values), pairs=d_diffs,
                     provisional=len(h1_values) < planned_pairs, missing_pairs=sorted(set(PAIRS) - set(d_diffs)))
    # H2: cos(O, local) of CERT vs OT (mean >= 0.05) and CERT vs ERT in at least 16 of the 20 planned pairs
    h2_pairs = [p for p in pairs if all(p in data.get(a, {}) and data[a][p]['has_final'] for a in (CERT_ARM, OT_ARM, ERT_ARM))]
    h2_diff = {p: data[CERT_ARM][p]['cos_OL_window'] - data[OT_ARM][p]['cos_OL_window'] for p in h2_pairs
               if data[CERT_ARM][p]['cos_OL_window'] is not None and data[OT_ARM][p]['cos_OL_window'] is not None}
    h2_mean = _mean(list(h2_diff.values()))
    above_ert = 0
    for p in h2_diff:
        ert_value = data[ERT_ARM][p]['cos_OL_window']
        if ert_value is not None and data[CERT_ARM][p]['cos_OL_window'] > ert_value + EPS:
            above_ert += 1
    n2 = len(h2_diff)
    if h2_mean is None:
        h2 = 'MISSING'
    elif h2_mean >= H2_MARGIN - EPS and above_ert >= required_pairs:
        h2 = 'PASS'
    elif h2_mean <= EPS:
        h2 = 'FAIL'
    else:
        h2 = 'UNCLEAR'
    out['H2'] = dict(question='CERT giảm conflict local–O (cos(O, local) trung bình bước 151–300)',
                     verdict=h2, n=n2, mean_difference=h2_mean, pairs_above_ert=above_ert,
                     required_pairs_above_ert=required_pairs, interval=paired_bootstrap(list(h2_diff.values())),
                     pairs=h2_diff, provisional=n2 < planned_pairs,
                     missing_pairs=sorted(set(PAIRS) - set(h2_diff)))
    # H3: entity and relation recovery of CERT above 10V by 0.05 in >= 16/20 pairs; D not worse by more than 0.01
    entity_diff, relation_diff, d_cert_minus_10v = {}, {}, {}
    for p in pairs:
        if p not in data.get(TEN_VIEW, {}) or p not in data.get(CERT_ARM, {}):
            continue
        ref = er_refs.get(p)
        if not (data[TEN_VIEW][p]['has_final'] and data[CERT_ARM][p]['has_final'] and ref):
            continue
        if any(data[arm][p].get(key) is None for arm in (TEN_VIEW, CERT_ARM) for key in ('er_entity', 'er_edge')):
            continue
        rec = {}
        for arm in (TEN_VIEW, CERT_ARM):
            entity_values, entity_mean = recovery(data[arm][p]['er_entity'], ref['source']['entity_cos'],
                                                  ref['target']['entity_cos'])
            edge_values, edge_mean = recovery(data[arm][p]['er_edge'], ref['source']['edge_cos'],
                                              ref['target']['edge_cos'])
            rec[arm] = dict(entity=entity_mean, relation=edge_mean)
        if rec[TEN_VIEW]['entity'] is not None and rec[CERT_ARM]['entity'] is not None:
            entity_diff[p] = rec[CERT_ARM]['entity'] - rec[TEN_VIEW]['entity']
        if rec[TEN_VIEW]['relation'] is not None and rec[CERT_ARM]['relation'] is not None:
            relation_diff[p] = rec[CERT_ARM]['relation'] - rec[TEN_VIEW]['relation']
        d_cert_minus_10v[p] = data[CERT_ARM][p]['D'] - data[TEN_VIEW][p]['D']
    e_mean, r_mean = _mean(list(entity_diff.values())), _mean(list(relation_diff.values()))
    d_mean = _mean(list(d_cert_minus_10v.values()))
    n3 = len(entity_diff)
    def _enough(diffs):
        return sum(1 for v in diffs.values() if v >= H3_MARGIN - EPS) >= required_pairs if diffs else False
    if e_mean is None or r_mean is None:
        h3 = 'MISSING'
    elif e_mean <= EPS or r_mean <= EPS:
        h3 = 'FAIL'
    elif (e_mean >= H3_MARGIN - EPS and r_mean >= H3_MARGIN - EPS and _enough(entity_diff)
          and _enough(relation_diff) and d_mean is not None and d_mean <= H3_D_TOLERANCE + EPS):
        h3 = 'PASS'
    else:
        h3 = 'UNCLEAR'
    out['H3'] = dict(question='CERT giữ bố cục tốt hơn 10V (phục hồi entity và relation)', verdict=h3, n=n3,
                     entity_mean_difference=e_mean, relation_mean_difference=r_mean,
                     entity_interval=paired_bootstrap(list(entity_diff.values())),
                     relation_interval=paired_bootstrap(list(relation_diff.values())),
                     D_mean_difference_cert_minus_10v=d_mean, entity_pairs=entity_diff,
                     relation_pairs=relation_diff, required_pairs=required_pairs,
                     entity_pairs_passing=sum(v >= H3_MARGIN - EPS for v in entity_diff.values()),
                     relation_pairs_passing=sum(v >= H3_MARGIN - EPS for v in relation_diff.values()),
                     overlap_pairs_passing=sorted(p for p in set(entity_diff) & set(relation_diff)
                                                  if entity_diff[p] >= H3_MARGIN - EPS and relation_diff[p] >= H3_MARGIN - EPS),
                     provisional=any(len(d) < planned_pairs for d in (entity_diff, relation_diff, d_cert_minus_10v)),
                     missing_entity_pairs=sorted(set(PAIRS) - set(entity_diff)),
                     missing_relation_pairs=sorted(set(PAIRS) - set(relation_diff)))
    return out


def convergence(data, arms=ARMS, pairs=PAIRS):
    result = {}
    for arm in arms:
        finals = [data[arm][p] for p in _pairs_with(data, arm, pairs)]
        if not finals:
            result[arm] = dict(converged=None)
            continue
        d250 = _mean([m['D250'] for m in finals])
        d300 = _mean([m['D'] for m in finals])
        gain = _mean([m['loss_gain_late'] for m in finals])
        rise = _mean([m['D_rise_fraction_late'] for m in finals])
        result[arm] = dict(D250=d250, D300=d300, delta_D=(None if d250 is None or d300 is None else abs(d300 - d250)),
                           converged=(None if d250 is None or d300 is None else abs(d300 - d250) < CONVERGED_TOLERANCE),
                           loss_gain_last100=gain, fraction_D_rises_last100=rise, n=len(finals))
    return result


def arm_means(data, pairs=PAIRS):
    table = {}
    for arm in ARMS:
        finals = [data[arm][p] for p in _pairs_with(data, arm, pairs)]
        table[arm] = dict(n=len(finals), D=_mean([m['D'] for m in finals]), G=_mean([m['G'] for m in finals]),
                          O=_mean([m['O'] for m in finals]), L_E=_mean([m['L_E'] for m in finals]),
                          L_R=_mean([m['L_R'] for m in finals]), cos_OL_window=_mean([m['cos_OL_window'] for m in finals]),
                          conflict_G_window=_mean([m['conflict_G_window'] for m in finals]),
                          conflict_O_window=_mean([m['conflict_O_window'] for m in finals]),
                          rms=_mean([m['rms'] for m in finals]))
    return table


def _fmt(value, digits=4):
    if value is None:
        return 'NA'
    return f'{value:.{digits}f}'


def build(run_root, inputs_dir=None, pairs=PAIRS):
    data = load_run(run_root, pairs)
    reference = load_reference(inputs_dir) if inputs_dir else {}
    er_refs = {p: load_er_reference(run_root, p) for p in pairs}
    er_refs = {p: r for p, r in er_refs.items() if r is not None}
    missing = [dict(arm=a, pair_id=p, reason='no trajectory/receipt') for a in ARMS for p in pairs
               if p not in data.get(a, {})]
    unfinished = [dict(arm=a, pair_id=p, steps_done=m['steps_done'])
                  for a in ARMS for p, m in data.get(a, {}).items() if not m['has_final']]
    summary = dict(run_root=str(run_root), pairs_requested=list(pairs), arms=list(ARMS), missing_runs=missing,
                   unfinished_runs=unfinished, provisional=bool(missing or unfinished),
                   means=arm_means(data, pairs), convergence=convergence(data, pairs=pairs),
                   verdicts=verdicts(data, reference, er_refs, pairs), exp16_D300={
                       str(p): reference[p]['300']['D'] for p in pairs if p in reference and '300' in reference[p]},
                   er_reference_available=sorted(er_refs), heldout=None)
    heldout_path = run_root / 'heldout.json'
    if heldout_path.exists():
        summary['heldout'] = json.loads(heldout_path.read_text(encoding='utf-8'))
    summary['provisional'] = summary['provisional'] or any(v.get('provisional', False) for v in summary['verdicts'].values())
    return summary, data, er_refs, reference


def _verdict_line(name, block):
    label = block['verdict']
    provisional = ' (tạm thời: chưa đủ 20 cặp hợp lệ)' if block.get('provisional', block.get('n', 0) < len(PAIRS)) else ''
    return f'- **{name}: {label}**{provisional}; n={block.get("n")}'


def write_markdown(summary, data, er_refs, path):
    v = summary['verdicts']
    lines = ['# Exp26 CERT: tóm tắt (tự động từ analyze.py)', '',
             f"Thư mục chạy: `{summary['run_root']}`", '',
             'Mục tiêu: trên 20 cặp FOA, kiểm tra 10 spatial view, ghép entity–relation và chi phí conflict bậc nhất '
             'có tối ưu loss và gradient tốt hơn Exp16 hay không. Không có caption hay judge trong file này; '
             'điểm benchmark là một bước khác.', '']
    complete = len(_pairs_with(data, TEN_VIEW, PAIRS))
    lines.append(f'Trạng thái: {complete}/{len(PAIRS)} cặp đã đủ 300 bước ở nhánh E26A.'
                 + (' Kết quả tạm thời.' if summary['provisional'] else ''))
    if summary['missing_runs'] or summary['unfinished_runs']:
        lines += ['', '## Thiếu hoặc chưa xong']
        lines += [f"- thiếu: {m['arm']} cặp {m['pair_id']:04d}" for m in summary['missing_runs']]
        lines += [f"- chưa xong: {u['arm']} cặp {u['pair_id']:04d} tại bước {u['steps_done']}"
                  for u in summary['unfinished_runs']]
    lines += ['', '## Câu hỏi 1: 10 view có tốt hơn Exp16 không?', '| nhánh | D trung bình (bước 300) |', '|---|---|']
    means = summary['means']
    lines.append(f"| Exp16 (tham chiếu, 5 view) | {_fmt(_mean(list(summary['exp16_D300'].values())))} |")
    lines.append(f"| E26A_10V | {_fmt(means[TEN_VIEW]['D'])} |")
    lines += ['', '## Câu hỏi 2: CERT có giảm conflict local–O không?',
              '| nhánh | cos(O, local) trung bình 151–300 | conflict G | conflict O |', '|---|---|---|---|']
    for arm in ARMS[1:]:
        m = means[arm]
        lines.append(f"| {arm} | {_fmt(m['cos_OL_window'])} | {_fmt(m['conflict_G_window'], 3)} | "
                     f"{_fmt(m['conflict_O_window'], 3)} |")
    lines += ['', '## Câu hỏi 3: giữ bố cục?',
              '| nhánh | phục hồi entity (bước 300, TB cặp) | phục hồi relation |', '|---|---|---|']
    for arm in ARMS:
        ent = [recovery(data[arm][p]['er_entity'], er_refs[p]['source']['entity_cos'],
                        er_refs[p]['target']['entity_cos'])[1] for p in er_refs if p in data.get(arm, {})
               and data[arm][p]['has_final'] and data[arm][p]['er_entity'] is not None]
        rel = [recovery(data[arm][p]['er_edge'], er_refs[p]['source']['edge_cos'],
                        er_refs[p]['target']['edge_cos'])[1] for p in er_refs if p in data.get(arm, {})
               and data[arm][p]['has_final'] and data[arm][p]['er_edge'] is not None]
        lines.append(f'| {arm} | {_fmt(_mean(ent), 3)} | {_fmt(_mean(rel), 3)} |')
    lines += ['', '## Quyết định (quy tắc DESIGN mục 5, khoảng bootstrap ghép cặp, 2000 lần, seed 0)']
    lines.append(_verdict_line('H1', v['H1']) + f"; hiệu D = {_fmt(v['H1']['mean_difference'])}")
    lines.append(_verdict_line('H2', v['H2']) + f"; hiệu cos(O, local) = {_fmt(v['H2']['mean_difference'])}, "
                 f"số cặp CERT > ERT = {v['H2']['pairs_above_ert']}")
    lines.append(_verdict_line('H3', v['H3']) + f"; hiệu entity = {_fmt(v['H3']['entity_mean_difference'], 3)}, "
                 f"hiệu relation = {_fmt(v['H3']['relation_mean_difference'], 3)}, "
                 f"hiệu D (CERT − 10V) = {_fmt(v['H3']['D_mean_difference_cert_minus_10v'])}")
    lines += [f"- Ngưỡng số cặp cố định: {majority_count(len(PAIRS))}/{len(PAIRS)}; không giảm khi có giá trị null.",
              f"- H2 thiếu/không hợp lệ: {v['H2'].get('missing_pairs', [])}",
              f"- H3 entity đạt: {v['H3'].get('entity_pairs_passing', 0)}; relation đạt: {v['H3'].get('relation_pairs_passing', 0)}.",
              f"- H3 entity thiếu/không hợp lệ: {v['H3'].get('missing_entity_pairs', [])}; relation: {v['H3'].get('missing_relation_pairs', [])}."]
    lines += ['', 'Khoảng tin cậy ghép cặp với n=20 chỉ mô tả cohort đã khóa; không kết luận cho cả tập.']
    lines += ['', '## Hội tụ (đã hội tụ: |D300 − D250| < 0,003)',
              '| nhánh | D300 | |D300 − D250| | đã hội tụ | tăng loss 100 bước cuối | tỉ lệ bước D tăng |',
              '|---|---|---|---|---|---|']
    for arm in ARMS:
        c = summary['convergence'][arm]
        lines.append(f"| {arm} | {_fmt(c.get('D300'))} | {_fmt(c.get('delta_D'))} | {c.get('converged')} | "
                     f"{_fmt(c.get('loss_gain_last100'))} | {_fmt(c.get('fraction_D_rises_last100'), 3)} |")
    heldout = summary.get('heldout')
    lines += ['', '## Đọc held-out', '- ' + ('không có dữ liệu (chưa chạy hoặc không có bản cache)' if not heldout
                                            else f"trạng thái: {heldout.get('status')}")]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def pair_entity_recovery(data, er_refs, arm, pid):
    """Mean entity recovery of one arm (or of Exp16 when arm == 'Exp16') on one pair; None if unavailable."""
    ref = er_refs.get(pid)
    if ref is None:
        return None
    if arm == 'Exp16':
        values = ref.get('exp16', {}).get('entity_cos')
    else:
        entry = data.get(arm, {}).get(pid)
        values = entry.get('er_entity') if entry and entry.get('has_final') else None
    if values is None:
        return None
    return recovery(values, ref['source']['entity_cos'], ref['target']['entity_cos'])[1]


def write_figures(data, run_root, reference, er_refs):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return dict(loss_curves=False, gradient_curves=False, entity_recovery=False)

    def curves(arm, key):
        table = {}
        for entry in data.get(arm, {}).values():
            for step, values in entry['series'].items():
                if values.get(key) is not None:
                    table.setdefault(step, []).append(values[key])
        steps = sorted(table)
        return steps, [float(np.mean(table[s])) for s in steps]

    result = {}
    try:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, key in zip(axes.ravel(), ('G', 'O', 'L', 'D')):
            for arm in ARMS:
                steps, values = curves(arm, key)
                if steps:
                    ax.plot(steps, values, label=arm)
            ax.set_title(key)
            ax.set_xlabel('step')
        exp16_points = {}
        for pid in PAIRS:
            for step in REFERENCE_STEPS:
                if pid in reference and str(step) in reference[pid]:
                    exp16_points.setdefault(step, []).append(reference[pid][str(step)]['D'])
        if exp16_points:
            steps = sorted(exp16_points)
            axes[1, 1].plot(steps, [float(np.mean(exp16_points[s])) for s in steps], 'k*--', label='Exp16 (D)')
        axes[0, 0].legend(fontsize=7)
        axes[1, 1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run_root / 'loss_curves.png', dpi=110)
        plt.close(fig)
        result['loss_curves'] = True
    except Exception:
        result['loss_curves'] = False
    try:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, key in zip((axes[0, 0], axes[0, 1], axes[1, 0]), ('cos_GO', 'cos_GL', 'cos_OL')):
            for arm in ARMS:
                steps, values = curves(arm, key)
                if steps:
                    ax.plot(steps, values, label=arm)
            ax.set_title(key)
            ax.set_xlabel('step')
        for arm in ARMS:
            by_step = {}
            for entry in data.get(arm, {}).values():
                for step, pairwise, _cancel in entry['views_series']:
                    by_step.setdefault(step, []).append(pairwise)
            if by_step:
                steps = sorted(by_step)
                axes[1, 1].plot(steps, [float(np.mean(by_step[s])) for s in steps], label=arm)
        axes[1, 1].set_title('view pairwise cosine (mean over pairs)')
        axes[1, 1].set_xlabel('step')
        axes[0, 0].legend(fontsize=7)
        axes[1, 1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run_root / 'gradient_curves.png', dpi=110)
        plt.close(fig)
        result['gradient_curves'] = True
    except Exception:
        result['gradient_curves'] = False
    try:
        fig, ax = plt.subplots(figsize=(9, 4))
        width = 0.16
        names = list(ARMS) + ['Exp16']
        for index, arm in enumerate(names):
            heights = [pair_entity_recovery(data, er_refs, arm, p) for p in PAIRS]
            heights = [0.0 if h is None else h for h in heights]
            ax.bar(np.arange(len(PAIRS)) + index * width, heights, width, label=arm)
        ax.set_xticks(np.arange(len(PAIRS)) + width * len(names) / 2, [f'{p:04d}' for p in PAIRS])
        ax.set_ylabel('entity recovery')
        ax.axhline(0.0, color='k', linewidth=0.5)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run_root / 'entity_recovery.png', dpi=110)
        plt.close(fig)
        result['entity_recovery'] = True
    except Exception:
        result['entity_recovery'] = False
    return result


def run_analysis(run_root, inputs_dir=None, pairs=PAIRS):
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)  # a failed first run still gets a SUMMARY that says what is missing
    summary, data, er_refs, _reference = build(run_root, inputs_dir, tuple(pairs))
    summary['figures'] = write_figures(data, run_root, _reference, er_refs)
    (run_root / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False, default=str) + '\n',
                                           encoding='utf-8')
    write_markdown(summary, data, er_refs, run_root / 'SUMMARY.md')
    return summary, summary['figures']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, default=None)
    parser.add_argument('--pairs', nargs='+', type=int, default=list(PAIRS))
    args = parser.parse_args(argv)
    summary, figures = run_analysis(args.run_root, args.inputs_dir, tuple(args.pairs))
    print(f"analysis written: {args.run_root / 'SUMMARY.md'} figures={figures}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
