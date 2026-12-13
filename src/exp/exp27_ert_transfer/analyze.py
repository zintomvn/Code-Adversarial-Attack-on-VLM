"""Exp27 analysis (Stage 3): stdlib + numpy (matplotlib only for figures). No torch, no network, no model calls.

Writes <run-root>/summary.json, <run-root>/SUMMARY.md (Vietnamese, short) and, when matplotlib is importable,
loss_curves.png, gradient_curves.png, entity_recovery.png and heldout_margin.png.
Decision rules: reports/exp27_ert_transfer_20261212/DESIGN_vi.md section 3 (frozen, n = 40 pairs):
  H4  mean paired difference of M (held-out margin, mean over the encoders) C - A > 0, CI95 lower bound > 0 and C > A in
      at least 24 of 40 pairs. Fails when the mean is <= 0. Otherwise UNCLEAR.
  H5  the same with C - B (OT).
  H6  (surrogate space, repeats Exp26) entity AND relation recovery C - A >= 0.05 in at least 32 of 40 pairs. Binary.
  H7  (only when judge scores exist) mean over pairs and VLMs of judge(C) - judge(A) >= +0.02 with CI95 lower bound > 0.
      Fails when <= 0. Otherwise UNCLEAR. Without judge scores it is reported as NOT_RUN.
Recovery = (adv - source) / (target - source) per node and per edge of the surrogate ER panel (final step). Pairs whose
denominator is below 0.05 are null and are excluded from that pair's mean. Verdicts that rest on fewer than three
held-out encoders, or on fewer than 40 pairs, are marked provisional.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ARMS = ('E27A_10V', 'E27B_10V_OT', 'E27C_10V_ERT')
TEN_VIEW = 'E27A_10V'
OT_ARM = 'E27B_10V_OT'
ERT_ARM = 'E27C_10V_ERT'
PAIRS = tuple(range(20, 60))
PLANNED_PAIRS = 40
ENCODERS = ('clip_l336', 'siglip2_b16', 'siglip_so400m')
FINAL_STEP = 300
WINDOW = range(151, 301)
LATE = range(201, 301)
CLEAN = 'clean_target'
WINS_REQUIRED = 24            # H4 and H5: pairs with C > (A or B), out of 40
H6_PAIRS_REQUIRED = 32        # H6: pairs with entity AND relation recovery C - A >= 0.05
H6_MARGIN = 0.05
H7_MARGIN = 0.02
RECOVERY_MIN_DENOMINATOR = 0.05
CONVERGED_TOLERANCE = 0.003
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 0


def read_jsonl(path):
    rows = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text(encoding='utf-8').splitlines():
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


def _window(by_step, key):
    return _mean([by_step[s].get(key) for s in WINDOW if s in by_step])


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
                                      cos_OL=by_step[s].get('cos_OL')) for s in by_step}
    metrics['views_series'] = [(int(s), by_step[s]['views_diagnostic']['pairwise_cos_mean'])
                               for s in sorted(by_step) if by_step[s].get('views_diagnostic')]
    if final is not None:
        panel = final.get('er_panel')
        metrics.update(D=float(final['D']), G=float(final['G']), O=float(final['O']), L_E=final.get('L_E'),
                       L_R=final.get('L_R'), rms=float(final['rms']), linf=float(final['linf']),
                       er_entity=panel['entity_cos'] if panel else None,
                       er_edge=panel['edge_cos'] if panel else None)
    metrics['D250'] = float(by_step[250]['D']) if 250 in by_step else None
    metrics['cos_OL_window'] = _window(by_step, 'cos_OL')
    metrics['cos_GO_window'] = _window(by_step, 'cos_GO')
    metrics['entropy_window'] = _mean([(by_step[s].get('transport') or {}).get('entropy') for s in WINDOW
                                       if s in by_step])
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
            directory = Path(run_root) / arm / f'{pid:04d}'
            receipt_path = directory / 'receipt.json'
            receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else None
            rows = read_jsonl(directory / 'trajectory.jsonl')
            if not rows and receipt is None:
                continue
            entry = pair_metrics(rows)
            entry['receipt_status'] = receipt.get('status') if receipt else 'missing_receipt'
            data[arm][pid] = entry
    return data


def load_er_references(run_root, pairs=PAIRS):
    refs = {}
    for pid in pairs:
        path = Path(run_root) / 'er' / f'{pid:04d}' / 'er_reference.json'
        if path.exists():
            refs[pid] = json.loads(path.read_text(encoding='utf-8'))
    return refs


def load_heldout(run_root):
    path = Path(run_root) / 'heldout.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def margin_table(heldout, pairs=PAIRS):
    """margins[(arm, pair)] = {model: margin} and the cohort mean M per (arm, pair) over the models that are present
    for that pair in all three arms (so the three arms are compared on the same encoders)."""
    per = {}
    for row in (heldout or {}).get('rows', []):
        if row['model'] in ENCODERS and math.isfinite(float(row['margin'])):
            per.setdefault((row['arm'], row['pair_id']), {})[row['model']] = float(row['margin'])
    result = {}
    for pid in pairs:
        arms_present = [per.get((arm, pid), {}) for arm in ARMS]
        common = set(arms_present[0]).intersection(*arms_present[1:]) if all(arms_present) else set()
        for arm in ARMS:
            values = {m: per[(arm, pid)][m] for m in sorted(common)} if common else {}
            result[(arm, pid)] = dict(by_model=values, M=_mean(values.values()) if values else None,
                                      n_models=len(common))
    return result


def paired_bootstrap(diffs):
    values = np.array([d for d in diffs if d is not None], dtype=float)
    if values.size == 0:
        return None
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    indices = generator.integers(0, values.size, size=(BOOTSTRAP_DRAWS, values.size))
    draws = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), low=float(np.percentile(draws, 2.5)),
                high=float(np.percentile(draws, 97.5)), n=int(values.size))


def _block(question, diffs, wins, planned, encoders_available, min_models, verdict, extra=None):
    values = [v for v in diffs.values() if v is not None]
    provisional = (encoders_available < len(ENCODERS) or min_models < len(ENCODERS)
                   or len(values) < planned)
    block = dict(question=question, verdict=verdict, n=len(values), wins=wins, required_wins=WINS_REQUIRED,
                 pairs=diffs, provisional=bool(provisional), missing_pairs=sorted(set(PAIRS) - set(diffs)))
    block.update(extra or {})
    return block


def paired_test(name, question, data_margins, base_arm, encoders_available):
    """H4 (base_arm = A) or H5 (base_arm = B): mean of M(C) - M(base) with the CI and the 24/40 win count."""
    diffs, wins, min_models = {}, 0, len(ENCODERS)
    for pid in PAIRS:
        c, b = data_margins[(ERT_ARM, pid)], data_margins[(base_arm, pid)]
        if c['M'] is None or b['M'] is None:
            continue
        diffs[pid] = c['M'] - b['M']
        min_models = min(min_models, c['n_models'], b['n_models'])
        if diffs[pid] > 0:
            wins += 1
    values = [v for v in diffs.values()]
    interval = paired_bootstrap(values)
    if not values:
        verdict = 'MISSING'
    elif interval['mean'] <= 0:
        verdict = 'FAIL'
    elif interval['mean'] > 0 and interval['low'] > 0 and wins >= WINS_REQUIRED:
        verdict = 'PASS'
    else:
        verdict = 'UNCLEAR'
    if not diffs:
        min_models = 0
    return _block(question, diffs, wins, PLANNED_PAIRS, encoders_available, min_models, verdict,
                  extra=dict(name=name, mean_difference=interval['mean'] if interval else None,
                             interval=interval))


def h6_block(data, refs, encoders_available):
    entity_diff, relation_diff, both = {}, {}, {}
    for pid in PAIRS:
        ref = refs.get(pid)
        if ref is None or pid not in data.get(ERT_ARM, {}) or pid not in data.get(TEN_VIEW, {}):
            continue
        ent, rel = {}, {}
        for arm in (TEN_VIEW, ERT_ARM):
            entry = data[arm][pid]
            if not entry['has_final'] or entry.get('er_entity') is None or entry.get('er_edge') is None:
                break
            ent[arm] = recovery(entry['er_entity'], ref['source']['entity_cos'], ref['target']['entity_cos'])[1]
            rel[arm] = recovery(entry['er_edge'], ref['source']['edge_cos'], ref['target']['edge_cos'])[1]
        else:
            if ent[TEN_VIEW] is not None and ent[ERT_ARM] is not None:
                entity_diff[pid] = ent[ERT_ARM] - ent[TEN_VIEW]
            if rel[TEN_VIEW] is not None and rel[ERT_ARM] is not None:
                relation_diff[pid] = rel[ERT_ARM] - rel[TEN_VIEW]
            if pid in entity_diff and pid in relation_diff:
                both[pid] = entity_diff[pid] >= H6_MARGIN - 1e-9 and relation_diff[pid] >= H6_MARGIN - 1e-9
    count = sum(1 for v in both.values() if v)
    verdict = 'MISSING' if not both else ('PASS' if count >= H6_PAIRS_REQUIRED else 'FAIL')
    return _block('H6: lặp lại Exp26 trên cặp mới (surrogate): phục hồi entity và relation C−A >= 0,05',
                  both, count, PLANNED_PAIRS, encoders_available=len(ENCODERS), min_models=len(ENCODERS),
                  verdict=verdict,
                  extra=dict(required_pairs=H6_PAIRS_REQUIRED, entity_pairs_passing=sum(
                      1 for v in entity_diff.values() if v >= H6_MARGIN - 1e-9),
                      relation_pairs_passing=sum(1 for v in relation_diff.values() if v >= H6_MARGIN - 1e-9),
                      entity_mean_difference=_mean(entity_diff.values()),
                      relation_mean_difference=_mean(relation_diff.values()),
                      entity_pairs=entity_diff, relation_pairs=relation_diff))


def h7_block(scores):
    """scores: {(model, pair_id, arm): judge score}. Per pair: mean over VLMs of judge(C) - judge(A)."""
    if not scores:
        return dict(question='H7: judge (chỉ khi được phép chấm)', verdict='NOT_RUN', n=0, provisional=True,
                    missing_pairs=sorted(PAIRS))
    per_pair = {}
    for pid in PAIRS:
        diffs = []
        for model in sorted({k[0] for k in scores}):
            ert, base = scores.get((model, pid, ERT_ARM)), scores.get((model, pid, TEN_VIEW))
            if ert is not None and base is not None:
                diffs.append(ert - base)
        if diffs:
            per_pair[pid] = float(np.mean(diffs))
    interval = paired_bootstrap(list(per_pair.values()))
    if interval is None:
        verdict = 'MISSING'
    elif interval['mean'] <= 0:
        verdict = 'FAIL'
    elif interval['mean'] >= H7_MARGIN and interval['low'] > 0:
        verdict = 'PASS'
    else:
        verdict = 'UNCLEAR'
    return _block('H7: điểm judge trung bình C − A trên các VLM', per_pair, sum(1 for v in per_pair.values() if v > 0),
                  PLANNED_PAIRS, encoders_available=len(ENCODERS), min_models=len(ENCODERS), verdict=verdict,
                  extra=dict(mean_difference=interval['mean'] if interval else None, interval=interval))


def judge_scores(run_root):
    scores = {}
    for model in ('qwen3_vl', 'internvl'):
        for row in read_jsonl(Path(run_root) / 'judge' / f'{model}.jsonl'):
            identity = row['identity']
            scores[(identity['model'], identity['pair_id'], identity['arm'])] = float(row['score'])
    return scores


def verdicts(data, refs, margins, encoders_available, scores):
    h4 = paired_test('H4', 'H4: ERT chuyển tốt hơn 10V (M của C − A)', margins, TEN_VIEW, encoders_available)
    h5 = paired_test('H5', 'H5: cấu trúc entity tốt hơn OT k-means (M của C − B)', margins, OT_ARM,
                     encoders_available)
    h6 = h6_block(data, refs, encoders_available)
    h7 = h7_block(scores)
    return {'H4': h4, 'H5': h5, 'H6': h6, 'H7': h7}


def per_encoder_table(heldout, margins):
    rows = []
    models = (heldout or {}).get('models', {})
    for model in ENCODERS:
        status = models.get(model, {}).get('status', 'missing')
        entry = dict(model=model, status=status, revision=models.get(model, {}).get('revision'))
        for arm in ARMS:
            values = [margins[(arm, p)]['by_model'].get(model) for p in PAIRS]
            entry[f'mean_margin_{arm}'] = _mean(values)
        diffs_ca = [margins[(ERT_ARM, p)]['by_model'].get(model) - margins[(TEN_VIEW, p)]['by_model'].get(model)
                    for p in PAIRS if model in margins[(ERT_ARM, p)]['by_model']
                    and model in margins[(TEN_VIEW, p)]['by_model']]
        diffs_cb = [margins[(ERT_ARM, p)]['by_model'].get(model) - margins[(OT_ARM, p)]['by_model'].get(model)
                    for p in PAIRS if model in margins[(ERT_ARM, p)]['by_model']
                    and model in margins[(OT_ARM, p)]['by_model']]
        entry.update(pairs_ca=len(diffs_ca), wins_ca=sum(1 for d in diffs_ca if d > 0), mean_ca=_mean(diffs_ca),
                     pairs_cb=len(diffs_cb), wins_cb=sum(1 for d in diffs_cb if d > 0), mean_cb=_mean(diffs_cb))
        rows.append(entry)
    return rows


def arm_means(data):
    table = {}
    for arm in ARMS:
        finals = [data[arm][p] for p in PAIRS if p in data.get(arm, {}) and data[arm][p]['has_final']]
        table[arm] = dict(n=len(finals), D=_mean([m['D'] for m in finals]), G=_mean([m['G'] for m in finals]),
                          O=_mean([m['O'] for m in finals]), L_E=_mean([m['L_E'] for m in finals]),
                          L_R=_mean([m['L_R'] for m in finals]),
                          cos_OL_window=_mean([m['cos_OL_window'] for m in finals]),
                          entropy_window=_mean([m['entropy_window'] for m in finals]))
    return table


def recovery_means(data, refs):
    table = {}
    for arm in ARMS:
        entity, relation = [], []
        for pid in PAIRS:
            entry = data.get(arm, {}).get(pid)
            ref = refs.get(pid)
            if not entry or not entry['has_final'] or ref is None or entry.get('er_entity') is None:
                continue
            entity.append(recovery(entry['er_entity'], ref['source']['entity_cos'], ref['target']['entity_cos'])[1])
            relation.append(recovery(entry['er_edge'], ref['source']['edge_cos'], ref['target']['edge_cos'])[1])
        table[arm] = dict(entity=_mean(entity), relation=_mean(relation), n=len(entity))
    return table


def convergence(data):
    result = {}
    for arm in ARMS:
        finals = [data[arm][p] for p in PAIRS if p in data.get(arm, {}) and data[arm][p]['has_final']]
        if not finals:
            result[arm] = dict(converged=None, n=0)
            continue
        d250, d300 = _mean([m['D250'] for m in finals]), _mean([m['D'] for m in finals])
        delta = None if d250 is None or d300 is None else abs(d300 - d250)
        result[arm] = dict(D250=d250, D300=d300, delta_D=delta,
                           converged=None if delta is None else delta < CONVERGED_TOLERANCE,
                           loss_gain_last100=_mean([m['loss_gain_late'] for m in finals]),
                           fraction_D_rises_last100=_mean([m['D_rise_fraction_late'] for m in finals]),
                           n=len(finals))
    return result


def pair_table(data, refs, margins):
    rows = []
    for pid in PAIRS:
        row = dict(pair_id=pid, n_models=margins[(ERT_ARM, pid)]['n_models'])
        for arm in ARMS:
            row[f'M_{arm}'] = margins[(arm, pid)]['M']
            entry = data.get(arm, {}).get(pid)
            row[f'D_{arm}'] = entry['D'] if entry and entry['has_final'] else None
        for arm in ARMS:
            entry = data.get(arm, {}).get(pid)
            ref = refs.get(pid)
            ok = entry and entry['has_final'] and ref is not None and entry.get('er_entity') is not None
            row[f'entity_{arm}'] = (recovery(entry['er_entity'], ref['source']['entity_cos'],
                                             ref['target']['entity_cos'])[1] if ok else None)
            row[f'relation_{arm}'] = (recovery(entry['er_edge'], ref['source']['edge_cos'],
                                               ref['target']['edge_cos'])[1] if ok else None)
        rows.append(row)
    return rows


def captions_status(run_root):
    status = {}
    for model in ('qwen3_vl', 'internvl'):
        rows = read_jsonl(Path(run_root) / 'captions' / f'{model}.jsonl')
        status[model] = dict(lines=len(rows), ok=sum(1 for r in rows if r.get('status') == 'ok'),
                             expected=PLANNED_PAIRS * 4)
    return status


def _fmt(value, digits=4):
    return 'NA' if value is None else f'{value:.{digits}f}'


def build(run_root, pairs=PAIRS):
    run_root = Path(run_root)
    data = load_run(run_root, pairs)
    refs = load_er_references(run_root, pairs)
    heldout = load_heldout(run_root)
    margins = margin_table(heldout, pairs)
    encoders_available = sum(1 for m in (heldout or {}).get('models', {}).values() if m.get('status') == 'ok')
    scores = judge_scores(run_root)
    missing = [dict(arm=a, pair_id=p, reason='no trajectory/receipt') for a in ARMS for p in pairs
               if p not in data.get(a, {})]
    unfinished = [dict(arm=a, pair_id=p, steps_done=m['steps_done'])
                  for a in ARMS for p, m in data.get(a, {}).items() if not m['has_final']]
    result = verdicts(data, refs, margins, encoders_available, scores)
    summary = dict(schema='exp27-analysis-v1', run_root=str(run_root), pairs_requested=list(pairs),
                   arms=list(ARMS), encoders_available=encoders_available, missing_runs=missing,
                   unfinished_runs=unfinished, er_reference_available=sorted(refs),
                   provisional=bool(missing or unfinished or encoders_available < len(ENCODERS)
                                    or any(v.get('provisional') for k, v in result.items() if k != 'H7' or v.get('verdict') != 'NOT_RUN')),
                   verdicts=result, means=arm_means(data), recovery=recovery_means(data, refs),
                   convergence=convergence(data), per_encoder=per_encoder_table(heldout, margins),
                   pairs=pair_table(data, refs, margins), heldout=(None if heldout is None else dict(
                       status=heldout.get('status'), models=heldout.get('models', {}))),
                   captions=captions_status(run_root), judge_scores=len(scores))
    return summary, data, refs, margins


def write_markdown(summary, path):
    v = summary['verdicts']
    lines = ['# Exp27 ERT transfer: tóm tắt (tự động từ analyze.py)', '',
             f"Thư mục chạy: `{summary['run_root']}`", '',
             'Mục tiêu: trên cặp FOA 20–59, ERT có làm ảnh tấn công khớp ảnh đích hơn trên encoder held-out '
             '(không dùng để tối ưu) so với 10V và OT không? Caption VLM là bước riêng; judge chỉ chạy khi được phép.',
             '']
    lines.append(f"Trạng thái: {summary['means'][TEN_VIEW]['n']}/{PLANNED_PAIRS} cặp đã đủ 300 bước ở nhánh "
                 f"E27A; encoder held-out: {summary['encoders_available']}/{len(ENCODERS)}."
                 + (' Kết quả tạm thời.' if summary['provisional'] else ''))
    if summary['missing_runs'] or summary['unfinished_runs']:
        lines += ['', '## Thiếu hoặc chưa xong']
        lines += [f"- thiếu: {m['arm']} cặp {m['pair_id']:04d}" for m in summary['missing_runs'][:20]]
        lines += [f"- chưa xong: {u['arm']} cặp {u['pair_id']:04d} tại bước {u['steps_done']}"
                  for u in summary['unfinished_runs'][:20]]
    lines += ['', '## Quyết định (quy tắc DESIGN mục 3, n = 40, bootstrap ghép cặp 10.000 lần, seed 0)']
    for key in ('H4', 'H5'):
        block = v[key]
        interval = block.get('interval') or {}
        lines.append(f"- **{key}: {block['verdict']}**{' (tạm thời)' if block['provisional'] else ''}; "
                     f"ΔM = {_fmt(block.get('mean_difference'))} "
                     f"[CI95 {_fmt(interval.get('low'))}, {_fmt(interval.get('high'))}]; "
                     f"C > {'A' if key == 'H4' else 'B'} ở {block['wins']}/{PLANNED_PAIRS} cặp")
    h6 = v['H6']
    lines.append(f"- **H6: {h6['verdict']}**{' (tạm thời)' if h6['provisional'] else ''}; n={h6['n']}; cặp đạt entity và relation ≥ 0,05: {h6['wins']}/{PLANNED_PAIRS} "
                 f"(entity {h6.get('entity_pairs_passing')}, relation {h6.get('relation_pairs_passing')})")
    lines.append(f"- H6 thiếu hoặc không hợp lệ: {h6.get('missing_pairs', [])}")
    h7 = v['H7']
    lines.append(f"- **H7: {h7['verdict']}**" + (f"; ΔJudge = {_fmt(h7.get('mean_difference'))}"
                                                   if h7.get('mean_difference') is not None else ''))
    lines += ['', '## Held-out theo encoder', '| encoder | trạng thái | M(A) | M(B) | M(C) | C−A (thắng/n) | '
              'C−B (thắng/n) |', '|---|---|---|---|---|---|---|']
    means = {arm: _mean([p[f'M_{arm}'] for p in summary['pairs']]) for arm in ARMS}
    for row in summary['per_encoder']:
        lines.append(f"| {row['model']} | {row['status']} | {_fmt(row['mean_margin_' + ARMS[0]])} | "
                     f"{_fmt(row['mean_margin_' + ARMS[1]])} | {_fmt(row['mean_margin_' + ARMS[2]])} | "
                     f"{_fmt(row['mean_ca'])} ({row['wins_ca']}/{row['pairs_ca']}) | "
                     f"{_fmt(row['mean_cb'])} ({row['wins_cb']}/{row['pairs_cb']}) |")
    lines.append(f"| trung bình M | | {_fmt(means[ARMS[0]])} | {_fmt(means[ARMS[1]])} | {_fmt(means[ARMS[2]])} | | |")
    lines += ['', '## Surrogate: D và phục hồi (bước 300, trung bình cặp)', '| nhánh | D | entity | relation |',
              '|---|---|---|---|']
    for arm in ARMS:
        rec = summary['recovery'][arm]
        lines.append(f"| {arm} | {_fmt(summary['means'][arm]['D'])} | {_fmt(rec['entity'], 3)} | "
                     f"{_fmt(rec['relation'], 3)} |")
    lines += ['', '## Hội tụ (|D300 − D250| < 0,003)', '| nhánh | D300 | |D300 − D250| | hội tụ |', '|---|---|---|---|']
    for arm in ARMS:
        c = summary['convergence'][arm]
        lines.append(f"| {arm} | {_fmt(c.get('D300'))} | {_fmt(c.get('delta_D'))} | {c.get('converged')} |")
    lines += ['', '## Caption (Stage 2a, không phải judge)']
    for model, entry in summary['captions'].items():
        lines.append(f"- {model}: {entry['lines']}/{entry['expected']} dòng, {entry['ok']} caption ok")
    lines += ['', '## Tóm tắt giả thuyết',
              '- H4/H5 đạt khi và chỉ khi trung bình ΔM > 0, cận dưới CI95 > 0 và đủ 24/40 cặp thắng; H6 cần 32/40 '
              'cặp có cả entity và relation ≥ 0,05; H7 chỉ có khi đã chấm.',
              '- Verdict dựa trên ít hơn 3 encoder held-out, hoặc chưa đủ 40 cặp, được ghi là tạm thời.']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_figures(data, run_root, margins, refs):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return dict(loss_curves=False, gradient_curves=False, entity_recovery=False, heldout_margin=False)
    result = {}

    def curves(arm, key):
        table = {}
        for entry in data.get(arm, {}).values():
            for step, values in entry['series'].items():
                if values.get(key) is not None:
                    table.setdefault(step, []).append(values[key])
        steps = sorted(table)
        return steps, [float(np.mean(table[s])) for s in steps]

    try:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, key in zip(axes.ravel(), ('G', 'O', 'L', 'D')):
            for arm in ARMS:
                steps, values = curves(arm, key)
                if steps:
                    ax.plot(steps, values, label=arm)
            ax.set_title(key)
            ax.set_xlabel('step')
        axes[0, 0].legend(fontsize=7)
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
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run_root / 'gradient_curves.png', dpi=110)
        plt.close(fig)
        result['gradient_curves'] = True
    except Exception:
        result['gradient_curves'] = False
    try:
        fig, ax = plt.subplots(figsize=(10, 4))
        width = 0.27
        x = np.arange(len(PAIRS))
        for index, arm in enumerate(ARMS):
            heights = []
            for pid in PAIRS:
                entry = data.get(arm, {}).get(pid)
                ref = refs.get(pid)
                if entry and entry['has_final'] and ref is not None and entry.get('er_entity') is not None:
                    heights.append(recovery(entry['er_entity'], ref['source']['entity_cos'],
                                            ref['target']['entity_cos'])[1] or 0.0)
                else:
                    heights.append(0.0)
            ax.bar(x + index * width, heights, width, label=arm)
        ax.set_xticks(x + width, [f'{p:02d}' for p in PAIRS], fontsize=6)
        ax.set_ylabel('entity recovery')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run_root / 'entity_recovery.png', dpi=110)
        plt.close(fig)
        result['entity_recovery'] = True
    except Exception:
        result['entity_recovery'] = False
    try:
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(len(PAIRS))
        ca = [None if margins[(ERT_ARM, p)]['M'] is None or margins[(TEN_VIEW, p)]['M'] is None
              else margins[(ERT_ARM, p)]['M'] - margins[(TEN_VIEW, p)]['M'] for p in PAIRS]
        cb = [None if margins[(ERT_ARM, p)]['M'] is None or margins[(OT_ARM, p)]['M'] is None
              else margins[(ERT_ARM, p)]['M'] - margins[(OT_ARM, p)]['M'] for p in PAIRS]
        ax.bar(x - 0.2, [0.0 if v is None else v for v in ca], 0.4, label='C − A (10V)')
        ax.bar(x + 0.2, [0.0 if v is None else v for v in cb], 0.4, label='C − B (OT)')
        ax.axhline(0.0, color='k', linewidth=0.5)
        ax.set_xticks(x, [f'{p:02d}' for p in PAIRS], fontsize=6)
        ax.set_ylabel('held-out M difference')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(run_root / 'heldout_margin.png', dpi=110)
        plt.close(fig)
        result['heldout_margin'] = True
    except Exception:
        result['heldout_margin'] = False
    return result


def run_analysis(run_root, inputs_dir=None, pairs=PAIRS):
    """inputs_dir is accepted for the supervisor's call signature; the analysis reads only run/ artefacts."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)  # a failed first run still gets a SUMMARY that says what is missing
    summary, data, refs, margins = build(run_root, tuple(pairs))
    summary['figures'] = write_figures(data, run_root, margins, refs)
    (run_root / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False, default=str) + '\n',
                                           encoding='utf-8')
    write_markdown(summary, run_root / 'SUMMARY.md')
    return summary, summary['figures']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', type=int, default=list(PAIRS))
    args = parser.parse_args(argv)
    summary, figures = run_analysis(args.run_root, None, tuple(args.pairs))
    print(f"analysis written: {args.run_root / 'SUMMARY.md'} figures={figures}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
