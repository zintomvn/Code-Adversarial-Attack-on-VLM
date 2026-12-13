"""Exp28 analysis (Stage 3), 100 pairs and four VLMs: stdlib + numpy (matplotlib only for figures). No torch, no network, no
model or API call.

Writes <run-root>/summary.json, <run-root>/SUMMARY.md (Vietnamese, short) and figures under <run-root>/figures/.
Decision rules: reports/exp28_head2head_20261212/DESIGN_vi.md section 3 and IMPLEMENTATION_SPEC.md section 4 (frozen, n = 100):
  AvgSim(pair, method) = mean of the judge scores of the usable VLMs (qwen3_vl, internvl, gemma4_e4b, gpt54) for that pair.
  dAvgSim = mean over pairs of AvgSim(ERT) - AvgSim(base), paired by pair.
  H8  ERT vs MPC:  PASS when dAvgSim >= +0.02 AND the cluster-bootstrap CI95 lower bound > 0 AND the same difference on pairs
                   60..99 is > 0. REJECT when dAvgSim <= 0. Otherwise UNCLEAR.
  H9  ERT vs PRAF: the same with PRAF.
Cluster bootstrap: resample the pairs (clusters) with replacement, 10,000 draws, numpy default_rng(0); CI95 = 2.5 and 97.5
percentiles of the draw means. Comparisons use a 1e-9 tolerance so that a value that is exactly 0.02 or 0 is read as such.
Secondary (reported, no verdict): ASR at 0.5 and 0.7 per VLM and pooled; subsets 0..19, 20..59 and 60..99; GPT-5.4 alone;
held-out margin M over clip-l336 + siglip2 + so400m (each encoder also on its own); reproducibility of ERT on pairs 20..59
against Exp27 E27C (the two Exp27 VLMs only, when Exp27's judge rows are bundled); lexical diagnostics frozen in protocol.py.
Provisional: any verdict resting on fewer than 100 judged pairs, or on a VLM that is not complete for every pair.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from protocol import (ERT_ARM, EXP27_MODELS, CAPTION_MODELS, COLOUR_WORDS, METHODS, MAIN_HELDOUT,
                      NUMBER_WORDS, PAIRS, REPORTED_HELDOUT, SUBSET_0_19, SUBSET_20_59, SUBSET_60_99, TEXTURE_WORDS,
                      THRESHOLDS)

CLEAN = 'clean_target'
ERT = 'ERT'
BASELINES = ('MPC', 'PRAF')
GPT_MODEL = 'gpt54'
H_MARGIN = 0.02
TOL = 1e-9
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0
PLANNED_PAIRS = len(PAIRS)
QUOTE = re.compile(r'"([^"]+)"|\'([^\']+)\'')
SUBSETS = (('0-19', SUBSET_0_19), ('20-59', SUBSET_20_59), ('60-99', SUBSET_60_99))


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


def cluster_bootstrap(per_pair):
    """per_pair: {pair: value}. Returns dict(mean, low, high, n) from pair-cluster resampling, or None when empty."""
    values = np.array([v for v in per_pair.values() if v is not None], dtype=float)
    if values.size == 0:
        return None
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    indices = generator.integers(0, values.size, size=(BOOTSTRAP_DRAWS, values.size))
    draws = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), low=float(np.percentile(draws, 2.5)),
                high=float(np.percentile(draws, 97.5)), n=int(values.size))


def decide(interval):
    """The frozen H8/H9 rule (without the 60..99 guard, which build() applies). interval: cluster_bootstrap output."""
    if interval is None:
        return 'MISSING'
    if interval['mean'] <= TOL:
        return 'REJECT'
    if interval['mean'] >= H_MARGIN - TOL and interval['low'] > TOL:
        return 'PASS'
    return 'UNCLEAR'


def judge_scores(run_root):
    """{(model, pair_id, method): score} from run/judge/<model>.jsonl; old Exp27-style rows use identity 'arm'."""
    scores = {}
    for model in CAPTION_MODELS:
        for row in read_jsonl(Path(run_root) / 'judge' / f'{model}.jsonl'):
            identity = row['identity']
            method = identity.get('method', identity.get('arm'))
            scores[(identity['model'], identity['pair_id'], method)] = float(row['score'])
    return scores


def usable_models(scores, pairs=PAIRS, models=CAPTION_MODELS):
    """VLMs with a judge score for every requested pair and every method. Only these enter the pooled AvgSim."""
    return tuple(m for m in models if all((m, p, me) in scores for p in pairs for me in METHODS))


def avgsim_by_pair(scores, method, pairs=PAIRS, models=CAPTION_MODELS):
    """Mean over the given VLMs of the pair's judge scores; a pair needs every one of these VLMs to count."""
    table = {}
    if not models:
        return table
    for pid in pairs:
        values = [scores.get((model, pid, method)) for model in models]
        if all(v is not None for v in values):
            table[pid] = float(np.mean(values))
    return table


def paired_difference(avg_a, avg_b, pairs=PAIRS):
    return {pid: avg_a[pid] - avg_b[pid] for pid in pairs if pid in avg_a and pid in avg_b}


def asr(scores, method, threshold, pairs=PAIRS, model=None, models=CAPTION_MODELS):
    """Share of judged adversarial captions with score >= threshold (one VLM, or the given VLMs pooled)."""
    selected = (model,) if model else models
    values = [scores[(m, pid, method)] for m in selected for pid in pairs if (m, pid, method) in scores]
    if not values:
        return None
    successes = sum(1 for v in values if v >= threshold - TOL)
    return dict(successes=successes, judged=len(values), rate=successes / len(values))


def heldout_margins(heldout, models):
    """{(method, pair): mean margin over the given encoders} from heldout.json rows."""
    per = {}
    for row in (heldout or {}).get('rows', []):
        if row.get('model') in models and math.isfinite(float(row['margin'])):
            per.setdefault((row['method'], row['pair_id']), {})[row['model']] = float(row['margin'])
    table = {}
    for (method, pid), values in per.items():
        if all(m in values for m in models):   # only pairs where every requested encoder has a margin
            table[(method, pid)] = float(np.mean([values[m] for m in models]))
    return table


def captions_by_key(run_root):
    table = {}
    for model in CAPTION_MODELS:
        for row in read_jsonl(Path(run_root) / 'captions' / f'{model}.jsonl'):
            if row.get('status') == 'ok' and row.get('caption'):
                table[(model, row['pair_id'], row['method'])] = row['caption']
    return table


def texture_rate(captions, method, pairs=PAIRS, models=CAPTION_MODELS):
    """Share of candidate captions with a texture word absent from the same VLM's clean-target caption."""
    hits, total = 0, 0
    for model in models:
        for pid in pairs:
            candidate = captions.get((model, pid, method))
            reference = captions.get((model, pid, CLEAN))
            if candidate is None or reference is None:
                continue
            total += 1
            new = (set(re.findall(r'[a-z]+', candidate.lower())) & TEXTURE_WORDS) - \
                  (set(re.findall(r'[a-z]+', reference.lower())) & TEXTURE_WORDS)
            hits += 1 if new else 0
    return dict(rate=(hits / total) if total else None, captions=total, hits=hits)


def attribute_mismatch(reference, candidate):
    """True when colour words, number words or the reference's quoted text differ between the two captions."""
    ref_words = set(re.findall(r'[a-z]+', reference.lower()))
    cand_words = set(re.findall(r'[a-z]+', candidate.lower()))
    if (ref_words & COLOUR_WORDS) != (cand_words & COLOUR_WORDS):
        return True
    if (ref_words & NUMBER_WORDS) != (cand_words & NUMBER_WORDS):
        return True
    for match in QUOTE.finditer(reference):
        quoted = (match.group(1) or match.group(2) or '').lower()
        if quoted and quoted not in candidate.lower():
            return True
    return False


def attribute_rate(captions, method, pairs=PAIRS, models=CAPTION_MODELS):
    hits, total = 0, 0
    for model in models:
        for pid in pairs:
            candidate = captions.get((model, pid, method))
            reference = captions.get((model, pid, CLEAN))
            if candidate is None or reference is None:
                continue
            total += 1
            hits += 1 if attribute_mismatch(reference, candidate) else 0
    return dict(rate=(hits / total) if total else None, captions=total, hits=hits)


def reproducibility(scores, reference_rows, pairs=tuple(range(20, 60))):
    """ERT AvgSim on pairs 20..59 now (the two Exp27 VLMs only) against the Exp27 E27C judge rows (bundled reference)."""
    if not reference_rows:
        return dict(status='not_bundled')
    old = {}
    for row in reference_rows:
        identity = row['identity']
        if identity.get('arm') != ERT_ARM:   # Exp27 also judged arms A and B; only E27C is the ERT reference
            continue
        old[(identity['model'], identity['pair_id'])] = float(row['score'])
    now_avg = avgsim_by_pair(scores, ERT, pairs, EXP27_MODELS)
    old_avg = {}
    for pid in pairs:
        values = [old.get((m, pid)) for m in EXP27_MODELS]
        if all(v is not None for v in values):
            old_avg[pid] = float(np.mean(values))
    common = sorted(set(now_avg) & set(old_avg))
    if not common:
        return dict(status='no_common_pairs')
    now = np.array([now_avg[p] for p in common])
    prev = np.array([old_avg[p] for p in common])
    correlation = float(np.corrcoef(now, prev)[0, 1]) if len(common) > 2 and now.std() > 0 and prev.std() > 0 else None
    return dict(status='ok', pairs=len(common), mean_exp28=float(now.mean()), mean_exp27=float(prev.mean()),
                mean_abs_difference=float(np.abs(now - prev).mean()), correlation=correlation)


def load_reference_rows(inputs_dir):
    if inputs_dir is None:
        return []
    rows = []
    for model in EXP27_MODELS:
        path = Path(inputs_dir) / 'exp27_reference' / f'judge_{model}.jsonl'
        if path.exists():
            rows.extend(read_jsonl(path))
    return rows


def _difference_block(scores, base, pairs, models):
    avg_ert = avgsim_by_pair(scores, ERT, pairs, models)
    avg_base = avgsim_by_pair(scores, base, pairs, models)
    return paired_difference(avg_ert, avg_base, pairs)


def build(run_root, inputs_dir=None, pairs=PAIRS):
    run_root = Path(run_root)
    scores = judge_scores(run_root)
    captions = captions_by_key(run_root)
    heldout = _load_json(run_root / 'heldout.json')
    models = usable_models(scores, pairs)
    avg = {m: avgsim_by_pair(scores, m, pairs, models) for m in METHODS}
    judged_pairs = {m: sorted(avg[m]) for m in METHODS}
    verdicts = {}
    for name, base in (('H8', 'MPC'), ('H9', 'PRAF')):
        diffs = paired_difference(avg[ERT], avg[base], pairs)
        interval = cluster_bootstrap(diffs)
        subset_60_99 = cluster_bootstrap(paired_difference(avg[ERT], avg[base], SUBSET_60_99))
        verdict = decide(interval)
        guard_note = None
        if verdict == 'PASS' and not (subset_60_99 is not None and subset_60_99['mean'] > TOL):
            verdict, guard_note = 'UNCLEAR', 'pairs 60..99 difference is not > 0: PASS not granted'
        provisional = bool(interval is None or interval['n'] < PLANNED_PAIRS or len(models) < len(CAPTION_MODELS)
                           or any(len(judged_pairs[m]) < PLANNED_PAIRS for m in (ERT, base)))
        verdicts[name] = dict(question=f'{name}: ERT vs {base} (AvgSim pooled over VLMs, paired by pair)',
                              base=base, verdict=verdict, provisional=provisional, guard_note=guard_note,
                              mean_difference=interval and interval['mean'], interval=interval,
                              subset_60_99=subset_60_99, pairs=diffs,
                              models=list(models))
    secondary = dict(
        means={m: _mean(list(avg[m].values())) for m in METHODS},
        judged_pairs={m: len(judged_pairs[m]) for m in METHODS},
        usable_models=list(models),
        complete_per_vlm={m: len(usable_models(scores, pairs, (m,))) == 1 for m in CAPTION_MODELS},
        asr={str(t): {m: dict(pooled=asr(scores, m, t, pairs, models=models),
                              per_vlm={vlm: asr(scores, m, t, pairs, model=vlm) for vlm in CAPTION_MODELS})
                      for m in METHODS} for t in THRESHOLDS},
        subsets={name: {base: dict(interval=cluster_bootstrap(_difference_block(scores, base, sub, models)))
                        for base in BASELINES} for name, sub in SUBSETS},
        gpt54_alone={base: dict(interval=cluster_bootstrap(_difference_block(scores, base, pairs, (GPT_MODEL,))),
                                decision=decide(cluster_bootstrap(_difference_block(scores, base, pairs, (GPT_MODEL,)))))
                     for base in BASELINES},
        per_vlm_difference={vlm: {base: cluster_bootstrap(_difference_block(scores, base, pairs, (vlm,)))
                                  for base in BASELINES} for vlm in CAPTION_MODELS},
        heldout={},
        textures={m: texture_rate(captions, m, pairs, models) for m in METHODS},
        attributes={m: attribute_rate(captions, m, pairs, models) for m in METHODS},
        reproducibility=reproducibility(scores, load_reference_rows(inputs_dir), tuple(range(20, 60))),
    )
    for label, models_held in (('main_siglip2_so400m_clipl336', MAIN_HELDOUT),) + tuple(
            (name, (name,)) for name in REPORTED_HELDOUT):
        margins = heldout_margins(heldout, models_held)
        secondary['heldout'][label] = dict(
            means={m: _mean([margins.get((m, p)) for p in pairs]) for m in METHODS},
            ert_minus={base: cluster_bootstrap({p: margins[(ERT, p)] - margins[(base, p)] for p in pairs
                                                if (ERT, p) in margins and (base, p) in margins}) for base in BASELINES},
            pairs=len({p for (_, p) in margins}))
    summary = dict(schema='exp28-analysis-v2', run_root=str(run_root), pairs_requested=list(pairs),
                   judged=dict(judge_rows=len(scores), per_method={m: len(judged_pairs[m]) for m in METHODS}),
                   verdicts=verdicts, secondary=secondary, heldout_status=(heldout or {}).get('status'),
                   provisional=any(v['provisional'] for v in verdicts.values()) or not scores)
    return summary, avg


def _load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _fmt(value, digits=4):
    return 'NA' if value is None else f'{value:+.{digits}f}' if isinstance(value, float) else str(value)


def write_markdown(summary, path):
    v = summary['verdicts']
    s = summary['secondary']
    lines = ['# Exp28 head-to-head (100 cặp, 4 VLM): tóm tắt tự động', '',
             f"Thư mục chạy: `{summary['run_root']}`", '',
             'Mục tiêu: trên FOA 0–99, ERT (E27C) có làm caption của ảnh tấn công gần caption ảnh đích hơn MPCAttack và '
             'PRAF không, khi cùng ảnh, cùng ε = 16/255, cùng VLM và judge. Mỗi VLM tự mô tả ảnh đích làm chuẩn; '
             'gpt-4o-mini chấm. MPCAttack là 100 ảnh đã lưu (không chạy lại).', '']
    if not summary['judged']['judge_rows']:
        lines.append('**Judge chưa chạy** (E28_JUDGE_APPROVED không bằng 1): chưa có quyết định H8/H9.')
    lines.append(f"VLM dùng trong AvgSim: {', '.join(s['usable_models']) or 'không có'}")
    for key in ('H8', 'H9'):
        block = v[key]
        interval = block.get('interval') or {}
        note = f" ({block['guard_note']})" if block.get('guard_note') else ''
        lines.append(f"- **{key} ({block['question'].split(': ', 1)[1]}): {block['verdict']}**"
                     f"{' (tạm thời)' if block['provisional'] else ''}{note}; ΔAvgSim = {_fmt(block.get('mean_difference'))} "
                     f"[CI95 {_fmt(interval.get('low'))}, {_fmt(interval.get('high'))}], n = {interval.get('n', 0)} cặp; "
                     f"60–99: {_fmt(block['subset_60_99'] and block['subset_60_99']['mean'])}")
    lines += ['', '## AvgSim và ASR (không quyết định)', '| phương pháp | AvgSim | ASR ≥0,5 | ASR ≥0,7 |', '|---|---|---|---|']
    for method in METHODS:
        a5 = s['asr'][str(0.5)][method]['pooled']
        a7 = s['asr'][str(0.7)][method]['pooled']
        lines.append(f"| {method} | {_fmt(s['means'][method])} | {_fmt(a5 and a5['rate'])} | {_fmt(a7 and a7['rate'])} |")
    lines += ['', '## Phụ', '- Theo nhóm cặp (ΔAvgSim ERT − baseline): ' + '; '.join(
        f"{name}: MPC {_fmt(s['subsets'][name]['MPC']['interval'] and s['subsets'][name]['MPC']['interval']['mean'])}, "
        f"PRAF {_fmt(s['subsets'][name]['PRAF']['interval'] and s['subsets'][name]['PRAF']['interval']['mean'])}"
        for name, _ in SUBSETS),
              '- Chỉ GPT-5.4 (ΔAvgSim): ' + ', '.join(
                  f"{base} {_fmt(s['gpt54_alone'][base]['interval'] and s['gpt54_alone'][base]['interval']['mean'])}"
                  for base in BASELINES),
              '- Held-out M (siglip2 + so400m + clip-l336): ' + ', '.join(
                  f"{m} {_fmt(s['heldout']['main_siglip2_so400m_clipl336']['means'][m], 4)}" for m in METHODS),
              '- Lỗi thuộc tính (màu, số, chữ trích): ' + ', '.join(
                  f"{m} {_fmt(s['attributes'][m]['rate'], 3)}" for m in METHODS),
              '- Từ hoa văn mới: ' + ', '.join(f"{m} {_fmt(s['textures'][m]['rate'], 3)}" for m in METHODS),
              f"- Tái lập ERT trên 20–59 so với Exp27: {s['reproducibility'].get('status')}"]
    lines += ['', '_Quy tắc: H8/H9 PASS khi ΔAvgSim ≥ +0,02, cận dưới CI95 > 0 và ΔAvgSim trên cặp 60–99 > 0; REJECT khi '
              'ΔAvgSim ≤ 0; còn lại UNCLEAR._']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_figures(avg, run_root):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return dict(written=False)
    figures = Path(run_root) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for method in METHODS:
        xs = [p for p in PAIRS if p in avg[method]]
        ax.plot(xs, [avg[method][p] for p in xs], marker='.', linewidth=0.6, label=method)
    ax.set_xlabel('FOA pair')
    ax.set_ylabel('AvgSim (mean of usable VLMs)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / 'avgsim_by_pair.png', dpi=110)
    plt.close(fig)
    return dict(written=True, files=['figures/avgsim_by_pair.png'])


def run_analysis(run_root, inputs_dir=None, pairs=PAIRS):
    """inputs_dir (optional) supplies the Exp27 reference rows; the analysis reads only run/ artefacts otherwise."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    summary, avg = build(run_root, inputs_dir, tuple(pairs))
    summary['figures'] = write_figures(avg, run_root)
    (run_root / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False, default=str) + '\n',
                                           encoding='utf-8')
    write_markdown(summary, run_root / 'SUMMARY.md')
    return summary, summary['figures']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--inputs-dir', type=Path, default=None)
    args = parser.parse_args(argv)
    summary, figures = run_analysis(args.run_root, args.inputs_dir)
    print(f"analysis written: {args.run_root / 'SUMMARY.md'} figures={figures}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
