"""Control comparison of the ORERT MoLab run: OLD Exp28/Exp27 ERT code vs NEW src/ORERT_Attack (twice) vs the stored
reference. CPU only, standard library (numpy/PIL/torch are optional and used only when importable).

Sources of per-step numbers
  old   out_old/E27C_10V_ERT/<pair:04d>/trajectory.jsonl   one JSON row per step, full float precision
  new   log of generate_adversarial_examples_ERT.py          'pair:<id> step:<n> G:.. O:.. L_E:.. L_R:.. D:..', 6 decimals
  ref   molab/reference_e27c.json                           stored Exp31 trajectory (full precision)
The new log is printed with 6 decimals, so a value read from it carries an absolute rounding error up to 5e-7. When exactly
one side of a comparison is a printed value, that quantisation is subtracted before the relative deviation is formed:
    dev = max(|a - b| - quant, 0) / max(|b|, 1e-12),   quant = 5e-7 (one printed side) or 0.

Quantities: G, O, L_E, L_R, D. At step 1, G/O/L_E/L_R are computed on the first forward pass before any update ("forward
quantities"); D is computed after the first update (it contains the sign update).

Verdict (decide): three explanations are tested with fixed numeric conditions and reported without preference.
  E1 run-to-run (GPU) nondeterminism : noise > 1e-6 and noise >= 0.3 * max(gap_old_new, gap_old_ref, gap_new_ref)
  E2 code difference old vs new      : noise <= 1e-6 and gap_old_new > max(1e-5, 10 * noise)
  E3 stored reference not reproduced : gap_old_ref > 1e-5, gap_new_ref > 1e-5, and both gap_old_new and noise
                                       <= 0.1 * min(gap_old_ref, gap_new_ref)
  noise = max deviation between two runs of the same code on this GPU in this session (new1 vs new2, and old vs old2 when
  the old repeat exists). gap_* are the maximum deviations over all compared quantities and steps. If every gap <= 1e-5 the
  verdict is NO_MATERIAL_DEVIATION. More than one supported explanation, or none, is reported as such.

Modes:  verdict  (3-step control)   dumps (step-1 diagnostic dumps)   long (pair 49, 300 steps, measurement only)
        dumps (S6) compares two dumps of diagnose_step1.py item by item (sha256 of the float32 bytes) and per quantity:
          cmp_old_vs_orert   old code vs new code with the Exp27 input layout (the expected equality)
          cmp_old_vs_old     old code vs a second run of the old code (the run-to-run noise of this GPU)
          cmp_old_vs_contiguous (optional) old code vs new code with the raw DataLoader layout (the layout experiment)
        long01   (pairs 0 and 1, 300 steps: measurement plus a PRE-REGISTERED three-tier verdict on the final D, see below)

long01 (S5c).  Pre-registered 18/12/2026, before any run of this stage.  Per pair, [lo, hi] = min/max of the stored final D of
that pair over the stored runs (Exp27, Exp28, Exp31 where a receipt exists; reference_long_pairs01.json lists them, pairs 0
and 1 have Exp28 and Exp31 only).  A final D is
    PASS        if  lo * (1 - 0.0185) <= D <= hi * (1 + 0.0185)       (0.0185 = median relative rerun spread, Exp28 vs Exp31)
    BORDERLINE  if  lo * (1 - 0.058)  <= D <= hi * (1 + 0.058)        (0.058  = p90 of that spread)
    FAIL        otherwise.
The same test is reported for the OLD code (does it reproduce its stored runs in this sandbox).  Overall: PASS only if both
pairs PASS for the NEW code and the validity checks hold; any FAIL (or a failed validity check) gives FAIL; otherwise
BORDERLINE.  Missing data (a run without step 300, a pair without stored runs) gives INCOMPLETE.  PNG metrics are reported without
a threshold.  The verdict says what was measured and never why.  D is the surrogate-side distance, not a judged attack success on
held-out VLMs; no caption or judge runs here.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ARM = 'E27C_10V_ERT'
FIELDS = ('G', 'O', 'L_E', 'L_R', 'D')
FORWARD_FIELDS = ('G', 'O', 'L_E', 'L_R')
PRINT_QUANT = 5e-7 * (1 + 1e-9)
TIERS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3)
TIER_PASS_REL = 0.0185         # pre-registered, long01
TIER_BORDERLINE_REL = 0.058    # pre-registered, long01
EPSILON_LINF = 16.0
LONG_STEPS = 300
NOISE_NEGLIGIBLE = 1e-6
SIGNIFICANT = 1e-5
STEP_RE = re.compile(r'pair:(\d+)\s+step:(\d+)\s+G:(\S+)\s+O:(\S+)\s+L_E:(\S+)\s+L_R:(\S+)\s+D:(\S+)')
FINAL_RE = re.compile(r'pair:(\d+)\s+linf:(\S+)\s+quantized_linf:(\S+)\s+D:(\S+)')
ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


# ----------------------------------------------------------------------------------------------- readers
def parse_new_log(text):
    """{pair: {step: {field: float}}}, number of tracebacks, list of conflicting duplicate lines."""
    steps, conflicts, tracebacks, finals = {}, [], 0, {}
    for raw in ANSI_RE.sub('', text).replace('\r', '\n').split('\n'):
        if 'Traceback (most recent call last)' in raw:
            tracebacks += 1
        done = FINAL_RE.search(raw)
        if done:
            finals[int(done.group(1))] = {'linf': float(done.group(2)), 'quantized_linf': float(done.group(3)),
                                          'D': float(done.group(4))}
        match = STEP_RE.search(raw)
        if not match:
            continue
        pair, step = int(match.group(1)), int(match.group(2))
        values = {name: float(match.group(3 + i)) for i, name in enumerate(FIELDS)}
        old = steps.setdefault(pair, {}).get(step)
        if old is not None and old != values:
            conflicts.append({'pair': pair, 'step': step})
        steps[pair][step] = values
    return {'steps': steps, 'tracebacks': tracebacks, 'conflicts': conflicts, 'finals': finals}


def read_old_trajectory(path):
    """{step: {field: float}} from a trajectory.jsonl of the old attack; conflicts = steps written twice with other values."""
    steps, conflicts = {}, []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('step') is None or any(row.get(f) is None for f in FIELDS):
            continue
        values = {f: float(row[f]) for f in FIELDS}
        if int(row['step']) in steps and steps[int(row['step'])] != values:
            conflicts.append(int(row['step']))
        steps[int(row['step'])] = values
    return steps, conflicts


def load_old_dir(root, pairs, arm=ARM):
    """{pair: {step: values}} from <root>/<arm>/<pair:04d>/trajectory.jsonl; pairs without a file are absent."""
    result, conflicts = {}, []
    for pair in pairs:
        path = Path(root) / arm / f'{pair:04d}' / 'trajectory.jsonl'
        if path.exists():
            steps, bad = read_old_trajectory(path)
            result[pair] = steps
            conflicts += [{'pair': pair, 'step': s} for s in bad]
    return {'steps': result, 'conflicts': conflicts}


def load_reference(path, pairs):
    reference = json.loads(Path(path).read_text(encoding='utf-8'))
    result = {}
    for pair in pairs:
        entry = reference['pairs'].get(str(pair))
        if entry is not None:
            result[pair] = {int(step): {f: float(v[f]) for f in FIELDS} for step, v in entry['steps'].items()}
    return result


# ----------------------------------------------------------------------------------------------- comparison
def rel_dev(a, b, quant=0.0):
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    return max(abs(a - b) - quant, 0.0) / max(abs(b), 1e-12)


def tier_of(value):
    """Smallest tier that contains the deviation: '0' (identical at the compared precision), '1e-06', ... or '>1e-3'."""
    for tier in TIERS:
        if value <= tier:
            return '0' if tier == 0.0 else f'{tier:g}'
    return '>1e-3'


def compare_series(x, y, pairs, steps, quant=0.0):
    """Max effective relative deviation between two {pair: {step: values}} maps over the given pairs and steps.
    steps=None compares the steps present in both (long mode). Missing pairs or steps are listed, never silently skipped."""
    missing, worst = [], None
    by_field = {f: 0.0 for f in FIELDS}
    by_step, by_pair = {}, {}
    forward_step1 = 0.0
    count = 0
    exact = True
    for pair in pairs:
        px, py = x.get(pair), y.get(pair)
        if px is None or py is None:
            missing.append({'pair': pair, 'side': 'first' if px is None else 'second'})
            continue
        wanted = sorted(set(px) & set(py)) if steps is None else list(steps)
        for step in wanted:
            if step not in px or step not in py:
                missing.append({'pair': pair, 'step': step, 'side': 'first' if step not in px else 'second'})
                continue
            for field in FIELDS:
                a, b = px[step][field], py[step][field]
                dev = rel_dev(a, b, quant)
                count += 1
                exact = exact and (a == b)
                by_field[field] = max(by_field[field], dev)
                by_step[step] = max(by_step.get(step, 0.0), dev)
                by_pair[pair] = max(by_pair.get(pair, 0.0), dev)
                if step == 1 and field in FORWARD_FIELDS:
                    forward_step1 = max(forward_step1, dev)
                if worst is None or dev > worst['dev']:
                    worst = {'pair': pair, 'step': step, 'field': field, 'first': a, 'second': b, 'dev': dev}
    maximum = max(by_field.values()) if count else math.inf
    return {'n_values': count, 'missing': missing, 'identical_values': bool(count) and exact, 'max_dev': maximum,
            'tier': tier_of(maximum) if count else 'NO_DATA', 'max_dev_forward_step1': forward_step1,
            'tier_forward_step1': tier_of(forward_step1), 'by_field': by_field,
            'by_step': {str(k): v for k, v in sorted(by_step.items())}, 'by_pair': {str(k): v for k, v in sorted(by_pair.items())},
            'worst': worst}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_pngs(first, second, pairs):
    """first/second: {pair: path}. Byte sha256 equality and, when numpy+PIL import, the pixel difference."""
    rows = {}
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        np = Image = None
    for pair in pairs:
        a, b = first.get(pair), second.get(pair)
        if a is None or b is None or not Path(a).exists() or not Path(b).exists():
            rows[str(pair)] = {'available': False}
            continue
        row = {'available': True, 'identical_bytes': sha256_file(a) == sha256_file(b)}
        if np is not None:
            ia = np.asarray(Image.open(a).convert('RGB'), dtype=np.int16)
            ib = np.asarray(Image.open(b).convert('RGB'), dtype=np.int16)
            if ia.shape == ib.shape:
                diff = np.abs(ia - ib)
                row.update(pixels_different=int((diff.sum(-1) > 0).sum()), max_abs=int(diff.max()))
        rows[str(pair)] = row
    return rows


# ----------------------------------------------------------------------------------------------- verdict
def decide(gaps):
    """gaps: dict of compare_series results keyed 'new1_new2', 'old_new1', 'old_new2', 'old_ref', 'new1_ref', 'new2_ref'
    and optionally 'old_old2'. Returns the explanation table (see the module docstring for the conditions)."""
    need = ('new1_new2', 'old_new1', 'old_new2', 'old_ref', 'new1_ref', 'new2_ref')
    incomplete = [k for k in need if k not in gaps or gaps[k]['missing'] or gaps[k]['n_values'] == 0]
    if incomplete:
        return {'overall': 'INCOMPLETE', 'explanation': f'comparisons without data: {incomplete}', 'incomplete': incomplete}
    noise_new = gaps['new1_new2']['max_dev']
    noise_old = gaps['old_old2']['max_dev'] if 'old_old2' in gaps and gaps['old_old2']['n_values'] else None
    noise = max(noise_new, noise_old or 0.0)
    gap_on = max(gaps['old_new1']['max_dev'], gaps['old_new2']['max_dev'])
    gap_or = gaps['old_ref']['max_dev']
    gap_nr = max(gaps['new1_ref']['max_dev'], gaps['new2_ref']['max_dev'])
    numbers = {'noise_new_new': noise_new, 'noise_old_old': noise_old, 'noise_used': noise, 'gap_old_new': gap_on,
               'gap_old_ref': gap_or, 'gap_new_ref': gap_nr}
    biggest = max(gap_on, gap_or, gap_nr)
    smallest_ref_gap = min(gap_or, gap_nr)
    e1 = noise > NOISE_NEGLIGIBLE and noise >= 0.3 * biggest
    e2 = noise <= NOISE_NEGLIGIBLE and gap_on > max(SIGNIFICANT, 10 * noise)
    e3 = (gap_or > SIGNIFICANT and gap_nr > SIGNIFICANT and gap_on <= 0.1 * smallest_ref_gap
          and noise <= 0.1 * smallest_ref_gap)
    explanations = {
        'E1_gpu_run_to_run_nondeterminism': {
            'supported': bool(e1),
            'condition': 'noise > 1e-6 and noise >= 0.3 * max(gap_old_new, gap_old_ref, gap_new_ref)'},
        'E2_code_difference_old_vs_new': {
            'supported': bool(e2), 'condition': 'noise <= 1e-6 and gap_old_new > max(1e-5, 10 * noise)'},
        'E3_stored_reference_not_reproducible': {
            'supported': bool(e3),
            'condition': 'gap_old_ref > 1e-5 and gap_new_ref > 1e-5 and gap_old_new <= 0.1*min(old_ref, new_ref) '
                         'and noise <= 0.1*min(old_ref, new_ref)'}}
    supported = [k for k, v in explanations.items() if v['supported']]
    if biggest <= SIGNIFICANT:
        overall = 'NO_MATERIAL_DEVIATION'
        text = 'every gap is <= 1e-5: old, new and the stored reference agree at that level.'
    elif len(supported) == 1:
        overall, text = supported[0], f'only {supported[0]} meets its numeric condition.'
    elif not supported:
        overall, text = 'NONE_SUPPORTED', 'a deviation above 1e-5 exists but no explanation meets its condition.'
    else:
        overall, text = 'AMBIGUOUS', f'more than one explanation meets its condition: {supported}.'
    return {'overall': overall, 'explanation': text, 'numbers': numbers, 'explanations': explanations,
            'new_deterministic_at_print_precision': bool(gaps['new1_new2']['identical_values']),
            'old_reproduces_reference_le_1e-5': gap_or <= SIGNIFICANT,
            'new_reproduces_reference_le_1e-5': gap_nr <= SIGNIFICANT,
            'old_repeat_available': noise_old is not None,
            'limitation': ('The old code was run once: its own run-to-run noise was not measured, so E1 rests on the new '
                           'code twice.' if noise_old is None else '')}


def build_verdict(args):
    pairs = args.pairs
    steps = list(range(1, args.steps + 1))
    old = load_old_dir(args.old_dir, pairs)
    old2 = load_old_dir(args.old2_dir, pairs) if args.old2_dir else None
    logs = {}
    for key, path in (('new1', args.new1_log), ('new2', args.new2_log)):
        text = Path(path).read_text(encoding='utf-8', errors='replace') if path and Path(path).exists() else ''
        logs[key] = parse_new_log(text)
    ref = load_reference(args.reference, pairs)
    ex, pr = 0.0, PRINT_QUANT
    gaps = {
        'new1_new2': compare_series(logs['new1']['steps'], logs['new2']['steps'], pairs, steps, ex),
        'old_new1': compare_series(old['steps'], logs['new1']['steps'], pairs, steps, pr),
        'old_new2': compare_series(old['steps'], logs['new2']['steps'], pairs, steps, pr),
        'old_ref': compare_series(old['steps'], ref, pairs, steps, ex),
        'new1_ref': compare_series(logs['new1']['steps'], ref, pairs, steps, pr),
        'new2_ref': compare_series(logs['new2']['steps'], ref, pairs, steps, pr)}
    if old2 is not None:
        gaps['old_old2'] = compare_series(old['steps'], old2['steps'], pairs, steps, ex)
        gaps['old2_ref'] = compare_series(old2['steps'], ref, pairs, steps, ex)
    pngs = {}
    if args.old_dir and args.new1_out and args.new2_out:
        o = {p: Path(args.old_dir) / ARM / f'{p:04d}' / 'adv.png' for p in pairs}
        n1 = {p: Path(args.new1_out) / 'img' / args.image_folder / f'{p}.png' for p in pairs}
        n2 = {p: Path(args.new2_out) / 'img' / args.image_folder / f'{p}.png' for p in pairs}
        pngs = {'new1_vs_new2': compare_pngs(n1, n2, pairs), 'old_vs_new1': compare_pngs(o, n1, pairs)}
        if args.old2_dir:
            o2 = {p: Path(args.old2_dir) / ARM / f'{p:04d}' / 'adv.png' for p in pairs}
            pngs['old_vs_old2'] = compare_pngs(o, o2, pairs)
    verdict = decide(gaps)
    checks = {'tracebacks_new1': logs['new1']['tracebacks'], 'tracebacks_new2': logs['new2']['tracebacks'],
              'conflicts_new1': logs['new1']['conflicts'], 'conflicts_new2': logs['new2']['conflicts'],
              'conflicts_old': old['conflicts']}
    return {'schema': 'orert-control-verdict-v1', 'pairs': pairs, 'steps': steps, 'environment_label': args.env_label,
            'quantisation': {'printed_6_decimals_abs': 5e-7, 'rule': 'dev = max(|a-b| - quant, 0) / max(|b|, 1e-12)'},
            'verdict': verdict, 'comparisons': gaps, 'png': pngs, 'checks': checks}


def format_table(result):
    """Plain-text table: one row per comparison, columns = max deviation per quantity, forward step 1 and the tier."""
    rows = ['comparison        n   max_dev    tier      fwd_step1  ' + '  '.join(f'{f:>8}' for f in FIELDS)]
    for name, stat in result['comparisons'].items():
        fields = '  '.join(f'{stat["by_field"][f]:8.1e}' for f in FIELDS)
        rows.append(f'{name:<16} {stat["n_values"]:3d}  {stat["max_dev"]:8.1e}  {stat["tier"]:<8}  '
                    f'{stat["max_dev_forward_step1"]:8.1e}   {fields}')
    verdict = result['verdict']
    rows.append(f'overall: {verdict["overall"]} - {verdict["explanation"]}')
    if 'numbers' in verdict:
        rows.append('numbers: ' + json.dumps(verdict['numbers']))
    return '\n'.join(rows)


# ----------------------------------------------------------------------------------------------- long mode (measurement)
def build_long(args):
    pairs = args.pairs
    old = load_old_dir(args.old_dir, pairs)
    text = Path(args.new1_log).read_text(encoding='utf-8', errors='replace') if args.new1_log and Path(args.new1_log).exists() else ''
    new = parse_new_log(text)
    ref = load_reference(args.reference, pairs)
    out = {'schema': 'orert-control-long-v1', 'pairs': pairs, 'note': 'measurement only, no verdict: sign-update trajectories '
           'amplify small differences, and the stored reruns themselves differ (see reference_e27c.json final_D_runs)'}
    for name, (x, y, q) in {'old_vs_ref': (old['steps'], ref, 0.0), 'new_vs_ref': (new['steps'], ref, PRINT_QUANT),
                            'old_vs_new': (old['steps'], new['steps'], PRINT_QUANT)}.items():
        out[name] = compare_series(x, y, pairs, None, q)
    finals = {}
    for pair in pairs:
        row = {}
        for key, series in (('old', old['steps']), ('new', new['steps']), ('ref', ref)):
            steps_of_pair = series.get(pair) or {}
            row[key] = {'step': max(steps_of_pair), 'D': steps_of_pair[max(steps_of_pair)]['D']} if steps_of_pair else None
        finals[str(pair)] = row
    out['final_D'] = finals
    return out


# ----------------------------------------------------------------------------------------------- long01 (pairs 0 and 1, 300 steps)
def tier_for(value, lo, hi):
    """Pre-registered three-tier test of one final D against the stored [lo, hi] (see the module docstring)."""
    if value is None or lo is None or hi is None or not (math.isfinite(value) and math.isfinite(lo) and math.isfinite(hi)):
        return 'NO_DATA'
    if lo * (1 - TIER_PASS_REL) <= value <= hi * (1 + TIER_PASS_REL):
        return 'PASS'
    if lo * (1 - TIER_BORDERLINE_REL) <= value <= hi * (1 + TIER_BORDERLINE_REL):
        return 'BORDERLINE'
    return 'FAIL'


def long_overall(rows, validity_ok):
    """rows: {pair: {'new_tier': ..}}.  PASS only if every pair PASSes for the new code and validity holds; a FAIL (or a
    failed validity check) gives FAIL; missing data gives INCOMPLETE; otherwise BORDERLINE."""
    tiers = [row['new_tier'] for row in rows.values()]
    if not tiers or 'NO_DATA' in tiers:
        return 'INCOMPLETE'
    if 'FAIL' in tiers or not validity_ok:
        return 'FAIL'
    if all(tier == 'PASS' for tier in tiers):
        return 'PASS'
    return 'BORDERLINE'


def load_long_reference(path, pairs):
    """{pair: {'runs': [...], 'lo': .., 'hi': ..}} from reference_long_pairs01.json; a pair without stored runs is absent."""
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    result = {}
    for pair in pairs:
        entry = document['pairs'].get(str(pair))
        if entry and entry.get('runs'):
            values = [float(r['D']) for r in entry['runs']]
            result[pair] = {'runs': entry['runs'], 'lo': min(values), 'hi': max(values)}
    return result


def png_stats(first, second):
    """Pixel statistics of two PNGs (8-bit RGB, same shape): max abs, pixels with any channel different, pixels with a
    channel difference > 2, mean abs and RMS over all values, identical bytes.  Measurement only, no threshold."""
    row = {'available': False}
    if first is None or second is None or not Path(first).exists() or not Path(second).exists():
        return row
    row = {'available': True, 'identical_bytes': sha256_file(first) == sha256_file(second)}
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        row['pixel_stats'] = False
        return row
    ia = np.asarray(Image.open(first).convert('RGB'), dtype=np.int16)
    ib = np.asarray(Image.open(second).convert('RGB'), dtype=np.int16)
    row['shape_a'], row['shape_b'] = list(ia.shape), list(ib.shape)
    if ia.shape != ib.shape:
        row['pixel_stats'] = False
        return row
    diff = np.abs(ia - ib)
    row.update(pixel_stats=True, n_pixels=int(diff.shape[0] * diff.shape[1]), max_abs=int(diff.max()),
               pixels_any_channel_different=int((diff.sum(-1) > 0).sum()),
               pixels_with_abs_diff_gt_2=int((diff.max(-1) > 2).sum()), mean_abs=float(diff.mean()),
               rms=float(np.sqrt((diff.astype(np.float64) ** 2).mean())))
    return row


def png_linf(adv, source):
    """Linf of the 8-bit adv image against its 8-bit source (quantised), and whether adv is a valid 8-bit RGB image."""
    if adv is None or source is None or not Path(adv).exists() or not Path(source).exists():
        return {'available': False}
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return {'available': False, 'reason': 'numpy/PIL missing'}
    ia = np.asarray(Image.open(adv).convert('RGB'), dtype=np.int16)
    ib = np.asarray(Image.open(source).convert('RGB'), dtype=np.int16)
    if ia.shape != ib.shape:
        return {'available': True, 'shape_equal': False, 'shape_adv': list(ia.shape), 'shape_source': list(ib.shape)}
    return {'available': True, 'shape_equal': True, 'linf': int(np.abs(ia - ib).max()),
            'domain_0_255': bool(ia.min() >= 0 and ia.max() <= 255)}


def read_old_receipt(root, pair, arm=ARM):
    path = Path(root) / arm / f'{pair:04d}' / 'receipt.json'
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def build_long01(args):
    pairs = args.pairs
    steps_total = args.steps
    old = load_old_dir(args.old_dir, pairs)
    text = Path(args.new1_log).read_text(encoding='utf-8', errors='replace') if args.new1_log and Path(args.new1_log).exists() else ''
    new = parse_new_log(text)
    ref = load_reference(args.reference, pairs)
    long_ref = load_long_reference(args.long_reference, pairs)
    out = {'schema': 'orert-control-long-pairs01-v1', 'pairs': pairs, 'steps': steps_total, 'environment_label': args.env_label,
           'preregistered_thresholds': {'PASS_relative_margin': TIER_PASS_REL, 'BORDERLINE_relative_margin': TIER_BORDERLINE_REL,
                                        'rule': 'PASS if lo*(1-m) <= D <= hi*(1+m) with m=0.0185; BORDERLINE with m=0.058; else FAIL; '
                                                'lo/hi = min/max of the stored final D of the pair (Exp27/Exp28/Exp31 where available)',
                                        'overall': 'PASS only if both pairs PASS for the new code and the validity checks hold; '
                                                   'any FAIL or failed validity check gives FAIL; missing data INCOMPLETE; else BORDERLINE'},
           'new_log_tracebacks': new['tracebacks'], 'new_log_conflicts': new['conflicts']}
    rows, validity = {}, {}
    for pair in pairs:
        old_steps, new_steps = old['steps'].get(pair) or {}, new['steps'].get(pair) or {}
        receipt = read_old_receipt(args.old_dir, pair)
        final_new = new['finals'].get(pair)
        d_old = old_steps[max(old_steps)]['D'] if old_steps and max(old_steps) == steps_total else None
        d_new = new_steps[max(new_steps)]['D'] if new_steps and max(new_steps) == steps_total else None
        stored = long_ref.get(pair)
        lo, hi = (stored['lo'], stored['hi']) if stored else (None, None)
        row = {'old': {'last_step': max(old_steps) if old_steps else None, 'D': d_old,
                       'receipt_D': receipt.get('final_distance') if receipt else None},
               'new': {'last_step': max(new_steps) if new_steps else None, 'D': d_new,
                       'final_line_D': final_new['D'] if final_new else None},
               'stored_runs': stored['runs'] if stored else [], 'stored_lo': lo, 'stored_hi': hi,
               'stored_trajectory_D_step300': (ref.get(pair) or {}).get(steps_total, {}).get('D'),
               'abs_diff_new_old': None, 'rel_diff_new_old': None}
        if d_old is not None and d_new is not None:
            row['abs_diff_new_old'] = abs(d_new - d_old)
            row['rel_diff_new_old'] = abs(d_new - d_old) / d_old
        row['old_tier'] = tier_for(d_old, lo, hi)
        row['new_tier'] = tier_for(d_new, lo, hi)
        if lo is not None:
            row['pass_band'] = [lo * (1 - TIER_PASS_REL), hi * (1 + TIER_PASS_REL)]
            row['borderline_band'] = [lo * (1 - TIER_BORDERLINE_REL), hi * (1 + TIER_BORDERLINE_REL)]
        # (c) steps 1..3 and every common step: old trajectory (every step) against the new log (step 1, every log_every-th, last)
        row['dev_old_new_by_common_step'] = compare_series({pair: old_steps}, {pair: new_steps}, [pair], None, PRINT_QUANT)
        row['dev_steps_1_to_3_old_new'] = {str(s): ({f: rel_dev(old_steps[s][f], new_steps[s][f], PRINT_QUANT) for f in FIELDS}
                                                    if s in old_steps and s in new_steps else 'not logged by the new run')
                                           for s in (1, 2, 3)}
        # (b) PNGs
        old_png = Path(args.old_dir) / ARM / f'{pair:04d}' / 'adv.png'
        new_png = Path(args.new1_out) / 'img' / args.image_folder / f'{pair}.png' if args.new1_out else None
        source = Path(args.source_dir) / f'{pair:04d}.png' if args.source_dir else None
        row['png_old_vs_new'] = png_stats(old_png, new_png)
        row['png_linf_vs_source'] = {'old': png_linf(old_png, source), 'new': png_linf(new_png, source)}
        # (d) validity
        checks = {
            'old_reached_step_300': bool(old_steps) and max(old_steps) == steps_total and len(old_steps) == steps_total,
            'old_receipt_complete_300': bool(receipt) and receipt.get('status') == 'complete' and receipt.get('steps') == steps_total,
            'old_linf_le_16': bool(receipt) and receipt.get('linf_pixel', 1e9) <= EPSILON_LINF + 1e-6
                              and receipt.get('quantized_linf', 1e9) <= EPSILON_LINF,
            'new_reached_step_300': bool(new_steps) and max(new_steps) == steps_total,
            'new_final_line_present': final_new is not None,
            'new_linf_le_16': final_new is not None and final_new['linf'] <= EPSILON_LINF + 1e-6
                              and final_new['quantized_linf'] <= EPSILON_LINF,
            'png_linf_le_16_and_domain': all(
                row['png_linf_vs_source'][k].get('available') and row['png_linf_vs_source'][k].get('shape_equal')
                and row['png_linf_vs_source'][k]['linf'] <= EPSILON_LINF and row['png_linf_vs_source'][k]['domain_0_255']
                for k in ('old', 'new')),
            'no_traceback_and_no_conflicting_lines': new['tracebacks'] == 0 and not new['conflicts'] and not old['conflicts']}
        validity[str(pair)] = checks
        rows[str(pair)] = row
    validity_ok = all(all(v.values()) for v in validity.values()) and bool(validity)
    verdict_rows = {p: {'new_tier': r['new_tier']} for p, r in rows.items()}
    overall = long_overall(verdict_rows, validity_ok)
    out.update(per_pair=rows, validity=validity, validity_ok=validity_ok)
    out['verdict'] = {
        'overall': overall,
        'new_tiers': {p: r['new_tier'] for p, r in rows.items()}, 'old_tiers': {p: r['old_tier'] for p, r in rows.items()},
        'explanation': ('Measured: the final D (step %d) of the old and the new code for each pair, tested against the stored final D '
                        'of the same pair with the pre-registered margins; PNG metrics are reported without a threshold.' % steps_total),
        'limitation': ('D is the surrogate-side distance, not the judged attack success on held-out VLMs; no caption or judge runs '
                       'here. Two stored runs per pair (Exp28, Exp31) bound [lo, hi]; the old code ran once, so its own run-to-run '
                       'spread in this sandbox was not measured. The new log prints step 1, every 10th step and step 300, so '
                       'steps 2 and 3 are not compared here.')}
    return out


def format_long01(result):
    lines = ['pair  code  step  final_D     tier        stored[lo,hi]                  rel|new-old|']
    for pair, row in result['per_pair'].items():
        span = f'[{row["stored_lo"]:.5f},{row["stored_hi"]:.5f}]' if row['stored_lo'] is not None else 'none'
        for key in ('old', 'new'):
            d = row[key]['D']
            lines.append(f'{pair:>4}  {key:<4}  {str(row[key]["last_step"]):>4}  {("%.6f" % d) if d is not None else "None":<10}  '
                         f'{row[key + "_tier"]:<10}  {span:<28}  '
                         f'{("%.4f" % row["rel_diff_new_old"]) if row["rel_diff_new_old"] is not None and key == "new" else ""}')
        png = row['png_old_vs_new']
        if png.get('pixel_stats'):
            lines.append(f'      png old vs new: max_abs={png["max_abs"]} pixels_any={png["pixels_any_channel_different"]} '
                         f'pixels_gt2={png["pixels_with_abs_diff_gt_2"]} mean_abs={png["mean_abs"]:.4f} rms={png["rms"]:.4f} '
                         f'identical_bytes={png["identical_bytes"]}')
    lines.append('validity_ok: ' + str(result['validity_ok']))
    lines.append('overall: ' + result['verdict']['overall'] + ' - ' + result['verdict']['explanation'])
    lines.append(result['verdict']['limitation'])
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------- step-1 dumps
def _flat(values):
    if hasattr(values, 'detach'):
        return values.detach().cpu().double().flatten().tolist()
    flat = []
    for item in values:
        flat.extend(_flat(item) if isinstance(item, (list, tuple)) or hasattr(item, 'detach') else [float(item)])
    return flat


def compare_dumps(first, second):
    """first/second: dumps of diagnose_step1.py: {'order': [...], 'items': {name: {shape, sha256, norm, values?}}}.
    Per item in computation order: identical bytes (sha256), max abs and max relative (to max |second|) difference when both
    have values, relative norm difference otherwise. first_divergent = first item whose sha256 differs.
    groups = the same verdict per quantity (names without the model index, e.g. 'ctx.fixed', 'step1.grad_x_g', 'step1.plan'),
    in computation order; divergent_groups lists those that are not byte-identical (S6 decision rules A-E). An item present in only one dump, a
    different shape (or recorded dtype) with equal bytes all count as divergent (reason 'missing in A'/'missing in B')."""
    rows, first_divergent, groups = [], None, {}
    names = list(first['order']) + [n for n in second['order'] if n not in first['items']]
    for name in names:
        a, b = first['items'].get(name), second['items'].get(name)
        group = groups.setdefault(re.sub(r'\.\d+$', '', name), {'identical': True, 'items': 0})
        group['items'] += 1
        if a is None or b is None:
            # a missing item (in either dump) is a divergence, never silently skipped
            reason = 'missing in A' if a is None else 'missing in B'
            rows.append({'name': name, 'status': 'missing', 'reason': reason, 'identical': False})
            group['identical'] = False
            if first_divergent is None:
                first_divergent = name
            continue
        shape_equal = a['shape'] == b['shape']
        dtype_equal = a.get('dtype') == b.get('dtype') if 'dtype' in a and 'dtype' in b else True
        row = {'name': name, 'shape_equal': shape_equal, 'dtype_equal': dtype_equal,
               'identical': a['sha256'] == b['sha256'] and shape_equal and dtype_equal}
        if 'values' in a and 'values' in b and len(a['values']) == len(b['values']):
            va, vb = _flat(a['values']), _flat(b['values'])
            scale = max(max((abs(v) for v in vb), default=0.0), 1e-30)
            diff = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
            row.update(max_abs=diff, max_rel_to_max=diff / scale)
        else:
            nb = max(abs(b['norm']), 1e-30)
            row.update(norm_rel=abs(a['norm'] - b['norm']) / nb)
        if not row['identical'] and first_divergent is None:
            first_divergent = name
        rows.append(row)
        group['identical'] = group['identical'] and row['identical']
    return {'first_divergent': first_divergent, 'all_identical': first_divergent is None, 'rows': rows, 'groups': groups,
            'divergent_groups': [name for name, group in groups.items() if not group['identical']]}


# ----------------------------------------------------------------------------------------------- CLI
def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    for name in ('verdict', 'long'):
        p = sub.add_parser(name)
        p.add_argument('--reference', required=True)
        p.add_argument('--old-dir', required=True, help='out_old (contains E27C_10V_ERT/<pair>/trajectory.jsonl)')
        p.add_argument('--old2-dir', default=None, help='optional repeat of the old run')
        p.add_argument('--new1-log', required=True)
        p.add_argument('--pairs', nargs='+', type=int, default=[0, 1])
        p.add_argument('--output', required=True)
        p.add_argument('--new2-log', default=None)
        p.add_argument('--new1-out', default=None)
        p.add_argument('--new2-out', default=None)
        p.add_argument('--steps', type=int, default=3)
        p.add_argument('--image-folder', default='nips17')
        p.add_argument('--env-label', default='')
    p = sub.add_parser('long01')
    p.add_argument('--reference', required=True)
    p.add_argument('--long-reference', required=True, help='reference_long_pairs01.json (stored final D of pairs 0 and 1)')
    p.add_argument('--old-dir', required=True)
    p.add_argument('--new1-log', required=True)
    p.add_argument('--new1-out', required=True)
    p.add_argument('--source-dir', required=True, help='control/inputs/images/source (NNNN.png)')
    p.add_argument('--pairs', nargs='+', type=int, default=[0, 1])
    p.add_argument('--steps', type=int, default=LONG_STEPS)
    p.add_argument('--image-folder', default='nips17')
    p.add_argument('--env-label', default='')
    p.add_argument('--output', required=True)
    p = sub.add_parser('dumps')
    p.add_argument('--a', required=True)
    p.add_argument('--b', required=True)
    p.add_argument('--output', required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    if args.mode == 'dumps':
        result = compare_dumps(json.loads(Path(args.a).read_text(encoding='utf-8')),
                               json.loads(Path(args.b).read_text(encoding='utf-8')))
        print(json.dumps({'first_divergent': result['first_divergent'], 'all_identical': result['all_identical'],
                          'divergent_groups': result['divergent_groups']}))
    elif args.mode == 'long01':
        result = build_long01(args)
        print(format_long01(result))
        print(json.dumps({'overall': result['verdict']['overall'], 'new_tiers': result['verdict']['new_tiers'],
                          'old_tiers': result['verdict']['old_tiers'], 'validity_ok': result['validity_ok']}))
    elif args.mode == 'long':
        result = build_long(args)
        print(json.dumps({k: result[k]['max_dev'] for k in ('old_vs_ref', 'new_vs_ref', 'old_vs_new')}))
    else:
        result = build_verdict(args)
        print(format_table(result))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
