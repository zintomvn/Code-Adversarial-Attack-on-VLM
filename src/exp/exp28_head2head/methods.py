"""Per-method file handling: staging the PRAF folders, collecting outputs into receipts, finalising ERT receipts, importing the
saved MPC200 images as finished receipts, reading PRAF's own loss from its log, smoke checks and pending-pair lists.

Layout under run/ (the production root, passed to every method):
  E27C_10V_ERT/<pair>/   attack.py output for arm E27C_10V_ERT (adv.png, receipt.json, trajectory.jsonl, ...)
  MPC/<pair>/            adv.png byte-copied from inputs/mpc_adv/NNNN.png, receipt.json (imported, never attacked here)
  PRAF/<pair>/           adv.png copied from the official PRAF output, receipt.json
  _staging/<method>/<lane>_<chunk>/   byte copies of the 224 PNGs in the folder layout the official script reads
  _raw/<method>/<lane>_<chunk>/      official script outputs (img/nips17/NNNN.png) before they are copied to <pair>/
Inputs are read from inputs/images/{source,target}/NNNN.png (the Exp27 cohort bytes, pairs 0..99).
"""
import json
import math
import re
import shutil
from pathlib import Path

import receipts
from protocol import ERT_ARM, EPSILON, MPC_MANIFEST, METHOD_DIRS, PAIRS, SMOKE_PAIR, SMOKE_STEPS


SOURCE_CLASS = 'nips17'     # the class folder name the official scripts write their output under
TARGET_CLASS = '1'          # the target folder class name PRAF reads
PRAF_LOSS = re.compile(r'\[img=(\d+)\]\[epoch=(\d+)\].*?\bloss=([-+0-9.eEinfa]+)')


def pair_name(pair):
    return f'{pair:04d}.png'


def input_png(inputs_dir, role, pair):
    return Path(inputs_dir) / 'images' / role / pair_name(pair)


def stage_baseline_folder(inputs_dir, staging_dir, pairs):
    """Writes staging_dir/source/nips17/NNNN.png and staging_dir/target/1/NNNN.png as byte copies of the cohort PNGs.
    Both folders get the same file names, so the official sorted pairing matches pair to pair. Returns the mapping."""
    staging_dir = Path(staging_dir)
    rows = []
    for pair in pairs:
        entry = dict(pair_id=pair)
        for role, cls in (('source', SOURCE_CLASS), ('target', TARGET_CLASS)):
            source = input_png(inputs_dir, role, pair)
            data = source.read_bytes()
            destination = staging_dir / role / cls / pair_name(pair)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            if receipts.sha_bytes(destination.read_bytes()) != receipts.sha_bytes(data):
                raise ValueError(f'staged copy differs from the cohort PNG: {destination}')
            entry[role] = dict(cohort=str(source.resolve()), staged=str(destination.resolve()),
                               sha256=receipts.sha_bytes(data))
        rows.append(entry)
    names = {role: sorted(p.name for p in (staging_dir / role).rglob('*.png')) for role in ('source', 'target')}
    if names['source'] != names['target']:
        raise ValueError('source and target folders do not pair one to one')
    return rows


def write_mapping(staging_dir, rows):
    Path(staging_dir).mkdir(parents=True, exist_ok=True)
    (Path(staging_dir) / 'MAPPING.json').write_text(json.dumps(rows, indent=1, sort_keys=True) + '\n', encoding='utf-8')


def method_dir(run_root, method):
    return Path(run_root) / METHOD_DIRS[method]


def pending_pairs(method, pairs, run_root, inputs_dir):
    """Pairs whose receipt is not complete (complete = receipts.is_complete, the linf check included)."""
    pending = []
    for pair in pairs:
        directory = method_dir(run_root, method) / f'{pair:04d}'
        if not receipts.is_complete(directory, input_png(inputs_dir, 'source', pair)):
            pending.append(pair)
    return pending


def collect_baseline(method, raw_root, run_root, inputs_dir, pairs, command, returncode):
    """Copies each official PRAF output to <pair>/adv.png and writes its receipt. A pair with no output, or whose output fails
    the linf check, gets a receipt that is not complete. Returns the list of pair ids that are complete now."""
    done = []
    for pair in pairs:
        directory = method_dir(run_root, method) / f'{pair:04d}'
        raw = Path(raw_root) / 'img' / SOURCE_CLASS / pair_name(pair)
        base = dict(method=method, pair_id=pair, command=command, returncode=returncode,
                    source_png=str(input_png(inputs_dir, 'source', pair).resolve()))
        if not raw.exists():
            receipts.reject(directory, base, 'official script wrote no output for this pair')
            continue
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw, directory / 'adv.png')
        check = receipts.check_pair(input_png(inputs_dir, 'source', pair), directory / 'adv.png', EPSILON)
        record = dict(base, status='complete' if check['ok'] else 'rejected', adv_sha256=check['adv_sha256'],
                      source_sha256=check['source_sha256'], linf=check['linf'], epsilon=EPSILON)
        if check['ok']:
            receipts.write_receipt(directory, record)
            done.append(pair)
        else:
            receipts.reject(directory, record, receipts.failure_reason(check, EPSILON))
    return done


def import_mpc_bundle(run_root, inputs_dir, bundle_dir=None):
    """Verifies the saved MPC200 images and writes their receipts. No attack runs here.

    Each image must (1) hash to the sha256 of its row in mpc_manifest.json, (2) be an RGB 224x224 PNG and (3) have quantized
    linf <= EPSILON against the clean source of the same pair. A passing image is byte-copied to run/MPC/<pair>/adv.png and
    gets a complete receipt; a failing one gets a rejected receipt. The manifest must list exactly the cohort 0..99 once.
    Returns dict(complete=[...], rejected=[...], manifest_sha256=...). Raises ValueError for a malformed manifest."""
    bundle_dir = Path(bundle_dir) if bundle_dir is not None else Path(inputs_dir) / 'mpc_adv'
    raw = (bundle_dir / MPC_MANIFEST).read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError('mpc manifest must be a list of rows')
    listed = [row.get('pair_id') for row in rows]
    if len(listed) != len(set(listed)) or sorted(listed) != list(PAIRS):
        raise ValueError('mpc manifest must list each cohort pair 0..99 exactly once')
    manifest_sha = receipts.sha_bytes(raw)
    complete, rejected = [], []
    for row in sorted(rows, key=lambda item: item['pair_id']):
        pair = row['pair_id']
        directory = method_dir(run_root, 'MPC') / f'{pair:04d}'
        source = input_png(inputs_dir, 'source', pair)
        png = Path(bundle_dir) / pair_name(pair)
        base = dict(method='MPC', pair_id=pair, source='inputs/mpc_adv (saved MPC200 output; not re-run)',
                    manifest_sha256=manifest_sha, manifest_position=row.get('position'), epsilon=EPSILON)
        if not png.exists():
            receipts.reject(directory, base, 'saved MPC image is missing from the bundle')
            rejected.append(pair)
            continue
        data = png.read_bytes()
        if receipts.sha_bytes(data) != row.get('sha256'):
            receipts.reject(directory, base, 'sha256 of the saved MPC image differs from mpc_manifest.json')
            rejected.append(pair)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'adv.png').write_bytes(data)
        try:
            check = receipts.check_pair(source, directory / 'adv.png', EPSILON)
        except ValueError as error:
            receipts.reject(directory, base, f'not an RGB 224x224 PNG: {error}')
            rejected.append(pair)
            continue
        record = dict(base, adv_sha256=check['adv_sha256'], source_sha256=check['source_sha256'], linf=check['linf'])
        if check['ok']:
            receipts.write_receipt(directory, dict(record, status='complete'))
            complete.append(pair)
        else:
            receipts.reject(directory, record, receipts.failure_reason(check, EPSILON))
            rejected.append(pair)
    return dict(complete=complete, rejected=rejected, manifest_sha256=manifest_sha)


def finalize_ert(run_root, inputs_dir, pairs):
    """attack.py wrote complete receipts without the Exp28 linf fields; this adds them after the same check.
    A pair that fails the check is rejected here. Returns (complete pairs, rejected pairs)."""
    complete, rejected = [], []
    for pair in pairs:
        directory = method_dir(run_root, 'ERT') / f'{pair:04d}'
        original = receipts.read_receipt(directory)
        if not original or original.get('status') != 'complete':
            continue
        check = receipts.check_pair(input_png(inputs_dir, 'source', pair), directory / 'adv.png', EPSILON)
        record = dict(original, method='ERT', pair_id=pair, linf=check['linf'], epsilon=EPSILON,
                      source_sha256=check['source_sha256'], adv_sha256=check['adv_sha256'],
                      status='complete' if check['ok'] else 'rejected')
        if check['ok']:
            receipts.write_receipt(directory, record)
            complete.append(pair)
        else:
            receipts.reject(directory, record, receipts.failure_reason(check, EPSILON))
            rejected.append(pair)
    return complete, rejected


def loss_from_log(method, text):
    """PRAF's own last logged loss '[img=I][epoch=N] ... loss=X'. None when absent or for any other method."""
    if method == 'PRAF':
        matches = PRAF_LOSS.findall(text)
        if not matches:
            return None
        _image, epoch, value = matches[-1]
        return dict(step=int(epoch) + 1, loss=float(value))
    return None


def finite(value):
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def smoke_check(method, smoke_root, inputs_dir, log_text=''):
    """One smoke result for one attacked method on pair 20 with 3 steps: finite losses and linf <= epsilon.
    ERT is also checked on its 3 trajectory rows. Returns dict(ok, ...); never raises for a bad output."""
    pair = SMOKE_PAIR
    result = dict(method=method, pair_id=pair, steps=SMOKE_STEPS, ok=False)
    if method == 'ERT':
        rows = read_jsonl(Path(smoke_root) / ERT_ARM / f'{pair:04d}' / 'trajectory.jsonl')
        values = [r.get(k) for r in rows for k in ('G', 'O', 'D', 'linf')]
        result.update(rows=len(rows), finite=all(finite(v) for v in values))
    else:
        loss = loss_from_log(method, log_text)
        result.update(rows=SMOKE_STEPS if loss else 0, finite=finite(loss['loss']) if loss else False)
    adv = Path(smoke_root) / METHOD_DIRS[method] / f'{pair:04d}' / 'adv.png'
    if adv.exists():
        check = receipts.check_pair(input_png(inputs_dir, 'source', pair), adv, EPSILON)
        result.update(max_linf=check['linf'], linf_ok=check['ok'])
    else:
        result.update(max_linf=None, linf_ok=False)
    result['ok'] = bool(result['rows'] == SMOKE_STEPS and result['finite'] and result['linf_ok'])
    return result


def read_jsonl(path):
    """Complete JSON lines of a trajectory; a partially flushed last line (live run) is ignored."""
    rows = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows
