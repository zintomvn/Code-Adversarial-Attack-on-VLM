# Exp31 lambda_rel / rel_cost sweep: pure helpers (standard library; PIL and numpy only inside functions). No model, no network.
# build.py embeds this file verbatim in the marimo notebook, which writes it to <base>/exp31rs/bin/ for the detached supervisor.
# Plan: reports/exp31_ert200_tune100_20261214/PLAN_rel_sweep_vi.md
import hashlib
import io
import json
import math
import os
import random
import re
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

REPO_URL = 'https://github.com/zintomvn/Code-Adversarial-Attack-on-VLM.git'
BRANCH = 'research/paper'
SPARSE_PATH = 'src/ORERT_Attack'
DRIVE_ROOT_FILE_ID = '1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2'   # the exp31 folder used by Exp29 (exp29_core.py)
DRIVE_BASE = 'Exp31_rel_sweep'

PAIRS = tuple(range(100))
VLMS = ('qwen3_vl', 'internvl', 'gemma4_e4b', 'gpt54')
EVAL_PACKAGES = {'bitsandbytes': '0.51.0', 'accelerate': '1.16.0', 'sentencepiece': '0.2.3'}
MARGIN_D, ALPHA = 0.001, 0.05                                # decision rule: mean I >= 0.001 and Holm p < 0.05

# Every hyperparameter is passed explicitly. A variant changes exactly one of lambda_rel / rel_cost.
FIXED = {'alpha': 1.0, 'epsilon': 16.0, 'seed': 2023, 'lam': 0.6, 'rho': 0.3, 'rel_rounds': 2, 'heat_tau': 0.5,
         'entity_mass': 0.6, 'sinkhorn_eps': 0.1, 'sinkhorn_iters': 30, 'adv_relax': 0.5, 'n_views': 10, 'input_res': 224}
FIXED_LISTS = {'scales': [0.25, 0.5, 1.0, 2.0, 4.0, 0.25, 0.5, 1.0, 2.0, 4.0], 'gain_range': [0.5, 1.5],
               'crop_scale': [0.5, 0.9], 'clip_backbone': ['B16', 'B32', 'Laion']}
CONFIGS = {
    'baseline': {'lambda_rel': 0.5, 'rel_cost': 0.5},
    'lambda_low': {'lambda_rel': 0.25, 'rel_cost': 0.5},
    'lambda_high': {'lambda_rel': 0.75, 'rel_cost': 0.5},
    'rel_cost_low': {'lambda_rel': 0.5, 'rel_cost': 0.25},
    'rel_cost_high': {'lambda_rel': 0.5, 'rel_cost': 0.75},
}
VARIANTS = tuple(k for k in CONFIGS if k != 'baseline')
LANES = {'A': range(0, 50), 'B': range(50, 100)}              # lanes split the PAIRS; each lane runs all five configs
STEPS, G0_STEPS = 300, 6

FLOAT = r'[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)'
STEP_RE = re.compile(rf'pair:(\d+) step:(\d+) G:({FLOAT}) O:({FLOAT}) L_E:({FLOAT}) L_R:({FLOAT}) D:({FLOAT})')
FINAL_RE = re.compile(rf'pair:(\d+) linf:({FLOAT}) quantized_linf:({FLOAT}) D:({FLOAT})')
SECRET_RE = re.compile(r'sk-[A-Za-z0-9_\-]{16,}')


# ------------------------------------------------------------------------------------------------------------- basics
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def utc_now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception:
        return None


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_bytes(data)
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                  # Windows only (tests): a reader holds the target open
            if attempt == 49:
                raise
            time.sleep(0.05)


def write_json(path, obj):
    write_bytes(path, (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8'))


def redact(text):
    return SECRET_RE.sub('sk-REDACTED', text)


def tail_text(path, lines=25, max_bytes=60000):
    """Last lines of a log; a carriage return (progress bar) counts as a line break."""
    path = Path(path)
    if not path.is_file():
        return ''
    with open(path, 'rb') as stream:
        stream.seek(max(0, path.stat().st_size - max_bytes))
        text = stream.read().decode('utf-8', 'replace')
    rows = [r for r in text.replace('\r', '\n').split('\n') if r.strip()]
    return redact('\n'.join(rows[-lines:]))


def pid_alive(pid, proc_root='/proc'):
    try:
        fields = (Path(proc_root) / str(int(pid)) / 'stat').read_text().rsplit(')', 1)[1].split()
    except Exception:
        return False
    return fields[0] != 'Z'


def read_env_key(paths, name='OPENAI_API_KEY', environ=None):
    """(key or '', where). The value is only handed to the child process that needs it; it is never printed."""
    environ = os.environ if environ is None else environ
    if environ.get(name):
        return environ[name], 'environment'
    for path in paths:
        try:
            for line in Path(path).read_text(encoding='utf-8').splitlines():
                key, _, value = line.strip().removeprefix('export ').partition('=')
                value = value.strip().strip('"').strip("'")
                if key.strip() == name and value:
                    return value, str(path)
        except OSError:
            continue
    return '', None


# ------------------------------------------------------------------------------------------------------------- layout
def make_cfg(base):
    root = Path(base) / 'exp31rs'
    code = root / 'code'
    return SimpleNamespace(
        base=Path(base), root=root, bin=root / 'bin', assets=root / 'assets', code=code, attack=code / SPARSE_PATH,
        data=root / 'data', upload=root / 'upload', run=root / 'run', gates=root / 'gates', eval=root / 'eval',
        state=root / 'state', logs=root / 'logs', cache=root / 'model_cache', drive_flag=root / 'state' / 'drive_signed_in.json')


def assets_manifest(cfg):
    manifest = read_json(cfg.assets / 'manifest.json')
    if not manifest:
        raise FileNotFoundError(f'{cfg.assets}/manifest.json is missing: run the setup cell of the notebook first')
    return manifest


def task_paths(root, config, pair):
    base = Path(root) / config
    return SimpleNamespace(png=base / 'img' / 'nips17' / f'{pair}.png', receipt=base / 'receipts' / f'{pair}.json',
                           trace=base / 'traces' / f'{pair}.jsonl', ack=base / 'acks' / f'{pair}.json')


def is_done(root, config, pair):
    paths = task_paths(root, config, pair)
    receipt = read_json(paths.receipt)
    return bool(receipt and paths.png.is_file() and sha256_file(paths.png) == receipt.get('adv_sha256'))


def has_result(root, config, pair):
    """Cheap form of is_done for counting: the receipt is written after the PNG and removed before a rerun."""
    paths = task_paths(root, config, pair)
    return paths.receipt.is_file() and paths.png.is_file()


def done_pairs(root, config):
    folder = Path(root) / config / 'receipts'
    return sorted(int(p.stem) for p in folder.glob('*.json') if p.stem.isdecimal() and is_done(root, config, int(p.stem)))


def build_argv(config, pair, steps, cfg, output, device='cuda:0'):
    """The full command line of generate_adversarial_examples_ERT.get_args for one pair of one config."""
    flags = {**FIXED, **CONFIGS[config], 'steps': steps, 'pair_start': pair, 'pair_end': pair + 1, 'batch_size': 1,
             'log_every': 10, 'device': device,
             'cle_data_path': (cfg.data / 'bigscale').as_posix(), 'tgt_data_path': (cfg.data / 'target_images').as_posix(),
             'graph_path': (cfg.attack / 'resources' / 'graphs' / 'graph_bank.json').as_posix(),
             'caption_path': (cfg.attack / 'resources' / 'captions' / 'caption_bank.json').as_posix(),
             'output': Path(output).as_posix()}
    argv = []
    for name, value in flags.items():
        argv += [f'--{name}', str(value)]
    for name, values in FIXED_LISTS.items():
        argv += [f'--{name}', *[str(v) for v in values]]
    return argv + ['--ensemble', '--allow_downloads']


def plan_tasks(lane):
    """[(config, pair)] in running order: all five configs pair by pair, so every comparison stays on one sandbox and GPU."""
    return [(config, pair) for pair in LANES[lane] for config in CONFIGS]


def missing_results(root, pairs=PAIRS):
    """{config: [pairs without a complete result]} (empty dict when everything is there)."""
    rows = {config: [p for p in pairs if not is_done(root, config, p)] for config in CONFIGS}
    return {config: missing for config, missing in rows.items() if missing}


def compact(pairs):
    """[0, 1, 2, 7] -> '0-2,7'."""
    spans = []
    for pair in sorted(pairs):
        if spans and pair == spans[-1][1] + 1:
            spans[-1][1] = pair
        else:
            spans.append([pair, pair])
    return ','.join(str(a) if a == b else f'{a}-{b}' for a, b in spans)


def parse_lines(text):
    """(trace rows, final row or None) from the printed lines of one attack."""
    trace = [{'pair': int(m[1]), 'step': int(m[2]), 'G': float(m[3]), 'O': float(m[4]), 'L_E': float(m[5]),
              'L_R': float(m[6]), 'D': float(m[7])} for m in STEP_RE.finditer(text)]
    found = FINAL_RE.search(text)
    final = {'linf': float(found[2]), 'quantized_linf': float(found[3]), 'D': float(found[4])} if found else None
    return trace, final


def compare_png(data_a, data_b):
    """Pixel comparison of two PNG byte strings (parity gate G1)."""
    import numpy as np
    from PIL import Image
    a, b = (np.asarray(Image.open(io.BytesIO(d)).convert('RGB'), dtype=np.int16) for d in (data_a, data_b))
    if a.shape != b.shape:
        return {'identical': False, 'shape_a': list(a.shape), 'shape_b': list(b.shape)}
    diff = np.abs(a - b)
    return {'identical': bool(diff.max() == 0), 'max_abs': int(diff.max()), 'mean_abs': float(diff.mean()),
            'differing_values': int((diff > 0).sum())}


# ------------------------------------------------------------------------------------------------------------- inputs
def extract_inputs(cfg, parts_dir):
    """Join the uploaded parts, check every sha256 against the assets of this notebook, unpack under data/."""
    expected = assets_manifest(cfg)['inputs']
    parts_dir = Path(parts_dir)
    missing = [n for n in expected['parts'] if not (parts_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f'missing parts: {missing}')
    blob = b''
    for name, digest in expected['parts'].items():
        data = (parts_dir / name).read_bytes()
        if sha256_bytes(data) != digest:
            raise ValueError(f'part {name} sha256 mismatch: upload it again')
        blob += data
    if sha256_bytes(blob) != expected['zip_sha256']:
        raise ValueError('assembled inputs zip sha256 mismatch')
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for name in archive.namelist():
            if not re.fullmatch(r'(bigscale/nips17|target_images/1)/\d+\.png', name):
                raise ValueError(f'unexpected member {name!r}')
            write_bytes(cfg.data / name, archive.read(name))
    return inputs_ready(cfg)


def inputs_ready(cfg):
    missing = [p for p in PAIRS if not (cfg.data / 'bigscale' / 'nips17' / f'{p}.png').is_file()
               or not (cfg.data / 'target_images' / '1' / f'{p}.png').is_file()]
    return {'ok': not missing, 'missing_pairs': len(missing)}


# ------------------------------------------------------------------------------------------------------------- Drive
class DriveError(RuntimeError):
    pass


class FsspecDrive:
    """Adapter over gdrive_fsspec (same as Exp29). Whole objects only; nothing is deleted or overwritten."""

    def __init__(self, fs):
        self.fs = fs

    def makedirs(self, path):
        self.fs.makedirs(path.strip('/'), exist_ok=True)

    def write(self, path, data):
        if hasattr(self.fs, 'pipe_file'):
            self.fs.pipe_file(path.strip('/'), data)
        else:
            with self.fs.open(path.strip('/'), 'wb') as stream:
                stream.write(data)

    def read(self, path):
        if hasattr(self.fs, 'cat_file'):
            return bytes(self.fs.cat_file(path.strip('/')))
        with self.fs.open(path.strip('/'), 'rb') as stream:
            return stream.read()

    def ls(self, path):
        try:
            rows = self.fs.ls(path.strip('/'), detail=False)
        except FileNotFoundError:
            return []
        return [PurePosixPath((r['name'] if isinstance(r, dict) else str(r)).rstrip('/')).name for r in rows]


def open_drive():
    """Same call as Exp29 (worked on MoLab). The library prints a Google URL and reads the code with input(). In a notebook cell
    marimo shows an input field: the USER pastes the code there. token='cache' reuses the credentials of this sandbox; the
    detached supervisor has stdin=DEVNULL, so a missing token fails at once there instead of waiting."""
    import gdrive_fsspec
    kwargs = dict(root_file_id=DRIVE_ROOT_FILE_ID, token='cache', access='full_control', use_listings_cache=False,
                  skip_instance_cache=True, auth_kwargs={'use_local_webserver': False})
    return FsspecDrive(gdrive_fsspec.GoogleDriveFileSystem(**kwargs))


def build_zip(files):
    """Deterministic zip of {name: bytes}."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name, (2026, 12, 21, 0, 0, 0)), files[name])
    return buffer.getvalue()


def drive_put(drive, folder, name, data):
    """write -> read back -> sha256 -> ack -> read back ack. Returns the ack. A name holding other bytes gets a suffix."""
    drive.makedirs(folder)
    existing = drive.ls(folder)
    stem, _, ext = name.rpartition('.')
    final, suffix = name, 1
    while final in existing and sha256_bytes(drive.read(f'{folder}/{final}')) != sha256_bytes(data):
        suffix += 1
        final = f'{stem}_r{suffix}.{ext}'
    if final not in existing:
        drive.write(f'{folder}/{final}', data)
    if sha256_bytes(drive.read(f'{folder}/{final}')) != sha256_bytes(data):
        raise DriveError(f'readback of {final} differs from the local object')
    ack = {'name': final, 'sha256': sha256_bytes(data), 'bytes': len(data), 'utc': utc_now()}
    ack_name = final.rsplit('.', 1)[0] + '.ack.json'
    blob = json.dumps(ack, sort_keys=True).encode()
    if ack_name not in existing:
        drive.write(f'{folder}/{ack_name}', blob)
        if json.loads(drive.read(f'{folder}/{ack_name}')) != ack:
            raise DriveError('ack readback differs')
    return ack


def drive_get_acked(drive, folder):
    """Yields (ack, blob) of every object whose bytes still equal its ack."""
    for name in sorted(set(drive.ls(folder))):
        if not name.endswith('.ack.json'):
            continue
        ack = json.loads(drive.read(f'{folder}/{name}'))
        blob = drive.read(f'{folder}/{ack["name"]}')
        if sha256_bytes(blob) == ack['sha256']:
            yield ack, blob


def pending_uploads(cfg):
    rows = []
    for config in CONFIGS:
        for receipt in sorted((cfg.run / config / 'receipts').glob('*.json')):
            if not receipt.stem.isdecimal():
                continue
            pair = int(receipt.stem)
            if not task_paths(cfg.run, config, pair).ack.is_file() and is_done(cfg.run, config, pair):
                rows.append((config, pair))
    return rows


def upload_task(drive, cfg, config, pair):
    paths = task_paths(cfg.run, config, pair)
    blob = build_zip({'adv.png': paths.png.read_bytes(), 'receipt.json': paths.receipt.read_bytes(),
                      'trace.jsonl': paths.trace.read_bytes()})
    ack = drive_put(drive, f'{DRIVE_BASE}/{config}', f'p{pair:04d}.zip', blob)
    write_json(paths.ack, ack)
    return ack


def restore_task_zip(cfg, config, pair, blob):
    """Unpack one verified pair zip into run/. False when the PNG does not match its receipt."""
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        png, receipt = archive.read('adv.png'), archive.read('receipt.json')
        trace = archive.read('trace.jsonl')
    row = json.loads(receipt)
    if (row.get('config'), row.get('pair')) != (config, pair) or sha256_bytes(png) != row.get('adv_sha256'):
        return False
    paths = task_paths(cfg.run, config, pair)
    write_bytes(paths.png, png)
    write_bytes(paths.trace, trace)
    write_bytes(paths.receipt, receipt)
    return True


def restore_tasks(drive, cfg, configs, pairs=PAIRS, skip=None, log=print, errors=None):
    """Rebuild run/ from the ACKed pair zips on Drive. Pairs already complete locally are not downloaded again."""
    restored = 0
    for config in configs:
        folder = f'{DRIVE_BASE}/{config}'
        for name in sorted(set(drive.ls(folder))):
            found = re.fullmatch(r'p(\d{4})(?:_r\d+)?\.ack\.json', name)
            if not found:
                continue
            pair = int(found[1])
            if pair not in pairs or (skip and skip() == (config, pair)):
                continue
            paths = task_paths(cfg.run, config, pair)
            if is_done(cfg.run, config, pair):
                continue
            try:
                ack = json.loads(drive.read(f'{folder}/{name}'))
                blob = drive.read(f'{folder}/{ack["name"]}')
                if sha256_bytes(blob) != ack['sha256'] or not restore_task_zip(cfg, config, pair, blob):
                    raise DriveError('object differs from its ack or receipt')
            except Exception as error:
                message = f'restore rejected {folder}/{name}: {type(error).__name__}: {redact(str(error))[:160]}'
                log(message)
                if errors is not None:
                    errors.append(message)
                continue
            write_json(paths.ack, ack)
            restored += 1
        log(f'restore {config}: {len(done_pairs(cfg.run, config))} pairs complete locally')
    return restored


# ------------------------------------------------------------------------------------------------------------- statistics
def mean(values):
    return sum(values) / len(values)


def paired_bootstrap(diffs, draws=10000, seed=0):
    """(mean, ci_low, ci_high, two-sided bootstrap p) of paired differences; the resampling unit is the FOA pair."""
    if not diffs:
        return None
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    low, high = means[int(0.025 * draws)], means[min(draws - 1, int(math.ceil(0.975 * draws)) - 1)]
    below = sum(m <= 0 for m in means) / draws
    above = sum(m >= 0 for m in means) / draws
    return mean(diffs), low, high, min(1.0, 2 * min(below, above))


def holm(pvalues):
    """{name: p} -> {name: Holm-adjusted p}."""
    out, running = {}, 0.0
    for rank, name in enumerate(sorted(pvalues, key=pvalues.get)):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[name]))
        out[name] = running
    return out


def d_table(cfg):
    """Per variant: paired improvement I = D_baseline - D_config over the pairs where BOTH were run in this sweep, with the
    two-sided bootstrap p and its Holm adjustment over the variants."""
    final = lambda config, pair: read_json(task_paths(cfg.run, config, pair).receipt)['final_D']
    base = {p: final('baseline', p) for p in done_pairs(cfg.run, 'baseline')}
    rows = {}
    for config in VARIANTS:
        diffs = [base[p] - final(config, p) for p in done_pairs(cfg.run, config) if p in base]
        if not diffs:
            rows[config] = {'n': 0}
            continue
        m, low, high, p = paired_bootstrap(diffs)
        rows[config] = {'n': len(diffs), 'mean_I': m, 'ci_low': low, 'ci_high': high, 'p': p}
    for config, adjusted in holm({c: r['p'] for c, r in rows.items() if r['n']}).items():
        rows[config]['p_holm'] = adjusted
    return rows


def decide(table):
    """The plan's rule. None while a variant has fewer than 100 paired results; otherwise the config to use."""
    if any(table.get(c, {}).get('n') != len(PAIRS) for c in VARIANTS):
        return None
    passing = [c for c in VARIANTS if table[c]['mean_I'] >= MARGIN_D and table[c]['p_holm'] < ALPHA]
    return max(passing, key=lambda c: table[c]['mean_I']) if passing else 'baseline'
