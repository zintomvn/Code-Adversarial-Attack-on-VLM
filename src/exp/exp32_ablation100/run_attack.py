"""Exp32 orchestration only. The bundled Exp27 attack and update stay unchanged."""
import argparse
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

PAIRS = tuple(range(100))
ARMS = ('E27A_10V', 'E27B_10V_OT')
PREFIX = 'exp32-ablation100-all100-20261219'
ROOT = Path('/marimo/exp32_ablation100_20261219')


class SessionBudgetReached(RuntimeError):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(event, **values):
    print(json.dumps(dict(event=event, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)), flush=True)


def validate_pair(directory, steps):
    import numpy as np
    from PIL import Image
    receipt = json.loads((directory / 'receipt.json').read_bytes())
    rows = [json.loads(x) for x in (directory / 'trajectory.jsonl').read_text().splitlines() if x.strip()]
    if (receipt['status'] != 'complete' or receipt['steps'] != steps
            or [r['step'] for r in rows] != list(range(1, steps + 1))):
        raise ValueError('incomplete receipt or noncontiguous trajectory')
    for row in rows:
        if any(row[key] != receipt[key] for key in ('pair_id', 'arm', 'fingerprint')):
            raise ValueError('trace and receipt identity mismatch')
        if not all(math.isfinite(row[key]) for key in ('G', 'O', 'D', 'rms', 'linf')):
            raise ValueError('nonfinite trajectory metric')
        if row['L'] is None:
            if receipt['arm'] != 'E27A_10V':
                raise ValueError('local arm is missing its local metric')
        elif not math.isfinite(row['L']):
            raise ValueError('nonfinite local metric')
    data = (directory / 'adv.png').read_bytes()
    if sha(data) != receipt['adv_sha256']:
        raise ValueError('adversarial PNG receipt hash mismatch')
    adv = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'), dtype=np.int16)
    source = np.asarray(Image.open(ROOT / 'inputs/images/source' / f'{receipt["pair_id"]:04d}.png').convert('RGB'), dtype=np.int16)
    if adv.shape != (224, 224, 3) or int(np.abs(adv - source).max()) > 16:
        raise ValueError('PNG dimensions or perturbation budget failed')
    return receipt


def pack_pair(directory):
    payloads = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file() and p.suffix in ('.png', '.json', '.jsonl')}
    payloads['MEMBER_HASHES.json'] = json.dumps({n: sha(v) for n, v in payloads.items()}, sort_keys=True).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class Store:
    def __init__(self):
        from gdrive_fsspec import GoogleDriveFileSystem
        self.fs = GoogleDriveFileSystem(root_file_id='1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2', token='cache',
                                       access='full_control', auth_kwargs={'use_local_webserver': False},
                                       skip_instance_cache=True, use_listings_cache=False)

    def write_verified(self, name, data):
        path = PREFIX + '/' + name
        self.fs.makedirs(path.rsplit('/', 1)[0], exist_ok=True)
        self.fs.pipe_file(path, data)
        actual = self.fs.cat_file(path)
        if sha(actual) != sha(data):
            raise IOError('Drive readback hash mismatch: ' + name)
        return sha(data)

    def commit(self, directory, receipt):
        task = receipt['arm'] + '-' + f'{receipt["pair_id"]:04d}'
        data = pack_pair(directory)
        digest = self.write_verified('pairs/' + task + '.zip', data)
        commit = dict(task=task, sha256=digest, bytes=len(data), fingerprint=receipt['fingerprint'],
                      adv_sha256=receipt['adv_sha256'], steps=300, state='COMPLETE_REMOTE')
        self.write_verified('commits/' + task + '.json', json.dumps(commit, sort_keys=True).encode())
        emit('COMPLETE_REMOTE', **commit)

    def restore(self, output):
        restored = set()
        try:
            names = self.fs.ls(PREFIX + '/commits')
        except FileNotFoundError:
            return restored
        for name in names:
            commit = json.loads(self.fs.cat_file(name))
            task = commit['task']
            arm, pid = task.rsplit('-', 1)
            if arm not in ARMS or int(pid) not in PAIRS or commit['state'] != 'COMPLETE_REMOTE':
                raise ValueError('remote task outside authorized scope')
            data = self.fs.cat_file(PREFIX + '/pairs/' + task + '.zip')
            if sha(data) != commit['sha256']:
                raise ValueError('remote ZIP hash mismatch')
            directory = output / arm / pid
            directory.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                hashes = json.loads(archive.read('MEMBER_HASHES.json'))
                for member, digest in hashes.items():
                    if Path(member).name != member:
                        raise ValueError('unsafe ZIP member')
                    payload = archive.read(member)
                    if sha(payload) != digest:
                        raise ValueError('remote member hash mismatch')
                    (directory / member).write_bytes(payload)
            receipt = validate_pair(directory, 300)
            if (receipt['arm'] != arm or receipt['pair_id'] != int(pid)
                    or receipt['fingerprint'] != commit['fingerprint']
                    or receipt['adv_sha256'] != commit['adv_sha256'] or commit['steps'] != 300):
                raise ValueError('remote commit and receipt identity mismatch')
            restored.add(task)
            emit('restored', task=task)
        return restored


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('All model execution and weights require MoLab')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('MoLab CUDA GPU is required')
    ROOT.mkdir(exist_ok=True)
    lock = (ROOT / 'attack.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['HF_HOME'] = '/marimo/exp32_model_cache'
    manifest = json.loads((ROOT / 'BUNDLE_MANIFEST.json').read_bytes())
    for name, digest in manifest['files'].items():
        if sha((ROOT / name).read_bytes()) != digest:
            raise ValueError('bundle source/input hash mismatch: ' + name)
    manifest_sha = sha((ROOT / 'BUNDLE_MANIFEST.json').read_bytes())
    if not args.smoke:
        gate = json.loads((ROOT / 'SMOKE_PASS.json').read_bytes())
        if not gate.get('passed') or gate.get('bundle_manifest_sha256') != manifest_sha:
            raise ValueError('current bundle has no passing MoLab model smoke')
    sys.path.insert(0, str(ROOT / 'code'))
    spec = importlib.util.spec_from_file_location('exp32_frozen_exp27', ROOT / 'code/attack.py')
    attack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(attack)
    attack.COHORT_PAIRS = tuple(range(100))
    output = ROOT / ('smoke' if args.smoke else 'run_ab100')
    pairs = (0,) if args.smoke else PAIRS
    steps = 3 if args.smoke else 300
    store = None if args.smoke else Store()
    if store is not None:
        store.write_verified('probes/launch.json', json.dumps({'objective': 'Exp27 A/B full100 rerun authorized', 'pairs': PAIRS, 'arms': ARMS}).encode())
        restored = store.restore(output)
        for arm in ARMS:
            for pair in PAIRS:
                directory = output / arm / f'{pair:04d}'
                if (directory / 'receipt.json').exists() and f'{arm}-{pair:04d}' not in restored:
                    receipt = json.loads((directory / 'receipt.json').read_bytes())
                    if receipt.get('status') == 'complete':
                        store.commit(directory, validate_pair(directory, 300))
    original_atomic = attack.atomic_json
    deadline = time.monotonic() + 10.5 * 3600

    def atomic_with_commit(path, document):
        original_atomic(path, document)
        if path.name == 'receipt.json' and document.get('status') == 'complete':
            receipt = validate_pair(path.parent, steps)
            if store is not None:
                store.commit(path.parent, receipt)
                if time.monotonic() >= deadline:
                    raise SessionBudgetReached('pair committed; stop before dispatching another pair')
            else:
                emit('SMOKE_VALIDATED', arm=receipt['arm'], pair=receipt['pair_id'], steps=steps)

    attack.atomic_json = atomic_with_commit
    emit('start', objective='Test ERT against no-local10V,10V+OT,MPC without presupposing superiority',
         pairs=list(pairs), arms=ARMS, steps=steps, surrogate_roles='optimize only', judge='gpt-4o')
    try:
        attack.main(['--input-dir', str(ROOT / 'inputs'), '--output-dir', str(output), '--pairs',
                     *map(str, pairs), '--arms', *ARMS, '--steps', str(steps), '--lane', 'exp32', '--allow-downloads'])
    except SessionBudgetReached:
        emit('session_budget_reached', state='COMPLETE_REMOTE through last finished pair', resume_required=True)
        return
    if args.smoke:
        for arm in ARMS:
            validate_pair(output / arm / '0000', 3)
        (ROOT / 'SMOKE_PASS.json').write_text(json.dumps({'passed': True, 'pairs': [0], 'arms': ARMS,
                                                       'steps': 3, 'bundle_manifest_sha256': manifest_sha}))
    emit('stage_complete', stage='smoke' if args.smoke else 'ab100_attack')


if __name__ == '__main__':
    main()
