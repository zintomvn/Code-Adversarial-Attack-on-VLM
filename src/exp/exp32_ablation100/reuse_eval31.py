"""MoLab adapter for the unchanged Exp31 evaluation code; only A/B incur new calls."""
import argparse
import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/marimo/exp32_eval31_ab100_20261219')
ATTACK_ROOT = Path('/marimo/exp32_ablation100_20261219')
PREFIX = 'exp32-eval31-reuse-ab100-mini-20261219'
MODELS = ('gpt54', 'internvl', 'gemma4_e4b', 'qwen3_vl')
NEW = ('A_10V', 'B_10V_OT')
METHODS = NEW + ('Ours-ERT', 'MPC-Attack')
ARMS = dict(A_10V='E27A_10V', B_10V_OT='E27B_10V_OT')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(row):
    return sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())


def emit(event, **data):
    print(json.dumps(dict(event=event, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **data)), flush=True)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()] if path.exists() else []


class Store:
    def __init__(self):
        from gdrive_fsspec import GoogleDriveFileSystem
        self.fs = GoogleDriveFileSystem(root_file_id='1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2', token='cache',
                                       access='full_control', auth_kwargs={'use_local_webserver': False},
                                       skip_instance_cache=True, use_listings_cache=False)

    def sync(self, path):
        name = PREFIX + '/' + path.relative_to(ROOT).as_posix()
        self.fs.makedirs(name.rsplit('/', 1)[0], exist_ok=True)
        data = path.read_bytes()
        self.fs.pipe_file(name, data)
        if sha(self.fs.cat_file(name)) != sha(data):
            raise IOError('Drive readback hash mismatch')

    def restore(self, path):
        try:
            data = self.fs.cat_file(PREFIX + '/' + path.relative_to(ROOT).as_posix())
        except FileNotFoundError:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        incoming = [json.loads(line) for line in data.decode('utf8').splitlines() if line.strip()]
        merged = {canonical(row): row for row in rows(path) + incoming}
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in merged.values()), encoding='utf8')


def modules():
    manifest = json.loads((ROOT / 'REUSE_BUNDLE_MANIFEST.json').read_bytes())
    for name, digest in manifest.items():
        if sha((ROOT / name).read_bytes()) != digest:
            raise ValueError('Reuse bundle hash mismatch: ' + name)
    sys.path.insert(0, str(ROOT / 'code'))
    sys.path.insert(0, str(ROOT / 'code/exp28'))
    import eval31
    import captions
    import judge
    judge.JUDGE_MODEL, judge.METHODS, judge.PAIRS, judge.MODELS = 'gpt-4o-mini', METHODS, tuple(range(100)), MODELS
    return eval31, captions, judge


def items():
    document = json.loads((ROOT / 'REUSE_AUTHORITY.json').read_bytes())
    result = []
    for method in ('clean_target',) + METHODS:
        for pair in range(100):
            path = ROOT / 'inputs' / method / f'{pair:04d}.png'
            digest = sha(path.read_bytes())
            expected = document['expected_images'].get(method, {}).get(str(pair))
            if expected is not None and digest != expected:
                raise ValueError('Reused image SHA mismatch')
            if method in NEW:
                receipt = json.loads((ATTACK_ROOT / 'run_ab100' / ARMS[method] / f'{pair:04d}/receipt.json').read_bytes())
                if (receipt['status'] != 'complete' or receipt['steps'] != 300 or receipt['adv_sha256'] != digest
                        or receipt['arm'] != ARMS[method] or receipt['pair_id'] != pair):
                    raise ValueError('A/B complete receipt mismatch')
            result.append(dict(method=method, pair_id=pair, path=path, image_sha256=digest))
    return result


def validate_captions(model, entries, captions):
    authority = json.loads((ROOT / 'REUSE_AUTHORITY.json').read_bytes())
    protocol = captions._generation_protocol(model, None)
    expected = {(r['pair_id'], r['method']): r['image_sha256'] for r in entries}
    accepted = {}
    for row in rows(ROOT / 'out/captions' / f'{model}.jsonl'):
        key = (row.get('pair_id'), row.get('method'))
        if row.get('status') != 'ok' or not row.get('caption'):
            continue
        if row.get('model') != model or row.get('image_sha256') != expected.get(key):
            raise ValueError('Caption image/model identity differs')
        if row['method'] in ('clean_target', 'Ours-ERT', 'MPC-Attack'):
            seed_key = f"{model}/{row['method']}/{row['pair_id']}"
            if canonical(row) != authority['seed_caption_hashes'].get(seed_key):
                raise ValueError('Historical caption/reference was changed')
        elif row['method'] not in NEW or row.get('generation_protocol') != protocol:
            raise ValueError('New caption decoding protocol differs')
        if key in accepted and accepted[key] != row:
            raise ValueError('Conflicting duplicate captions')
        accepted[key] = row
    return accepted


def prepare():
    import numpy as np
    from PIL import Image
    authority = json.loads((ROOT / 'REUSE_AUTHORITY.json').read_bytes())
    assert authority['judge'] == 'gpt-4o-mini' and authority['new_captions'] == authority['new_scores'] == 800
    source_doc = json.loads((ATTACK_ROOT / 'inputs/inputs.json').read_bytes())
    for pair in range(100):
        row = source_doc['pairs'][str(pair)]
        source = np.asarray(Image.open(ATTACK_ROOT / 'inputs' / row['source']['png']).convert('RGB'), dtype=np.int16)
        mapping = {'clean_target': ATTACK_ROOT / 'inputs' / row['target']['png'],
                   'Ours-ERT': ATTACK_ROOT / f'recovered/E27C_10V_ERT/{pair:04d}/adv.png'}
        mapping.update({m: ATTACK_ROOT / 'run_ab100' / ARMS[m] / f'{pair:04d}/adv.png' for m in NEW})
        for method, path in mapping.items():
            target = ROOT / 'inputs' / method / f'{pair:04d}.png'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        for method in METHODS:
            path = ROOT / 'inputs' / method / f'{pair:04d}.png'
            rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.int16)
            assert rgb.shape == (224, 224, 3) and int(abs(rgb - source).max()) <= 16
    eval31, captions, judge = modules()
    entries = items()
    store = Store()
    for model in MODELS:
        for kind in ('captions', 'judge'):
            path = ROOT / 'out' / kind / f'{model}.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                shutil.copyfile(ROOT / 'seed' / kind / path.name, path)
            store.restore(path)
        accepted = validate_captions(model, entries, captions)
        assert len(accepted) >= 300
        table = {(p, m): r['caption'] for (p, m), r in accepted.items()}
        score_keys = {}
        for score in rows(ROOT / 'out/judge' / f'{model}.jsonl'):
            identity = score['identity']; p, m = identity['pair_id'], identity['method']
            assert identity == judge.identity(model, p, m, table[(p, 'clean_target')], table[(p, m)], captions.PROTOCOL_SHA256)
            assert judge.digest(identity) == score['key']
            if m in ('Ours-ERT', 'MPC-Attack'):
                assert canonical(score) == authority['seed_score_hashes'][score['key']]
            if score['key'] in score_keys:
                assert score_keys[score['key']] == score, 'Conflicting duplicate score'
            score_keys[score['key']] = score
        store.sync(ROOT / 'out/captions' / f'{model}.jsonl')
        store.sync(ROOT / 'out/judge' / f'{model}.jsonl')
    for name in ('REUSE_AUTHORITY.json', 'REUSE_BUNDLE_MANIFEST.json'):
        store.sync(ROOT / name)
    emit('REUSE_READY', reused_captions=1200, reused_scores=800, new_captions=800, new_scores=800, judge='gpt-4o-mini')


def caption(model, smoke):
    _, captions, _ = modules()
    entries = items()
    accepted = validate_captions(model, entries, captions)
    pending = [r for r in entries if r['method'] in NEW and (r['pair_id'], r['method']) not in accepted]
    if not pending:
        emit('CAPTION_COMPLETE', model=model, new_done=200, reused=300)
        return
    if smoke:
        pending = pending[:1]
    missing = captions.missing_packages(model)
    if missing:
        raise RuntimeError('Missing packages: ' + ','.join(missing))
    generator = captions.default_factory(model, allow_downloads=False)
    protocol = captions._generation_protocol(model, generator)
    store = Store()
    try:
        for item in pending:
            result = generator.generate_batch([str(item['path'])])[0]
            if result.get('status') != 'ok' or not result.get('caption'):
                raise RuntimeError('Caption failed: ' + str((result.get('error') or {}).get('error_type')))
            row = dict(model=model, pair_id=item['pair_id'], method=item['method'], image_sha256=item['image_sha256'],
                       status='ok', caption=result['caption'], generation_protocol=protocol,
                       response=result.get('response'), token_count=None, eos=None, token_metadata='unavailable')
            output = ROOT / 'out/captions' / f'{model}.jsonl'
            with output.open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
            store.sync(output)
            accepted[(item['pair_id'], item['method'])] = row
            emit('CAPTION', model=model, pair=item['pair_id'], method=item['method'], new_done=len(accepted)-300, new_total=200)
    finally:
        del generator
        captions._free_gpu()
    emit('MODEL_SMOKE_PASS' if smoke else 'CAPTION_COMPLETE', model=model, new_done=len(accepted)-300)


def judge_all():
    _, captions, judge = modules()
    entries = items()
    for model in MODELS:
        assert len(validate_captions(model, entries, captions)) == 500, model
    protocol = captions.load_protocol(trace_path=None)
    scorer = protocol.GPTScorer(os.environ['OPENAI_API_KEY'], model='gpt-4o-mini')
    store = Store(); original = judge.append_jsonl

    def durable(path, row):
        if 'message' in row:
            row = dict(row, message='[provider exception omitted]')
        original(path, row); store.sync(Path(path))
        if 'score' in row:
            ident = row['identity']
            emit('JUDGE', model=ident['model'], method=ident['method'], pair=ident['pair_id'], judge=ident['judge'])

    judge.append_jsonl = durable
    result = judge.run_judge(ROOT / 'out/captions', ROOT / 'out/judge', scorer, captions.PROTOCOL_SHA256, pairs=tuple(range(100)))
    assert result['complete'] and result['expected'] == 1600, result
    emit('JUDGE_COMPLETE', reused=800, new=800, total=1600)


def branch(models):
    for model in models:
        for smoke in (True, False):
            command = [sys.executable, '-u', __file__, 'caption', '--model', model] + (['--smoke'] if smoke else [])
            if subprocess.run(command, cwd=ROOT).returncode:
                raise RuntimeError('Caption branch stopped: ' + model)


def main():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('All execution and weights require MoLab')
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'run', 'caption', 'gpu', 'gpt', 'judge', 'summary'))
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ['HF_HOME'] = '/marimo/exp32_model_cache'
    from dotenv import load_dotenv
    load_dotenv('/marimo/.env', override=False)
    lock_name = args.stage + ('_' + args.model if args.model else '')
    lock = (ROOT / (lock_name + '.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'caption':
        caption(args.model, args.smoke)
    elif args.stage in ('gpu', 'gpt'):
        branch(('internvl', 'gemma4_e4b', 'qwen3_vl') if args.stage == 'gpu' else ('gpt54',))
    elif args.stage == 'judge':
        judge_all()
    elif args.stage == 'summary':
        eval31, _, _ = modules()
        eval31.run_summary(SimpleNamespace(judge_dir=ROOT / 'out/judge', configs=METHODS, reference='Ours-ERT'))
        store = Store()
        for path in (ROOT / 'out/judge').glob('summary.*'):
            store.sync(path)
        emit('COMPARISON_COMPLETE', methods=METHODS, pairs=100, reused_scores=800, new_scores=800)
    else:
        prepare()
        processes = []
        for stage in ('gpt', 'gpu'):
            stream = (ROOT / f'{stage}.log').open('ab')
            process = subprocess.Popen([sys.executable, '-u', __file__, stage], stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, cwd=ROOT)
            processes.append(process); emit('BRANCH_STARTED', branch=stage, pid=process.pid)
        codes = [p.wait() for p in processes]
        if any(codes):
            raise RuntimeError('One or more caption branches stopped: ' + str(codes))
        for stage in ('judge', 'summary'):
            if subprocess.run([sys.executable, '-u', __file__, stage], cwd=ROOT).returncode:
                raise RuntimeError(stage + ' failed')


if __name__ == '__main__':
    main()
