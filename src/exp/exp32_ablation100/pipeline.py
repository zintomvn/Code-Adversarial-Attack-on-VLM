"""Post-attack MoLab watcher. Never regenerates ERT or starts a second attack job."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/marimo/exp32_ablation100_20261219')
ARMS = {'A_10V': 'E27A_10V', 'B_10V_OT': 'E27B_10V_OT'}
MODELS = ('gpt54', 'internvl', 'gemma4_e4b', 'qwen3_vl')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def emit(root, event, **values):
    row = dict(event=event, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)
    root.mkdir(parents=True, exist_ok=True)
    status = root / 'pipeline_status.json'
    temp = status.with_suffix('.tmp')
    temp.write_text(json.dumps(row, indent=2))
    temp.replace(status)
    print(json.dumps(row), flush=True)


def attack_alive(pid):
    process = Path('/proc') / str(pid)
    try:
        return b'run_attack.py' in (process / 'cmdline').read_bytes()
    except FileNotFoundError:
        return False


def local_attacks(root):
    complete = {}
    for method, arm in ARMS.items():
        for pair in range(100):
            directory = root / 'run_ab100' / arm / f'{pair:04d}'
            receipt_path = directory / 'receipt.json'
            if not receipt_path.is_file():
                continue
            try:
                receipt = json.loads(receipt_path.read_bytes())
            except json.JSONDecodeError:
                continue
            if receipt.get('status') != 'complete':
                continue
            if receipt.get('arm') != arm or receipt.get('pair_id') != pair or receipt.get('steps') != 300:
                raise ValueError('Fresh A/B receipt identity mismatch')
            image = directory / 'adv.png'
            if not image.is_file() or sha(image.read_bytes()) != receipt.get('adv_sha256'):
                raise ValueError('Fresh A/B PNG missing or hash mismatch')
            complete[f'{arm}-{pair:04d}'] = dict(method=method, pair_id=pair, path=str(image.relative_to(root)),
                                                sha256=receipt['adv_sha256'], receipt=receipt)
    return complete


def log_acknowledgments(path, local):
    """COMPLETE_REMOTE is emitted only after the original writer verified remote bytes."""
    confirmed = {}
    if not path.exists():
        return confirmed
    for line in path.read_text(errors='replace').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task = row.get('task')
        if row.get('event') == 'restored' and task in local:
            confirmed[task] = dict(row, state='RESTORED_REMOTE_VERIFIED')
            continue
        if row.get('event') != 'COMPLETE_REMOTE' or task not in local:
            continue
        receipt = local[task]['receipt']
        if (row.get('state') == 'COMPLETE_REMOTE' and row.get('steps') == 300
                and row.get('adv_sha256') == receipt['adv_sha256']
                and row.get('fingerprint') == receipt['fingerprint']):
            confirmed[task] = row
    return confirmed


def verify_remote_commits(store, prefix, local):
    verified = {}
    for task, item in local.items():
        try:
            commit = json.loads(store.fs.cat_file(prefix + '/commits/' + task + '.json'))
        except FileNotFoundError:
            continue
        receipt = item['receipt']
        if (commit.get('state') != 'COMPLETE_REMOTE' or commit.get('steps') != 300
                or commit.get('task') != task or commit.get('adv_sha256') != receipt['adv_sha256']
                or commit.get('fingerprint') != receipt['fingerprint']):
            raise ValueError('Remote commit identity differs from fresh A/B result')
        verified[task] = commit
    return verified


def assemble_artifacts(root, local):
    expected_path = root / 'metadata/ERT_ACCEPTED_IMAGE_HASHES.json'
    expected = json.loads(expected_path.read_bytes()) if expected_path.is_file() else {'expected_images': []}
    expected_ert = {int(row['pair_id']): row['sha256'] for row in expected['expected_images']}
    mpc_manifest = json.loads((root / 'inputs/mpc_adv/mpc_manifest.json').read_bytes())
    expected_mpc = {int(row['pair_id']): row['sha256'] for row in mpc_manifest}
    rows = [{k: v for k, v in item.items() if k != 'receipt'} for item in local.values()]
    counts = {'A_10V': sum(r['method'] == 'A_10V' for r in rows),
              'B_10V_OT': sum(r['method'] == 'B_10V_OT' for r in rows), 'ERT': 0, 'MPC': 0}
    candidates = {}
    supplied = root / 'EVALUATION_ARTIFACTS.json'
    if supplied.is_file():
        doc = json.loads(supplied.read_bytes())
        candidates = {(r['method'], int(r['pair_id'])): r for r in doc.get('images', [])}
    missing_ert = []
    for pair in range(100):
        source = root / 'inputs/mpc_adv' / f'{pair:04d}.png'
        if not source.is_file() or sha(source.read_bytes()) != expected_mpc.get(pair):
            raise ValueError(f'Bundled MPC hash mismatch: {pair:04d}')
        destination = root / 'recovered/MPC' / f'{pair:04d}' / 'adv.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        rows.append(dict(method='MPC', pair_id=pair, path=str(destination.relative_to(root)), sha256=expected_mpc[pair]))
        counts['MPC'] += 1
        ert = root / 'recovered/E27C_10V_ERT' / f'{pair:04d}' / 'adv.png'
        if not ert.is_file() and ('ERT', pair) in candidates:
            relative = Path(candidates[('ERT', pair)]['path'])
            candidate = (root / relative).resolve()
            if relative.is_absolute() or not candidate.is_relative_to(root.resolve()):
                raise ValueError('User-supplied ERT path escapes experiment root')
            ert = candidate
        if not ert.is_file() or pair not in expected_ert:
            missing_ert.append(pair)
            continue
        if sha(ert.read_bytes()) != expected_ert.get(pair):
            raise ValueError(f'ERT differs from the accepted Exp31 baseline image: {pair:04d}')
        rows.append(dict(method='ERT', pair_id=pair, path=str(ert.relative_to(root)), sha256=expected_ert[pair],
                         provenance=expected.get('provenance')))
        counts['ERT'] += 1
    if any(count != 100 for count in counts.values()):
        return None, counts, missing_ert
    manifest = dict(schema='exp32-evaluation-artifacts-v1', images=rows,
                    objective='Compare ERT against no-local10V,10V+OT and MPC without presupposing superiority',
                    judge='gpt-4o', ERT_provenance=expected.get('provenance'))
    temp = supplied.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(supplied)
    return manifest, counts, []


def restore_evaluation_cache(store, prefix, root):
    for kind in ('captions', 'judge'):
        for model in MODELS:
            path = root / 'evaluation' / kind / f'{model}.jsonl'
            remote = prefix + '/evaluation/' + path.relative_to(root).as_posix()
            try:
                payload = store.fs.cat_file(remote)
            except FileNotFoundError:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            old = path.read_bytes() if path.exists() else b''
            if payload not in old:
                path.write_bytes(old + (b'\n' if old and not old.endswith(b'\n') else b'') + payload)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--attack-pid', type=int, required=True)
    parser.add_argument('--attack-log', type=Path, required=True)
    args = parser.parse_args(argv)
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('Post-attack pipeline is MoLab only')
    import fcntl
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ['HF_HOME'] = '/marimo/exp32_model_cache'
    sys.path.insert(0, str(root))
    store = None
    while True:
        local = local_attacks(root)
        acknowledged = log_acknowledgments(args.attack_log, local)
        alive = attack_alive(args.attack_pid)
        emit(root, 'PIPELINE_WAITING_ATTACK', attack_pid=args.attack_pid, attack_alive=alive,
             local_complete=len(local), remote_acknowledged=len(acknowledged), expected_attacks=200)
        if len(local) == 200:
            from run_attack import Store, PREFIX
            if store is None:
                store = Store()
            verified = verify_remote_commits(store, PREFIX, local)
            emit(root, 'PIPELINE_REMOTE_AUDIT', verified=len(verified), expected=200)
            if len(verified) == 200:
                break
        if not alive:
            emit(root, 'WAITING_ATTACK_RESUME', local_complete=len(local), remote_acknowledged=len(acknowledged),
                 expected_attacks=200, reason='Attack process ended before all200 remote commits; resume attack checkpoint first')
            return 5
        time.sleep(10)
    manifest, counts, missing_ert = assemble_artifacts(root, local)
    if manifest is None:
        emit(root, 'EVALUATION_BLOCKED', counts=counts, expected_per_method=100, missing_ert_pairs=missing_ert,
             reason='User-approved Exp31 baseline ERT PNGs missing or not recovered yet')
        return 4
    from eval_runner import artifact_items
    artifact_items(root)
    emit(root, 'EVALUATION_ARTIFACTS_VERIFIED', counts=counts, total_adversarial=400)
    restore_evaluation_cache(store, PREFIX, root)
    phases = [('--model', model, '--smoke') for model in MODELS]
    phases += [('--model', model) for model in MODELS] + [('--judge',), ('--analyze',)]
    for index, phase in enumerate(phases, start=1):
        emit(root, 'EVALUATION_START', stage=index, total_stages=len(phases), arguments=phase)
        result = subprocess.run([sys.executable, '-u', str(root / 'eval_runner.py'), '--root', str(root), *phase], cwd=root)
        if result.returncode:
            emit(root, 'EVALUATION_STAGE_STOPPED', stage=index, arguments=phase, exit_code=result.returncode)
            return result.returncode
        emit(root, 'EVALUATION_STAGE_COMPLETE', stage=index, total_stages=len(phases), arguments=phase)
    emit(root, 'PIPELINE_COMPLETE', attack_tasks=200, captions=2000, judge_scores=1600)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
