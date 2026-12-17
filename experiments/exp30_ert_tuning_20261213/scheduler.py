"""MoLab scheduling/export adapter; scientific release remains immutable.

Each worker owns an entire configuration; configs never share output directories.
Exports contain only run artifacts, never the MoLab model cache.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive_config(root, config, steps):
    folder = root/'run'/config/f'steps{steps}'
    destination = root/'exports'/f'{config}_steps{steps}.zip'
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix('.zip.tmp')
    members = {}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                data = path.read_bytes()
                members[relative] = sha(data)
                archive.writestr(relative, data)
        archive.writestr('RELEASE_MANIFEST.json', (root/'MANIFEST.json').read_bytes())
        archive.writestr('EXPORT_MANIFEST.json', json.dumps(members, sort_keys=True, indent=2))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('Export CRC failed')
        for name, digest in members.items():
            if sha(archive.read(name)) != digest:
                raise ValueError('Export member digest failed')
    temporary.replace(destination)
    return dict(path=str(destination), bytes=destination.stat().st_size, sha256=sha(destination.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--steps', choices=(3, 50), type=int, required=True)
    parser.add_argument('--workers', choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('MoLab only')
    root = args.root.resolve()
    sys.path.insert(0, str(root/'code'))
    from pilot import CONFIGS, PAIRS, ARM
    from run_pilot import verify
    verify(root)
    pairs = (20, 21) if args.steps == 3 else PAIRS
    output = root/'run'
    output.mkdir(exist_ok=True)
    environment = dict(os.environ, PYTHONPATH=str(root/'code'), HF_HOME='/marimo/exp30_model_cache',
                       HF_HUB_DISABLE_XET='1', PYTHONUNBUFFERED='1')
    events = output/f'scheduler_steps{args.steps}.jsonl'
    def emit(value):
        value['utc_unix'] = time.time()
        value['scheduler_sha256'] = sha(Path(__file__).read_bytes())
        line = json.dumps(value)+'\n'
        with events.open('a') as stream:
            stream.write(line)
        print(line, end='', flush=True)

    def check(config, step_count, required_pairs):
        for pair in required_pairs:
            directory = output/config/f'steps{step_count}'/ARM/f'{pair:04d}'
            receipt = json.loads((directory/'receipt.json').read_bytes())
            if receipt['status'] != 'complete' or receipt['steps'] != step_count:
                raise ValueError(f'Incomplete {config}/{pair}')
            if sha((directory/'adv.png').read_bytes()) != receipt['adv_sha256']:
                raise ValueError(f'PNG mismatch {config}/{pair}')
            rows = [json.loads(line) for line in (directory/'trajectory.jsonl').read_text().splitlines()]
            if len(rows) != step_count or [r['step'] for r in rows] != list(range(1, step_count+1)):
                raise ValueError('Trajectory completeness mismatch')
            if rows[-1]['linf'] > 16 or rows[-1]['fixed_panel']['panel_D'] is None:
                raise ValueError('Invalid endpoint')
            offsets = [json.loads(line) for line in (output/config/f'steps{step_count}'/
                       'view_offsets'/f'{pair:04d}.jsonl').read_text().splitlines()]
            if [r['step'] for r in offsets] != list(range(1, step_count+1)):
                raise ValueError('Offsets completeness mismatch')

    def worker(config):
        with (output/f'{config}.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                check(config, args.steps, pairs)
                reusable = True
            except FileNotFoundError:
                reusable = False
            if not reusable:
                command = [sys.executable, str(root/'code/pilot.py'), '--base-code', str(root/'base'),
                           '--config', config, '--input-dir', str(root/'inputs'), '--output-root', str(output),
                           '--pairs', *map(str, pairs), '--steps', str(args.steps)]
                emit(dict(event='launch', config=config, pairs=list(pairs), steps=args.steps))
                with (output/f'{config}_steps{args.steps}.log').open('a') as log:
                    result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{config} failed with returncode={result.returncode}')
            check(config, args.steps, pairs)
            export = archive_config(root, config, args.steps)
            emit(dict(event='config_complete_exported', config=config, steps=args.steps, reused=reusable, export=export))
            return export

    with (output/'launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.steps == 50:
            for config in CONFIGS:
                check(config, 3, (20, 21))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            exports = list(pool.map(worker, CONFIGS))
        subprocess.run([sys.executable, str(root/'code/summarize.py'), '--run-root', str(output),
                        '--steps', str(args.steps)], env=environment, check=True)
        emit(dict(event='grid_complete', steps=args.steps, configurations=len(CONFIGS), pairs=len(pairs), exports=exports))


if __name__ == '__main__':
    main()
