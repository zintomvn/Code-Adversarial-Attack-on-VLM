"""MoLab-only explicit launcher; no API, installation, model export or old supervisor."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from pilot_parameters import CONFIGS


def verify(root):
    document = json.loads((root/'MANIFEST.json').read_bytes())
    for name, expected in document['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Unsafe manifest member')
        if hashlib.sha256((root/path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Bundle hash mismatch: {name}')
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--configs', nargs='+', choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument('--pairs', nargs='+', type=int, default=[20, 21])
    parser.add_argument('--steps', choices=(3, 50), type=int, default=3)
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('MoLab only')
    verify(args.root)
    if len(set(args.configs)) != len(args.configs):
        raise ValueError('Duplicate configurations')
    output = args.root/'run'
    output.mkdir(exist_ok=True)
    environment = dict(os.environ)
    environment['HF_HOME'] = '/marimo/exp30_model_cache'
    environment['HF_HUB_DISABLE_XET'] = '1'
    environment['PYTHONUNBUFFERED'] = '1'
    with (output/'launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for config in args.configs:
            command = [sys.executable, str(args.root/'code/pilot_parameters.py'), '--base-code', str(args.root/'base'),
                       '--config', config, '--input-dir', str(args.root/'inputs'), '--output-root', str(output),
                       '--pairs', *map(str, args.pairs), '--steps', str(args.steps)]
            if args.allow_downloads:
                command.append('--allow-downloads')
            with (output/f'{config}_steps{args.steps}.log').open('a') as stream:
                print(json.dumps(dict(event='launch', config=config, pairs=args.pairs, steps=args.steps)), flush=True)
                result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{config} failed, return code {result.returncode}; inspect its log')
        subprocess.run([sys.executable, str(args.root/'code/summarize_parameters.py'), '--run-root', str(output),
                        '--steps', str(args.steps)], check=True)


if __name__ == '__main__':
    main()
