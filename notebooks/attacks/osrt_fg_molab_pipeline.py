"""MoLab-only deployment stages for the approved OSRT-FG n20 experiment.

Upload this script, code ZIP, input ZIP and LLaVA bank to MoLab. Use --help for
the staged entry points. Secrets are read from MoLab environment only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED


ARMS = ['B_OT', 'B_readout', 'G_dynamic', 'F_fixed', 'F_dynamic', 'M_dynamic']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def extract_code(archive_path, expected, destination):
    if digest(archive_path) != expected:
        raise ValueError('Code archive SHA256 mismatch')
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read('BUNDLE_SHA256.json'))
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        if set(names) != set(manifest) | {'BUNDLE_SHA256.json'}:
            raise ValueError('Archive members differ from manifest')
        for name in names:
            relative = PurePosixPath(name)
            info = archive.getinfo(name)
            if (relative.is_absolute() or '..' in relative.parts or '\\' in name
                    or ':' in name or (info.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError('Unsafe archive member')
            raw = archive.read(name)
            if name != 'BUNDLE_SHA256.json' and hashlib.sha256(raw).hexdigest() != manifest[name]:
                raise ValueError('Code member SHA256 mismatch')
            path = destination.joinpath(*relative.parts)
            if path.exists() and path.read_bytes() != raw:
                raise ValueError('Deployment path already contains different code')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)


def snapshot(work, name):
    """Archive only experiment artifacts. Model caches/env files are excluded."""
    destination = work / 'archives' / f'{name}.zip'
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix('.partial')
    roots = [work / key for key in ('grounding', 'smoke5', 'timing30', 'n20', 'evaluation', 'checks')]
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for root in roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob('*')):
                if path.is_file() and path.suffix in ('.json', '.jsonl', '.png', '.csv', '.log'):
                    archive.write(path, path.relative_to(work).as_posix())
        for name in ('deployment.json', 'stage.json', 'timing_summary.json'):
            path = work / name
            if path.exists():
                archive.write(path, name)
        for path in sorted(work.glob('*.log')):
            archive.write(path, path.name)
    temporary.replace(destination)
    write_json(destination.with_suffix('.sha256.json'), {'sha256': digest(destination),
                                                       'bytes': destination.stat().st_size})
    return destination


def run_stage(work, code, label, command):
    state = {'stage': label, 'status': 'running', 'command': command,
             'started_utc': datetime.now(timezone.utc).isoformat()}
    write_json(work / 'stage.json', state)
    print(json.dumps(state), flush=True)
    start = time.perf_counter()
    with (work / f'{label}.log').open('a', buffering=1) as log:
        process = subprocess.Popen(command, cwd=code, stdout=log, stderr=subprocess.STDOUT)
        next_snapshot = time.monotonic() + 300
        while process.poll() is None:
            time.sleep(5)
            if time.monotonic() >= next_snapshot:
                snapshot(work, 'checkpoint')
                next_snapshot = time.monotonic() + 300
        state.update(status='complete' if process.returncode == 0 else 'failed',
                     returncode=process.returncode, seconds=time.perf_counter() - start)
    write_json(work / 'stage.json', state)
    snapshot(work, 'checkpoint')
    print(json.dumps(state), flush=True)
    if process.returncode:
        raise RuntimeError(f'{label} failed, see {work / (label + ".log")}')


def timing_summary(work):
    result = {}
    for arm in ARMS:
        path = work / 'timing30' / arm / '0000' / 'trajectory.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        seconds = [row['elapsed_seconds'] for row in rows]
        intervals = [second-first for first, second in zip(seconds, seconds[1:])][4:]
        import statistics
        median = statistics.median(intervals)
        result[arm] = {'median_warmed_step_seconds': median,
                       'estimated_attack_seconds_20x300': median * 20 * 300}
    result['attack_hours_serial'] = sum(row['estimated_attack_seconds_20x300']
                                        for row in result.values()) / 3600
    write_json(work / 'timing_summary.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--stage', required=True, choices=['prepare', 'sanity', 'grounding', 'smoke', 'timing',
                                                          'production', 'evaluation', 'archive'])
    parser.add_argument('--code-zip', type=Path, required=True)
    parser.add_argument('--code-sha256', required=True)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--caption-bank', type=Path, required=True)
    parser.add_argument('--work-root', type=Path, default=Path('/marimo/osrt_fg_n20_v1'))
    parser.add_argument('--review-file', type=Path)
    parser.add_argument('--install-dependencies', action='store_true')
    args = parser.parse_args()
    if not args.molab or sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('Run only within MoLab Linux, with --molab')
    work = args.work_root.resolve()
    if not work.is_relative_to(Path('/marimo')):
        raise ValueError('Work root must stay inside /marimo')
    work.mkdir(parents=True, exist_ok=True)
    code = work / 'code'
    extract_code(args.code_zip, args.code_sha256, code)
    deployment = {'code_sha256': args.code_sha256, 'input_sha256': digest(args.input_zip),
                  'caption_bank_sha256': digest(args.caption_bank), 'work_root': str(work),
                  'arms': ARMS, 'pairs': list(range(20)), 'steps': 300, 'views': 10,
                  'caption_models': ['qwen3_vl', 'internvl', 'gpt-5-2025-08-07'],
                  'judge': 'gpt-4o-mini', 'weights_location': 'MoLab only'}
    old = work / 'deployment.json'
    if old.exists() and json.loads(old.read_text()) != deployment:
        raise ValueError('Work root deployment identity differs')
    write_json(old, deployment)
    if args.install_dependencies:
        run_stage(work, code, 'dependencies', [sys.executable, '-m', 'pip', 'install',
                                              '-r', str(code / 'requirements.txt')])
    common = [sys.executable, '-u', str(code / 'attack.py'), '--molab', '--allow-downloads',
              '--input-zip', str(args.input_zip.resolve()), '--caption-bank', str(args.caption_bank.resolve())]
    def attack(label, pairs, steps):
        run_stage(work, code, label, common + ['--output-dir', str(work / label), '--pairs']
                  + [str(pair) for pair in pairs] + ['--steps', str(steps)])
        run_stage(work, code, label + '_verify', [sys.executable, str(code / 'verify_run.py'),
                  '--output-dir', str(work / label), '--pairs'] + [str(pair) for pair in pairs]
                  + ['--steps', str(steps), '--summary', str(work / 'checks' / (label + '.json'))])
    if args.stage == 'prepare':
        print(json.dumps({'status': 'prepared', **deployment}), flush=True)
    elif args.stage == 'sanity':
        run_stage(work, code, 'tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
    elif args.stage == 'grounding':
        run_stage(work, code, 'grounding', [sys.executable, '-u', str(code / 'grounding.py'),
                  '--molab', '--allow-downloads', '--input-zip', str(args.input_zip.resolve()),
                  '--caption-bank', str(args.caption_bank.resolve()), '--output-dir',
                  str(work / 'grounding'), '--pairs', '0', '1'])
    elif args.stage == 'smoke':
        attack('smoke5', [0, 1], 5)
    elif args.stage == 'timing':
        attack('timing30', [0], 30)
        timing_summary(work)
    elif args.stage == 'production':
        if not args.review_file:
            raise ValueError('Independent smoke/grounding review receipt required')
        review = json.loads(args.review_file.read_text())
        evidence = {
            'code_sha256': args.code_sha256,
            'input_sha256': deployment['input_sha256'],
            'caption_bank_sha256': deployment['caption_bank_sha256'],
            'smoke_summary_sha256': digest(work / 'checks' / 'smoke5.json'),
            'grounding_receipt_sha256': digest(work / 'grounding' / 'receipt.json'),
            'sanity_log_sha256': digest(work / 'tests.log'),
        }
        if (any(review.get(key) != value for key, value in evidence.items())
                or review.get('status') != 'pass'
                or not review.get('grounding_passed') or not review.get('real_ot_gradient_passed')
                or not review.get('independent_reviewer')):
            raise ValueError('Review must bind exact code/data/smoke/grounding/tests and confirm original OT gradient')
        grounding = json.loads((work / 'grounding' / 'receipt.json').read_text())
        if (not grounding.get('measurement_checks_passed')
                or grounding.get('grounding_report_sha256') != digest(work / 'grounding' / 'grounding.json')
                or grounding['identity']['input_sha256'] != deployment['input_sha256']
                or grounding['identity']['caption_bank_sha256'] != deployment['caption_bank_sha256']):
            raise ValueError('Grounding measurements failed or their report/data identity differs')
        if json.loads((work / 'checks' / 'smoke5.json').read_text()).get('status') != 'complete':
            raise ValueError('Smoke verification incomplete')
        if not (work / 'timing_summary.json').exists():
            raise ValueError('Warmed timing missing')
        attack('n20', list(range(20)), 300)
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('Attack complete; set OPENAI_API_KEY in MoLab then run evaluation stage')
        args.stage = 'evaluation'
    if args.stage == 'evaluation':
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY must be supplied through MoLab environment')
        run_stage(work, code, 'evaluation', [sys.executable, '-u', str(code / 'evaluation.py'),
                  '--molab', '--allow-downloads', '--protocol', str(code / 'vendor/eval_protocol_v32.py'),
                  '--attack-index', str(work / 'n20/attack_index.json'), '--output-dir',
                  str(work / 'evaluation'), '--expected-steps', '300', '--skip-clean-controls'])
    print(json.dumps({'archive': str(snapshot(work, 'latest_results')),
                     'note': 'Persist/download archives through MoLab UI; /marimo alone is ephemeral'}), flush=True)


if __name__ == '__main__':
    main()
