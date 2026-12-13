"""MoLab-only sequential CG1 construction, with durable fail-closed time reservations.

B_compute requests twice the outer steps; actual counters determine compute matching.
Launch with nohup externally. No pretrained imports or weight access in this supervisor.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import zipfile

CAP = 300.0
INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def emit(event, **fields):
    print(json.dumps(dict(event=event, utc=time.time(), **fields)), flush=True)


def durable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.read_bytes() != data:
        raise RuntimeError('Persistent readback mismatch: ' + str(path))


def persist(path, value):
    durable(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def pinned(stage, suffix, expected):
    found = [p for p in stage.rglob('*' + suffix) if p.is_file() and digest(p.read_bytes()) == expected]
    if not found:
        raise RuntimeError('Missing pinned input: ' + expected)
    return found[0]


def snapshot(root, arm, pair):
    directory = root / ('CG1_' + arm) / f'{pair:04d}'
    checkpoint = directory / 'checkpoint.pt'
    if not checkpoint.exists():
        return None
    first = checkpoint.read_bytes()
    files = {str(checkpoint.relative_to(root)): first}
    for path in [directory / 'trajectory.jsonl', directory / 'receipt.json',
                 root / 'cg1_release.json', root / 'protocol.json']:
        if path.exists():
            files[str(path.relative_to(root))] = path.read_bytes()
    if checkpoint.read_bytes() != first:
        return None
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    data = output.getvalue()
    destination = root / 'snapshots' / f'{arm}_{pair:04d}_{digest(first)}.zip'
    durable(destination, data)
    with zipfile.ZipFile(io.BytesIO(destination.read_bytes())) as archive:
        for name, expected in files.items():
            if archive.read(name) != expected:
                raise RuntimeError('Archive member readback mismatch')
    emit('persistent_checkpoint_verified', arm=arm, pair=pair,
         checkpoint_sha256=digest(first), archive_sha256=digest(data), path=str(destination))
    return digest(first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--pairs', type=int, nargs='+', required=True)
    parser.add_argument('--arms', nargs='+', choices=('B', 'A', 'M', 'B_compute'), default=['B', 'A', 'M', 'B_compute'])
    args = parser.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('Supervisor restricted to MoLab')
    if args.steps < 1 or len(set(args.pairs)) != len(args.pairs) or any(p not in range(20) for p in args.pairs):
        raise ValueError('Invalid steps/pairs')
    stage, output = args.stage.resolve(), args.output.resolve()
    if not output.is_relative_to(Path('/marimo/__marimo__/cache').resolve()):
        raise ValueError('Output must be in MoLab persistent cache')
    output.mkdir(parents=True, exist_ok=True)
    # flock prevents two supervisors racing the same ledger; OS releases it on death.
    import fcntl
    lock = (output / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attacks = [p for p in stage.rglob('attack.py') if p.parent.name == 'exp25_cg1']
    if len(attacks) != 1:
        raise RuntimeError('Expected exactly one staged exp25_cg1/attack.py')
    attack = attacks[0]
    source_root = attack.parent.parent
    sources = {str(p.relative_to(source_root)): digest(p.read_bytes())
               for name in ('exp25_cg1', 'exp1_osrt_no_ot')
               for p in (source_root / name).rglob('*.py') if '__pycache__' not in p.parts}
    inputs = pinned(stage, '.zip', INPUT_SHA)
    bank = pinned(stage, '.json', BANK_SHA)
    identity = dict(sources=sources, input_sha256=INPUT_SHA, bank_sha256=BANK_SHA,
                    steps=args.steps, pairs=args.pairs, cap_seconds=CAP,
                    arms=args.arms, b_compute_steps_multiplier=2,
                    research_objective='Test whether cross-surrogate lookahead improves held-out transfer, AvgSim and ASR over matched OSRT_NOLOCAL; construction only')
    ledger_path = output / 'construction_ledger.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(identity=identity, runs={})
    if ledger['identity'] != identity:
        raise RuntimeError('Supervisor identity mismatch')
    for key, row in ledger['runs'].items():
        if row['status'] == 'running':
            raise RuntimeError('Unsettled reservation consumes cap; refusing automatic resume: ' + key)
    persist(ledger_path, ledger)
    for pair in args.pairs:
        for arm in identity['arms']:
            key = f'{arm}/{pair:04d}'
            old = ledger['runs'].get(key)
            if old:
                if old['status'] == 'complete':
                    previous = output / arm / ('CG1_' + arm) / f'{pair:04d}'
                    receipt = json.loads((previous / 'receipt.json').read_text())
                    if receipt.get('status') != 'complete' or digest((previous / 'adv.png').read_bytes()) != receipt.get('adv_sha256'):
                        raise RuntimeError('Completed artifact integrity mismatch: ' + key)
                    snapshot(output / arm, arm, pair)
                    continue
                raise RuntimeError('Settled failure requires explicit review: ' + key)
            steps = args.steps * (2 if arm == 'B_compute' else 1)
            root = output / arm
            row = dict(status='running', reserved_seconds=CAP, requested_steps=steps,
                       launched_utc=time.time())
            ledger['runs'][key] = row
            persist(ledger_path, ledger)
            began = time.monotonic()
            command = [sys.executable, '-u', str(attack), '--arm', arm,
                       '--max-runtime-seconds', str(CAP), '--persistent-root', str(output),
                       '--input-zip', str(inputs), '--caption-bank', str(bank),
                       '--output-dir', str(root), '--steps', str(steps), '--pairs', str(pair), '--molab']
            emit('production_start', arm=arm, pair=pair, steps=steps, cap_seconds=CAP)
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, start_new_session=True,
                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'))
            deadline_fired = threading.Event()
            def enforce_deadline():
                if process.poll() is None:
                    deadline_fired.set()
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            watchdog = threading.Timer(max(0, CAP - (time.monotonic() - began)), enforce_deadline)
            watchdog.daemon = True
            watchdog.start()
            lines = queue.Queue()
            def reader():
                for line in process.stdout:
                    lines.put(line.rstrip())
            threading.Thread(target=reader, daemon=True).start()
            verified = None
            expired = False
            while True:
                remaining = CAP - (time.monotonic() - began)
                if remaining <= 0 and process.poll() is None:
                    expired = True
                    os.killpg(process.pid, signal.SIGKILL)
                try:
                    line = lines.get(timeout=max(.001, min(.2, max(remaining, 0))))
                    emit('child_stdout', arm=arm, pair=pair, line=line)
                    try:
                        event = json.loads(line)
                    except ValueError:
                        event = {}
                    if (event.get('event') == 'checkpoint' and event['step'] % 10 == 0
                            and process.poll() is None):
                        # Readback work counts against the same deadline.
                        verified = snapshot(root, arm, pair) or verified
                except queue.Empty:
                    pass
                if process.poll() is not None and lines.empty():
                    break
            code = process.wait()
            watchdog.cancel()
            expired = expired or deadline_fired.is_set()
            receipt = root / ('CG1_' + arm) / f'{pair:04d}' / 'receipt.json'
            result = json.loads(receipt.read_text()) if receipt.exists() else {}
            elapsed = time.monotonic() - began
            adv = receipt.parent / 'adv.png'
            success = (not expired and elapsed <= CAP and code == 0 and result.get('status') == 'complete'
                       and result.get('steps') == steps and adv.exists()
                       and digest(adv.read_bytes()) == result.get('adv_sha256'))
            verified = snapshot(root, arm, pair) or verified
            success = success and verified is not None
            row.update(status='complete' if success else 'failed', elapsed_seconds=elapsed,
                       returncode=code, deadline_exceeded=expired or elapsed > CAP,
                       checkpoint_sha256=verified, counts=result.get('counts'))
            persist(ledger_path, ledger)
            emit('production_settled', arm=arm, pair=pair, **row)
            if not success:
                raise RuntimeError('Construction failed closed: ' + key)
    emit('construction_complete', ledger=str(ledger_path), evaluation_pending=True)


if __name__ == '__main__':
    main()
