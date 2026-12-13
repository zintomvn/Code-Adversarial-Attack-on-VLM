"""Exp19 detached supervisor (runs inside MoLab, started by the runner cell).

Order: prefetch the three pinned CLIP snapshots -> 3-step smoke on pair 0 (all arms, smoke/) ->
two lanes in parallel, pairs [0,11,18] and [10,12] -> analysis -> results zip -> final status.
Lanes write only into their own pair folders, their own logs and their own lane status files.
The supervisor alone writes status.json. A heartbeat thread refreshes it every HEARTBEAT_SECONDS
from the moment the single-instance lock is taken until the final status is written, so blocking
phases (prefetch, smoke, lanes, analysis, zipping) keep the runner's liveness check fresh.
The results zip is built before the final status says complete, and it embeds that final status.
A lane failure does not stop the other lane.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

HEARTBEAT_SECONDS = 20
LANES = {'a': (0, 11, 18), 'b': (10, 12)}
SMOKE_PAIR = 0
SMOKE_STEPS = 3
FINAL_STEPS = 300
ARMS = ('E19_a1_m0', 'E19_a2_m0', 'E19_a1_m09', 'E19_a2_m09')
RESULT_EXCLUDE_SUFFIXES = ('.pt', '.bin', '.safetensors', '.ckpt', '.onnx')
RESULTS_ZIP = 'exp19_results.zip'
LOCK_NAME = 'supervisor.lock'


def _now():
    return time.time()


def _utc(value):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(value))


class Status:
    """status.json writer. write() and render() hold one lock, so the heartbeat thread and the main
    thread never interleave an update, a dump or a replace (the temp name is per pid, shared by threads)."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self.data = dict(state='starting', phase='init', started_unix=_now(), started_utc=_utc(_now()),
                         pid=os.getpid(), lanes={}, progress={}, errors=[])

    def _update(self, fields):
        """Caller holds the lock."""
        self.data.update(fields)
        self.data['heartbeat_unix'] = _now()
        self.data['heartbeat_utc'] = _utc(self.data['heartbeat_unix'])
        return json.dumps(self.data, indent=2, allow_nan=False) + '\n'

    def write(self, **fields):
        with self._lock:
            text = self._update(fields)
            tmp = self.path.with_name(self.path.name + f'.{os.getpid()}.tmp')
            tmp.write_text(text, encoding='utf-8')
            tmp.replace(self.path)

    def render(self, **fields):
        """Final status text without touching the file; the results zip embeds it before the file is written."""
        with self._lock:
            return self._update(fields)


class Heartbeat:
    """Daemon thread that calls status.write() every HEARTBEAT_SECONDS until stop() is called."""

    def __init__(self, status):
        self._status = status
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name='exp19-heartbeat', daemon=True)

    def _loop(self):
        while not self._stop.wait(HEARTBEAT_SECONDS):
            try:
                self._status.write()
            except Exception as exc:  # keep beating on the next tick; the failure is visible in the log
                print(f'heartbeat write failed: {exc}', file=sys.stderr, flush=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        """Blocks until the thread has exited, so no heartbeat can land after this call returns."""
        self._stop.set()
        self._thread.join()


def progress(run_root):
    """Lines in each trajectory (steps done) plus receipt status, for the progress table."""
    table = {}
    if not run_root.exists():
        return table
    for arm in ARMS:
        table[arm] = {}
        for directory in sorted((run_root / arm).glob('[0-9][0-9][0-9][0-9]')) if (run_root / arm).exists() else []:
            trace = directory / 'trajectory.jsonl'
            steps = 0
            if trace.exists():
                with trace.open(encoding='utf-8') as stream:
                    steps = sum(1 for line in stream if line.strip())
            receipt = directory / 'receipt.json'
            status = 'running'
            if receipt.exists():
                try:
                    status = json.loads(receipt.read_text(encoding='utf-8')).get('status', 'running')
                except json.JSONDecodeError:
                    status = 'writing'
            table[arm][directory.name] = dict(steps=steps, status=status)
    return table


def prefetch(root):
    sys.path.insert(0, str(root / 'code'))
    from huggingface_hub import snapshot_download
    from models import baseline
    for repo, (revision, files) in baseline().CLIP_SNAPSHOTS.items():
        snapshot_download(repo, revision=revision, allow_patterns=list(files))


def _tail(path, lines=30):
    if not path.exists():
        return ''
    return '\n'.join(path.read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])


def _env(root):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(root / 'code')
    env['PYTHONUNBUFFERED'] = '1'
    return env


def spawn_process(command, log_path, root):
    """Start a child with stdout and stderr in log_path. Popen gives the child its own descriptor."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=_env(root),
                                cwd=str(root / 'code'))


def _rel(path, root):
    return path.relative_to(root).as_posix()


def _attack_command(root, inputs, output, pairs, steps, lane):
    return [sys.executable, str(root / 'code' / 'attack.py'), '--input-dir', str(inputs),
            '--output-dir', str(output), '--pairs', *[str(p) for p in pairs], '--steps', str(steps),
            '--lane', lane, '--device', 'cuda:0']


def _analyze_module():
    directory = str(Path(__file__).resolve().parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import analyze
    return analyze


def smoke_checks(smoke_dir, inputs_dir):
    """Exactly SMOKE_STEPS rows, finite losses and linf <= 16 per arm. Control parity vs E16 is recorded, not fatal."""
    analyze = _analyze_module()
    report = dict(arms={})
    control = analyze.load_run(smoke_dir, (analyze.CONTROL,), (SMOKE_PAIR,))[analyze.CONTROL]
    report['parity'] = analyze.parity(control, analyze.load_reference(inputs_dir))
    for arm in ARMS:
        trace = smoke_dir / arm / f'{SMOKE_PAIR:04d}' / 'trajectory.jsonl'
        rows = analyze.read_jsonl(trace)
        finite = all(math.isfinite(v) for r in rows
                     for v in (r['raw_losses']['G'], r['raw_losses']['O'], r['fixed_distance_after']))
        max_linf = max((r['linf'] for r in rows), default=None)
        report['arms'][arm] = dict(steps=len(rows), finite=finite, max_linf=max_linf,
                                   ok=len(rows) == SMOKE_STEPS and finite and max_linf is not None
                                   and max_linf <= 16)
    return report


def run_analysis(root):
    analyze = _analyze_module()
    summary, _figure = analyze.run_analysis(root / 'run', root / 'inputs', pairs=sorted(
        {p for lane in LANES.values() for p in lane}))
    return summary


def build_results_zip(root, zip_path, status_text):
    """Zip run/, logs/ and status/, plus status.json carrying status_text (the final state, never a stale file)."""
    members = []
    for base in (root / 'run', root / 'logs', root / 'status'):
        if base.exists():
            for path in sorted(base.rglob('*')):
                if path.is_file() and not path.name.endswith(RESULT_EXCLUDE_SUFFIXES) and 'hf_cache' not in path.parts:
                    members.append(path)
    tmp = zip_path.with_name(zip_path.name + '.tmp')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in members:
                archive.write(path, arcname=_rel(path, root))
            archive.writestr('status.json', status_text)
        tmp.replace(zip_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return zip_path


def take_lock(path, lock_fn):
    """Exclusive lock held by the returned handle; None when another supervisor holds it.
    lock_fn(fd) raises OSError while the lock is busy (fcntl.flock with LOCK_EX | LOCK_NB on MoLab)."""
    handle = path.open('a+', encoding='utf-8')
    try:
        lock_fn(handle.fileno())
    except OSError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(f'{os.getpid()}\n')
    handle.flush()
    return handle


def _run_lanes(root, status, spawn):
    """Start both lanes, poll until both end, return {lane: returncode}. A lane failure does not stop the other."""
    run_root = root / 'run'
    lanes = {}
    for name, pairs in LANES.items():
        log = root / 'logs' / f'lane_{name}.log'
        command = _attack_command(root, root / 'inputs', run_root, pairs, FINAL_STEPS, f'lane_{name}')
        lanes[name] = dict(process=spawn(command, log, root), pairs=list(pairs), log=log)
    codes = {}
    while True:
        live = False
        lane_state = {}
        for name, lane in lanes.items():
            code = lane['process'].poll()
            live = live or code is None
            codes[name] = code
            state = 'running' if code is None else ('complete' if code == 0 else 'error')
            lane_state[name] = dict(state=state, returncode=code, pid=lane['process'].pid, pairs=lane['pairs'],
                                    log=_rel(lane['log'], root))
            (root / 'status' / f'lane_{name}.json').write_text(
                json.dumps(lane_state[name], indent=2, allow_nan=False) + '\n', encoding='utf-8')
        status.write(phase='lanes', lanes=lane_state, progress=progress(run_root))
        if not live:
            return codes
        time.sleep(HEARTBEAT_SECONDS)


def _pipeline(root, status, prefetch_fn, spawn):
    """Prefetch, smoke gate, then both lanes. Returns error strings; a failed smoke skips the lanes."""
    logs = root / 'logs'
    inputs = root / 'inputs'
    smoke_dir = root / 'run' / 'smoke'
    errors = []
    try:
        status.write(state='running', phase='prefetch')
        prefetch_fn(root)
        status.write(phase='smoke')
        command = _attack_command(root, inputs, smoke_dir, [SMOKE_PAIR], SMOKE_STEPS, 'smoke')
        rc = spawn(command, logs / 'smoke.log', root).wait()
        if rc != 0:
            raise RuntimeError(f'smoke failed rc={rc}: {_tail(logs / "smoke.log", 15)}')
        smoke = smoke_checks(smoke_dir, inputs)
        (smoke_dir / 'smoke_checks.json').write_text(json.dumps(smoke, indent=2, allow_nan=False) + '\n',
                                                     encoding='utf-8')
        if not all(v['ok'] for v in smoke['arms'].values()):
            raise RuntimeError(f'smoke checks failed: {smoke}')
        status.write(phase='lanes', smoke=smoke)
        codes = _run_lanes(root, status, spawn)
    except Exception:
        errors.append(traceback.format_exc()[-4000:])
        return errors
    for name, code in codes.items():
        if code != 0:
            errors.append(f'lane_{name} rc={code}: {_tail(logs / f"lane_{name}.log", 20)}')
    return errors


def _analysis(root, status):
    """Analysis failure is recorded and does not stop the zip."""
    try:
        status.write(phase='analysis')
        summary = run_analysis(root)
        status.write(analysis=dict(verdicts=summary.get('verdicts')))
        return []
    except Exception:
        return ['analysis: ' + traceback.format_exc()[-2000:]]


def run(root, *, prefetch_fn, spawn):
    """Whole supervisor flow. Callers pass the prefetch and process-spawn functions (fakes in tests)."""
    for name in ('logs', 'status', 'run'):
        (root / name).mkdir(parents=True, exist_ok=True)
    status = Status(root / 'status.json')
    status.write()
    heartbeat = Heartbeat(status).start()
    zip_path = root / RESULTS_ZIP
    zip_ok = False
    errors = []
    try:
        errors = _pipeline(root, status, prefetch_fn, spawn)
        errors += _analysis(root, status)
        status.write(phase='zip')
        final_text = status.render(state='error' if errors else 'complete', phase='done', errors=errors[:3],
                                   results_zip=RESULTS_ZIP)
        try:
            build_results_zip(root, zip_path, final_text)
            zip_ok = True
        except Exception:
            errors.append('results zip: ' + traceback.format_exc()[-2000:])
    finally:
        heartbeat.stop()  # joined: no late heartbeat can alter the final status below
    state = 'error' if errors else 'complete'
    status.write(state=state, phase='done', errors=errors[:3], results_zip=RESULTS_ZIP if zip_ok else None)
    return 0 if state == 'complete' else 1


def supervise(root, lock_fn, *, prefetch_fn, spawn):
    """Single-instance guard, then run(). A held lock prints and returns 0 without touching status.json."""
    root.mkdir(parents=True, exist_ok=True)
    lock = take_lock(root / LOCK_NAME, lock_fn)
    if lock is None:
        print('E19_ALREADY_RUNNING ' + str(root / LOCK_NAME), flush=True)
        return 0
    try:
        return run(root, prefetch_fn=prefetch_fn, spawn=spawn)  # the lock is held for the whole run
    finally:
        lock.close()  # released only after the final status is written; the process exits right after


def molab_guard():
    return sys.platform.startswith('linux') and Path('/marimo').is_dir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not molab_guard():
        print('E19_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo)', file=sys.stderr,
              flush=True)
        return 2
    import fcntl  # imported after the guard: Windows has no fcntl
    return supervise(root, lambda fd: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB),
                     prefetch_fn=prefetch, spawn=spawn_process)


if __name__ == '__main__':
    raise SystemExit(main())
