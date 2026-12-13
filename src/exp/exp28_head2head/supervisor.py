"""Exp28 detached supervisor (runs inside MoLab, started by the runner cell), 100 pairs and four VLMs.

Order: prefetch the pinned surrogates -> import the 100 saved MPC200 images as finished receipts (verified, never attacked) ->
3-step smoke on pair 20 for ERT and PRAF (run/smoke/) -> three lanes (a, b, c; pairs mod 3 over 0..99; each lane works
through its chunks of CHUNK_PAIRS pairs, and within a chunk runs ERT and PRAF in turn) -> held-out readout (non-fatal) ->
captions (non-fatal; qwen3_vl, internvl, gemma4_e4b in its own venv, gpt54 after its preflight; E28_MISSING_PACKAGES when a
package is missing) -> judge ONLY when E28_JUDGE_APPROVED is "1" -> analysis -> results zips and inline summary zip ->
final status. Both attacked methods must pass a fresh smoke attempt before any production or evaluation is admitted.
A lane failure does not stop the other lanes. Every step skips pairs whose receipt is already complete (resume).

Lanes write only into their own staging and raw folders and their own logs. The supervisor alone writes status.json.
A heartbeat thread refreshes it every HEARTBEAT_SECONDS from the moment the single-instance lock is taken until the final
status is written. The zips are built before the final status says complete and embed it.
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from collections import deque
from pathlib import Path

HEARTBEAT_SECONDS = 20
POLL_SECONDS = 5
SMOKE_PAIR = 20
SMOKE_STEPS = 3
FINAL_STEPS = 300
GEMMA_VENV = 'venv_gemma'                 # <exp root>/venv_gemma, created by the runner (approved installs only)
CAPTION_EXIT = {0: 'complete', 3: 'skipped', 5: 'gpt54_preflight_failed', 6: 'gemma_refused'}
EPSILON_PIXEL = 16
TAIL_LINES = 40
RESULTS_ZIP = 'exp28_results.zip'
LIGHT_ZIP = 'exp28_results_light.zip'
SUMMARY_ZIP = 'exp28_summary.zip'
SUMMARY_ZIP_LIMIT = 2_000_000
LOCK_NAME = 'supervisor.lock'
RESULT_EXCLUDE_SUFFIXES = ('.pt', '.bin', '.safetensors', '.ckpt', '.onnx', '.msgpack', '.h5')
LIGHT_JSON = frozenset(('trajectory.jsonl', 'receipt.json', 'protocol.json', 'exp28_protocol.json', 'summary.json', 'SUMMARY.md',
                        'heldout.json', 'linf_check.json'))
LIGHT_DIRS = frozenset(('captions', 'judge'))


def _now():
    return time.time()


def _utc(value):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(value))


def _sha_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Status:
    """status.json writer. write() and render() hold one lock so the heartbeat thread and the main thread never
    interleave an update, a dump or a replace."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self.data = dict(state='starting', phase='init', started_unix=_now(), started_utc=_utc(_now()),
                         pid=os.getpid(), lanes={}, progress={}, prefetch={}, captions={}, errors=[])

    def _update(self, fields):
        self.data.update(fields)
        self.data['heartbeat_unix'] = _now()
        self.data['heartbeat_utc'] = _utc(self.data['heartbeat_unix'])
        return json.dumps(self.data, indent=2, allow_nan=False, default=str) + '\n'

    def write(self, **fields):
        with self._lock:
            text = self._update(fields)
            tmp = self.path.with_name(self.path.name + f'.{os.getpid()}.tmp')
            tmp.write_text(text, encoding='utf-8')
            tmp.replace(self.path)

    def render(self, **fields):
        with self._lock:
            return self._update(fields)


class Heartbeat:
    def __init__(self, status):
        self._status = status
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name='exp28-heartbeat', daemon=True)

    def _loop(self):
        while not self._stop.wait(HEARTBEAT_SECONDS):
            try:
                self._status.write()
            except Exception as exc:
                print(f'heartbeat write failed: {exc}', file=sys.stderr, flush=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        """Blocks until the thread has exited, so no heartbeat can land after this call returns."""
        self._stop.set()
        self._thread.join()


def _tail(path, lines=30):
    if not Path(path).exists():
        return ''
    return '\n'.join(Path(path).read_text(encoding='utf-8', errors='replace').splitlines()[-lines:])


def _env(root):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(root / 'code')
    env['PYTHONUNBUFFERED'] = '1'
    return env


def spawn_process(command, log_path, root):
    """Start a child with stdout and stderr in log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=_env(root),
                                cwd=str(root / 'code'), stdin=subprocess.DEVNULL)


def _code(root):
    return root / 'code'


def _modules(root):
    """Imports the bundle modules that the supervisor itself needs (code/ on sys.path)."""
    code = str(_code(root))
    if code not in sys.path:
        sys.path.insert(0, code)
    import methods
    import protocol
    import receipts
    return methods, protocol, receipts


def gemma_python(root):
    return Path(root) / GEMMA_VENV / 'bin' / 'python'


# ----------------------------------------------------------------------------------------- commands

def command_for(root, method, *, staging, raw, inputs, pairs, steps, lane):
    """The exact command line of one attacked method on one set of pairs. ERT: ert_launch.py (attack.py unchanged). PRAF:
    baseline_launch.py with the official arguments of protocol.py. MPCAttack has no command: it is never run in Exp28."""
    _, protocol, _ = _modules(root)
    code = _code(root)
    if method == 'ERT':
        return protocol.ert_command(sys.executable, inputs, raw, pairs, steps, lane, code)
    if method == 'PRAF':
        official = protocol.praf_official_args(staging / 'source', staging / 'target', raw, raw / 'hydra', steps)
        return protocol.launcher_command(sys.executable, 'praf', official, code)
    raise ValueError(method)


def _heldout_command(root):
    return [sys.executable, str(_code(root) / 'heldout.py'), '--run-root', str(root / 'run'),
            '--inputs-dir', str(root / 'inputs'), '--allow-downloads']


def _caption_command(root, model):
    python = gemma_python(root) if model == 'gemma4_e4b' else sys.executable
    return [str(python), str(_code(root) / 'captions.py'), '--model', model, '--run-root', str(root / 'run'),
            '--inputs-dir', str(root / 'inputs'), '--output-dir', str(root / 'run' / 'captions'),
            '--allow-downloads']


def _judge_command(root):
    return [sys.executable, str(_code(root) / 'judge.py'), '--captions-dir', str(root / 'run' / 'captions'),
            '--output-dir', str(root / 'run' / 'judge')]


def _import_bundle(root, name):
    code = str(_code(root))
    if code not in sys.path:
        sys.path.insert(0, code)
    return __import__(name)


def caption_missing(root, model):
    """Names this VLM needs that are absent. Gemma runs in its own venv: missing when the venv interpreter is absent (its
    packages are checked by captions.py inside that venv, which exits 3 when one is missing)."""
    if model == 'gemma4_e4b':
        return [] if gemma_python(root).exists() else [GEMMA_VENV + ' (python not found; the runner builds it)']
    return list(_import_bundle(root, 'captions').missing_packages(model))


# ----------------------------------------------------------------------------------------- progress

def _last_row(path):
    """Last complete JSON line of a trajectory, read from the file tail (a partial last line is skipped)."""
    path = Path(path)
    if not path.exists():
        return None
    size = path.stat().st_size
    with path.open('rb') as stream:
        stream.seek(max(0, size - 65536))
        chunk = stream.read().decode('utf-8', 'replace')
    for line in reversed([item for item in chunk.splitlines() if item.strip()]):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def progress_table(root, pairs_by_method):
    """Per method and pair: receipt status and, for ERT, the last logged row (steps, G, O, L_E, L_R, D)."""
    run = root / 'run'
    _, protocol, receipts = _modules(root)
    table = {}
    for method, pairs in pairs_by_method.items():
        table[method] = {}
        for pair in pairs:
            directory = run / protocol.METHOD_DIRS[method] / f'{pair:04d}'
            receipt = receipts.read_receipt(directory) if directory.exists() else None
            entry = dict(status=(receipt or {}).get('status', 'pending'), steps=0)
            if method == 'ERT':
                last = _last_row(directory / 'trajectory.jsonl')
                if last:
                    entry.update(steps=int(last['step']), G=last.get('G'), O=last.get('O'), L_E=last.get('L_E'),
                                 L_R=last.get('L_R'), D=last.get('D'))
            table[method][f'{pair:04d}'] = entry
    return table


def caption_progress(run_root):
    _, protocol, _ = _modules(run_root.parent)
    table = {}
    for model in protocol.CAPTION_MODELS:
        path = run_root / 'captions' / f'{model}.jsonl'
        identities = set()
        if path.exists():
            for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
                try:
                    row = json.loads(line)
                    if row.get('status') == 'ok':
                        identities.add((row['pair_id'], row['method'], row['image_sha256']))
                except (ValueError, KeyError):
                    pass
        table[model] = dict(lines=len(identities), expected=protocol.CAPTIONS_PER_MODEL)
    return table


def judge_progress(run_root):
    total = 0
    _, protocol, _ = _modules(run_root.parent)
    for model in protocol.CAPTION_MODELS:
        path = run_root / 'judge' / f'{model}.jsonl'
        if path.exists():
            total += sum(1 for line in path.read_text(encoding='utf-8', errors='replace').splitlines() if line.strip())
    return total


# ----------------------------------------------------------------------------------------- prefetch and smoke

def prefetch(root, note):
    """Caches the pinned surrogates inside MoLab (the 3 ERT CLIPs with their allow-list, the 5 baseline repos in full).
    note(repo, state) reports each one. A failing repo is recorded and does not stop the others."""
    sys.path.insert(0, str(_code(root)))
    from huggingface_hub import snapshot_download
    from protocol import SURROGATE_IGNORE, SURROGATE_PINS
    from models import baseline
    for repo, (revision, files) in baseline().CLIP_SNAPSHOTS.items():
        try:
            snapshot_download(repo, revision=revision, local_files_only=True, allow_patterns=list(files))
            note(repo, 'cached')
        except Exception:
            note(repo, 'downloading')
            try:
                snapshot_download(repo, revision=revision, allow_patterns=list(files))
                note(repo, 'cached')
            except Exception as exc:
                note(repo, f'error: {type(exc).__name__}')
    for repo, revision in SURROGATE_PINS.items():
        try:
            snapshot_download(repo, revision=revision, local_files_only=True, ignore_patterns=list(SURROGATE_IGNORE))
            note(repo, 'cached')
        except Exception:
            note(repo, 'downloading')
            try:
                snapshot_download(repo, revision=revision, ignore_patterns=list(SURROGATE_IGNORE))
                note(repo, 'cached')
            except Exception as exc:
                note(repo, f'error: {type(exc).__name__}')


def run_smoke(root, status, spawn, methods_to_run):
    """Pair 20, 3 steps, each method, using new output/staging paths so prior successes cannot satisfy this attempt."""
    methods, protocol, _ = _modules(root)
    results = {}
    smoke_run = root / 'run' / 'smoke'
    attempt = f'{time.time_ns()}-{os.getpid()}'
    previous = root / 'run' / f'smoke_previous_{attempt}'
    if smoke_run.exists():
        smoke_run.rename(previous)
    for method in methods_to_run:
        old_log = root / 'logs' / f'smoke_{method}.log'
        if old_log.exists():
            (previous / 'logs').mkdir(parents=True, exist_ok=True)
            old_log.rename(previous / 'logs' / old_log.name)
    smoke_run.mkdir(parents=True, exist_ok=True)
    for method in methods_to_run:
        status.write(phase='smoke', smoke={'current': method, 'results': dict(results)})
        log = root / 'logs' / f'smoke_{method}.log'
        staging = root / 'run' / '_staging' / 'smoke' / attempt / method
        raw = smoke_run / '_raw' / method
        if method == 'ERT':
            command = command_for(root, 'ERT', staging=staging, raw=smoke_run, inputs=root / 'inputs',
                                  pairs=[SMOKE_PAIR], steps=SMOKE_STEPS, lane='smoke')
        else:
            methods.write_mapping(staging, methods.stage_baseline_folder(root / 'inputs', staging, [SMOKE_PAIR]))
            command = command_for(root, method, staging=staging, raw=raw, inputs=root / 'inputs',
                                  pairs=[SMOKE_PAIR], steps=SMOKE_STEPS, lane='smoke')
        rc = spawn(command, log, root).wait()
        text = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''
        if method != 'ERT':
            methods.collect_baseline(method, raw, smoke_run, root / 'inputs', [SMOKE_PAIR], command, rc)
        result = methods.smoke_check(method, smoke_run, root / 'inputs', text)
        result['returncode'] = rc
        result['attempt'] = attempt
        result['ok'] = bool(result.get('ok') and rc == 0)
        results[method] = result
    status.write(phase='smoke', smoke={'results': results})
    return results


# ----------------------------------------------------------------------------------------- lanes

ATTEMPTS_PER_STEP = 2   # a failed lane step is queued once more; a second failure is recorded as an error


def lane_plan(root, healthy):
    _, protocol, _ = _modules(root)
    plan = {}
    for lane in protocol.LANES:
        steps = []
        for index, chunk in enumerate(protocol.lane_chunks(lane)):
            for method in protocol.ATTACK_METHODS:
                if method in healthy:
                    steps.append(dict(method=method, chunk=index, pairs=list(chunk)))
        plan[lane] = deque(steps)
    return plan


def _start_next(root, name, lane, spawn):
    """Spawns the next step of a lane that has pending pairs. Steps without pending pairs are skipped."""
    methods, protocol, _ = _modules(root)
    while lane['queue']:
        step = lane['queue'].popleft()
        pending = methods.pending_pairs(step['method'], step['pairs'], root / 'run', root / 'inputs')
        if not pending:
            lane['done_steps'].append(dict(method=step['method'], chunk=step['chunk'], skipped=True))
            continue
        tag = f"{name}{step['chunk']}"
        staging = root / 'run' / '_staging' / step['method'] / tag
        raw = root / 'run' / '_raw' / step['method'] / tag
        if step['method'] == 'ERT':
            output = root / 'run'          # attack.py writes run/E27C_10V_ERT/<pair>/ itself
        else:
            methods.write_mapping(staging, methods.stage_baseline_folder(root / 'inputs', staging, pending))
            output = raw
        command = command_for(root, step['method'], staging=staging, raw=output, inputs=root / 'inputs',
                              pairs=pending, steps=FINAL_STEPS, lane=name)
        log = root / 'logs' / f"lane_{name}_{step['method']}_{step['chunk']}.log"
        process = spawn(command, log, root)
        lane['current'] = dict(method=step['method'], chunk=step['chunk'], pairs=pending, attempt=step.get('attempt', 1), command=command,
                               log=log, staging=staging, raw=raw, process=process, started=_now())
        return True
    return False


def _finish_current(root, name, lane, errors):
    methods, protocol, _ = _modules(root)
    current = lane['current']
    code = current['process'].poll()
    if current['method'] == 'ERT':
        complete, rejected = methods.finalize_ert(root / 'run', root / 'inputs', current['pairs'])
    else:
        complete = methods.collect_baseline(current['method'], current['raw'], root / 'run', root / 'inputs',
                                            current['pairs'], current['command'], code)
        rejected = [p for p in current['pairs'] if p not in complete]
    attempt = current.get('attempt', 1)
    retry = code != 0 and attempt < ATTEMPTS_PER_STEP
    lane['done_steps'].append(dict(method=current['method'], chunk=current['chunk'], returncode=code, attempt=attempt,
                                   complete=len(complete), rejected=len(rejected), retry_queued=retry))
    if retry:
        # The same step goes to the front of its lane; _start_next recomputes which of its pairs are still pending.
        lane['queue'].appendleft(dict(method=current['method'], chunk=current['chunk'], pairs=list(current['pairs']),
                                      attempt=attempt + 1))
    elif code != 0:
        errors.append(f"lane_{name} {current['method']} rc={code} attempt={attempt}: {_tail(current['log'], 12)[-400:]}")
    lane['current'] = None


def run_lanes(root, status, spawn, healthy, errors, *, poll_seconds=None):
    poll_seconds = POLL_SECONDS if poll_seconds is None else poll_seconds
    plan = lane_plan(root, healthy)
    lanes = {name: dict(queue=queue, current=None, done_steps=[], state='pending') for name, queue in plan.items()}
    _, protocol, _ = _modules(root)
    pairs_by_method = {m: list(protocol.PAIRS) for m in protocol.METHODS}   # MPC rows show its imported receipts
    while True:
        live = False
        for name, lane in lanes.items():
            if lane['current'] is not None and lane['current']['process'].poll() is not None:
                _finish_current(root, name, lane, errors)
            if lane['current'] is None:
                if not _start_next(root, name, lane, spawn):
                    lane['state'] = 'complete' if not any(
                        s.get('returncode') not in (None, 0) and not s.get('retry_queued')
                        for s in lane['done_steps']) else 'error'
                    continue
            live = True
            lane['state'] = 'running'
        status.write(phase='lanes', lanes=_lane_status(root, lanes), progress=progress_table(root, pairs_by_method))
        if not live:
            break
        time.sleep(poll_seconds)
    return lanes


def _own_loss(root, current):
    """The method's own last value for the progress table: ERT G, O and the local terms; PRAF its loss line."""
    methods, protocol, _ = _modules(root)
    if current is None:
        return {}
    if current['method'] == 'ERT':
        last = _last_row(root / 'run' / protocol.METHOD_DIRS['ERT'] / f"{current['pairs'][0]:04d}" / 'trajectory.jsonl') or {}
        return dict(step=last.get('step'), text='G=%s O=%s L_E=%s L_R=%s' % tuple(
            (None if last.get(k) is None else round(float(last[k]), 4)) for k in ('G', 'O', 'L_E', 'L_R')))
    loss = methods.loss_from_log(current['method'], _tail(current['log'], 200)) if current['log'].exists() else None
    return dict(loss or {})


def _lane_status(root, lanes):
    table = {}
    for name, lane in lanes.items():
        current = lane['current']
        table[name] = dict(state=lane['state'], steps_done=len(lane['done_steps']),
                           method=current['method'] if current else None,
                           chunk=current['chunk'] if current else None,
                           pairs=current['pairs'] if current else [],
                           pid=current['process'].pid if current else None,
                           log=str(current['log'].relative_to(root)) if current else None,
                           loss=_own_loss(root, current))
    return table


# ----------------------------------------------------------------------------------------- stages after the lanes

def _heldout(root, status, spawn):
    try:
        status.write(phase='heldout')
        rc = spawn(_heldout_command(root), root / 'logs' / 'heldout.log', root).wait()
        path = root / 'run' / 'heldout.json'
        result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(status='missing')
        status.write(heldout=dict(returncode=rc, status=result.get('status'),
                                  models={k: v.get('status') for k, v in result.get('models', {}).items()}))
    except Exception:
        status.write(heldout=dict(status='error', detail=traceback.format_exc()[-400:]))


def _captions(root, status, spawn, missing_fn=None):
    """Stage 2a, non-fatal, one VLM after another (qwen3_vl, internvl, gemma4_e4b, gpt54). A VLM with a missing package or
    venv is recorded as skipped with E28_MISSING_PACKAGES and the next VLM runs. Exit 5 (GPT-5.4 preflight failed) and
    exit 6 (Gemma pin refused) are recorded as their own states. No model is ever substituted for another."""
    _, protocol, _ = _modules(root)
    states, skipped = {}, {}

    def write():
        status.write(phase='captions', captions=dict(states=dict(states), skipped=dict(skipped),
                                                     progress=caption_progress(root / 'run')))
    try:
        for model in protocol.CAPTION_MODELS:
            try:
                missing = list(missing_fn(root, model) if missing_fn else caption_missing(root, model))
            except Exception:
                missing = ['(import check failed)']
            if missing:
                skipped[model] = missing
                states[model] = 'skipped'
                write()
                print(f'E28_MISSING_PACKAGES {model}: ' + ' '.join(missing) + ' (skipped; nothing installed)', flush=True)
                continue
            states[model] = 'running'
            write()
            process = spawn(_caption_command(root, model), root / 'logs' / f'captions_{model}.log', root)
            while process.poll() is None:
                write()
                time.sleep(POLL_SECONDS)
            code = process.poll()
            states[model] = CAPTION_EXIT.get(code, 'error')
            if code == 3:
                skipped[model] = ['E28_MISSING_PACKAGES reported by captions.py (see its log)']
            write()
    except Exception:
        status.write(captions=dict(states=dict(states), skipped=dict(skipped),
                                   error=traceback.format_exc()[-400:]))


def _judge_total(root):
    return _modules(root)[1].JUDGE_TOTAL


def _judge(root, status, spawn, environ):
    """Runs only when E28_JUDGE_APPROVED is exactly "1" in this environment. Otherwise recorded as not approved."""
    if environ.get('E28_JUDGE_APPROVED') != '1':
        status.write(phase='judge', judge={'state': 'not_approved'})
        return []
    try:
        status.write(phase='judge', judge={'state': 'running'})
        process = spawn(_judge_command(root), root / 'logs' / 'judge.log', root)
        while process.poll() is None:
            status.write(phase='judge', judge={'state': 'running', 'k': judge_progress(root / 'run'),
                                               'total': _judge_total(root)})
            time.sleep(POLL_SECONDS)
        status.write(phase='judge', judge={'state': 'complete' if process.poll() == 0 else 'error',
                                           'k': judge_progress(root / 'run'), 'total': _judge_total(root),
                                           'returncode': process.poll()})
        if process.poll() != 0:
            return [f'judge rc={process.poll()}; evaluation is incomplete (see logs/judge.log)']
    except Exception:
        status.write(judge=dict(state='error', error=traceback.format_exc()[-400:]))
        return ['judge: ' + traceback.format_exc()[-800:]]
    return []


def run_analysis(root):
    analyze = _import_bundle(root, 'analyze')
    summary, _figures = analyze.run_analysis(root / 'run', root / 'inputs')
    return summary


def _analysis(root, status):
    try:
        status.write(phase='analysis')
        summary = run_analysis(root)
        status.write(analysis=dict(provisional=summary.get('provisional'),
                                   h8=summary['verdicts']['H8']['verdict'], h9=summary['verdicts']['H9']['verdict']))
        return []
    except Exception:
        return ['analysis: ' + traceback.format_exc()[-2000:]]


# ----------------------------------------------------------------------------------------- zips

def _keep(path):
    return path.is_file() and not path.name.endswith(RESULT_EXCLUDE_SUFFIXES) and 'hf_cache' not in path.parts \
        and '_staging' not in path.parts and '_raw' not in path.parts


def _tree(base):
    return [path for path in sorted(base.rglob('*')) if _keep(path)] if base.exists() else []


def _light_run(run):
    """Metadata JSON, captions and judge rows, the final adv.png of each pair (not under smoke/) and the figures."""
    members = []
    for path in _tree(run):
        parts = path.relative_to(run).parts
        if path.suffix == '.png':
            keep = parts[0] == 'figures' or (path.name == 'adv.png' and parts[0] != 'smoke')
        else:
            keep = path.name in LIGHT_JSON or parts[0] in LIGHT_DIRS or parts[0] == 'figures'
        if keep:
            members.append(path)
    return members


def _write_zip(root, zip_path, members, status_text):
    tmp = zip_path.with_name(zip_path.name + '.tmp')
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in members:
                archive.write(path, arcname=path.relative_to(root).as_posix())
            archive.writestr('status.json', status_text)
        tmp.replace(zip_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return zip_path


def build_results_zip(root, zip_path, status_text):
    members = _tree(root / 'run') + _tree(root / 'logs') + _tree(root / 'status')
    return _write_zip(root, zip_path, members, status_text)


def build_light_zip(root, zip_path, status_text):
    members = _light_run(root / 'run') + _tree(root / 'logs') + _tree(root / 'status')
    return _write_zip(root, zip_path, members, status_text)


def _jpeg(path, max_width=900):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert('RGB')
        if image.width > max_width:
            image = image.resize((max_width, max(1, int(image.height * max_width / image.width))))
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=72)
    return buffer.getvalue()


def per_method_final(root):
    """One row per method and pair: receipt status, quantized linf, adv sha and, for ERT, the final scalars."""
    _, protocol, receipts = _modules(root)
    run = root / 'run'
    rows = []
    for method in protocol.METHODS:
        for pair in protocol.PAIRS:
            directory = run / protocol.METHOD_DIRS[method] / f'{pair:04d}'
            receipt = receipts.read_receipt(directory) or {}
            row = dict(method=method, pair_id=pair, status=receipt.get('status', 'pending'),
                       linf=receipt.get('linf'), adv_sha256=receipt.get('adv_sha256'))
            if method == 'ERT':
                last = _last_row(directory / 'trajectory.jsonl') or {}
                row.update({k: last.get(k) for k in ('step', 'G', 'O', 'L_E', 'L_R', 'D', 'linf')})
            rows.append(row)
    return rows


def summary_members(root):
    """(name, bytes) for the inline summary: core members, log tails and figures as JPEG, in that order."""
    run = root / 'run'
    core, tails, figures = [], [], []
    for name in ('summary.json', 'SUMMARY.md', 'heldout.json', 'exp28_protocol.json'):
        if (run / name).exists():
            core.append((name, (run / name).read_bytes()))
    for base in ('captions', 'judge'):
        for path in sorted((run / base).glob('*.jsonl')) if (run / base).exists() else []:
            core.append((f'{base}/{path.name}', path.read_bytes()))
    for path in sorted((run / 'figures').glob('*.png')) if (run / 'figures').exists() else []:
        figures.append((f'figures/{path.stem}.jpg', _jpeg(path)))
    for method_dir in _modules(root)[1].METHOD_DIRS.values():
        for path in sorted((run / method_dir).glob('*/receipt.json')) if (run / method_dir).exists() else []:
            core.append((f'receipts/{method_dir}/{path.parent.name}.json', path.read_bytes()))
    smoke = run / 'smoke' / 'smoke_checks.json'
    if smoke.exists():
        core.append(('smoke/smoke_checks.json', smoke.read_bytes()))
    logs = root / 'logs'
    for path in sorted(logs.glob('*.log')) if logs.exists() else []:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()[-TAIL_LINES:]
        tails.append((f'logs_tail/{path.name}.txt', '\n'.join(lines).encode('utf-8')))
    return core, tails, figures


def build_summary_zip(root, zip_path, status_text, limit=SUMMARY_ZIP_LIMIT):
    """Inline summary (<= 2 MB). Figures are dropped first, then log tails, when too large; stated in the zip and the record."""
    core, tails, figures = summary_members(root)
    core = core + [('per_method_final.json', (json.dumps(per_method_final(root), indent=1, allow_nan=False) + '\n')
                    .encode('utf-8'))]

    def assemble(members, dropped):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in members:
                archive.writestr(name, data)
            archive.writestr('status.json', status_text)
            archive.writestr('MANIFEST.json', json.dumps(dict(dropped=dropped, limit_bytes=limit,
                                                             members=[n for n, _ in members]), indent=1) + '\n')
        return buffer.getvalue()

    dropped = []
    data = assemble(core + tails + figures, dropped)
    if len(data) > limit and figures:
        dropped.append('figures')
        data = assemble(core + tails, dropped)
    if len(data) > limit and tails:
        dropped.append('log tails')
        data = assemble(core, dropped)
    if len(data) > limit:
        dropped.append('over limit even without figures and log tails')
    tmp = zip_path.with_name(zip_path.name + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(zip_path)
    import hashlib
    return dict(path=zip_path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), dropped=dropped,
                within_limit=len(data) <= limit)


# ----------------------------------------------------------------------------------------- flow

def take_lock(path, lock_fn):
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


def write_protocol(root, bundle_manifest):
    """run/exp28_protocol.json: schema, cohort, lanes, chunking, commands per method, pins, bundle hashes. No secret, no key.
    Not named protocol.json: attack.py checks run/protocol.json under the shared ERT root (run/) and refuses any other document."""
    methods, protocol, _ = _modules(root)
    document = dict(schema=protocol.SCHEMA, research_objective=(
        'On FOA pairs 0..99, test whether ERT (E27C) makes each VLM caption of the adversarial image closer to that VLM '
        'caption of the clean target than MPCAttack and PRAF, at epsilon 16/255 on the same PNG pairs, with the same '
        'captions and judge. ERT and PRAF are attacked here; the MPCAttack images are the 100 saved MPC200 outputs, '
        'verified against mpc_manifest.json and not re-attacked. Surrogates optimise; held-out encoders measure; VLM '
        'captions (qwen3_vl, internvl, gemma4_e4b, gpt54) are scored by gpt-4o-mini only after E28_JUDGE_APPROVED=1.'),
        pairs=list(protocol.PAIRS), lanes={k: list(v) for k, v in protocol.LANES.items()},
        chunk_pairs=protocol.CHUNK_PAIRS, attack_methods=list(protocol.ATTACK_METHODS),
        bundled_methods=list(protocol.BUNDLED_METHODS), methods=list(protocol.METHODS),
        method_dirs=protocol.METHOD_DIRS, epsilon=protocol.EPSILON, steps=FINAL_STEPS,
        smoke=dict(pair=SMOKE_PAIR, steps=SMOKE_STEPS), surrogate_pins=protocol.SURROGATE_PINS,
        heldout=list(protocol.HELDOUT_MODELS), caption_models=list(protocol.CAPTION_MODELS),
        bundle=bundle_manifest,
        praf_arguments=protocol.praf_official_args('<source>', '<target>', '<raw>', '<hydra>'))
    (root / 'run').mkdir(parents=True, exist_ok=True)
    (root / 'run' / 'exp28_protocol.json').write_text(json.dumps(document, indent=2, allow_nan=False, sort_keys=True) + '\n',
                                                encoding='utf-8')
    return document


def import_mpc(root, status, errors):
    """Verify saved MPC images. The caller requires the complete valid cohort before admitting the head-to-head run."""
    methods, protocol, _ = _modules(root)
    try:
        result = methods.import_mpc_bundle(root / 'run', root / 'inputs')
    except Exception:
        errors.append('mpc bundle: ' + traceback.format_exc()[-800:])
        status.write(mpc_bundle=dict(status='error'))
        return None
    status.write(mpc_bundle=dict(status='imported', complete=len(result['complete']),
                                 rejected=result['rejected'][:12], manifest_sha256=result['manifest_sha256']))
    if result['rejected']:
        errors.append(f"mpc bundle: {len(result['rejected'])} saved image(s) rejected: {result['rejected'][:12]}")
    return result


def run(root, *, prefetch_fn, spawn, missing_fn=None, environ=None, poll_seconds=None):
    """Whole supervisor flow. Callers pass the prefetch and process-spawn functions (fakes in tests)."""
    environ = os.environ if environ is None else environ
    for name in ('logs', 'status', 'run'):
        (root / name).mkdir(parents=True, exist_ok=True)
    status = Status(root / 'status.json')
    status.write()
    heartbeat = Heartbeat(status).start()
    zip_ok = light_ok = summary_ok = False
    summary_record = None
    errors = []
    bundle_manifest = {}
    healthy = []
    try:
        manifest_path = root / 'code' / 'BUNDLE_MANIFEST.json'
        bundle_manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
        marker = root / 'BUNDLE_SHA256'   # written by the runner after unpacking; the zip's own sha
        bundle_manifest = dict(bundle_manifest, bundle_sha256=marker.read_text(encoding='utf-8').strip()
                               if marker.exists() else None)
        status.write(state='running', phase='prefetch')
        prefetch_state = {}

        def note(repo, state):
            prefetch_state[repo] = state
            status.write(prefetch=dict(prefetch_state))

        prefetch_fn(root, note)
        write_protocol(root, dict(bundle_sha256=bundle_manifest.get('bundle_sha256')))
        mpc = import_mpc(root, status, errors)
        protocol = _modules(root)[1]
        if (mpc is None or mpc.get('rejected') or
                sorted(mpc.get('complete', [])) != sorted(protocol.PAIRS)):
            raise RuntimeError('MPC admission failed: the full valid reused cohort is required; no smoke or production started')
        required = tuple(protocol.ATTACK_METHODS)
        smoke = run_smoke(root, status, spawn, list(required))
        healthy = [m for m, r in smoke.items() if r.get('ok') and r.get('returncode') == 0]
        (root / 'run' / 'smoke').mkdir(parents=True, exist_ok=True)
        (root / 'run' / 'smoke' / 'smoke_checks.json').write_text(json.dumps(smoke, indent=2, allow_nan=False) + '\n',
                                                                  encoding='utf-8')
        for method, result in smoke.items():
            if not result.get('ok') or result.get('returncode') != 0:
                errors.append(f'smoke {method} failed: {json.dumps(result, sort_keys=True)[:300]}')
        if set(smoke) != set(required) or set(healthy) != set(required):
            raise RuntimeError('smoke admission failed: every required attack method must pass with returncode 0; '
                               'production, held-out, captions and judge were not started')
        run_lanes(root, status, spawn, healthy, errors, poll_seconds=poll_seconds)
        _, protocol, receipts = _modules(root)
        missing = [f'{m} {p:04d}' for m in protocol.METHODS for p in protocol.PAIRS
                   if not receipts.is_complete(root / 'run' / protocol.METHOD_DIRS[m] / f'{p:04d}',
                                               root / 'inputs' / 'images' / 'source' / f'{p:04d}.png')]
        status.write(incomplete_runs=len(missing), incomplete_sample=missing[:12])
        if missing:
            raise RuntimeError(f'attack admission failed: {len(missing)} valid receipts missing; '
                               'held-out, captions and judge were not started')
        _heldout(root, status, spawn)
        _captions(root, status, spawn, missing_fn)
        errors += _judge(root, status, spawn, environ)
        errors += _analysis(root, status)
    except Exception:
        errors.append(traceback.format_exc()[-4000:])
    # Failure evidence is exported too; a rejected smoke must never lose its logs/receipts.
    try:
        status.write(phase='zip')
        final_text = status.render(state='error' if errors else 'complete', phase='done', errors=errors[:3],
                                   results_zip=RESULTS_ZIP, summary_zip=SUMMARY_ZIP)
        try:
            build_results_zip(root, root / RESULTS_ZIP, final_text)
            zip_ok = True
        except Exception:
            errors.append('results zip: ' + traceback.format_exc()[-2000:])
        try:
            build_light_zip(root, root / LIGHT_ZIP, final_text)
            light_ok = True
        except Exception:
            errors.append('light zip: ' + traceback.format_exc()[-2000:])
        try:
            summary_record = build_summary_zip(root, root / SUMMARY_ZIP, final_text)
            summary_ok = summary_record['within_limit']
            if not summary_ok:
                errors.append(f'summary zip over {SUMMARY_ZIP_LIMIT} bytes: {summary_record}')
        except Exception:
            errors.append('summary zip: ' + traceback.format_exc()[-2000:])
    except Exception:
        errors.append('failure export: ' + traceback.format_exc()[-4000:])
    finally:
        heartbeat.stop()
    state = 'error' if errors else 'complete'
    status.write(state=state, phase='done', errors=errors[:3], results_zip=RESULTS_ZIP if zip_ok else None,
                 results_light_zip=LIGHT_ZIP if light_ok else None,
                 summary_zip=SUMMARY_ZIP if summary_ok else None, summary_record=summary_record)
    return 0 if state == 'complete' else 1


def supervise(root, lock_fn, *, prefetch_fn, spawn, missing_fn=None, environ=None):
    root.mkdir(parents=True, exist_ok=True)
    lock = take_lock(root / LOCK_NAME, lock_fn)
    if lock is None:
        print('E28_ALREADY_RUNNING ' + str(root / LOCK_NAME), flush=True)
        return 0
    try:
        return run(root, prefetch_fn=prefetch_fn, spawn=spawn, missing_fn=missing_fn, environ=environ)
    finally:
        lock.close()


def molab_guard():
    return sys.platform.startswith('linux') and Path('/marimo').is_dir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not molab_guard():
        print('E28_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo)', file=sys.stderr, flush=True)
        return 2
    import fcntl  # imported after the guard: Windows has no fcntl
    return supervise(root, lambda fd: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB),
                     prefetch_fn=prefetch, spawn=spawn_process)


if __name__ == '__main__':
    raise SystemExit(main())
