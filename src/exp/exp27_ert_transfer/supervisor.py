"""Exp27 detached supervisor (runs inside MoLab, started by the runner cell).

Order: prefetch the three pinned CLIP surrogates -> 3-step smoke on pair 20 (three arms, smoke/) -> three lanes by pair
mod 3 (a: 20,23,..,59; b: 21,24,..,57; c: 22,25,..,58; every arm, 300 steps; 120 runs) -> Stage 1b held-out readout
(non-fatal, after all lanes) -> Stage 2a captions for qwen3_vl and internvl (non-fatal; skipped and recorded as
E27_MISSING_PACKAGES when a package is missing) -> Stage 3 analysis -> results zips and the inline summary zip -> final
status. The judge is never called here: judge.py is shipped but not run by this supervisor.
Lanes write only into their own pair folders, their own logs and their own lane status files. The supervisor alone
writes status.json. A heartbeat thread refreshes it every HEARTBEAT_SECONDS from the moment the single-instance lock is
taken until the final status is written. The zips are built before the final status says complete and embed it. A lane
failure does not stop the other lanes.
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
from pathlib import Path

HEARTBEAT_SECONDS = 20
LANES = {'a': tuple(range(20, 60, 3)), 'b': tuple(range(21, 60, 3)), 'c': tuple(range(22, 60, 3))}
SMOKE_PAIR = 20
SMOKE_STEPS = 3
FINAL_STEPS = 300
ARMS = ('E27A_10V', 'E27B_10V_OT', 'E27C_10V_ERT')
TRANSPORT_ARMS = ('E27B_10V_OT', 'E27C_10V_ERT')
ALL_PAIRS = tuple(range(20, 60))
CAPTION_MODELS = ('qwen3_vl', 'internvl')
CAPTIONS_PER_MODEL = 40 + 40 * len(ARMS)     # 40 clean targets + 120 adversarial images
RUN_TOTAL = len(ARMS) * len(ALL_PAIRS)
RESULT_EXCLUDE_SUFFIXES = ('.pt', '.bin', '.safetensors', '.ckpt', '.onnx', '.msgpack')
RESULTS_ZIP = 'exp27_results.zip'
LIGHT_ZIP = 'exp27_results_light.zip'
SUMMARY_ZIP = 'exp27_summary.zip'
SUMMARY_ZIP_LIMIT = 2_000_000
LIGHT_JSON = frozenset(('trajectory.jsonl', 'receipt.json', 'protocol.json', 'summary.json', 'SUMMARY.md',
                        'er_reference.json', 'heldout.json'))
LIGHT_DIRS = frozenset(('captions', 'judge'))
PANEL_KEYS = frozenset(('er_panel', 'fixed_panel', 'views_diagnostic', 'crop_cosine_per_model'))
LOCK_NAME = 'supervisor.lock'
EPSILON_PIXEL = 16
TAIL_LINES = 40


def _now():
    return time.time()


def _utc(value):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(value))


class Status:
    """status.json writer. write() and render() hold one lock, so the heartbeat thread and the main thread never
    interleave an update, a dump or a replace (the temp name is per pid, shared by threads)."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self.data = dict(state='starting', phase='init', started_unix=_now(), started_utc=_utc(_now()),
                         pid=os.getpid(), lanes={}, progress={}, prefetch={}, captions={}, errors=[])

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
        """Final status text without touching the file; the zips embed it before the file is written."""
        with self._lock:
            return self._update(fields)


class Heartbeat:
    """Daemon thread that calls status.write() every HEARTBEAT_SECONDS until stop() is called."""

    def __init__(self, status):
        self._status = status
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name='exp27-heartbeat', daemon=True)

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


def _last_row(path):
    """Last complete JSON line of a trajectory, read from the file tail (a partial last line is skipped)."""
    if not path.exists():
        return None
    size = path.stat().st_size
    with path.open('rb') as stream:
        stream.seek(max(0, size - 65536))
        chunk = stream.read().decode('utf-8', 'replace')
    for line in reversed([l for l in chunk.splitlines() if l.strip()]):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def progress(run_root):
    """Per arm and pair: steps done, receipt status and the last logged values (for the visible progress table)."""
    table = {}
    for arm in ARMS:
        table[arm] = {}
        base = run_root / arm
        if not base.exists():
            continue
        for directory in sorted(base.glob('[0-9][0-9][0-9][0-9]')):
            last = _last_row(directory / 'trajectory.jsonl')
            status = 'running'
            receipt = directory / 'receipt.json'
            if receipt.exists():
                try:
                    status = json.loads(receipt.read_text(encoding='utf-8')).get('status', 'running')
                except json.JSONDecodeError:
                    status = 'writing'
            entry = dict(steps=0, status=status)
            if last:
                entry.update(steps=int(last['step']), G=last.get('G'), O=last.get('O'), L_E=last.get('L_E'),
                             L_R=last.get('L_R'), D=last.get('D'), cos_OL=last.get('cos_OL'),
                             seconds_per_step=(float(last['elapsed_seconds']) / int(last['step'])
                                               if last.get('step') else None))
            table[arm][directory.name] = entry
    return table


def caption_progress(run_root):
    """Lines written per VLM (each VLM has CAPTIONS_PER_MODEL images)."""
    table = {}
    for model in CAPTION_MODELS:
        path = run_root / 'captions' / f'{model}.jsonl'
        lines = 0
        if path.exists():
            identities = set()
            for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
                try:
                    row = json.loads(line)
                    if row.get('status') == 'ok':
                        identities.add((row['pair_id'], row['arm'], row['image_sha256']))
                except (ValueError, KeyError):
                    pass
            lines = len(identities)
        table[model] = dict(lines=lines, expected=CAPTIONS_PER_MODEL)
    return table


def prefetch(root, note):
    """Cache or download the three pinned CLIP surrogates inside MoLab; note(repo, state) reports each one."""
    sys.path.insert(0, str(root / 'code'))
    from huggingface_hub import snapshot_download
    from models import baseline
    for repo, (revision, files) in baseline().CLIP_SNAPSHOTS.items():
        try:
            snapshot_download(repo, revision=revision, local_files_only=True, allow_patterns=list(files))
            note(repo, 'cached')
        except Exception:
            note(repo, 'downloading')
            snapshot_download(repo, revision=revision, allow_patterns=list(files))
            note(repo, 'cached')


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


def _heldout_command(root):
    return [sys.executable, str(root / 'code' / 'heldout.py'), '--run-root', str(root / 'run'),
            '--inputs-dir', str(root / 'inputs'), '--allow-downloads']


def _caption_command(root, model):
    return [sys.executable, str(root / 'code' / 'captions.py'), '--model', model, '--run-root', str(root / 'run'),
            '--inputs-dir', str(root / 'inputs'), '--output-dir', str(root / 'run' / 'captions'),
            '--allow-downloads']


def _analyze_module():
    directory = str(Path(__file__).resolve().parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import analyze
    return analyze


def _captions_module():
    directory = str(Path(__file__).resolve().parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import captions
    return captions


def caption_packages_missing():
    """Packages stage 2a needs that are not importable. Nothing is imported or installed here."""
    return _captions_module().missing_packages()


def smoke_checks(smoke_dir):
    """Per arm: exactly SMOKE_STEPS rows, finite G, O, D; linf <= 16; the two transport arms with nonzero h norms."""
    analyze = _analyze_module()
    report = dict(arms={})
    for arm in ARMS:
        rows = analyze.read_jsonl(smoke_dir / arm / f'{SMOKE_PAIR:04d}' / 'trajectory.jsonl')
        finite = all(_finite(r.get(k)) for r in rows for k in ('G', 'O', 'D', 'linf'))
        max_linf = max((r['linf'] for r in rows), default=None)
        nonzero_h = True
        if arm in TRANSPORT_ARMS:
            nonzero_h = bool(rows) and all((r.get('transport') or {}).get('h_norm_G', 0) > 0
                                           and (r.get('transport') or {}).get('h_norm_O', 0) > 0 for r in rows)
        ok = len(rows) == SMOKE_STEPS and finite and max_linf is not None and max_linf <= EPSILON_PIXEL and nonzero_h
        report['arms'][arm] = dict(steps=len(rows), finite=finite, max_linf=max_linf, nonzero_h=nonzero_h, ok=ok)
    return report


def _finite(value):
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def run_analysis(root):
    analyze = _analyze_module()
    summary, _figures = analyze.run_analysis(root / 'run', root / 'inputs', pairs=ALL_PAIRS)
    return summary


def _keep(path):
    return path.is_file() and not path.name.endswith(RESULT_EXCLUDE_SUFFIXES) and 'hf_cache' not in path.parts


def _tree(base):
    return [path for path in sorted(base.rglob('*')) if _keep(path)] if base.exists() else []


def _light_run(run):
    """Light members under run/: metadata JSON, captions and judge scores, the final adv.png per run and the grounding
    and figure PNGs. Excludes adv_s100.png, adv_s200.png and every PNG under run/smoke."""
    members = []
    for path in _tree(run):
        parts = path.relative_to(run).parts
        if path.suffix == '.png':
            keep = parts[0] in ('grounding',) or (path.name == 'adv.png' and parts[0] != 'smoke') \
                or (len(parts) == 1 and parts[0].endswith('.png'))
        else:
            keep = path.name in LIGHT_JSON or parts[0] in LIGHT_DIRS
        if keep:
            members.append(path)
    return members


def _write_zip(root, zip_path, members, status_text):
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


def build_results_zip(root, zip_path, status_text):
    """Full zip: run/ (without weights), logs/, status/ and status.json carrying status_text."""
    members = _tree(root / 'run') + _tree(root / 'logs') + _tree(root / 'status')
    return _write_zip(root, zip_path, members, status_text)


def build_light_zip(root, zip_path, status_text):
    """Light zip for the notebook download: see _light_run, plus logs, status and status.json. No weights."""
    members = _light_run(root / 'run') + _tree(root / 'logs') + _tree(root / 'status')
    return _write_zip(root, zip_path, members, status_text)


def per_run_final(run_root):
    """The final-step row of every trajectory, without the panels (scalars only)."""
    analyze = _analyze_module()
    rows = []
    for arm in ARMS:
        for pid in ALL_PAIRS:
            trace = analyze.read_jsonl(run_root / arm / f'{pid:04d}' / 'trajectory.jsonl')
            final = next((r for r in trace if int(r.get('step', 0)) == FINAL_STEPS), None)
            if final is None:
                continue
            row = {key: value for key, value in final.items() if key not in PANEL_KEYS}
            row.update(arm=arm, pair_id=pid)
            rows.append(row)
    return rows


def _jpeg(path, max_width=900):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert('RGB')
        if image.width > max_width:
            image = image.resize((max_width, max(1, int(image.height * max_width / image.width))))
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=72)
    return buffer.getvalue()


def summary_members(root):
    """(name, bytes) for the inline summary: core members, log tails and figures as JPEG, in that order."""
    run = root / 'run'
    core, tails, figures = [], [], []

    def add(target, name, data):
        target.append((name, data))

    for name in ('summary.json', 'SUMMARY.md', 'heldout.json', 'protocol.json'):
        if (run / name).exists():
            add(core, name, (run / name).read_bytes())
    for base in ('captions', 'judge'):
        for path in sorted((run / base).glob('*.jsonl')) if (run / base).exists() else []:
            add(core, f'{base}/{path.name}', path.read_bytes())
    for path in sorted(run.glob('*.png')) if run.exists() else []:
        add(figures, f'figures/{path.stem}.jpg', _jpeg(path))
    for arm in ARMS:
        for pid in ALL_PAIRS:
            receipt = run / arm / f'{pid:04d}' / 'receipt.json'
            if receipt.exists():
                add(core, f'receipts/{arm}/{pid:04d}.json', receipt.read_bytes())
    smoke = run / 'smoke' / 'smoke_checks.json'
    if smoke.exists():
        add(core, 'smoke/smoke_checks.json', smoke.read_bytes())
    logs = root / 'logs'
    for path in sorted(logs.glob('*.log')) if logs.exists() else []:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()[-TAIL_LINES:]
        add(tails, f'logs_tail/{path.name}.txt', '\n'.join(lines).encode('utf-8'))
    return core, tails, figures


def build_summary_zip(root, zip_path, status_text, limit=SUMMARY_ZIP_LIMIT):
    """Inline summary (<= 2 MB). Figures are dropped first, then log tails, when the zip is too large; that is stated
    in the returned record and in the zip's status.json. per_run_final.json is always included."""
    core, tails, figures = summary_members(root)
    rows = per_run_final(root / 'run')
    core = core + [('per_run_final.json', (json.dumps(rows, indent=1, allow_nan=False) + '\n').encode('utf-8'))]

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
    """Start the three lanes, poll until all end, return {lane: returncode}. A lane failure does not stop the others."""
    run_root = root / 'run'
    lanes = {}
    for name, pairs in LANES.items():
        log = root / 'logs' / f'lane_{name}.log'
        command = _attack_command(root, root / 'inputs', run_root, pairs, FINAL_STEPS, f'lane_{name}')
        lanes[name] = dict(process=spawn(command, log, root), pairs=list(pairs), log=log)
    codes = {}
    checkpoint_pairs = -1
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
        complete_pairs = sum(all((run_root / arm / f'{pid:04d}' / 'receipt.json').exists()
                                 and json.loads((run_root / arm / f'{pid:04d}' / 'receipt.json').read_text()).get('status') == 'complete'
                                 for arm in ARMS) for pid in ALL_PAIRS)
        if complete_pairs > checkpoint_pairs and complete_pairs > 0:
            try:
                record = build_summary_zip(root, root / 'exp27_checkpoint.zip', status.render())
                status.write(checkpoint=dict(record, completed_pairs=complete_pairs))
                checkpoint_pairs = complete_pairs
            except Exception as exc:
                status.write(checkpoint=dict(error=f'{type(exc).__name__}: {str(exc)[:160]}'))
        if not live:
            return codes
        time.sleep(HEARTBEAT_SECONDS)


def _pipeline(root, status, prefetch_fn, spawn):
    """Prefetch, smoke gate, then the three lanes. Returns (error strings, whether the lanes ran)."""
    logs = root / 'logs'
    inputs = root / 'inputs'
    smoke_dir = root / 'run' / 'smoke'
    errors = []
    lanes_ran = False
    prefetch_state = {}

    def note(repo, state):
        prefetch_state[repo] = state
        status.write(prefetch=dict(prefetch_state))

    try:
        status.write(state='running', phase='prefetch')
        prefetch_fn(root, note)
        status.write(phase='smoke')
        command = _attack_command(root, inputs, smoke_dir, [SMOKE_PAIR], SMOKE_STEPS, 'smoke')
        rc = spawn(command, logs / 'smoke.log', root).wait()
        if rc != 0:
            raise RuntimeError(f'smoke failed rc={rc}: {_tail(logs / "smoke.log", 15)}')
        smoke = smoke_checks(smoke_dir)
        (smoke_dir / 'smoke_checks.json').write_text(json.dumps(smoke, indent=2, allow_nan=False) + '\n',
                                                     encoding='utf-8')
        if not all(v['ok'] for v in smoke['arms'].values()):
            raise RuntimeError(f'smoke checks failed: {smoke}')
        status.write(phase='lanes', smoke=smoke)
        lanes_ran = True
        codes = _run_lanes(root, status, spawn)
    except Exception:
        errors.append(traceback.format_exc()[-4000:])
        return errors, lanes_ran
    for name, code in codes.items():
        if code != 0:
            errors.append(f'lane_{name} rc={code}: {_tail(logs / f"lane_{name}.log", 20)}')
    return errors, lanes_ran


def _heldout(root, status, spawn):
    """Stage 1b, non-fatal, after all lanes. Its failure is recorded and never added to the errors."""
    try:
        status.write(phase='heldout')
        rc = spawn(_heldout_command(root), root / 'logs' / 'heldout.log', root).wait()
        path = root / 'run' / 'heldout.json'
        result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(status='missing')
        status.write(heldout=dict(returncode=rc, status=result.get('status'),
                                  models={k: v.get('status') for k, v in result.get('models', {}).items()}))
    except Exception:
        status.write(heldout=dict(status='error', detail=traceback.format_exc()[-400:]))


def _captions(root, status, spawn, missing_fn=caption_packages_missing):
    """Stage 2a, non-fatal. Missing packages are recorded as E27_MISSING_PACKAGES and stage 2a is skipped."""
    try:
        missing = list(missing_fn())
    except Exception:
        missing = ['(import check failed)']
    if missing:
        status.write(phase='captions', captions={'state': 'skipped', 'E27_MISSING_PACKAGES': missing})
        print('E27_MISSING_PACKAGES ' + ' '.join(missing) + ' (stage 2a skipped; nothing installed)', flush=True)
        return
    states = {}
    try:
        for model in CAPTION_MODELS:
            states[model] = 'running'
            status.write(phase='captions', captions=dict(states=dict(states)))
            process = spawn(_caption_command(root, model), root / 'logs' / f'captions_{model}.log', root)
            while process.poll() is None:
                status.write(phase='captions', captions=dict(states=dict(states), progress=caption_progress(root / 'run')))
                time.sleep(HEARTBEAT_SECONDS)
            states[model] = 'complete' if process.poll() == 0 else 'error'
            status.write(phase='captions', captions=dict(states=dict(states), progress=caption_progress(root / 'run'),
                                                         returncode={model: process.poll()}))
    except Exception:
        status.write(captions=dict(states=dict(states), error=traceback.format_exc()[-400:]))


def _analysis(root, status):
    """Analysis failure is recorded and does not stop the zips."""
    try:
        status.write(phase='analysis')
        summary = run_analysis(root)
        status.write(analysis=dict(verdicts={k: v.get('verdict') for k, v in summary.get('verdicts', {}).items()},
                                   provisional=summary.get('provisional')))
        return []
    except Exception:
        return ['analysis: ' + traceback.format_exc()[-2000:]]


def run(root, *, prefetch_fn, spawn, missing_fn=caption_packages_missing):
    """Whole supervisor flow. Callers pass the prefetch and process-spawn functions (fakes in tests)."""
    for name in ('logs', 'status', 'run'):
        (root / name).mkdir(parents=True, exist_ok=True)
    status = Status(root / 'status.json')
    status.write()
    heartbeat = Heartbeat(status).start()
    zip_path = root / RESULTS_ZIP
    zip_ok = light_ok = summary_ok = False
    summary_record = None
    errors = []
    try:
        errors, lanes_ran = _pipeline(root, status, prefetch_fn, spawn)
        if lanes_ran:
            _heldout(root, status, spawn)
            _captions(root, status, spawn, missing_fn)
        errors += _analysis(root, status)
        status.write(phase='zip')
        final_text = status.render(state='error' if errors else 'complete', phase='done', errors=errors[:3],
                                   results_zip=RESULTS_ZIP, summary_zip=SUMMARY_ZIP)
        try:
            build_results_zip(root, zip_path, final_text)
            zip_ok = True
        except Exception:
            errors.append('results zip: ' + traceback.format_exc()[-2000:])
        try:
            build_light_zip(root, root / LIGHT_ZIP, final_text)  # built even after a failed lane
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
    finally:
        heartbeat.stop()  # joined: no late heartbeat can alter the final status below
    state = 'error' if errors else 'complete'
    status.write(state=state, phase='done', errors=errors[:3], results_zip=RESULTS_ZIP if zip_ok else None,
                 results_light_zip=LIGHT_ZIP if light_ok else None,
                 summary_zip=SUMMARY_ZIP if summary_ok else None, summary_record=summary_record)
    return 0 if state == 'complete' else 1


def supervise(root, lock_fn, *, prefetch_fn, spawn, missing_fn=caption_packages_missing):
    """Single-instance guard, then run(). A held lock prints and returns 0 without touching status.json."""
    root.mkdir(parents=True, exist_ok=True)
    lock = take_lock(root / LOCK_NAME, lock_fn)
    if lock is None:
        print('E27_ALREADY_RUNNING ' + str(root / LOCK_NAME), flush=True)
        return 0
    try:
        return run(root, prefetch_fn=prefetch_fn, spawn=spawn, missing_fn=missing_fn)  # lock held for the run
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
        print('E27_NOT_MOLAB refusing: pretrained execution only in MoLab (linux + /marimo)', file=sys.stderr,
              flush=True)
        return 2
    import fcntl  # imported after the guard: Windows has no fcntl
    return supervise(root, lambda fd: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB),
                     prefetch_fn=prefetch, spawn=spawn_process)


if __name__ == '__main__':
    raise SystemExit(main())
