# Exp29 N1000 (pairs 500..999) detached supervisor (attack in chunks of 25 pairs with Google Drive checkpoints, then the VLM evaluation).
# It is embedded verbatim in the marimo notebook exp29_n1000_run.py (build_n1000.py keeps the copy in sync), written to
# /marimo/exp29/code_n1000/ and started there with `setsid nohup python exp29_run.py attack|eval ...`, so closing the browser does not stop it.
# Evidence labels: everything about Drive and MoLab behaviour is UNVERIFIED until the gates G1/G4 pass on MoLab.
import argparse
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp29_core as C  # noqa: E402

ZIP_MEMBER = re.compile(r'(bigscale/nips17/\d+\.png|target_images/1/\d+\.jpg)')


# ------------------------------------------------------------------------------------------------------------- drive
def open_drive(interactive=False):
    """Google Drive through gdrive_fsspec (OAuth 2.0 via pydata-google-auth). token='cache' reads the credentials cached by an earlier sign-in
    of this sandbox, so a detached process needs no browser. interactive=True forces the console flow (use_local_webserver=False): the library
    prints a Google URL, the user opens it in their own browser, signs in and pastes the code into the input box of the notebook
    (read from the installed library: GoogleDriveFileSystem.auth_kwargs, pydata_google_auth 1.9.1). UNVERIFIED on a real sign-in."""
    import gdrive_fsspec
    kwargs = dict(root_file_id=C.DRIVE_ROOT_FILE_ID, token='cache', access='full_control', use_listings_cache=False, skip_instance_cache=True)
    if interactive:
        kwargs['auth_kwargs'] = {'use_local_webserver': False}
    return C.FsspecDrive(gdrive_fsspec.GoogleDriveFileSystem(**kwargs))


def run_cmd(cmd, cwd=None, env=None, timeout=900):
    process = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    return process.returncode, C.redact_text(C.ANSI.sub('', process.stdout + process.stderr))[-3000:]


# ------------------------------------------------------------------------------------------------------------- code and data
def stage_code(cfg):
    """git clone (sparse, only src/ORERT_Attack), HEAD must be the pinned commit, every tracked file must match CODE_MANIFEST sha256."""
    result = {'ok': False, 'notes': []}
    code = cfg.code
    if not (code / '.git').exists():
        code.parent.mkdir(parents=True, exist_ok=True)
        rc, out = run_cmd(['git', 'clone', '--depth', '1', '--branch', C.BRANCH, '--filter=blob:none', '--sparse', C.REPO_URL, str(code)])
        if rc:
            result['notes'].append('git clone failed: ' + out)
            return result
    rc, out = run_cmd(['git', '-C', str(code), 'sparse-checkout', 'set', C.SPARSE_PATH])
    if rc:
        result['notes'].append('sparse-checkout failed: ' + out)
        return result
    head = run_cmd(['git', '-C', str(code), 'rev-parse', 'HEAD'])[1].strip()
    if head != C.PINNED_COMMIT:
        run_cmd(['git', '-C', str(code), 'fetch', '--depth', '1', 'origin', C.PINNED_COMMIT])
        rc, out = run_cmd(['git', '-C', str(code), 'checkout', '--detach', C.PINNED_COMMIT])
        head = run_cmd(['git', '-C', str(code), 'rev-parse', 'HEAD'])[1].strip()
    result['head'] = head
    if head != C.PINNED_COMMIT:
        result['notes'].append(f'HEAD {head} is not the pinned commit {C.PINNED_COMMIT}')
        return result
    if not C.CODE_MANIFEST:
        result['notes'].append('CODE_MANIFEST is empty (build_notebook.py did not fill it): refusing to continue')
        return result
    tracked = set(run_cmd(['git', '-C', str(code), 'ls-files', C.SPARSE_PATH])[1].split())
    bad = [rel for rel, sha in C.CODE_MANIFEST.items() if not (code / rel).is_file() or C.sha256_file(code / rel) != sha]
    extra = sorted(tracked - set(C.CODE_MANIFEST))
    result.update(files=len(C.CODE_MANIFEST), bad=bad, extra=extra, ok=not bad and not extra)
    return result


def _extract_inputs(cfg, blob, expected_sha=None):
    """Verify the inputs zip (sha256 of the whole zip, then of each member against its manifest) and unpack it under resources/images."""
    if expected_sha is not None and C.sha256_bytes(blob) != expected_sha:
        raise ValueError('inputs zip sha256 differs from the constant of this notebook')
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if archive.testzip() is not None:
            raise ValueError('inputs zip CRC failure')
        manifest = json.loads(archive.read('manifest.json'))
        written = 0
        for name, row in manifest['files'].items():
            if not ZIP_MEMBER.fullmatch(name):
                raise ValueError(f'unexpected member {name!r}')
            data = archive.read(name)
            if C.sha256_bytes(data) != row['sha256'] or len(data) != row['bytes']:
                raise ValueError(f'member sha256/size mismatch {name}')
            target = C.safe(cfg, cfg.images_root / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            written += 1
    sources = sorted(int(m.group(1)) for n in manifest['files'] for m in [re.fullmatch(r'bigscale/nips17/(\d+)\.png', n)] if m)
    targets = sorted(int(m.group(1)) for n in manifest['files'] for m in [re.fullmatch(r'target_images/1/(\d+)\.jpg', n)] if m)
    expected = list(range(C.RANGE_START, C.RANGE_END))
    if sources != expected or targets != expected:
        raise ValueError('the zip does not hold exactly the pairs 500..999 (sources and targets)')
    return {'ok': True, 'written': written, 'pairs': len(sources)}


def stage_data_from_drive(cfg, drive):
    blob = drive.read(f'{C.DRIVE_BASE}/inputs/{C.INPUTS_ZIP_NAME}')
    return _extract_inputs(cfg, blob, C.INPUTS_ZIP_SHA256)


def stage_data_from_parts(cfg, parts_dir):
    """Fallback: parts <= 2 MiB uploaded with the widget, PARTS_MANIFEST.json lists {name: sha256} and the sha256 of the whole zip."""
    parts_dir = Path(parts_dir)
    manifest = json.loads((parts_dir / 'PARTS_MANIFEST.json').read_text())
    blob = b''
    for name in manifest['parts']:
        data = (parts_dir / name).read_bytes()
        if C.sha256_bytes(data) != manifest['parts'][name]:
            raise ValueError(f'part {name} sha256 mismatch')
        blob += data
    if C.sha256_bytes(blob) != manifest['zip_sha256']:
        raise ValueError('assembled zip sha256 differs from PARTS_MANIFEST.json')
    return _extract_inputs(cfg, blob, C.INPUTS_ZIP_SHA256)


def inputs_ready(cfg):
    pairs = range(C.RANGE_START, C.RANGE_END)
    miss = [p for p in pairs if not (cfg.images_root / 'bigscale' / 'nips17' / f'{p}.png').is_file()
            or not (cfg.images_root / 'target_images' / '1' / f'{p}.jpg').is_file()]
    return {'ok': not miss, 'missing': miss[:10], 'n_missing': len(miss)}


# ------------------------------------------------------------------------------------------------------------- status
class Status:
    def __init__(self, cfg, name, session):
        self.cfg, self.path, self.data = cfg, cfg.state / f'{name}_status.json', {'session': session, 'lane': cfg.lane, 'state': 'starting'}
        self.lock = threading.Lock()

    def update(self, **kw):
        with self.lock:
            self.data.update(kw)
            self.data['updated_utc'] = C.utc_now()
            C.write_json(self.cfg, self.path, self.data)


def child_env(cfg, extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'ERT_ALLOW_NON_MOLAB')}
    env.update({'HF_HOME': str(cfg.cache), 'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    env.update(extra or {})
    return env


def terminate(process, wait=30):
    """SIGTERM then SIGKILL of a child that WE started (own process group)."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except Exception:
        process.terminate()
    try:
        process.wait(wait)
    except Exception:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            process.kill()


# ------------------------------------------------------------------------------------------------------------- attack supervisor
def attack_main(args, cli=None):
    """Chunked attack. `cli` (tests) replaces [python, -u, script]. Returns the final status dict."""
    cfg = C.make_cfg(args.base, args.lane, test=args.test)
    if args.pair_start is not None:
        cfg.pair_start, cfg.pair_end = args.pair_start, args.pair_end
    if not cfg.attack_allowed:
        raise SystemExit('this lane does not run the attack')
    for directory in (cfg.out, cfg.state, cfg.logs, cfg.queue):
        C.safe(cfg, directory).mkdir(parents=True, exist_ok=True)
    clock = time.time
    t0 = args.t0 if args.t0 else C.sandbox_t0()[0]
    if t0 is None:
        raise SystemExit('cannot read /proc: no deadline clock, refusing to run')
    status = Status(cfg, 'attack', args.session)
    drive = open_drive() if args.drive_factory is None else args.drive_factory()
    uploader = C.Uploader(drive, cfg.queue, log=lambda text: _log(cfg, text))
    thread = C.UploaderThread(uploader, interval=3.0)
    thread.start()
    pairs_range = set(range(cfg.pair_start, cfg.pair_end))
    png_dir = cfg.out / 'img' / 'nips17'
    drive_dir = C.attack_drive_dir(cfg)
    restored = C.restore_from_drive(drive, cfg.drive_base, pairs_range, png_dir, dir_prefixes=(f'attack_{cfg.key}',))
    trusted = set(restored['done'])
    acked_pairs = set(restored['done'])
    mirrored = set(restored['done'])
    moved = C.quarantine_invalid(cfg, cfg.out, pairs_range)
    status.update(state='running', range=[cfg.pair_start, cfg.pair_end], restored=len(restored['done']), rejected=len(restored['rejected']),
                  conflicts=len(restored['conflicts']), quarantined=moved, t0_utc=C.utc_now(t0), drive_dir=drive_dir)
    chunks = C.chunk_grid(cfg.pair_start, cfg.pair_end, cfg.chunk_size)
    started = {'chunks_acked': 0}
    last_beat = [clock()]
    failure = None

    def refresh_acks():
        for ack in uploader.acked():
            if ack.get('kind') == 'chunk':
                acked_pairs.update(ack.get('pairs', []))
            elif ack.get('kind') == 'pair':
                acked_pairs.update(ack.get('pairs', []))

    def beat(extra=None):
        refresh_acks()
        stats = uploader.stats()
        status.update(done_local=len(trusted), acked_pairs=len(acked_pairs), upload=stats, phase=C.deadline_phase(clock(), t0),
                      age_h=round((clock() - t0) / 3600, 3), **(extra or {}))
        if clock() - last_beat[0] > 1800:
            last_beat[0] = clock()
            blob = json.dumps(status.data, sort_keys=True, indent=1).encode()
            uploader.enqueue('aux', f'{cfg.drive_base}/sessions/{args.session}', f'heartbeat_{int(clock())}.json', blob)
        return stats

    for chunk in chunks:
        kk, a, b = chunk['kk'], chunk['a'], chunk['b']
        pending = C.pending_in_chunk(chunk, trusted)
        if not pending:
            continue
        # wait for the backpressure rule, the deadline phase and the admission control
        while True:
            beat()
            phase = C.deadline_phase(clock(), t0)
            if phase != 'run' and not args.ignore_deadline:
                status.update(state='draining', note=f'phase {phase}: no new chunk')
                failure = failure or 'deadline'
                break
            if uploader.stats()['paused_storage']:
                status.update(state='PAUSED_STORAGE', note='Drive upload failing for 10 minutes; retries continue; no new chunk')
                time.sleep(10)
                continue
            if not uploader.can_start_chunk(kk):
                status.update(state='waiting_ack', note=f'chunk {kk}: waiting for older chunks to be ACKed')
                time.sleep(5)
                continue
            break
        if failure:
            break
        admit = len(pending) if args.ignore_deadline else C.admit_pairs(clock(), t0, len(pending), args.sec_per_pair)
        if admit <= 0:
            status.update(state='draining', note='no pair fits before 10h30')
            failure = 'deadline'
            break
        run_end = pending[admit - 1] + 1
        log_path = cfg.logs / f'chunk_{kk:02d}_{int(clock())}.log'
        command = (cli or [cfg.python, '-u', cfg.attack_script]) + ['--pair_start', str(a), '--pair_end', str(run_end), '--allow_downloads',
                                                                   '--output', str(cfg.out)]
        if args.steps:
            command += ['--steps', str(args.steps), '--log_every', '1']
        attempts = 0
        while True:
            attempts += 1
            watcher = C.LogWatcher(log_path)
            with open(log_path, 'ab') as log:
                process = subprocess.Popen(command, cwd=cfg.attack, env=child_env(cfg), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status.update(state='attacking', chunk=kk, chunk_pairs=[a, run_end - 1], pid=process.pid, attempt=attempts, log=str(log_path))
            aborted = None
            while process.poll() is None:
                time.sleep(args.poll)
                for level, text in watcher.poll():
                    if level == 'ABORT':
                        aborted = text
                        terminate(process)
                        break
                    status.update(last_alert=text)
                if aborted:
                    break
                for pair in range(a, run_end):                  # per-pair mirror of every finished, valid PNG
                    path = png_dir / f'{pair}.png'
                    if pair not in mirrored and pair in watcher.pairs and watcher.pairs[pair].get('done') and path.is_file():
                        data = path.read_bytes()
                        if C.png_info(data)['valid'] and not args.no_pair_mirror:
                            mirrored.add(pair)
                            uploader.enqueue('pair', f'{drive_dir}/pair', f'{pair}.png', data, {'pairs': [pair], 'lane': cfg.lane})
                phase = C.deadline_phase(clock(), t0)
                if phase in ('term', 'exit') and not args.ignore_deadline:
                    status.update(state='terminating', note='11h00: stopping our attack process and checkpointing finished pairs')
                    terminate(process)
                    failure = 'deadline'
                    break
                last = watcher.pairs.get(watcher.current[0], {}) if watcher.current[0] is not None else {}
                beat({'current_pair': watcher.current[0], 'current_step': watcher.current[1], 'pair_d_first': last.get('d_first'),
                      'pair_d_last': last.get('d_last'), 'median_sec_per_pair': watcher.median_sec(), 'events': watcher.events[-5:]})
            watcher.poll()
            rc = process.poll()
            for pair, row in watcher.pairs.items():
                if row.get('done') and (png_dir / f'{pair}.png').is_file():
                    path_ok = C.png_info(png_dir / f'{pair}.png')['valid'] and row['quantized_linf'] <= 16.0
                    if path_ok and pair in range(a, run_end):
                        trusted.add(pair)
            if aborted or (rc not in (0, None) and not failure):
                reason = aborted or f'attack process exit code {rc}'
                C.quarantine_invalid(cfg, cfg.out, range(a, run_end))
                if not aborted and attempts < 2:
                    status.update(state='retry', note=f'{reason}; retrying the chunk once')
                    continue
                failure = failure or f'{kk}: {reason}'
                status.update(state='FAILED', error=reason)
            break
        # checkpoint: every valid trusted PNG of the chunk (also after a failure or a deadline stop)
        have = {p: (png_dir / f'{p}.png').read_bytes() for p in range(a, b) if p in trusted and (png_dir / f'{p}.png').is_file()
                and C.png_info(png_dir / f'{p}.png')['valid']}
        if have:
            complete = len(have) == b - a
            info = {p: {k: v for k, v in watcher.pairs.get(p, {}).items() if k in ('d_first', 'd_last', 'd_final', 'linf', 'quantized_linf', 'sec')}
                    for p in have}
            log_text = C.redact_text(C.tail_text(log_path, lines=400, max_bytes=400000))
            name = C.chunk_base_name(kk, a, b) + ('' if complete else f'_part{int(clock())}') + '.zip'
            blob, manifest = C.build_chunk_zip(kk, a, b, have, {f'logs/{log_path.name}': log_text.encode()},
                                              {'session': args.session, 'lane': cfg.lane, 'commit': C.PINNED_COMMIT, 'command': ' '.join(command),
                                               'pair_info': info, 'complete': complete, 'steps': args.steps or 300})
            uploader.enqueue('chunk', drive_dir, name, blob, {'kk': kk, 'pairs': sorted(have), 'lane': cfg.lane, 'session': args.session})
            started['chunks_acked'] += 1
        beat()
        if failure:
            break
        if args.stop_after_chunks and started['chunks_acked'] >= args.stop_after_chunks:
            # G4: drain this chunk's upload, then stop as if the sandbox disappeared
            deadline = clock() + 600
            while uploader.stats()['queued'] and clock() < deadline:
                beat()
                time.sleep(2)
            failure = 'stop_after_chunks'
            break
    # drain every upload, then the final status
    end_by = clock() + (args.drain_sec if not args.ignore_deadline else 900)
    while uploader.stats()['queued'] and clock() < end_by:
        beat()
        time.sleep(3)
    beat()
    final_state = 'DONE' if failure is None and len(trusted) == len(pairs_range) else ('STOPPED' if failure in ('deadline', 'stop_after_chunks') else 'FAILED')
    stats = uploader.stats()
    thread.stop()
    status.update(state=final_state, error=failure, upload=stats, finished_utc=C.utc_now())
    return status.data


def _log(cfg, text):
    try:
        with open(C.safe(cfg, cfg.logs / 'supervisor.log'), 'a', encoding='utf-8') as stream:
            stream.write(f'{C.utc_now()} {C.redact_text(text)}\n')
    except Exception:
        pass


# ------------------------------------------------------------------------------------------------------------- evaluation
EVAL_FILES = ('descriptions_src_tgt/target_{m}.jsonl', 'description/adversarial_{m}.jsonl', 'description/scores_{m}.jsonl',
              'description/scores_{m}.txt', 'description/gpt54_preflight.json')


def count_lines(path):
    try:
        with open(path, 'rb') as stream:
            return sum(1 for line in stream if line.strip())
    except OSError:
        return 0


def eval_counts(eval_in, model):
    root = Path(eval_in)
    return {'target': count_lines(root / f'descriptions_src_tgt/target_{model}.jsonl'),
            'adv': count_lines(root / f'description/adversarial_{model}.jsonl'),
            'scores': count_lines(root / f'description/scores_{model}.jsonl')}


def eval_snapshot(eval_in, model, extra_logs=()):
    files = {}
    for pattern in EVAL_FILES:
        rel = pattern.format(m=model)
        path = Path(eval_in) / rel
        if path.is_file():
            files[rel] = path.read_bytes()
    for path in extra_logs:
        if Path(path).is_file():
            files[f'logs/{Path(path).name}'] = C.redact_text(C.tail_text(path, lines=300, max_bytes=300000)).encode()
    return files


def build_eval_zip(model, seq, files, meta):
    for name, data in files.items():
        if C.has_secret(data):
            raise ValueError(f'secret-like text in {name}: not uploading')
    manifest = {'schema': 'exp29-eval-v1', 'model': model, 'seq': seq, 'created_utc': C.utc_now(),
                'files': {n: {'sha256': C.sha256_bytes(d), 'bytes': len(d)} for n, d in sorted(files.items())}, **meta}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name, (2026, 12, 19, 0, 0, 0)), files[name])
        archive.writestr(zipfile.ZipInfo('manifest.json', (2026, 12, 19, 0, 0, 0)), json.dumps(manifest, indent=1, sort_keys=True))
    return buffer.getvalue(), manifest


def restore_eval(drive, base, eval_in):
    """Latest ACKed eval zip per model (highest seq whose object sha256 equals its ack) is unpacked into eval_in."""
    best = {}
    for name in sorted(set(drive.ls(f'{base}/eval'))):
        if not name.endswith('.ack.json'):
            continue
        try:
            ack = json.loads(drive.read(f'{base}/eval/{name}'))
            if ack.get('kind') != 'eval':
                continue
            blob = drive.read(f'{ack["dest"]}/{ack["name"]}')
            if C.sha256_bytes(blob) != ack['sha256']:
                continue
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                manifest = json.loads(archive.read('manifest.json'))
                members = {n: archive.read(n) for n in manifest['files']}
            if any(C.sha256_bytes(d) != manifest['files'][n]['sha256'] for n, d in members.items()):
                continue
        except Exception:
            continue
        model = manifest['model']
        if model not in best or manifest['seq'] > best[model][0]:
            best[model] = (manifest['seq'], members)
    for model, (seq, members) in best.items():
        for rel, data in members.items():
            if rel.startswith(('description/', 'descriptions_src_tgt/')) and '..' not in rel:
                target = Path(eval_in) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or count_lines(target) < data.count(b'\n'):
                    target.write_bytes(data)
    return {m: seq for m, (seq, _) in best.items()}


def summarize_scores(eval_in, models, pairs):
    rows, summary = [], {}
    for model in models:
        scores = {}
        score_path = Path(eval_in) / f'description/scores_{model}.jsonl'
        if score_path.exists():
            with open(score_path, encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    scores[record['filename']] = record['score']
        values = [scores[f'{p}.png'] for p in pairs if f'{p}.png' in scores]
        summary[model] = {'n': len(values), 'mean': (sum(values) / len(values)) if values else None,
                          'asr_0.5': (sum(v >= 0.5 for v in values) / len(values)) if values else None,
                          'asr_0.7': (sum(v >= 0.7 for v in values) / len(values)) if values else None}
        rows += [(p, model, scores[f'{p}.png']) for p in pairs if f'{p}.png' in scores]
    return summary, rows


def pip_freeze(cfg):
    """Installed distributions {normalised name: version}. importlib.metadata, because `pip freeze` skips packages installed from a VCS URL
    (the MoLab fork of gdrive-fsspec) and so reported them as missing."""
    code = ("import importlib.metadata as m, json; print('PKGJSON ' + json.dumps({(d.metadata['Name'] or '').lower().replace('_', '-'): d.version "
            "for d in m.distributions() if d.metadata['Name']}))")
    process = subprocess.run([cfg.python, '-W', 'ignore', '-c', code], capture_output=True, text=True, timeout=300)
    for line in reversed(process.stdout.splitlines()):          # stdout only: warnings on stderr must not break the parse
        if line.startswith('PKGJSON '):
            return json.loads(line[len('PKGJSON '):])
    return {}


def ensure_eval_packages(cfg):
    """Install bitsandbytes/accelerate/sentencepiece with --no-deps (user-approved, as in the Exp27 receipt); abort if torch, transformers or numpy changed."""
    before = pip_freeze(cfg)
    if not before.get('torch'):
        return {'ok': False, 'installed': [], 'error': 'could not read the installed packages (torch missing from the listing); refusing to install blindly'}
    need = [f'{n}=={v}' for n, v in C.EVAL_PACKAGES.items() if before.get(n) != v]
    if need:
        rc, out = run_cmd([cfg.python, '-m', 'pip', 'install', '--no-deps', *need], timeout=1500)
        if rc:
            return {'ok': False, 'installed': need, 'error': out[-600:]}
    after = pip_freeze(cfg)
    changed = {k: (before.get(k), after.get(k)) for k in ('torch', 'transformers', 'numpy') if before.get(k) != after.get(k)}
    return {'ok': not changed, 'installed': need, 'changed': changed}


def eval_main(args, cli_caption=None, cli_judge=None):
    """Caption with the four VLMs (local ones one after another, gpt54 in parallel), judge each model as soon as its captions are complete,
    checkpoint to Drive every 25 new records / 10 minutes / stage end. Flags and the key only reach the child that needs them."""
    cfg = C.make_cfg(args.base, 'EVAL', test=args.test)
    source = C.make_cfg(args.base, args.code_lane)                 # the lane directory whose clone and images this evaluation uses
    cfg.code, cfg.attack, cfg.images_root = source.code, source.attack, source.images_root
    if args.eval_in:
        cfg.eval_in = Path(args.eval_in)
    for directory in (cfg.eval_in, cfg.state, cfg.logs, cfg.queue):
        C.safe(cfg, directory).mkdir(parents=True, exist_ok=True)
    approval = C.read_json(cfg.state / 'eval_approved.json') if not args.approval_file else C.read_json(args.approval_file)
    if not approval or approval.get('user_clicked_start') is not True:
        raise SystemExit('the Start eval button has not been pressed: refusing to set the API approval flags')
    t0 = args.t0 if args.t0 else C.sandbox_t0()[0]
    status = Status(cfg, 'eval', args.session)
    drive = open_drive() if args.drive_factory is None else args.drive_factory()
    uploader = C.Uploader(drive, cfg.queue, log=lambda text: _log(cfg, text))
    thread = C.UploaderThread(uploader, interval=3.0)
    thread.start()
    clock = time.time
    pairs = list(range(args.pair_start, args.pair_end))
    key, source = C.read_env_key([p for p in args.env_files.split(os.pathsep) if p])
    status.update(state='starting', key_present=bool(key), key_source=source)
    models = [m for m in args.models.split(',') if m]
    if models and not key:
        status.update(state='FAILED', error='OPENAI_API_KEY is not set (judge and gpt54 need it): add it to the notebook .env, then start again')
        thread.stop()
        return status.data
    png_dir = cfg.eval_in / 'img' / 'nips17'
    if not args.skip_restore:
        restored = C.restore_from_drive(drive, cfg.drive_base, set(pairs), png_dir, dir_prefixes=('attack_',)) if not args.test_png else {'done': set(pairs)}
        missing = [p for p in pairs if p not in restored['done']]
        if missing and not args.allow_partial:
            status.update(state='FAILED', error=f'{len(missing)} adversarial PNGs are not verified on Drive (first {missing[:5]}): finish the attack first')
            thread.stop()
            return status.data
        status.update(restored_png=len(restored['done']), restored_eval=restore_eval(drive, cfg.drive_base, cfg.eval_in))
    if not args.skip_install and any(m != 'gpt54' for m in models):
        pkg = ensure_eval_packages(cfg)
        status.update(packages=pkg)
        if not pkg['ok']:
            status.update(state='FAILED', error='package install failed or changed torch/transformers/numpy')
            thread.stop()
            return status.data
    base_cmd = (cli_caption or [cfg.python, '-u', cfg.blackbox_script])
    judge_cmd = (cli_judge or [cfg.python, '-u', cfg.judge_script])
    common = ['--output', str(cfg.eval_in), '--des_path_src_tgt', str(cfg.eval_in / 'descriptions_src_tgt')]
    state = {m: {'stage': 'waiting', 'rc': None} for m in models}
    lock = threading.Lock()
    children = []
    stop = threading.Event()
    seq = {m: 0 for m in models}
    last_up = {m: {'adv': 0, 'scores': 0, 't': clock()} for m in models}

    def snapshot(model, force=False):
        counts = eval_counts(cfg.eval_in, model)
        last = last_up[model]
        if force or counts['adv'] >= last['adv'] + 25 or counts['scores'] >= last['scores'] + 25 or clock() - last['t'] > 600:
            files = eval_snapshot(cfg.eval_in, model, [cfg.logs / f'eval_{model}_caption.log', cfg.logs / f'eval_{model}_judge.log'])
            if not files:
                return
            seq[model] += 1
            blob, manifest = build_eval_zip(model, seq[model], files, {'session': args.session, 'counts': counts})
            uploader.enqueue('eval', f'{cfg.drive_base}/eval', f'eval_{model}_{seq[model]:03d}.zip', blob, {'model': model, 'session': args.session})
            last.update(adv=counts['adv'], scores=counts['scores'], t=clock())

    def run_stage(model, kind, command, extra_env):
        log_path = cfg.logs / f'eval_{model}_{kind}.log'
        for attempt in (1, 2):
            with open(log_path, 'ab') as log:
                process = subprocess.Popen(command, cwd=cfg.attack, env=child_env(cfg, extra_env), stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
            with lock:
                children.append(process)
                state[model].update(stage=kind, pid=process.pid, attempt=attempt)
            while process.poll() is None:
                time.sleep(args.poll)
                snapshot(model)
                if stop.is_set() or (t0 and C.deadline_phase(clock(), t0) in ('term', 'exit')):
                    terminate(process)
                    stop.set()
                    break
            rc = process.poll()
            snapshot(model, force=True)
            if rc == 0 or stop.is_set():
                break
            if rc != 5:                       # 3/4 missing approval or key, 6 file/pixel error, preflight failed: never retried, never substituted
                break
        with lock:
            state[model].update(stage=f'{kind}_done', rc=rc)
        return rc

    def pipeline(model_list):
        for model in model_list:
            if stop.is_set():
                return
            env = {'ERT_API_CAPTION_APPROVED': '1', 'OPENAI_API_KEY': key} if model == 'gpt54' else {}
            cmd = base_cmd + common + ['--model_name', model] + ([] if model == 'gpt54' else ['--allow_downloads'])
            rc = run_stage(model, 'caption', cmd, env)
            if rc != 0 or stop.is_set():
                continue
            counts = eval_counts(cfg.eval_in, model)
            if counts['target'] < len(pairs) or counts['adv'] < len(pairs):
                with lock:
                    state[model].update(stage='caption_incomplete', note=str(counts))
                continue
            threading.Thread(target=run_stage, args=(model, 'judge', judge_cmd + common + ['--model_name', model],
                                                     {'E27_JUDGE_APPROVED': '1', 'OPENAI_API_KEY': key}), daemon=True,
                             name=f'judge_{model}').start()

    local = [m for m in models if m != 'gpt54']
    workers = [threading.Thread(target=pipeline, args=(local,), name='local_vlms'),
               threading.Thread(target=pipeline, args=(['gpt54'] if 'gpt54' in models else [],), name='gpt54')]
    for worker in workers:
        worker.start()
    while any(w.is_alive() for w in workers) or any(t.name.startswith('judge_') and t.is_alive() for t in threading.enumerate()):
        time.sleep(args.poll)
        with lock:
            snap = {m: dict(v) for m, v in state.items()}
        status.update(state='evaluating', models={m: {**snap[m], **eval_counts(cfg.eval_in, m)} for m in models}, upload=uploader.stats(),
                      phase=C.deadline_phase(clock(), t0) if t0 else None)
    end_by = clock() + 900
    while uploader.stats()['queued'] and clock() < end_by:
        time.sleep(2)
    summary, rows = summarize_scores(cfg.eval_in, models, pairs)
    ok = all(eval_counts(cfg.eval_in, m)['scores'] >= len(pairs) and state[m].get('rc') == 0 for m in models)
    final = {'summary': summary, 'models': models, 'n_pairs': len(pairs), 'judge': C.JUDGE_MODEL, 'utc': C.utc_now()}
    csv = 'pair,model,score\n' + ''.join(f'{p},{m},{s:.4f}\n' for p, m, s in rows)
    uploader.enqueue('aux', f'{cfg.drive_base}/final', f'SUMMARY_{int(clock())}.json', json.dumps(final, indent=1, sort_keys=True).encode())
    uploader.enqueue('aux', f'{cfg.drive_base}/final', f'per_pair_scores_{int(clock())}.csv', csv.encode())
    end_by = clock() + 600
    while uploader.stats()['queued'] and clock() < end_by:
        time.sleep(2)
    thread.stop()
    status.update(state='DONE' if ok else 'INCOMPLETE', summary=summary, upload=uploader.stats(), finished_utc=C.utc_now())
    return status.data


# ------------------------------------------------------------------------------------------------------------- probe, G4 and launching
def probe_main(args):
    """G1 from a detached process: write/readback a real PNG zip on Drive (and prove that a process without the kernel can authenticate)."""
    result = C.drive_probe(open_drive(), args.session, 'detached')
    print(json.dumps(result))
    return {'state': 'DONE' if result['ok'] else 'FAILED', 'error': result.get('error')}


def g4_main(args, cli=None):
    """Checkpoint round trip with the real CLI, 3 steps, pairs 500..503, chunk size 2, namespace Exp29_N1000/_g4test: run until the first
    chunk is ACKed, wipe the local output (as a MoLab reclaim would), run again: the two ACKed pairs must be restored byte-identically
    and only 202..203 may be attacked."""
    import copy
    cfg = C.make_cfg(args.base, args.lane, test=True)
    first = copy.copy(args)
    first.test, first.pair_start, first.pair_end, first.steps, first.stop_after_chunks, first.ignore_deadline = True, 500, 504, 3, 1, True
    first.session = args.session + '_g4a'
    r1 = attack_main(first, cli)
    png = cfg.out / 'img' / 'nips17'
    before = {p: C.sha256_file(png / f'{p}.png') for p in (500, 501) if (png / f'{p}.png').is_file()}
    import shutil
    shutil.rmtree(C.safe(cfg, cfg.out))
    second = copy.copy(first)
    second.stop_after_chunks, second.session = 0, args.session + '_g4b'
    r2 = attack_main(second, cli)
    after = {p: C.sha256_file(png / f'{p}.png') for p in (500, 501, 502, 503) if (png / f'{p}.png').is_file()}
    report = {'first_state': r1.get('state'), 'second_state': r2.get('state'), 'restored_in_second': r2.get('restored'),
              'same_sha_for_acked_pairs': all(before.get(p) == after.get(p) for p in (500, 501)) and len(before) == 2,
              'all_four_present': sorted(after) == [500, 501, 502, 503], 'acked_pairs_second': r2.get('acked_pairs')}
    report['ok'] = bool(report['same_sha_for_acked_pairs'] and report['all_four_present'] and r2.get('restored') == 2
                        and r2.get('state') == 'DONE' and (r2.get('acked_pairs') or 0) >= 4)
    C.write_json(cfg, cfg.state / 'g4_report.json', report)
    print(json.dumps(report))
    return {'state': 'DONE' if report['ok'] else 'FAILED', 'error': None if report['ok'] else 'G4 failed'}


def launch_detached(cfg, mode, extra, session, log_name=None):
    """Start `exp29_run.py <mode>` in its own session so that closing the browser does not stop it. One per mode and lane."""
    alive = supervisor_alive(cfg, mode)
    if alive:
        return {'launched': False, 'reason': 'already running', 'pid': alive}
    log = C.safe(cfg, cfg.logs / (log_name or f'{mode}_supervisor.out'))
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [cfg.python, '-u', str(cfg.code_n500 / 'exp29_run.py'), mode, '--base', str(cfg.base), '--lane', cfg.lane if cfg.lane in ('A', 'B', 'C', 'D', 'SINGLE') else 'SINGLE',
               '--session', session] + list(extra)
    with open(log, 'ab') as stream:
        process = subprocess.Popen(command, cwd=cfg.root, env=child_env(cfg), stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
    C.write_json(cfg, cfg.state / f'{mode}_pid.json', {'pid': process.pid, 'start': C.proc_start(process.pid), 'session': session, 'utc': C.utc_now()})
    return {'launched': True, 'pid': process.pid}


def supervisor_alive(cfg, mode):
    row = C.read_json(cfg.state / f'{mode}_pid.json')
    if row and C.pid_alive(row['pid'], row.get('start')):
        return row['pid']
    return None


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['attack', 'eval', 'probe', 'g4'])
    parser.add_argument('--base', default='/marimo')
    parser.add_argument('--lane', default='SINGLE', choices=['A', 'B', 'C', 'D', 'SINGLE'])
    parser.add_argument('--session', default='s' + time.strftime('%Y%m%dT%H%M%S'))
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--pair_start', type=int, default=None)
    parser.add_argument('--pair_end', type=int, default=None)
    parser.add_argument('--stop_after_chunks', type=int, default=0)
    parser.add_argument('--sec_per_pair', type=float, default=C.SEC_PER_PAIR_PRIOR)
    parser.add_argument('--drain_sec', type=float, default=1800)
    parser.add_argument('--poll', type=float, default=5.0)
    parser.add_argument('--t0', type=float, default=None)
    parser.add_argument('--ignore_deadline', action='store_true')
    parser.add_argument('--no_pair_mirror', action='store_true')
    parser.add_argument('--models', default=','.join(C.VLM_ALL))
    parser.add_argument('--eval_in', default=None)
    parser.add_argument('--code_lane', default='SINGLE', choices=['A', 'B', 'C', 'D', 'SINGLE'])
    parser.add_argument('--approval_file', default=None)
    parser.add_argument('--env_files', default='')
    parser.add_argument('--allow_partial', action='store_true')
    parser.add_argument('--skip_restore', action='store_true')
    parser.add_argument('--skip_install', action='store_true')
    parser.add_argument('--test_png', action='store_true')
    parser.set_defaults(drive_factory=None)
    return parser


if __name__ == '__main__':
    parsed = get_parser().parse_args()
    if parsed.mode == 'attack':
        result = attack_main(parsed)
    elif parsed.mode == 'probe':
        result = probe_main(parsed)
    elif parsed.mode == 'g4':
        result = g4_main(parsed)
    else:
        parsed.pair_start = C.RANGE_START if parsed.pair_start is None else parsed.pair_start
        parsed.pair_end = C.RANGE_END if parsed.pair_end is None else parsed.pair_end
        result = eval_main(parsed)
    print(json.dumps({k: v for k, v in result.items() if k in ('state', 'error', 'done_local', 'acked_pairs')}))
    sys.exit(0 if result.get('state') in ('DONE', 'STOPPED') else 1)
