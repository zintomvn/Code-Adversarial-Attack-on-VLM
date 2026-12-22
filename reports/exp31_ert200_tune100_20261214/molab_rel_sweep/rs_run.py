# Exp31 lambda_rel / rel_cost sweep: detached supervisor. `python -u rs_run.py attack --lane A` or `... eval`.
# The attack is src/ORERT_Attack itself (run_attack); this file only schedules it, records receipts and copies to Drive.
import argparse
import base64
import contextlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rs_core as C  # noqa: E402


def log(text):
    print(f'[{C.utc_now()}] {C.redact(str(text))}', flush=True)


def run_cmd(cmd, cwd=None, timeout=900):
    process = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return process.returncode, C.redact(process.stdout + process.stderr)[-3000:]


def stage_code(cfg):
    """Sparse clone of src/ORERT_Attack at the pinned commit; every file must match the sha256 of the assets manifest."""
    manifest = C.assets_manifest(cfg)
    code = cfg.code
    if not (code / '.git').exists():
        code.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(code, ignore_errors=True)
        rc, out = run_cmd(['git', 'clone', '--depth', '1', '--branch', C.BRANCH, '--filter=blob:none', '--sparse', C.REPO_URL, str(code)])
        if rc:
            raise RuntimeError('git clone failed: ' + out)
    rc, out = run_cmd(['git', '-C', str(code), 'sparse-checkout', 'set', C.SPARSE_PATH])
    if rc:
        raise RuntimeError('sparse-checkout failed: ' + out)
    head = run_cmd(['git', '-C', str(code), 'rev-parse', 'HEAD'])[1].strip()
    if head != manifest['commit']:
        run_cmd(['git', '-C', str(code), 'fetch', '--depth', '1', 'origin', manifest['commit']])
        run_cmd(['git', '-C', str(code), 'checkout', '--detach', manifest['commit']])
        head = run_cmd(['git', '-C', str(code), 'rev-parse', 'HEAD'])[1].strip()
    if head != manifest['commit']:
        raise RuntimeError(f'HEAD {head} is not the pinned commit {manifest["commit"]}')
    bad = [rel for rel, sha in manifest['code'].items() if not (code / rel).is_file() or C.sha256_file(code / rel) != sha]
    if bad:
        raise RuntimeError(f'files differ from the pinned commit: {bad[:5]}')
    return {'commit': head, 'files': len(manifest['code'])}


def environment():
    info = {'python': platform.python_version()}
    try:
        import numpy
        import torch
        import torchvision
        import transformers
        info.update(torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__,
                    numpy=numpy.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as error:
        info['error'] = f'{type(error).__name__}: {error}'
    return info


# ------------------------------------------------------------------------------------------------------------- attack engine
class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


class OrertEngine:
    """src/ORERT_Attack in this process. The three surrogates are built once and reused by run_attack."""

    def __init__(self, cfg):
        sys.path.insert(0, str(cfg.attack))
        import generate_adversarial_examples_ERT as gen
        build, cache = gen.build_clip_models, {}

        def cached(args):
            key = (args.lam, tuple(args.clip_backbone), args.ensemble, args.device)
            if key not in cache:
                log(f'loading surrogates {key} (first time may download inside MoLab)')
                cache[key] = build(args)
            return cache[key]

        gen.build_clip_models = cached
        gen.set_seed(C.FIXED['seed'])
        self.gen = gen

    def run(self, argv, capture):
        args = self.gen.get_args(argv)
        with contextlib.redirect_stdout(Tee(sys.stdout, capture)):
            self.gen.run_attack(args)
        return dict(vars(args))


def run_task(engine, cfg, config, pair, steps, root, meta):
    """One pair of one config -> PNG, trace.jsonl and receipt.json under root/<config>/."""
    paths = C.task_paths(root, config, pair)
    for stale in (paths.png, paths.receipt, paths.ack):   # run_attack skips an existing PNG: a partial one must go
        if stale.exists():
            stale.unlink()
    capture, started = io.StringIO(), time.time()
    args = engine.run(C.build_argv(config, pair, steps, cfg, Path(root) / config), capture)
    elapsed = time.time() - started
    trace, final = C.parse_lines(capture.getvalue())
    if final is None or not paths.png.is_file():
        raise RuntimeError(f'{config} pair {pair}: no final line or no PNG')
    if not math.isfinite(final['D']) or final['linf'] > C.FIXED['epsilon'] + 1e-6 or final['quantized_linf'] > C.FIXED['epsilon']:
        raise RuntimeError(f'{config} pair {pair}: invalid result {final}')
    flags = {k: args.get(k) for k in [*C.FIXED, *C.FIXED_LISTS, 'lambda_rel', 'rel_cost', 'steps', 'ensemble']}
    expected = {**C.FIXED, **C.FIXED_LISTS, **C.CONFIGS[config], 'steps': steps, 'ensemble': True}
    if flags != expected:
        raise RuntimeError(f'{config}: parsed flags differ from the plan: {flags}')
    receipt = {'config': config, 'pair': pair, 'steps': steps, 'flags': flags, 'adv_sha256': C.sha256_file(paths.png),
               'linf': final['linf'], 'quantized_linf': final['quantized_linf'], 'final_D': final['D'],
               'elapsed_s': round(elapsed, 1), 'utc': C.utc_now(), **meta}
    C.write_bytes(paths.trace, ''.join(json.dumps(r) + '\n' for r in trace).encode())
    C.write_json(paths.receipt, receipt)
    return receipt


def gate_g0(engine, cfg, lane, meta):
    """Smoke: pair 0, 6 steps, all five configs. Flags, L-inf, finiteness (inside run_task) and the variants differ from baseline."""
    rows = {}
    for config in C.CONFIGS:
        receipt = run_task(engine, cfg, config, 0, C.G0_STEPS, cfg.gates / f'g0_lane{lane}', meta)
        rows[config] = {k: receipt[k] for k in ('adv_sha256', 'linf', 'quantized_linf', 'final_D')}
        rows[config].update(lambda_rel=receipt['flags']['lambda_rel'], rel_cost=receipt['flags']['rel_cost'])
        log(f'G0 {config}: {rows[config]}')
    same = [c for c in C.VARIANTS if rows[c]['adv_sha256'] == rows['baseline']['adv_sha256']]
    verdict = {'ok': not same, 'identical_to_baseline': same, 'rows': rows}
    log(f'G0 VERDICT: {"PASS" if verdict["ok"] else "FAIL, identical to baseline: " + str(same)}')
    return verdict


def report_g1(cfg, lane):
    """LOG ONLY, gates nothing: this sweep's baseline of the lane's first pair against the stored Exp31 PNG, if there is one."""
    pair = C.LANES[lane][0]
    try:
        stored = (cfg.assets / 'baseline' / f'{pair}.png').read_bytes()
        row = C.compare_png(C.task_paths(cfg.run, 'baseline', pair).png.read_bytes(), stored)
    except Exception as error:
        row = {'unavailable': f'{type(error).__name__}: {error}'}
    log(f'G1 (report only) baseline pair {pair} against the stored Exp31 image: {row}')
    return {'pair': pair, **row}


# ------------------------------------------------------------------------------------------------------------- Drive thread
class DriveSync(threading.Thread):
    """Waits for the sign-in flag, restores the ACKed pairs of the lane once, then uploads every finished pair. Each object has
    its own try and backoff, so one failing object never blocks the others."""

    def __init__(self, cfg, pairs, drive_factory, interval=10.0):
        super().__init__(name='drive_sync', daemon=True)
        self.cfg, self.pairs, self.factory, self.interval = cfg, pairs, drive_factory, interval
        self.drive, self.restored, self.current = None, threading.Event(), None
        self.status, self.stop_flag, self.gates_to_put = 'NOT_CONNECTED', threading.Event(), []
        self.restore_errors, self.upload_errors, self.retry = [], {}, {}

    def attempt(self, key, action):
        attempts, next_try = self.retry.get(key, (0, 0.0))
        if time.time() < next_try:
            return False
        try:
            action()
        except Exception as error:
            attempts += 1
            self.retry[key] = (attempts, time.time() + min(600.0, self.interval * 2 ** min(attempts - 1, 10)))
            self.upload_errors[key] = f'attempt {attempts}: {type(error).__name__}: {C.redact(str(error))[:160]}'
            log(f'upload failed {key}, {self.upload_errors[key]}')
            return False
        self.retry.pop(key, None)
        self.upload_errors.pop(key, None)
        return True

    def step(self):
        if self.drive is None:
            if not self.cfg.drive_flag.is_file():
                return
            self.status = 'RESTORING'
            drive = self.factory()
            errors = []
            count = C.restore_tasks(drive, self.cfg, C.CONFIGS, pairs=self.pairs, skip=lambda: self.current, log=log,
                                    errors=errors)
            self.restore_errors = errors[-5:]
            log(f'Drive connected; restored {count} results, {len(errors)} rejected')
            self.drive = drive
            self.restored.set()
        for name, data in list(self.gates_to_put):
            if self.attempt(name, lambda: C.drive_put(self.drive, f'{C.DRIVE_BASE}/gates', name, data)):
                self.gates_to_put.remove((name, data))
        for config, pair in C.pending_uploads(self.cfg):
            if (config, pair) == self.current:
                continue
            if self.attempt(f'{config}/{pair}', lambda: C.upload_task(self.drive, self.cfg, config, pair)):
                log(f'uploaded and verified on Drive: {config} pair {pair}')
        self.status = f'CONNECTED ({len(self.upload_errors)} uploads failing)' if self.upload_errors else 'CONNECTED'

    def run(self):
        while not self.stop_flag.is_set():
            try:
                self.step()
            except Exception as error:
                self.status = f'ERROR (will retry): {type(error).__name__}: {C.redact(str(error))[:200]}'
                if self.drive is None:
                    self.restore_errors = [self.status]
                log(self.status)
                self.stop_flag.wait(min(60.0, self.interval * 3))
            self.stop_flag.wait(self.interval)


# ------------------------------------------------------------------------------------------------------------- attack mode
def write_status(cfg, data, sync, tasks):
    done = [t for t in tasks if C.has_result(cfg.run, *t)]
    data.update(updated_utc=C.utc_now(), drive=sync.status, restore_errors=list(sync.restore_errors),
                upload_errors=dict(list(sync.upload_errors.items())[-5:]), tasks_done=len(done), tasks_total=len(tasks),
                pid=os.getpid())
    C.write_json(cfg.state / f'status_lane{data["lane"]}.json', data)


def attack_main(args, engine=None, drive_factory=C.open_drive, interval=10.0, restore_wait=1800.0):
    cfg = C.make_cfg(args.base)
    lane = args.lane
    status = {'state': 'STARTING', 'lane': lane, 'session': args.session}
    sync = DriveSync(cfg, C.LANES[lane], drive_factory, interval)
    tasks = C.plan_tasks(lane)
    give_up = None                                           # one restore wait per session, set when it first starts

    def update(**kw):
        status.update(kw)
        write_status(cfg, status, sync, tasks)

    def wait_restore():
        nonlocal give_up
        while cfg.drive_flag.is_file() and not sync.restored.is_set():
            give_up = give_up or time.time() + restore_wait
            if time.time() >= give_up:
                return
            update(state='restoring from Drive')
            sync.restored.wait(interval)

    update()
    sync.start()
    try:
        if not C.inputs_ready(cfg)['ok']:
            raise RuntimeError('input images are not ready: upload the parts in the notebook first')
        if engine is None:
            code = stage_code(cfg)
            log(f'code {code}')
            engine = OrertEngine(cfg)
        meta = {'commit': C.assets_manifest(cfg)['commit'], 'env': environment(), 'lane': lane, 'session': args.session}
        log(f'environment {meta["env"]}')

        gates_path = cfg.gates / f'gates_lane{lane}.json'
        gates = C.read_json(gates_path)
        if not gates or gates.get('commit') != meta['commit'] or not gates['G0']['ok']:
            update(state='G0 smoke (6 steps, 5 configs)')
            g0 = gate_g0(engine, cfg, lane, meta)
            gates = {'commit': meta['commit'], 'G0': g0, 'env': meta['env'], 'lane': lane, 'utc': C.utc_now()}
            C.write_json(gates_path, gates)
            if not g0['ok']:
                raise RuntimeError('gate G0 failed')
        sync.gates_to_put.append((f'gates_lane{lane}_{args.session}.json', gates_path.read_bytes()))
        update(state='RUNNING', gates={'G0': 'PASS'})

        times, g1_done = [], False
        for config, pair in tasks:
            wait_restore()
            if not C.is_done(cfg.run, config, pair):
                sync.current = (config, pair)
                update(state='RUNNING', current={'config': config, 'pair': pair, 'started_utc': C.utc_now()})
                try:
                    receipt = run_task(engine, cfg, config, pair, C.STEPS, cfg.run, meta)
                except Exception:
                    log(traceback.format_exc())
                    log(f'retrying once: {config} pair {pair}')
                    receipt = run_task(engine, cfg, config, pair, C.STEPS, cfg.run, meta)
                sync.current = None
                times.append(receipt['elapsed_s'])
                per = sorted(times[-7:])[len(times[-7:]) // 2]
                left = sum(not C.has_result(cfg.run, *t) for t in tasks)
                log(f'DONE {config} pair {pair}: D {receipt["final_D"]:.6f} linf {receipt["quantized_linf"]} '
                    f'{receipt["elapsed_s"]}s; {left} of {len(tasks)} left, ETA {left * per / 3600:.1f} h')
                update(sec_per_task=per, eta_h=round(left * per / 3600, 2), current=None)
            if not g1_done and (config, pair) == ('baseline', C.LANES[lane][0]):
                g1_done = True
                parity = report_g1(cfg, lane)
                sync.gates_to_put.append((f'g1_lane{lane}_{args.session}.json', json.dumps(parity, sort_keys=True).encode()))
                update(g1_report=parity)

        while C.pending_uploads(cfg) or sync.gates_to_put:  # keeps waiting: results are durable only on Drive
            update(state='ATTACK COMPLETE - WAITING FOR DRIVE UPLOAD (sign in if not connected)', current=None)
            time.sleep(interval)
        update(state='DONE', current=None, eta_h=0)
        log('DONE: every task of this lane is verified on Drive')
    except BaseException as error:
        update(state='FAILED', error=f'{type(error).__name__}: {C.redact(str(error))[:400]}')
        log(traceback.format_exc())
        raise
    finally:
        sync.stop_flag.set()
    return status


# ------------------------------------------------------------------------------------------------------------- eval mode
def ensure_eval_packages():
    """bitsandbytes/accelerate/sentencepiece with --no-deps (as in Exp27/29); torch, transformers and numpy must not change."""
    import importlib.metadata as metadata

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    before = {k: version(k) for k in ('torch', 'transformers', 'numpy')}
    need = [f'{n}=={v}' for n, v in C.EVAL_PACKAGES.items() if version(n) != v]
    if need:
        rc, out = run_cmd([sys.executable, '-m', 'pip', 'install', '--no-deps', *need], timeout=1500)
        if rc:
            raise RuntimeError('pip install failed: ' + out[-600:])
    after_cmd = 'import importlib.metadata as m, json; print(json.dumps({k: m.version(k) for k in ("torch","transformers","numpy")}))'
    rc, out = run_cmd([sys.executable, '-c', after_cmd])
    if rc or json.loads(out.strip().splitlines()[-1]) != before:
        raise RuntimeError(f'package install changed the stack: before {before}, after {out[-300:]}')


def read_scores(eval_dir, model):
    scores = {}
    path = Path(eval_dir) / 'description' / f'scores_{model}.jsonl'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                scores[int(Path(row['filename']).stem)] = row['score']
    return scores


def summarize(cfg):
    """Per config x VLM mean / ASR, AvgSim paired against this sweep's baseline, and the D decision rule. Any config x VLM with
    fewer than 100 scored pairs is listed and blocks the decision."""
    scores = {config: {m: read_scores(cfg.eval / config, m) for m in C.VLMS} for config in C.CONFIGS}
    per_vlm, avg, incomplete = [], {}, []
    for config in C.CONFIGS:
        for model in C.VLMS:
            values = [scores[config][model][p] for p in C.PAIRS if p in scores[config][model]]
            if len(values) < len(C.PAIRS):
                incomplete.append([config, model, len(values)])
            per_vlm.append((config, model, len(values),
                            f'{C.mean(values):.4f}' if values else '-',
                            f'{C.mean([v >= 0.5 for v in values]):.2f}' if values else '-',
                            f'{C.mean([v >= 0.7 for v in values]):.2f}' if values else '-'))
        avg[config] = {p: C.mean([scores[config][m][p] for m in C.VLMS]) for p in C.PAIRS
                       if all(p in scores[config][m] for m in C.VLMS)}
    sim = {}
    for config in C.VARIANTS:
        pairs = sorted(set(avg[config]) & set(avg['baseline']))
        if pairs:
            diffs = [avg[config][p] - avg['baseline'][p] for p in pairs]
            m, low, high, p = C.paired_bootstrap(diffs)
            sim[config] = {'n': len(pairs), 'AvgSim': C.mean([avg[config][q] for q in pairs]),
                           'AvgSim_baseline': C.mean([avg['baseline'][q] for q in pairs]), 'diff': m, 'ci_low': low,
                           'ci_high': high, 'p': p, 'win': sum(d > 0 for d in diffs), 'tie': sum(d == 0 for d in diffs),
                           'loss': sum(d < 0 for d in diffs)}
    for config, adjusted in C.holm({c: r['p'] for c, r in sim.items()}).items():
        sim[config]['p_holm'] = adjusted
    dist = C.d_table(cfg)
    chosen = None if incomplete else C.decide(dist)

    lines = ['# Exp31 lambda_rel / rel_cost sweep (pairs 0..99, 300 steps, baseline rerun in the same sweep)', '']
    if incomplete:
        lines += [f'## INCOMPLETE: {len(incomplete)} config x VLM cells have fewer than 100 scored pairs. No decision.', '']
        lines += [f'- {c} / {m}: {n} of 100' for c, m, n in incomplete] + ['']
    lines += ['## D (surrogate, selection criterion): I = D_baseline - D_config', '',
              '| config | n | mean I | 95% CI | p | p (Holm) |', '|---|---|---|---|---|---|']
    lines += [f'| {c} | {r["n"]} | {r["mean_I"]:+.5f} | [{r["ci_low"]:+.5f}, {r["ci_high"]:+.5f}] | {r["p"]:.4f} | {r["p_holm"]:.4f} |'
              for c, r in dist.items() if r['n']]
    lines += ['', f'Decision (mean I >= {C.MARGIN_D} and Holm p < {C.ALPHA}, n = 100): **{chosen or "BLOCKED (incomplete)"}**', '',
              '## VLM x judge (exploratory)', '', '| config | VLM | n | mean | ASR@0.5 | ASR@0.7 |', '|---|---|---|---|---|---|']
    lines += [f'| {c} | {m} | {n} | {a} | {b} | {d} |' for c, m, n, a, b, d in per_vlm]
    lines += ['', '## AvgSim vs baseline (paired by pair, 10,000 bootstrap draws, seed 0)', '',
              '| config | n | AvgSim | baseline | diff | 95% CI | p | p (Holm) | W/T/L |', '|---|---|---|---|---|---|---|---|---|']
    lines += [f'| {c} | {r["n"]} | {r["AvgSim"]:.4f} | {r["AvgSim_baseline"]:.4f} | {r["diff"]:+.4f} | '
              f'[{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}] | {r["p"]:.4f} | {r["p_holm"]:.4f} | {r["win"]}/{r["tie"]}/{r["loss"]} |'
              for c, r in sim.items()]
    csv = 'config,pair,' + ','.join(C.VLMS) + ',D\n'
    for config in C.CONFIGS:
        for pair in C.PAIRS:
            d = C.read_json(C.task_paths(cfg.run, config, pair).receipt)['final_D'] if C.is_done(cfg.run, config, pair) else None
            row = [scores[config][m].get(pair) for m in C.VLMS]
            if d is not None or any(v is not None for v in row):
                csv += f'{config},{pair},' + ','.join('' if v is None else str(v) for v in row) + f',{"" if d is None else d}\n'
    result = {'D': dist, 'chosen_by_D': chosen, 'avgsim': sim, 'incomplete': incomplete, 'utc': C.utc_now()}
    C.write_bytes(cfg.eval / 'summary.md', ('\n'.join(lines) + '\n').encode())
    C.write_json(cfg.eval / 'summary.json', result)
    C.write_bytes(cfg.eval / 'per_pair_scores.csv', csv.encode())
    return result


EVAL_FILES = ('description/adversarial_{m}.jsonl', 'description/scores_{m}.jsonl', 'description/scores_{m}.txt')


def pack_eval(cfg, config, model):
    files = {}
    for pattern in EVAL_FILES:
        rel = pattern.format(m=model)
        if (cfg.eval / config / rel).is_file():
            files[rel] = (cfg.eval / config / rel).read_bytes()
    return C.build_zip(files)


def restore_eval(drive, cfg):
    import zipfile
    for _, blob in C.drive_get_acked(drive, f'{C.DRIVE_BASE}/eval'):
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                meta = json.loads(archive.read('meta.json'))
                for name in archive.namelist():
                    if name.startswith('description/') and '..' not in name:
                        target = cfg.eval / meta['config'] / name
                        if not target.is_file() or target.stat().st_size < archive.getinfo(name).file_size:
                            C.write_bytes(target, archive.read(name))
        except Exception as error:
            log(f'eval restore skipped one object: {type(error).__name__}')


def eval_main(args, drive_factory=C.open_drive, caption_cmd=None, judge_cmd=None):
    import zipfile
    cfg = C.make_cfg(args.base)
    status = {'state': 'STARTING', 'session': args.session, 'stages': {}}
    lock = threading.Lock()

    def update(**kw):
        with lock:
            status.update(kw, updated_utc=C.utc_now(), pid=os.getpid())
            C.write_json(cfg.state / 'eval_status.json', status)

    def set_stage(key, value):
        with lock:
            status['stages'][key] = value
            status['updated_utc'] = C.utc_now()
            C.write_json(cfg.state / 'eval_status.json', status)

    update()
    try:
        approval = C.read_json(cfg.state / 'eval_approved.json')
        if not approval or approval.get('user_clicked_start') is not True:
            raise RuntimeError('the Start eval button was not pressed')
        key, where = C.read_env_key([p for p in args.env_files.split(os.pathsep) if p])
        if not key:
            raise RuntimeError('OPENAI_API_KEY is not set (gpt54 captions and the judge need it): add it to .env')
        if not cfg.drive_flag.is_file():
            raise RuntimeError('sign in to Drive first')
        if not C.inputs_ready(cfg)['ok']:
            raise RuntimeError('input images are not ready')
        if caption_cmd is None:
            stage_code(cfg)
            ensure_eval_packages()
        drive = drive_factory()
        update(state='restoring from Drive')
        C.restore_tasks(drive, cfg, C.CONFIGS, log=log)
        restore_eval(drive, cfg)
        missing = C.missing_results(cfg.run)
        if missing:
            listing = {config: C.compact(pairs) for config, pairs in missing.items()}
            update(missing=listing)
            raise RuntimeError(f'refusing: {sum(map(len, missing.values()))} of 500 (config, pair) results are missing on Drive: {listing}')
        refs = cfg.eval / 'refs'
        for model in C.VLMS:
            C.write_bytes(refs / f'target_{model}.jsonl', (cfg.assets / 'refs' / f'target_{model}.jsonl').read_bytes())
        configs = list(C.CONFIGS)
        for config in configs:
            for pair in C.done_pairs(cfg.run, config):
                C.write_bytes(cfg.eval / config / 'img' / 'nips17' / f'{pair}.png', C.task_paths(cfg.run, config, pair).png.read_bytes())

        base_env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'ERT_ALLOW_NON_MOLAB')}
        base_env.update(HF_HOME=str(cfg.cache), PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        failures = []

        def stage(config, model, kind, command, extra):
            path = cfg.logs / f'eval_{model}.log'
            path.parent.mkdir(parents=True, exist_ok=True)
            for attempt in (1, 2):
                set_stage(f'{config}/{model}', f'{kind} (attempt {attempt})')
                with open(path, 'ab') as out:
                    out.write(f'\n== {config} {kind} attempt {attempt} {C.utc_now()}\n'.encode())
                    out.flush()
                    rc = subprocess.run(command, cwd=cfg.attack, env={**base_env, **extra}, stdout=out,
                                        stderr=subprocess.STDOUT).returncode
                if rc not in (1, 5):                         # 1 crash, 5 some items missing: retry once; others are final
                    break
            return rc

        def pipeline(models):
            for model in models:
                for config in configs:
                    common = ['--output', str(cfg.eval / config), '--des_path_src_tgt', str(refs), '--model_name', model]
                    caption = (caption_cmd or [sys.executable, '-u', 'blackbox_text_generation.py']) + common + [
                        '--tgt_data_path', str(cfg.data / 'target_images')] + ([] if model == 'gpt54' else ['--allow_downloads'])
                    judge = (judge_cmd or [sys.executable, '-u', 'gpt_evaluate.py']) + common
                    rc = stage(config, model, 'caption', caption,
                               {'ERT_API_CAPTION_APPROVED': '1', 'OPENAI_API_KEY': key} if model == 'gpt54' else {})
                    if rc in (0, 1, 5):                          # judge whatever was captioned; the judge gives the final code
                        rc = stage(config, model, 'judge', judge, {'E27_JUDGE_APPROVED': '1', 'OPENAI_API_KEY': key})
                    try:
                        blob = io.BytesIO(pack_eval(cfg, config, model))
                        with zipfile.ZipFile(blob, 'a') as archive:
                            archive.writestr('meta.json', json.dumps({'config': config, 'model': model}))
                        with lock:
                            C.drive_put(drive, f'{C.DRIVE_BASE}/eval', f'{config}__{model}.zip', blob.getvalue())
                    except Exception as error:
                        log(f'eval upload failed {config}/{model}: {type(error).__name__}: {C.redact(str(error))[:200]}')
                        failures.append(f'{config}/{model} upload')
                    set_stage(f'{config}/{model}', 'done' if rc == 0 else f'FAILED rc={rc}')
                    if rc != 0:
                        failures.append(f'{config}/{model} rc={rc}')
                        if rc in (3, 4):
                            return

        update(state='evaluating', key_source=where)
        workers = [threading.Thread(target=pipeline, args=(tuple(m for m in C.VLMS if m != 'gpt54'),)),
                   threading.Thread(target=pipeline, args=(('gpt54',),))]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        result = summarize(cfg)
        for name in ('summary.md', 'summary.json', 'per_pair_scores.csv'):
            stem, _, ext = name.rpartition('.')
            C.drive_put(drive, f'{C.DRIVE_BASE}/final', f'{stem}_{args.session}.{ext}', (cfg.eval / name).read_bytes())
        update(state='DONE' if not failures and not result['incomplete'] else 'INCOMPLETE', failures=failures,
               incomplete=result['incomplete'], chosen_by_D=result['chosen_by_D'])
        log(f'eval finished: {status["state"]} {failures}')
    except BaseException as error:
        update(state='FAILED', error=f'{type(error).__name__}: {C.redact(str(error))[:400]}')
        log(traceback.format_exc())
        raise
    return status


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['attack', 'eval'])
    parser.add_argument('--base', default='/marimo')
    parser.add_argument('--lane', default='A', choices=sorted(C.LANES))
    parser.add_argument('--session', default=time.strftime('s%Y%m%dT%H%M%S'))
    parser.add_argument('--env_files', default='')
    return parser


if __name__ == '__main__':
    parsed = get_parser().parse_args()
    cfg_main = C.make_cfg(parsed.base)
    os.environ.setdefault('HF_HOME', str(cfg_main.cache))
    attack_main(parsed) if parsed.mode == 'attack' else eval_main(parsed)
