"""MoLab-only runner: independent LLaVA-1.5-7B caption bank for exp29 pairs 100-999.

Research objective (bank role): produce the construction captions that the exp29 attack
uses, from an independent LLaVA model. Each evaluated VLM caption is out of scope here.

Modes (one dedicated notebook cell calls main([...]) and returns quickly):
  env       foreground, short: print environment, GPU, model cache state; verify the input ZIP
  parity    launch a DETACHED worker: load the pinned model, re-caption PARITY_PAIRS from the
            dev100 bank, compare text and token ids; writes parity_report.json
  run       launch a DETACHED worker: gate on a passing parity report (unless
            --allow-parity-mismatch), caption every pending row (one flushed JSONL row per
            image, resume-safe, never re-captions a done row), then write the final bank JSON
  status    read-only: worker state, heartbeat age, stage, progress, rows on disk, log tail
  worker    internal entry point used by parity/run; refuses to run unless launched as a child
            (EXP29_BANK_CHILD=1). A single instance is guaranteed by worker.lock (PID-checked).

Notebook cell (no other cells; exec does not run anything by itself):
  exec(open('/marimo/exp29_bank/code/molab_caption_runner.py').read())
  main(['--mode', 'parity', '--expect-zip-sha256', '<sha>'])
  main(['--mode', 'status'])

Only /marimo/exp29_bank is written. Model weights stay in the MoLab HF cache.
"""
import argparse
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

BASE = Path('/marimo/exp29_bank')
CODE_DIR = BASE / 'code'
RUNNER_PATH = CODE_DIR / 'molab_caption_runner.py'
INPUT_DIR = BASE / 'inputs'
INPUT_ZIP = INPUT_DIR / 'exp29_bank_inputs_p100_999_v1.zip'
PARITY_REFERENCE = INPUT_DIR / 'exp29_bank_parity_reference_v1.json'
RUNS_DIR = BASE / 'runs'
DEFAULT_RUN = 'exp29_llava_p100_999_v1'
WORKER_LOCK = 'worker.lock'
PRINT_SECONDS = 20          # visible progress line at most this often
HEARTBEAT_SECONDS = 15      # status.json rewritten at least this often (also during model download)
STALE_SECONDS = 90          # heartbeat older than this while the worker is alive => reported stale
LOG_TAIL_LINES = 5

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
import protocol as P  # noqa: E402  (shared protocol, hash-checked against the input manifest)


class WorkerBusy(RuntimeError):
    pass


def _stamp():
    return time.strftime('%H:%M:%S', time.gmtime()) + 'Z'


def pid_alive(pid):
    """True if a process with this PID exists. Windows is conservative: always treated as alive."""
    if sys.platform == 'win32':
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(run_dir):
    path = Path(run_dir) / WORKER_LOCK
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {'pid': None, 'corrupt': True}


def worker_alive(run_dir):
    lock = read_lock(run_dir)
    return bool(lock and lock.get('pid') and pid_alive(lock['pid'])), lock


def acquire_lock(run_dir, job):
    path = Path(run_dir) / WORKER_LOCK
    existing = read_lock(run_dir)
    if existing is not None:
        if existing.get('pid') and pid_alive(existing['pid']):
            raise WorkerBusy(f"worker pid={existing['pid']} job={existing.get('job')} already running")
        path.unlink()  # stale lock from a worker that is gone
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise WorkerBusy('lock taken concurrently by another worker') from error
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), job=job, started=_stamp()), stream)
    return path


def release_lock(path):
    """Remove the lock only if this process still owns it."""
    try:
        current = read_lock(Path(path).parent)
        if current and current.get('pid') == os.getpid():
            Path(path).unlink()
    except OSError:
        pass


class Monitor:
    """Bounded visible progress. Writes status.json (atomic) and a run.log; never blocks the worker."""

    def __init__(self, run_dir, total, label, job):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        self.log_path = run_dir / 'run.log'
        self.status_path = run_dir / 'status.json'
        self.log = open(self.log_path, 'a', encoding='utf-8')
        self.total = total
        self.label = label
        self.job = job
        self.pid = os.getpid()
        self.state = 'running'
        self.stage = 'start'
        self.detail = ''
        self.error = None
        self.done = 0
        self.started = time.time()
        self.last_print = 0.0
        self.tail = []
        self.guard = threading.Lock()

    def event(self, text):
        line = f'{_stamp()} {text}'
        with self.guard:
            self.log.write(line + '\n')
            self.log.flush()
            self.tail = (self.tail + [line])[-LOG_TAIL_LINES:]

    def write_status(self):
        with self.guard:
            elapsed = max(time.time() - self.started, 1e-6)
            rate = self.done / elapsed if self.done else 0.0
            remaining = (self.total - self.done) / rate if rate else None
            status = dict(schema='exp29_bank_worker_status_v1', state=self.state, job=self.job, label=self.label,
                          pid=self.pid, stage=self.stage, detail=self.detail, done=self.done, total=self.total,
                          elapsed_s=round(elapsed, 1), eta_s=None if remaining is None else round(remaining, 1),
                          error=self.error, updated=_stamp(), heartbeat_epoch=round(time.time(), 1),
                          log_tail=self.tail[-3:], log=str(self.log_path))
            temporary = self.status_path.with_suffix('.json.tmp')
            with open(temporary, 'w', encoding='utf-8', newline='\n') as stream:
                json.dump(status, stream, indent=1)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.status_path)

    def refresh(self, stage, detail='', force=False):
        self.stage = stage
        self.detail = detail
        self.write_status()
        now = time.time()
        if not force and now - self.last_print < PRINT_SECONDS:
            return
        self.last_print = now
        pct = 100.0 * self.done / self.total if self.total else 100.0
        print(f'[{_stamp()}] {self.job} {self.label}: {stage} {self.done}/{self.total} ({pct:.1f}%) | {detail}',
              flush=True)
        print('  log tail: ' + ' || '.join(self.tail[-3:]), flush=True)

    def finish(self, state, error=None):
        self.state = state
        self.error = error
        self.write_status()

    def close(self):
        with self.guard:
            self.log.close()


class Heartbeat(threading.Thread):
    """Rewrites status.json on a fixed interval so the status stays fresh during model download."""

    def __init__(self, monitor, interval):
        super().__init__(daemon=True)
        self.monitor = monitor
        self.interval = interval
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.monitor.write_status()
            except OSError:
                pass

    def stop(self):
        self.stop_event.set()


def _environment(monitor=None):
    import torch
    import transformers
    info = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
                cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
        info['capability'] = list(torch.cuda.get_device_capability(0))
        info['vram_total_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    try:
        import PIL
        info['pillow'] = PIL.__version__
    except ImportError:
        info['pillow'] = None
    try:
        from huggingface_hub import try_to_load_from_cache
        found = {}
        for name in ('config.json', 'processor_config.json', 'model.safetensors.index.json'):
            cached = try_to_load_from_cache(P.MODEL_ID, name, revision=P.MODEL_REVISION)
            found[name] = isinstance(cached, str)
        info['model_cache_for_pinned_revision'] = found
    except Exception as error:  # reported, not fatal: the parity job loads the model anyway
        info['model_cache_for_pinned_revision'] = f'unavailable: {type(error).__name__}'
    if monitor is not None:
        monitor.event(f'environment {json.dumps(info, sort_keys=True)}')
    return info


class InputReader:
    """Verifies the ZIP and per-image hashes, then serves PIL images on demand."""

    def __init__(self, expect_zip_sha256):
        if not expect_zip_sha256:
            raise ValueError('--expect-zip-sha256 is required (fail-closed)')
        if not INPUT_ZIP.exists():
            raise FileNotFoundError(f'missing input ZIP {INPUT_ZIP}')
        actual = P.sha256_file(INPUT_ZIP)
        if actual != expect_zip_sha256:
            raise ValueError(f'input ZIP sha256 mismatch: {actual} != expected {expect_zip_sha256}')
        self.zip_sha256 = actual
        self.protocol_sha256 = P.sha256_file(Path(P.__file__))
        self.archive = zipfile.ZipFile(INPUT_ZIP)
        self.manifest = json.loads(self.archive.read('manifest.json').decode('utf-8'))
        if self.manifest['protocol_py_sha256'] != self.protocol_sha256:
            raise ValueError('protocol.py does not match the sha256 recorded in the input manifest')
        if self.manifest['model'] != P.MODEL_ID or self.manifest['revision'] != P.MODEL_REVISION:
            raise ValueError('input manifest model or revision differs from the pinned protocol')
        self.members = {}
        for row in self.manifest['rows']:
            self.members[(row['pair_id'], row['role'], 'images')] = row
        for row in self.manifest['parity_rows']:
            self.members[(row['pair_id'], row['role'], 'parity')] = row
        self._verify_all()

    def _verify_all(self):
        bad = []
        for key, row in self.members.items():
            data = self.archive.read(row['member'])
            if P.sha256_bytes(data) != row['png_sha256']:
                bad.append((key, 'png'))
                continue
            image = open_png(data)
            if image.size != (P.IMAGE_SIZE, P.IMAGE_SIZE) or P.rgb_sha256(image) != row['crop_rgb_sha256']:
                bad.append((key, 'rgb'))
        if bad:
            raise ValueError(f'{len(bad)} input images failed hash verification, first: {bad[:3]}')

    def expected(self, pair_id, role):
        return self.members[(pair_id, role, 'images')]

    def image(self, row):
        return open_png(self.archive.read(row['member']))


def open_png(data):
    from PIL import Image
    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert('RGB')


def expected_fields(row):
    return dict(pair_id=row['pair_id'], role=row['role'], raw_sha256=row.get('raw_sha256'),
                original_rgb_sha256=row.get('original_rgb_sha256'), crop_rgb_sha256=row['crop_rgb_sha256'],
                original_size=row.get('original_size', [P.IMAGE_SIZE, P.IMAGE_SIZE]))


def load_model(monitor, dtype_name):
    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for the LLaVA caption bank')
    if dtype_name == 'auto':
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    else:
        dtype = getattr(torch, dtype_name)
    monitor.refresh('load', 'loading pinned processor (MoLab cache or in-sandbox fetch)', force=True)
    processor = AutoProcessor.from_pretrained(P.MODEL_ID, revision=P.MODEL_REVISION)
    monitor.refresh('load', 'loading pinned model weights (heartbeat continues during download)', force=True)
    # No device_map: accelerate is not installed in MoLab and installs are not allowed.
    # Load on CPU, then move to the GPU explicitly in both attention branches.
    try:
        model = LlavaForConditionalGeneration.from_pretrained(
            P.MODEL_ID, revision=P.MODEL_REVISION, dtype=dtype,
            attn_implementation='sdpa').eval().to('cuda:0')
        attention = 'sdpa'
    except (ValueError, RuntimeError) as error:
        if 'sdpa' not in str(error).lower() and 'attention' not in str(error).lower():
            raise
        model = LlavaForConditionalGeneration.from_pretrained(
            P.MODEL_ID, revision=P.MODEL_REVISION, dtype=dtype,
            attn_implementation='eager').eval().to('cuda:0')
        attention = 'eager'
    monitor.event(f'model ready dtype={dtype} attention={attention}')
    return processor, model, dtype


def caption_image(processor, model, dtype, image):
    import torch
    inputs = processor(images=image, text=P.PROMPT_TEMPLATE.format(prompt=P.PROMPT), return_tensors='pt')
    device = model.device
    model_inputs = {key: value.to(device) for key, value in inputs.items()}
    model_inputs['pixel_values'] = model_inputs['pixel_values'].to(dtype)
    input_ids = inputs['input_ids'][0].tolist()
    with torch.inference_mode():
        output = model.generate(**model_inputs, do_sample=P.DO_SAMPLE, num_beams=P.NUM_BEAMS,
                                max_new_tokens=P.MAX_NEW_TOKENS, use_cache=True,
                                pad_token_id=processor.tokenizer.pad_token_id)
    generated = output[0, len(input_ids):].tolist()
    if P.EOS_TOKEN_ID in generated:
        generated = generated[:generated.index(P.EOS_TOKEN_ID) + 1]
    decoded = processor.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return input_ids, generated, P.caption_text(generated, decoded)


def identity(reader, dtype_label, extra=None):
    import torch
    import transformers
    data = dict(model=P.MODEL_ID, revision=P.MODEL_REVISION, prompt=P.PROMPT, prompt_template=P.PROMPT_TEMPLATE,
                decoding=dict(do_sample=P.DO_SAMPLE, num_beams=P.NUM_BEAMS, max_new_tokens=P.MAX_NEW_TOKENS,
                              seed=P.SEED, eos_token_id=P.EOS_TOKEN_ID),
                dtype=str(dtype_label), batch_size=1, input_zip_sha256=reader.zip_sha256,
                protocol_py_sha256=reader.protocol_sha256, torch=torch.__version__,
                transformers=transformers.__version__)
    if extra:
        data.update(extra)
    return data


def run_parity(args, monitor):
    reader = InputReader(args.expect_zip_sha256)
    reference = json.loads(PARITY_REFERENCE.read_text(encoding='utf-8'))
    processor, model, dtype = load_model(monitor, args.dtype)
    results = []
    monitor.total = len(reference['rows'])
    for ref in reference['rows']:
        monitor.refresh('parity', f"pair {ref['pair_id']} {ref['role']}")
        row = reader.members[(ref['pair_id'], ref['role'], 'parity')]
        input_ids, generated, caption = caption_image(processor, model, dtype, reader.image(row))
        item = dict(pair_id=ref['pair_id'], role=ref['role'],
                    input_ids_equal=input_ids == ref['model_input_ids'],
                    generated_ids_equal=generated == ref['generated_token_ids'],
                    caption_equal=caption == ref['caption'],
                    caption_sha256_equal=P.sha256_bytes(caption.encode('utf-8')) == ref['caption_sha256'],
                    caption=caption, reference_caption=ref['caption'])
        results.append(item)
        monitor.done += 1
        monitor.event(f"parity pair={ref['pair_id']} role={ref['role']} caption_equal={item['caption_equal']} "
                      f"tokens_equal={item['generated_ids_equal']} input_ids_equal={item['input_ids_equal']}")
    def ok(item):
        return item['input_ids_equal'] and item['generated_ids_equal'] and item['caption_equal']
    passed = all(ok(item) for item in results)
    run_dir = RUNS_DIR / args.run
    report = dict(schema=P.SCHEMA_PARITY_REPORT, status='pass' if passed else 'fail', count=len(results),
                  mismatches=sum(1 for item in results if not ok(item)),
                  identity=identity(reader, str(dtype)), results=results)
    P.write_json_atomic(run_dir / 'parity_report.json', report)
    for item in results:
        print(f"parity {item['pair_id']:>4} {item['role']:<6} input_ids={item['input_ids_equal']} "
              f"tokens={item['generated_ids_equal']} caption={item['caption_equal']}", flush=True)
    print(f"PARITY {report['status'].upper()} mismatches={report['mismatches']}/{report['count']}", flush=True)
    return report


def run_captions(args, monitor):
    reader = InputReader(args.expect_zip_sha256)
    run_dir = RUNS_DIR / args.run
    report_path = run_dir / 'parity_report.json'
    dtype_label = args.dtype
    if report_path.exists():
        parity = json.loads(report_path.read_text(encoding='utf-8'))
        if parity['status'] != 'pass' and not args.allow_parity_mismatch:
            raise RuntimeError('parity report did not pass; refusing the long run')
        if parity['identity']['input_zip_sha256'] != reader.zip_sha256:
            raise RuntimeError('parity report was made for a different input ZIP')
        parity_status = parity['status']
        dtype_label = parity['identity']['dtype']
    elif args.allow_parity_mismatch:
        parity_status = 'not_run_override'
    else:
        raise RuntimeError('no parity report; run the parity job first')

    keys = [(pid, role) for pid in P.pair_ids() for role in P.ROLES]
    jsonl = run_dir / 'rows.jsonl'
    repair = P.repair_jsonl_tail(jsonl)
    if repair != 'none':
        monitor.event(f'rows.jsonl tail repaired before append: {repair}')
    existing = {}
    for row in P.read_rows_jsonl(jsonl):
        key = (row['pair_id'], row['role'])
        if key in existing:
            raise ValueError(f'duplicate row {key} in {jsonl}')
        problems = P.validate_row(row, expected_fields(reader.expected(*key)))
        if problems:
            raise ValueError(f'existing row {key} invalid: {problems}')
        existing[key] = row
    pending = [key for key in keys if key not in existing]
    if args.max_rows is not None:
        pending = pending[:args.max_rows]
    monitor.done = len(existing)
    monitor.total = len(keys)
    monitor.event(f'resume: {len(existing)} done, {len(pending)} pending this run, parity={parity_status}')
    if not pending:
        return finalize(run_dir, reader, keys, existing, parity_status, dtype_label, monitor)

    processor, model, dtype = load_model(monitor, args.dtype)
    dtype_label = str(dtype)
    attempts = 0
    with open(jsonl, 'a', encoding='utf-8') as handle:
        for pid, role in pending:
            expected = expected_fields(reader.expected(pid, role))
            monitor.refresh('caption', f'pair {pid} {role}')
            image = reader.image(reader.expected(pid, role))
            input_ids, generated, caption = caption_image(processor, model, dtype, image)
            attempts += 1
            row = P.build_row(pair_id=pid, role=role, expected=expected, model_input_ids=input_ids,
                              generated_ids=generated, caption=caption)
            problems = P.validate_row(row, expected)
            if problems:
                raise RuntimeError(f'row {(pid, role)} failed self-check: {problems}')
            P.append_row_jsonl(handle, row)
            existing[(pid, role)] = row
            monitor.done += 1
            if row['status'] != 'complete':
                monitor.event(f"invalid pair={pid} role={role} reasons={row['invalid_reasons']}")
            monitor.refresh('caption', f'pair {pid} {role} status={row["status"]} attempts={attempts}')
    return finalize(run_dir, reader, keys, existing, parity_status, dtype_label, monitor)


def finalize(run_dir, reader, keys, existing, parity_status, dtype_label, monitor):
    rows = [existing[key] for key in keys if key in existing]
    extra = dict(parity_status=parity_status, run=run_dir.name)
    bank = P.summarize_bank(rows, keys, identity(reader, dtype_label, extra))
    bank_path = run_dir / 'exp29_llava_pairs100_999_caption_bank_v1.json'
    P.write_json_atomic(bank_path, bank)
    monitor.refresh('finalize', f"status={bank['status']} valid={bank['valid_rows']} invalid={bank['invalid_rows']} "
                    f"missing={bank['missing_rows']}", force=True)
    print(f"BANK {bank['status']} rows={len(rows)}/{len(keys)} invalid={bank['invalid_rows']} "
          f"limit_hits={bank['limit_hits']} path={bank_path}", flush=True)
    return bank


def parse_args(argv):
    parser = argparse.ArgumentParser(prog='molab_caption_runner', add_help=False)
    parser.add_argument('--mode', required=True,
                        choices=('env', 'parity', 'run', 'status', 'worker'))
    parser.add_argument('--job', choices=('parity', 'run'), default=None)
    parser.add_argument('--run', default=DEFAULT_RUN)
    parser.add_argument('--expect-zip-sha256', default=None)
    parser.add_argument('--dtype', default='auto', choices=('auto', 'bfloat16', 'float16'))
    parser.add_argument('--max-rows', type=int, default=None, help='caption at most N pending rows (smoke)')
    parser.add_argument('--allow-parity-mismatch', action='store_true')
    try:
        return parser.parse_args(list(argv))
    except SystemExit:  # never let argparse terminate the notebook kernel
        raise ValueError(f'invalid runner arguments: {list(argv)}') from None


def launch(args, job):
    """Start the detached worker unless one is already alive for this run (single instance)."""
    if not args.expect_zip_sha256:
        raise ValueError('--expect-zip-sha256 is required (fail-closed)')
    run_dir = RUNS_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    alive, lock = worker_alive(run_dir)
    if alive:
        print(f"EXP29_BANK_BUSY pid={lock['pid']} job={lock.get('job')} not started again", flush=True)
        return dict(launched=False, busy_pid=lock['pid'], job=lock.get('job'))
    command = [sys.executable, str(RUNNER_PATH), '--mode', 'worker', '--job', job, '--run', args.run,
               '--expect-zip-sha256', args.expect_zip_sha256, '--dtype', args.dtype]
    if args.max_rows is not None:
        command += ['--max-rows', str(args.max_rows)]
    if args.allow_parity_mismatch:
        command.append('--allow-parity-mismatch')
    environment = dict(os.environ, EXP29_BANK_CHILD='1', PYTHONUNBUFFERED='1')
    with open(run_dir / 'worker.stdout.log', 'a', encoding='utf-8') as output:
        process = subprocess.Popen(command, cwd=str(BASE), stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, env=environment, close_fds=True,
                                   start_new_session=(os.name == 'posix'))
    print(f'EXP29_BANK_LAUNCHED job={job} pid={process.pid} run={args.run}; poll with --mode status', flush=True)
    return dict(launched=True, pid=process.pid, job=job)


def status(args):
    """Read-only: never creates files or directories, never starts work."""
    run_dir = RUNS_DIR / args.run
    snapshot_path = run_dir / 'status.json'
    snapshot = json.loads(snapshot_path.read_text(encoding='utf-8')) if snapshot_path.exists() else None
    alive, lock = worker_alive(run_dir) if run_dir.exists() else (False, None)
    rows_path = run_dir / 'rows.jsonl'
    rows_on_disk = 0
    if rows_path.exists():
        rows_on_disk = sum(1 for line in rows_path.read_text(encoding='utf-8').split('\n') if line.strip())
    parity_path = run_dir / 'parity_report.json'
    parity = json.loads(parity_path.read_text(encoding='utf-8'))['status'] if parity_path.exists() else 'not_run'
    bank_path = run_dir / 'exp29_llava_pairs100_999_caption_bank_v1.json'
    heartbeat_age = None
    if snapshot and snapshot.get('heartbeat_epoch'):
        heartbeat_age = round(time.time() - snapshot['heartbeat_epoch'], 1)
    stale = bool(alive and snapshot and snapshot.get('state') == 'running' and heartbeat_age is not None
                 and heartbeat_age > STALE_SECONDS)
    tail = []
    log_path = run_dir / 'run.log'
    if log_path.exists():
        tail = log_path.read_text(encoding='utf-8').splitlines()[-LOG_TAIL_LINES:]
    summary = dict(run=args.run, worker_alive=alive, worker_pid=(lock or {}).get('pid'),
                   state=(snapshot or {}).get('state', 'not_started'), job=(snapshot or {}).get('job'),
                   stage=(snapshot or {}).get('stage'), detail=(snapshot or {}).get('detail'),
                   done=(snapshot or {}).get('done'), total=(snapshot or {}).get('total'),
                   eta_s=(snapshot or {}).get('eta_s'), error=(snapshot or {}).get('error'),
                   heartbeat_age_s=heartbeat_age, stale=stale, rows_on_disk=rows_on_disk, parity=parity,
                   bank_final=bank_path.exists(), log_tail=tail)
    print(f"EXP29_BANK_STATUS state={summary['state']} job={summary['job']} worker_alive={alive} "
          f"stale={stale} stage={summary['stage']} done={summary['done']}/{summary['total']} "
          f"rows_on_disk={rows_on_disk} parity={parity} bank_final={summary['bank_final']} "
          f"heartbeat_age_s={heartbeat_age} error={summary['error']}", flush=True)
    for line in tail:
        print('  ' + line[:200], flush=True)
    return summary


def worker(args):
    if os.environ.get('EXP29_BANK_CHILD') != '1':
        raise RuntimeError('worker mode is internal; start jobs with --mode parity or --mode run')
    if args.job is None:
        raise ValueError('worker mode needs --job parity|run')
    run_dir = RUNS_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock = acquire_lock(run_dir, args.job)
    except WorkerBusy as busy:
        print(f'EXP29_BANK_BUSY {busy}; this duplicate worker exits without work', flush=True)
        return 'busy'
    monitor = Monitor(run_dir, total=len(P.pair_ids()) * len(P.ROLES), label=args.run, job=args.job)
    heartbeat = Heartbeat(monitor, HEARTBEAT_SECONDS)
    heartbeat.start()
    try:
        monitor.refresh('environment', 'collecting environment', force=True)
        _environment(monitor)
        if args.job == 'parity':
            result = run_parity(args, monitor)['status']
        else:
            result = run_captions(args, monitor)['status']
        monitor.finish('finished')
        print(f'EXP29_BANK_DONE job={args.job} result={result} run={args.run}', flush=True)
        return result
    except Exception as error:
        tail = ''.join(traceback.format_exception(type(error), error, error.__traceback__))[-800:]
        message = f'{type(error).__name__}: {str(error)[:300]}'
        monitor.event(f'ERROR {message}')
        monitor.finish('error', message)
        print(f'EXP29_BANK_ERROR {message}', flush=True)
        print(tail, flush=True)
        raise
    finally:
        heartbeat.stop()
        monitor.close()
        release_lock(lock)


def main(argv=None):
    args = parse_args(list(argv or []))
    if args.mode == 'status':
        return status(args)
    if args.mode in ('parity', 'run'):
        return launch(args, args.mode)
    if args.mode == 'worker':
        return worker(args)
    # env: short foreground check, no model load
    run_dir = RUNS_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(run_dir, total=len(P.pair_ids()) * len(P.ROLES), label=args.run, job='env')
    try:
        _environment(monitor)
        if args.expect_zip_sha256:
            reader = InputReader(args.expect_zip_sha256)
            monitor.event(f'input verified images={len(reader.members)} zip_sha256={reader.zip_sha256}')
        monitor.finish('finished')
        print('EXP29_BANK_DONE job=env result=env', flush=True)
        return 'env'
    except Exception as error:
        monitor.finish('error', f'{type(error).__name__}: {str(error)[:300]}')
        print(f'EXP29_BANK_ERROR {type(error).__name__}: {str(error)[:300]}', flush=True)
        raise
    finally:
        monitor.close()


# Child entry point only. Under exec() from the notebook cell this guard is False, so importing
# or exec-ing this file never parses sys.argv and never starts work.
if __name__ == '__main__' and os.environ.get('EXP29_BANK_CHILD') == '1':
    main(sys.argv[1:])
