# /// script
# [tool.marimo]
# name = "ORERT control 20261218"
# version = "0.1.0"
# ///
import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium", app_title="ORERT control 20261218")


# ---------------------------------------------------------------------------------------------------------- intro
@app.cell
def _():
    import marimo as mo

    mo.md(r'''# ORERT control run on MoLab (18/12/2026)

**Research objective.** The smoke test of `src/ORERT_Attack` (17/12) differed from the stored Exp27/28/31 numbers
(step 1: G 4.5e-5, D 1.6e-3 relative; growing to 6.6e-3 at step 3). Step 1 G is computed before any update, so the gap is in the
forward pass. This control decides, on ONE sandbox, ONE GPU and the SAME inputs, between three explanations:
GPU run-to-run nondeterminism, a code difference between old and new, or a stored reference that a fresh session cannot reproduce.
Surrogate CLIPs (B16, B32, Laion g-14) only optimise; D is a surrogate distance, not a VLM score. No caption, no judge, no API key.

Arms: **(A)** the original ERT code: `ert_launch.py` from `src/exp/exp28_head2head` (arm `E27C_10V_ERT`, pairs 0 and 1, 3 steps; its core modules `attack.py`, `core.py`, `models.py`, `transport.py`, `surrogates26.py` are byte-identical to `src/exp/exp27_ert_transfer`, the launcher itself is Exp28's), **(B)** `src/ORERT_Attack`
twice (`out_new_run1`, `out_new_run2`), **(C)** `reference_e27c.json`. All on the MoLab preinstalled python (no pinned stack, as in the smoke).

Stages: **S0** environment, **S1** upload and unpack, **S2** CUDA check of the preinstalled python, **S3** OLD code (+ optional
repeat, optional pair 49 x 300 steps S3c, optional pairs 0 and 1 x 300 steps S3d), **S4** NEW code twice (+ optional pair 49 x 300 S4c, optional pairs 0 and 1 x 300 S4d), **S5** compare and neutral conclusion (+ optional S5b and S5c, the latter with a pre-registered three-tier verdict on the final D; its 0.0185 margin is the median Exp28-vs-Exp31 spread, about 0.0180 to 0.0185 depending on the denominator, and is used as registered),
**S6** step-1 tensor diagnostic (the next stage after S2, off until confirmed; it dumps old, old repeated, and the new code with the Exp27 input layout, 18/12 layout finding), **S7** small results zip as an in-page download (save it and check its sha256 at once).

Rules: every write is under `/marimo/orert_*`; nothing under `/marimo/exp31*` is touched; one GPU process at a time (job-state JSON plus /proc start time);
a stage that fails twice stops. Weights are fetched inside MoLab only (`HF_HOME=/marimo/orert_model_cache`). No key is read.''')
    return (mo,)


# ---------------------------------------------------------------------------------------------------------- setup
@app.cell
def _(mo):
    import hashlib, io, json, os, re, shlex, shutil, subprocess, sys, time, zipfile
    from pathlib import Path, PurePosixPath
    from types import SimpleNamespace

    # --- guard: MoLab only (linux + /marimo). Nothing moves the base or switches the guard off: no environment variable and no
    # test seam in this file (the tests redirect the base by monkeypatching pathlib.Path and sys.platform around the direct call
    # of this cell function, see run_setup in tests/test_orert_molab_control_prep.py).
    BASE = Path('/marimo')
    if not (sys.platform.startswith('linux') and BASE.is_dir()):
        raise RuntimeError('This notebook runs only on MoLab (linux with /marimo). Refusing to run anywhere else.')

    BUNDLE_SHA256 = 'bbcc8cbd7da1dc480cad07bef311ccfaf45c2afdf9cd164f291eb3b95806598d'  # set by build_control_bundle.py
    CHUNK_MAX = 2 * 1024 * 1024
    UPLOAD, ROOT, CACHE = BASE / 'orert_control_upload', BASE / 'orert_control', BASE / 'orert_model_cache'
    ENTRY = ROOT / 'src' / 'ORERT_Attack'
    OLD_CODE, OLD_INPUTS = ROOT / 'control' / 'old_code', ROOT / 'control' / 'inputs'
    CTRL, REFERENCE = ROOT / 'molab_control', ROOT / 'molab' / 'reference_e27c.json'
    LONG_REFERENCE = ROOT / 'molab_control' / 'reference_long_pairs01.json'
    STATE, LOGS = ROOT / 'state', ROOT / 'logs'
    MIN_FREE_GPU_MIB = 24000       # one attack process (3 CLIPs, 10 views); Exp31 lanes used about 22 GB each
    MIN_FREE_DISK_GB = 10          # the CLIP checkpoints (about 7 GB, estimate)
    ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
    JOBS = ('old', 'old_run2', 'new_run1', 'new_run2', 'old300', 'new300', 'old300_p01', 'new300_p01', 'diag')
    ENV_LABEL = 'CONTROL: MoLab preinstalled python (no pinned stack; same stack as the 17/12 smoke)'

    def safe(path):
        """Every write of this notebook stays under <base>/orert_* and never under exp31*."""
        text = os.path.abspath(str(path))
        if not text.startswith(os.path.abspath(str(BASE / 'orert_'))) or 'exp31' in text:
            raise PermissionError(f'refusing to touch {text}')
        return Path(text)

    def read_json(path):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8'))
        except Exception:
            return None

    def write_json(path, obj):
        target = safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(target) + '.tmp')
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(tmp, target)

    def sha256_file(path):
        digest = hashlib.sha256()
        with open(path, 'rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        return digest.hexdigest()

    def run_cmd(argv, timeout=120, cwd=None, env=None):
        try:
            done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
            return {'rc': done.returncode, 'out': done.stdout, 'err': done.stderr}
        except Exception as error:
            return {'rc': -1, 'out': '', 'err': f'{type(error).__name__}: {error}'}

    def gpu_free_mib():
        result = run_cmd(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], timeout=30)
        try:
            return min(int(line.strip()) for line in result['out'].splitlines() if line.strip())
        except Exception:
            return None

    def free_disk_gb():
        return shutil.disk_usage(str(BASE)).free / 1e9

    # --- background jobs: one process per name, pid file, exit-code file, log file
    def job_files(name):
        return STATE / f'{name}.job.json', STATE / f'{name}.exit', LOGS / f'{name}.log'

    def proc_fields(pid, proc_root='/proc'):
        """Fields of /proc/<pid>/stat after the command name: index 0 is field 3 (state), index 19 is field 22 (starttime)."""
        try:
            return (Path(proc_root) / str(int(pid)) / 'stat').read_text().rsplit(')', 1)[1].split()
        except Exception:
            return None

    def proc_start(pid, proc_root='/proc'):
        fields = proc_fields(pid, proc_root)
        return fields[19] if fields is not None and len(fields) > 19 else None

    def pid_alive(pid, start=None, proc_root='/proc'):
        """Alive = exists, not a zombie, and (when a start time was stored at launch) the same process: a pid reused by
        another process after a sandbox restart has another starttime and is treated as dead."""
        fields = proc_fields(pid, proc_root)
        if fields is None or fields[0] == 'Z':
            return False
        if start is not None and (len(fields) <= 19 or fields[19] != str(start)):
            return False
        return True

    def job_status(name, proc_root='/proc'):
        meta_path, exit_path, _ = job_files(name)
        meta = read_json(meta_path)
        if meta is None:
            return {'state': 'not_started', 'attempts': 0}
        if exit_path.exists():
            text = exit_path.read_text().strip()
            code = int(text) if text.lstrip('-').isdigit() else -1
            return {**meta, 'state': 'done' if code == 0 else 'failed', 'rc': code}
        return {**meta, 'state': 'running' if pid_alive(meta['pid'], meta.get('pid_start'), proc_root) else 'died'}

    def archive_previous_attempt(name):
        """Before a new attempt: move the old log to <name>.attempt<N>.log and the old output dir to out_<name>.attempt<N>
        (N = first integer for which neither target exists), so a failed attempt's Traceback or PNGs are never read by the
        compare step and the entry script's resume rule (skip a pair whose PNG or receipt exists) cannot hide step lines."""
        _, _, log_path = job_files(name)
        out_dir = safe(ROOT / f'out_{name}')
        safe(log_path)
        moved = {}
        if not log_path.exists() and not out_dir.exists():
            return moved
        index = 1
        while safe(LOGS / f'{name}.attempt{index}.log').exists() or safe(ROOT / f'out_{name}.attempt{index}').exists():
            index += 1
        if log_path.exists():
            target = safe(LOGS / f'{name}.attempt{index}.log')
            os.replace(safe(log_path), target)
            moved['log'] = str(target)
        if out_dir.exists():
            target = safe(ROOT / f'out_{name}.attempt{index}')
            os.replace(safe(out_dir), target)
            moved['output'] = str(target)
        return moved

    def launch_job(name, command, cwd, env_extra=None, retry=False, label=''):
        """Start `command` (a shell string) detached. Never starts a second process while one is alive, never
        re-runs a finished job, a failed job only on explicit retry and at most twice in total."""
        status = job_status(name)
        if status['state'] in ('running', 'done'):
            return {**status, 'launched': False, 'note': f'{status["state"]}: not launched again'}
        if status['state'] in ('failed', 'died'):
            if not retry:
                return {**status, 'launched': False, 'note': 'failed earlier; if this stage has a retry button (S3a, S4a/S4b, S3d, S4d, S6) use it (max 2 attempts), otherwise report and do not retry'}
            if status.get('attempts', 1) >= 2:
                return {**status, 'launched': False, 'note': 'STOP: failed twice, report instead of improvising'}
        meta_path, exit_path, log_path = job_files(name)
        for path in (meta_path, exit_path, log_path):
            safe(path)
        LOGS.mkdir(parents=True, exist_ok=True)
        STATE.mkdir(parents=True, exist_ok=True)
        if exit_path.exists():
            exit_path.unlink()
        archived = archive_previous_attempt(name)
        env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HOME=str(CACHE), HF_HUB_CACHE=str(CACHE / 'hub'),
                   HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', PIP_DISABLE_PIP_VERSION_CHECK='1',
                   **(env_extra or {}))
        wrapped = f'( {command} ) ; echo $? > {shlex.quote(str(exit_path))}'
        with open(log_path, 'wb') as handle:   # fresh log for this attempt (the old one was archived above)
            handle.write(f'\n=== {name} start {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {label} ===\n'.encode())
            handle.flush()
            process = subprocess.Popen(['sh', '-c', wrapped], stdout=handle, stderr=subprocess.STDOUT, cwd=str(cwd),
                                       env=env, start_new_session=True)
        meta = {'pid': process.pid, 'pid_start': proc_start(process.pid), 'command': command, 'cwd': str(cwd),
                'label': label, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'attempts': status.get('attempts', 0) + 1, 'archived_previous': archived}
        write_json(meta_path, meta)
        return {**meta, 'state': 'running', 'launched': True}

    def other_running(name, proc_root='/proc'):
        """Names of the other control jobs that are alive: the control runs one GPU process at a time (no concurrency noise)."""
        return [other for other in JOBS if other != name and job_status(other, proc_root)['state'] == 'running']

    def start_job(name, command, cwd, retry=False, label='', proc_root='/proc'):
        """launch_job behind the gates of the control: serial lock, free GPU memory, free disk. Returns a dict with 'note'."""
        busy = other_running(name, proc_root)
        if busy:
            return {'launched': False, 'state': 'blocked', 'note': f'STOP: job(s) {busy} are still running; one GPU process at a time.'}
        free = gpu_free_mib()
        if free is not None and free < MIN_FREE_GPU_MIB:
            return {'launched': False, 'state': 'blocked', 'note': f'STOP: {free} MiB GPU memory free < {MIN_FREE_GPU_MIB}; report, do not kill anything.'}
        if free_disk_gb() < MIN_FREE_DISK_GB:
            return {'launched': False, 'state': 'blocked', 'note': f'STOP: {free_disk_gb():.1f} GB disk free < {MIN_FREE_DISK_GB}.'}
        smi = run_cmd(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw',
                       '--format=csv'], timeout=30)
        write_json(STATE / f'{name}.gpu_before.json', {'nvidia_smi': smi['out'], 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        return launch_job(name, command, cwd, retry=retry, label=label)

    def tail_text(path, lines=25, max_bytes=60000):
        path = Path(path)
        if not path.exists():
            return '(no log yet)'
        with open(path, 'rb') as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - max_bytes))
            data = stream.read().decode('utf-8', 'replace')
        rows = [row for row in ANSI.sub('', data).replace('\r', '\n').split('\n') if row.strip()]
        return '\n'.join(rows[-lines:])

    def board_row(name):
        status = job_status(name)
        return {'job': name, 'state': status['state'], 'attempts': status.get('attempts', 0),
                'rc': status.get('rc', ''), 'label': status.get('label', ''), 'started': status.get('started_utc', '')}

    # --- upload / unpack
    def assemble_parts():
        manifest = read_json(UPLOAD / 'PARTS_MANIFEST.json')
        if manifest is None or manifest.get('schema') != 'orert-bundle-parts-v1':
            raise ValueError('PARTS_MANIFEST.json missing or wrong schema')
        if manifest['original_sha256'] != BUNDLE_SHA256:
            raise ValueError(f'manifest sha {manifest["original_sha256"][:12]} differs from the notebook constant '
                             f'{BUNDLE_SHA256[:12]}')
        data, offset = b'', 0
        for part in sorted(manifest['parts'], key=lambda row: row['index']):
            blob = (UPLOAD / part['name']).read_bytes()
            if part['offset'] != offset or len(blob) != part['size'] or hashlib.sha256(blob).hexdigest() != part['sha256']:
                raise ValueError(f'part {part["name"]} has the wrong offset, size or sha256')
            data += blob
            offset += len(blob)
        if hashlib.sha256(data).hexdigest() != BUNDLE_SHA256 or len(data) != manifest['original_size']:
            raise ValueError('assembled zip does not match the sha256 constant of this notebook')
        target = safe(UPLOAD / 'control_bundle.zip')
        target.write_bytes(data)
        return {'path': str(target), 'bytes': len(data), 'sha256': BUNDLE_SHA256, 'parts': len(manifest['parts'])}

    def extract_bundle(zip_path):
        """Fail closed: unsafe names, weights/secrets, a hash different from the manifest, an existing file whose content differs."""
        forbidden = ('.safetensors', '.bin', '.pt', '.pth', '.env')
        written = skipped = 0
        with zipfile.ZipFile(zip_path) as archive:
            if archive.testzip() is not None:
                raise ValueError('zip CRC failure')
            manifest = json.loads(archive.read('manifest.json'))
            if manifest.get('schema') != 'orert-molab-control-bundle-v1' or manifest.get('weights_included') is not False:
                raise ValueError('unexpected bundle schema or weight policy')
            if set(archive.namelist()) != set(manifest['files']) | {'manifest.json'}:
                raise ValueError('zip members differ from the manifest')
            for name, digest in manifest['files'].items():
                member = PurePosixPath(name)
                if member.is_absolute() or '..' in member.parts or name.lower().endswith(forbidden):
                    raise ValueError(f'unsafe member {name}')
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f'member sha256 mismatch {name}')
                target = safe(ROOT.joinpath(*member.parts))
                if target.exists():
                    if sha256_file(target) != digest:
                        raise FileExistsError(f'{target} exists with different content; not overwritten')
                    skipped += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                written += 1
            safe(ROOT / 'manifest.json').write_bytes(archive.read('manifest.json'))
        return {'files': len(manifest['files']), 'written': written, 'already_present': skipped, 'root': str(ROOT)}

    # --- python environment: the MoLab preinstalled python only
    CUDA_CHECK = r'''
import json, sys
r = {"python": sys.version.split()[0], "executable": sys.executable}
try:
    import torch
    r["torch"] = torch.__version__
    r["torch_cuda"] = torch.version.cuda
    r["cuda_available"] = bool(torch.cuda.is_available())
    r["cudnn_version"] = torch.backends.cudnn.version()
    r["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    r["matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    r["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    for name in ("torchvision", "transformers", "numpy", "PIL", "huggingface_hub", "tokenizers", "safetensors",
                 "accelerate", "tqdm"):
        try:
            module = __import__(name)
            r[name] = getattr(module, "__version__", "?")
        except Exception as error:
            r[name] = "IMPORT FAILED: " + repr(error)[:120]
    if r["cuda_available"]:
        major, minor = torch.cuda.get_device_capability(0)
        r["device"] = torch.cuda.get_device_name(0)
        r["capability"] = f"sm_{major}{minor}"
        r["arch_list"] = torch.cuda.get_arch_list()
        r["arch_listed"] = r["capability"] in r["arch_list"]
        try:
            import torch.nn.functional as F
            a = torch.randn(512, 512, device="cuda", requires_grad=True)
            (a @ a).sum().backward()
            x = torch.randn(2, 3, 64, 64, device="cuda", requires_grad=True)
            w = torch.randn(8, 3, 16, 16, device="cuda")
            F.conv2d(x, w, stride=16).sum().backward()
            q = torch.randn(2, 4, 50, 16, device="cuda", requires_grad=True)
            F.scaled_dot_product_attention(q, q, q).sum().backward()
            from torchvision.transforms import functional as TF, InterpolationMode
            y = torch.rand(2, 3, 224, 224, device="cuda", requires_grad=True) * 255
            TF.resized_crop(y, 10, 20, 100, 120, [224, 224], InterpolationMode.BILINEAR, antialias=True).sum().backward()
            torch.cuda.synchronize()
            r["kernels_ok"] = True
        except Exception as error:
            r["kernels_ok"] = False
            r["kernel_error"] = repr(error)[:400]
    r["ok"] = bool(r.get("cuda_available") and r.get("kernels_ok"))
except Exception as error:
    r["ok"] = False
    r["error"] = repr(error)[:400]
print("CUDA_CHECK_JSON " + json.dumps(r))
'''

    def cuda_check(python):
        script = safe(STATE / 'cuda_check.py')
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(CUDA_CHECK, encoding='utf-8')
        result = run_cmd([python, str(script)], timeout=900)
        report = None
        for line in result['out'].splitlines():
            if line.startswith('CUDA_CHECK_JSON '):
                report = json.loads(line[len('CUDA_CHECK_JSON '):])
        if report is None:
            report = {'ok': False, 'error': 'check did not print a result', 'stderr_tail': result['err'][-600:], 'rc': result['rc']}
        report['label'] = 'base'
        write_json(STATE / 'cuda_base.json', report)
        return report

    def env_ok():
        report = read_json(STATE / 'cuda_base.json')
        return bool(report and report.get('ok'))

    # --- commands of the control
    def old_command(pairs, steps, output):
        """The ORIGINAL Exp28 launcher, unchanged: main() accepts only steps 3 or 300 and the hyphenated --allow-downloads."""
        return (f'{shlex.quote(sys.executable)} -u ert_launch.py --input-dir {shlex.quote(str(OLD_INPUTS))} '
                f'--output-dir {shlex.quote(str(output))} --pairs {" ".join(str(p) for p in pairs)} '
                f'--arms E27C_10V_ERT --steps {steps} --lane control --allow-downloads')

    def new_command(extra, output):
        return (f'{shlex.quote(sys.executable)} -u generate_adversarial_examples_ERT.py {extra} '
                f'--output {shlex.quote(str(output))} --allow_downloads')

    def compare_command(old_dir, new1, new2, old2_dir=None):
        parts = [shlex.quote(sys.executable), shlex.quote(str(CTRL / 'compare_control.py')), 'verdict',
                 '--reference', shlex.quote(str(REFERENCE)), '--old-dir', shlex.quote(str(old_dir)),
                 '--new1-log', shlex.quote(str(LOGS / 'new_run1.log')), '--new2-log', shlex.quote(str(LOGS / 'new_run2.log')),
                 '--new1-out', shlex.quote(str(new1)), '--new2-out', shlex.quote(str(new2)),
                 '--pairs', '0', '1', '--steps', '3', '--env-label', shlex.quote(ENV_LABEL),
                 '--output', shlex.quote(str(ROOT / 'verdict_control.json'))]
        if old2_dir is not None:
            parts += ['--old2-dir', shlex.quote(str(old2_dir))]
        return ' '.join(parts)

    def long01_command(old_dir=None, new_dir=None):
        """S5c: pairs 0 and 1 x 300 steps, old vs new vs stored runs, pre-registered three-tier verdict (compare_control.py long01)."""
        old_dir, new_dir = old_dir or ROOT / 'out_old300_p01', new_dir or ROOT / 'out_new300_p01'
        parts = [shlex.quote(sys.executable), shlex.quote(str(CTRL / 'compare_control.py')), 'long01',
                 '--reference', shlex.quote(str(REFERENCE)), '--long-reference', shlex.quote(str(LONG_REFERENCE)),
                 '--old-dir', shlex.quote(str(old_dir)), '--new1-log', shlex.quote(str(LOGS / 'new300_p01.log')),
                 '--new1-out', shlex.quote(str(new_dir)), '--source-dir', shlex.quote(str(OLD_INPUTS / 'images' / 'source')),
                 '--pairs', '0', '1', '--steps', '300', '--env-label', shlex.quote(ENV_LABEL),
                 '--output', shlex.quote(str(ROOT / 'long_pairs01.json'))]
        return ' '.join(parts)

    def diag_command(out_dir, contiguous=False):
        """S6: step-1 dumps of the old code (twice: old-vs-old is the noise of this GPU) and of the new code with the Exp27 input
        layout (diagnose_step1.py default, the real exp27_layout function), plus the comparisons; contiguous=True adds the raw
        DataLoader layout as a layout experiment (one more dump and comparison)."""
        py, script = shlex.quote(sys.executable), shlex.quote(str(CTRL / 'diagnose_step1.py'))
        cmp_ = f'{py} {shlex.quote(str(CTRL / "compare_control.py"))} dumps'
        d = lambda name: shlex.quote(str(out_dir / name))   # noqa: E731
        old = f'{py} -u {script} --code old --code-dir {shlex.quote(str(OLD_CODE))} --inputs {shlex.quote(str(OLD_INPUTS))} --pair 0 --allow-downloads'
        new = f'{py} -u {script} --code new --code-dir {shlex.quote(str(ENTRY))} --pair 0 --allow-downloads'
        steps = [f'{old} --output {d("dump_old.json")}',
                 f'{old} --output {d("dump_old_repeat.json")}',
                 f'{new} --output {d("dump_orert.json")}']
        if contiguous:
            steps.append(f'{new} --layout contiguous --output {d("dump_contiguous.json")}')
        # Every step is chained with ';' and records a failure in rc, so a failed dump does not stop the independent comparisons;
        # each comparison runs only when both of its dump files exist; the subshell exits with 1 if any dump or comparison failed
        # (the job is then 'failed', nothing is hidden).
        steps = [f'{step} || rc=1' for step in steps]
        for first, second, target in (('dump_old', 'dump_orert', 'cmp_old_vs_orert'), ('dump_old', 'dump_old_repeat', 'cmp_old_vs_old'),
                                      ('dump_old', 'dump_contiguous', 'cmp_old_vs_contiguous')):
            if second == 'dump_contiguous' and not contiguous:
                continue
            steps.append(f'[ -f {d(first + ".json")} ] && [ -f {d(second + ".json")} ] && {cmp_} --a {d(first + ".json")} '
                         f'--b {d(second + ".json")} --output {d(target + ".json")} || rc=1')
        return 'rc=0; ' + '; '.join(steps) + '; exit $rc'

    def export_zip():
        """Small results zip (logs, state, verdicts, trajectories, PNGs, dumps' comparison, env report); weights are never included."""
        buffer = io.BytesIO()
        members = []
        wanted = ('trajectory.jsonl', 'receipt.json', 'protocol.json', 'adv.png')
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            def add(path, arcname):
                data = Path(path).read_bytes()
                if arcname.lower().endswith(('.safetensors', '.bin', '.pt', '.pth', '.env')):
                    return
                if arcname.endswith('.log') and len(data) > 1_000_000:
                    data = data[-1_000_000:]
                archive.writestr(zipfile.ZipInfo(arcname, (2026, 12, 18, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
                members.append({'name': arcname, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
            for folder, pattern in ((LOGS, '*.log'), (STATE, '*.json'), (STATE, '*.exit')):
                for path in sorted(folder.glob(pattern)) if folder.exists() else []:
                    add(path, f'{folder.name}/{path.name}')
            for path in sorted(ROOT.glob('verdict_*.json')) + sorted(ROOT.glob('long_*.json')):
                add(path, path.name)
            for folder in sorted(ROOT.glob('out_*')) if ROOT.exists() else []:
                if not folder.is_dir():
                    continue
                for path in sorted(folder.rglob('*')):
                    if not path.is_file():
                        continue
                    relative = path.relative_to(folder).as_posix()
                    if path.name in wanted or relative.startswith('img/') or (folder.name.startswith('out_diag') and path.suffix == '.json'):
                        add(path, f'{folder.name}/{relative}')
            archive.writestr(zipfile.ZipInfo('RESULTS_MANIFEST.json', (2026, 12, 18, 0, 0, 0)),
                             json.dumps({'schema': 'orert-molab-control-results-v1', 'bundle_sha256': BUNDLE_SHA256,
                                         'members': members}, indent=1), zipfile.ZIP_DEFLATED)
        return buffer.getvalue()

    H = SimpleNamespace(**{k: v for k, v in locals().items() if k not in ('mo', 'SimpleNamespace')})
    return H, Path, json, os, sys, time


@app.cell
def _(H, mo):
    # Read-only sandbox check (nothing is created, changed or deleted): this notebook must start in a fresh sandbox, because S0 and S1b write
    # under /marimo/orert_control. It is evaluated once, when the notebook opens, before any button is pressed.
    _exists = H.ROOT.exists()
    mo.md((f'**STOP and report: `{H.ROOT}` already exists** in this sandbox (an earlier notebook or run left it). Do not press S0 or S1, do not '
           'delete anything; create a NEW notebook by Import and report this message.') if _exists else
          f'Sandbox check: `{H.ROOT}` does not exist yet (fresh sandbox, OK to continue).')
    return


# ---------------------------------------------------------------------------------------------------------- S0
@app.cell
def _(mo):
    env_btn = mo.ui.run_button(label='S0 - collect environment report (nvidia-smi, python, versions, disk)')
    env_btn
    return (env_btn,)


@app.cell
def _(H, env_btn, json, mo, sys):
    mo.stop(not env_btn.value, mo.md('_Press the S0 button. Short, no model, no GPU context in this kernel._'))
    _gpu = H.run_cmd(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap',
                      '--format=csv'], timeout=30)
    _smi = H.run_cmd(['nvidia-smi'], timeout=30)
    _base = H.run_cmd([sys.executable, '-c',
                       'import sys,json\nr={"python":sys.version.split()[0]}\n'
                       'for n in ("torch","torchvision","transformers","numpy","PIL","huggingface_hub","tokenizers","tqdm"):\n'
                       ' try:\n  m=__import__(n); r[n]=getattr(m,"__version__","?")\n'
                       ' except Exception as e: r[n]="MISSING "+repr(e)[:80]\nprint(json.dumps(r))'], timeout=120)
    _report = {'gpu_csv': _gpu['out'], 'nvidia_smi': _smi['out'][-2500:], 'base_python_packages': _base['out'].strip(),
               'free_disk_gb': round(H.free_disk_gb(), 1), 'free_gpu_mib': H.gpu_free_mib()}
    H.write_json(H.STATE / 'env_report.json', _report)
    _warn = []
    if _report['free_gpu_mib'] is not None and _report['free_gpu_mib'] < H.MIN_FREE_GPU_MIB:
        _warn.append(f'STOP: only {_report["free_gpu_mib"]} MiB of GPU memory is free (need {H.MIN_FREE_GPU_MIB}); '
                     'another process is using the GPU. Report, do not kill anything.')
    if _report['free_disk_gb'] < H.MIN_FREE_DISK_GB:
        _warn.append(f'STOP: only {_report["free_disk_gb"]} GB of disk is free (need {H.MIN_FREE_DISK_GB}).')
    mo.vstack([mo.md('### S0 environment report (saved to `state/env_report.json`)'),
               mo.md('```\n' + _gpu['out'] + '\n```'), mo.md('```\n' + _smi['out'][-2500:] + '\n```'),
               mo.md('Preinstalled python packages:\n```json\n' + _base['out'].strip() + '\n```'),
               mo.md(f'Free disk {_report["free_disk_gb"]} GB; free GPU {_report["free_gpu_mib"]} MiB. '
                     'Nothing under `/marimo/exp31*` is read, written, listed or stat-ed by this notebook.'),
               mo.md('**' + ' '.join(_warn) + '**' if _warn else 'Gates for GPU memory and disk: OK.')])
    return


# ---------------------------------------------------------------------------------------------------------- S1
@app.cell
def _(mo):
    uploader = mo.ui.file(kind='area', multiple=True, label='Drop control_bundle.partNN and PARTS_MANIFEST.json (each <= 2 MiB)')
    save_btn = mo.ui.run_button(label='S1a - save the uploaded parts to /marimo/orert_control_upload')
    unpack_btn = mo.ui.run_button(label='S1b - assemble, verify sha256, unpack to /marimo/orert_control')
    mo.vstack([mo.md('## S1 - bundle upload (2 MiB parts)'), uploader, save_btn, unpack_btn])
    return save_btn, unpack_btn, uploader


@app.cell
def _(H, mo, save_btn, uploader):
    mo.stop(not save_btn.value, mo.md('_Upload the parts, then press S1a._'))
    _saved, _refused = [], []
    H.UPLOAD.mkdir(parents=True, exist_ok=True)
    for _file in uploader.value:
        _name = _file.name
        if not H.re.fullmatch(r'control_bundle\.part\d{2}|PARTS_MANIFEST\.json', _name) or len(_file.contents) > H.CHUNK_MAX:
            _refused.append(_name)
            continue
        H.safe(H.UPLOAD / _name).write_bytes(_file.contents)
        _saved.append((_name, len(_file.contents)))
    mo.md(f'Saved: `{_saved}`. Refused (name or size): `{_refused}`. Present now: '
          f'`{sorted(p.name for p in H.UPLOAD.glob("*"))}`')
    return


@app.cell
def _(H, json, mo, unpack_btn):
    mo.stop(not unpack_btn.value, mo.md('_Press S1b after S1a._'))
    try:
        _assembled = H.assemble_parts()
        _extracted = H.extract_bundle(_assembled['path'])
        H.write_json(H.STATE / 'bundle.json', {'assembled': _assembled, 'extracted': _extracted})
        _out = mo.md('Bundle OK. ```json\n' + json.dumps({'assembled': _assembled, 'extracted': _extracted}, indent=1) + '\n```')
    except Exception as _error:
        _out = mo.md(f'**S1 FAILED, stop and report:** `{type(_error).__name__}: {_error}`')
    _out
    return


# ---------------------------------------------------------------------------------------------------------- S2
@app.cell
def _(mo):
    cuda_btn = mo.ui.run_button(label='S2 - CUDA check of the MoLab preinstalled python (versions, TF32 flags, kernels)')
    mo.vstack([mo.md('## S2 - environment (preinstalled python only; no pinned-stack attempt)'), cuda_btn])
    return (cuda_btn,)


@app.cell
def _(H, cuda_btn, json, mo):
    mo.stop(not cuda_btn.value, mo.md('_Press S2 once S1b is done. Every later job refuses to start without a passing S2._'))
    _report = H.cuda_check(H.sys.executable)
    _keys = ('ok', 'python', 'torch', 'torch_cuda', 'cudnn_version', 'cudnn_allow_tf32', 'matmul_allow_tf32',
             'float32_matmul_precision', 'transformers', 'numpy', 'device', 'capability', 'arch_list', 'arch_listed',
             'kernels_ok', 'kernel_error', 'error')
    mo.md('```\n' + json.dumps({k: _report.get(k) for k in _keys}, indent=1) + '\n```\n'
          + ('CUDA check passed.' if _report.get('ok') else '**CUDA check FAILED: STOP and report.**'))
    return


@app.cell
def _(H, mo):
    refresh = mo.ui.refresh(options=['10s', '30s', '1m'], default_interval='10s')
    mo.vstack([mo.md('Auto-refresh of the job views below (read only):'), refresh])
    return (refresh,)


# ---------------------------------------------------------------------------------------------------------- S3
@app.cell
def _(mo):
    old_btn = mo.ui.run_button(label='S3a - OLD code (ert_launch.py, E27C_10V_ERT, pairs 0 1, 3 steps; background; loads 3 CLIPs; the first load of the sandbox, S6 when it runs first, downloads them)')
    old_retry = mo.ui.run_button(label='retry S3a after a failure (max 2 attempts)')
    mo.vstack([mo.md('## S3 - OLD code: the original Exp28 ERT launcher, unchanged'), old_btn, old_retry])
    return old_btn, old_retry


@app.cell
def _(H, mo, old_btn, old_retry):
    mo.stop(not (old_btn.value or old_retry.value), mo.md('_Run S1 and S2 first, then press S3a._'))
    mo.stop(not H.env_ok(), mo.md('STOP: the S2 CUDA check has not passed.'))
    mo.stop(not (H.OLD_CODE / 'ert_launch.py').exists(), mo.md('STOP: the bundle is not unpacked.'))
    _status = H.start_job('old', H.old_command([0, 1], 3, H.ROOT / 'out_old'), H.OLD_CODE, retry=bool(old_retry.value), label=H.ENV_LABEL)
    mo.md(f'old job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _status = H.job_status('old')
    _tail = H.tail_text(H.LOGS / 'old.log', 14)
    _rows = [row for row in _tail.splitlines() if '"event"' in row or 'Error' in row or 'Traceback' in row]
    mo.md(f'**old state `{_status["state"]}`** rc=`{_status.get("rc", "")}`\n\n```\n' + '\n'.join(_rows[-8:] or [_tail[-600:]]) + '\n```')
    return


@app.cell
def _(mo):
    extras_ok = mo.ui.switch(label='I want the OPTIONAL runs (old repeat; pair 49 x 300 steps; pairs 0 and 1 x 300 steps for old and new). Each takes several minutes.')
    old2_btn = mo.ui.run_button(label='S3b - OPTIONAL old repeat (same command; measures the old code run-to-run noise)')
    old300_btn = mo.ui.run_button(label='S3c - OPTIONAL old pair 49, 300 steps (about 5-12 min)')
    old300p_btn = mo.ui.run_button(label='S3d - OPTIONAL old pairs 0 and 1, 300 steps (2 pairs, estimate 10-25 min, not measured)')
    old300p_retry = mo.ui.run_button(label='retry S3d after a failure (max 2 attempts)')
    mo.vstack([mo.md('### Optional old runs (off until the switch is on)'), extras_ok, old2_btn, old300_btn, old300p_btn, old300p_retry])
    return extras_ok, old2_btn, old300_btn, old300p_btn, old300p_retry


@app.cell
def _(H, extras_ok, mo, old2_btn):
    mo.stop(not old2_btn.value, mo.md('_Optional old repeat not started._'))
    mo.stop(not extras_ok.value, mo.md('Switch is off: refused.'))
    mo.stop(H.job_status('old')['state'] != 'done', mo.md('Run S3a to completion first.'))
    _status = H.start_job('old_run2', H.old_command([0, 1], 3, H.ROOT / 'out_old_run2'), H.OLD_CODE, label=H.ENV_LABEL)
    mo.md(f'old_run2 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, extras_ok, mo, old300_btn):
    mo.stop(not old300_btn.value, mo.md('_Optional old 300-step run not started._'))
    mo.stop(not extras_ok.value, mo.md('Switch is off: refused.'))
    mo.stop(H.job_status('old')['state'] != 'done', mo.md('Run S3a to completion first.'))
    _status = H.start_job('old300', H.old_command([49], 300, H.ROOT / 'out_old300'), H.OLD_CODE, label=H.ENV_LABEL)
    mo.md(f'old300 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, extras_ok, mo, old300p_btn, old300p_retry):
    mo.stop(not (old300p_btn.value or old300p_retry.value), mo.md('_Optional old pairs 0 and 1 x 300 steps not started._'))
    mo.stop(not extras_ok.value, mo.md('Switch is off: refused.'))
    mo.stop(H.job_status('old')['state'] != 'done', mo.md('Run S3a to completion first.'))
    _status = H.start_job('old300_p01', H.old_command([0, 1], 300, H.ROOT / 'out_old300_p01'), H.OLD_CODE,
                          retry=bool(old300p_retry.value), label=H.ENV_LABEL)
    mo.md(f'old300_p01 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


# ---------------------------------------------------------------------------------------------------------- S4
@app.cell
def _(mo):
    new1_btn = mo.ui.run_button(label='S4a - NEW code run 1 (--pair_start 0 --pair_end 2 --steps 3 --log_every 1; background)')
    new2_btn = mo.ui.run_button(label='S4b - NEW code run 2 (identical command; determinism)')
    new_retry = mo.ui.run_button(label='retry S4a/S4b after a failure (max 2 attempts per job)')
    new300_btn = mo.ui.run_button(label='S4c - OPTIONAL new pair 49, 300 steps, log_every 10 (needs the optional switch above)')
    new300p_btn = mo.ui.run_button(label='S4d - OPTIONAL new pairs 0 and 1, 300 steps, log_every 10 (needs the optional switch; run S3d first)')
    new300p_retry = mo.ui.run_button(label='retry S4d after a failure (max 2 attempts)')
    mo.vstack([mo.md('## S4 - NEW code (src/ORERT_Attack) twice'), new1_btn, new2_btn, new_retry, new300_btn, new300p_btn, new300p_retry])
    return new1_btn, new2_btn, new300_btn, new300p_btn, new_retry, new300p_retry


@app.cell
def _(H, mo, new1_btn, new_retry):
    mo.stop(not new1_btn.value, mo.md('_Press S4a after S3a is done._'))
    mo.stop(not H.env_ok(), mo.md('STOP: the S2 CUDA check has not passed.'))
    mo.stop(H.job_status('old')['state'] != 'done', mo.md('Run S3a to completion first (the control keeps the order old, new1, new2).'))
    _status = H.start_job('new_run1', H.new_command('--pair_start 0 --pair_end 2 --steps 3 --log_every 1', H.ROOT / 'out_new_run1'),
                          H.ENTRY, retry=bool(new_retry.value), label=H.ENV_LABEL)
    mo.md(f'new_run1 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, mo, new2_btn, new_retry):
    mo.stop(not new2_btn.value, mo.md('_Press S4b after S4a is done._'))
    mo.stop(H.job_status('new_run1')['state'] != 'done', mo.md('Run S4a to completion first.'))
    _status = H.start_job('new_run2', H.new_command('--pair_start 0 --pair_end 2 --steps 3 --log_every 1', H.ROOT / 'out_new_run2'),
                          H.ENTRY, retry=bool(new_retry.value), label=H.ENV_LABEL)
    mo.md(f'new_run2 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, extras_ok, mo, new300_btn):
    mo.stop(not new300_btn.value, mo.md('_Optional new 300-step run not started._'))
    mo.stop(not extras_ok.value, mo.md('Switch is off: refused.'))
    mo.stop(H.job_status('new_run2')['state'] != 'done', mo.md('Run S4a and S4b first.'))
    _status = H.start_job('new300', H.new_command('--pair_start 49 --pair_end 50 --steps 300 --log_every 10', H.ROOT / 'out_new300'),
                          H.ENTRY, label=H.ENV_LABEL)
    mo.md(f'new300 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, extras_ok, mo, new300p_btn, new300p_retry):
    mo.stop(not (new300p_btn.value or new300p_retry.value), mo.md('_Optional new pairs 0 and 1 x 300 steps not started._'))
    mo.stop(not extras_ok.value, mo.md('Switch is off: refused.'))
    mo.stop(H.job_status('new_run2')['state'] != 'done', mo.md('Run S4a and S4b first.'))
    mo.stop(H.job_status('old300_p01')['state'] != 'done',
            mo.md('Run S3d (old pairs 0 and 1, 300 steps) to completion first: the old and new 300-step jobs run in order, never at the same time.'))
    _status = H.start_job('new300_p01', H.new_command('--pair_start 0 --pair_end 2 --steps 300 --log_every 10', H.ROOT / 'out_new300_p01'),
                          H.ENTRY, retry=bool(new300p_retry.value), label=H.ENV_LABEL)
    mo.md(f'new300_p01 job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _lines = []
    for _name in ('new_run1', 'new_run2', 'old_run2', 'old300', 'new300', 'old300_p01', 'new300_p01'):
        _s = H.job_status(_name)
        if _s['state'] != 'not_started':
            _steps = H.re.findall(r'pair:(\d+) step:(\d+)', H.tail_text(H.LOGS / f'{_name}.log', 30))
            _lines.append(f'{_name}: `{_s["state"]}` rc=`{_s.get("rc", "")}` last step line `{_steps[-1] if _steps else "none"}`')
    _cache = (sum(p.stat().st_size for p in H.CACHE.rglob('*') if p.is_file() and not p.is_symlink()) / 1e9
              if H.CACHE.exists() else 0.0)
    mo.md('\n\n'.join(_lines or ['_No NEW job started yet._']) + f'\n\nModel cache size: `{_cache:.2f} GB`')
    return


# ---------------------------------------------------------------------------------------------------------- S5
@app.cell
def _(mo):
    cmp_btn = mo.ui.run_button(label='S5 - compare old / new1 / new2 / reference and print the neutral conclusion (CPU)')
    long_btn = mo.ui.run_button(label='S5b - OPTIONAL pair 49 x 300 steps: old vs new vs reference drift (measurement only)')
    long01_btn = mo.ui.run_button(label='S5c - OPTIONAL pairs 0 and 1 x 300 steps: old vs new vs stored runs, pre-registered three-tier verdict on the final D (CPU)')
    mo.vstack([mo.md('## S5 - comparison (needs S3a, S4a, S4b done)'), cmp_btn, long_btn, long01_btn])
    return cmp_btn, long_btn, long01_btn


@app.cell
def _(H, cmp_btn, json, mo):
    mo.stop(not cmp_btn.value, mo.md('_Press S5 after S3a, S4a and S4b are done._'))
    _need = [n for n in ('old', 'new_run1', 'new_run2') if H.job_status(n)['state'] != 'done']
    mo.stop(bool(_need), mo.md(f'Jobs not done: `{_need}`; nothing to compare.'))
    _old2 = H.ROOT / 'out_old_run2' if H.job_status('old_run2')['state'] == 'done' else None
    _result = H.run_cmd(['sh', '-c', H.compare_command(H.ROOT / 'out_old', H.ROOT / 'out_new_run1', H.ROOT / 'out_new_run2', _old2)], timeout=300)
    _verdict = H.read_json(H.ROOT / 'verdict_control.json') or {}
    _v = _verdict.get('verdict', {})
    mo.vstack([mo.md(f'### Control verdict: `{_v.get("overall", "NO VERDICT")}`\n\n{_v.get("explanation", "")}'),
               mo.md('```\n' + _result['out'] + _result['err'][-500:] + '\n```'),
               mo.md('Explanations (numeric conditions, no preference):\n```json\n'
                     + json.dumps(_v.get('explanations', {}), indent=1) + '\n```\nPNG comparison:\n```json\n'
                     + json.dumps(_verdict.get('png', {}), indent=1) + '\n```\nChecks:\n```json\n'
                     + json.dumps(_verdict.get('checks', {}), indent=1) + '\n```\n' + _v.get('limitation', ''))])
    return


@app.cell
def _(H, json, long_btn, mo):
    mo.stop(not long_btn.value, mo.md('_Optional 300-step comparison not started._'))
    _need = [n for n in ('old300', 'new300') if H.job_status(n)['state'] != 'done']
    mo.stop(bool(_need), mo.md(f'Jobs not done: `{_need}`.'))
    _cmd = ' '.join([H.shlex.quote(H.sys.executable), H.shlex.quote(str(H.CTRL / 'compare_control.py')), 'long', '--reference',
                     H.shlex.quote(str(H.REFERENCE)), '--old-dir', H.shlex.quote(str(H.ROOT / 'out_old300')), '--new1-log',
                     H.shlex.quote(str(H.LOGS / 'new300.log')), '--pairs', '49', '--output', H.shlex.quote(str(H.ROOT / 'long_pair49.json'))])
    _result = H.run_cmd(['sh', '-c', _cmd], timeout=300)
    _long = H.read_json(H.ROOT / 'long_pair49.json') or {}
    mo.md('```\n' + _result['out'] + _result['err'][-500:] + '\n```\nFinal D (old, new, stored):\n```json\n'
          + json.dumps(_long.get('final_D', {}), indent=1) + '\n```\n' + _long.get('note', ''))
    return


@app.cell
def _(H, json, long01_btn, mo):
    mo.stop(not long01_btn.value, mo.md('_Optional S5c (pairs 0 and 1 x 300 steps) not started._'))
    _need = [n for n in ('old300_p01', 'new300_p01') if H.job_status(n)['state'] != 'done']
    mo.stop(bool(_need), mo.md(f'Jobs not done: `{_need}`.'))
    _result = H.run_cmd(['sh', '-c', H.long01_command()], timeout=600)
    _long = H.read_json(H.ROOT / 'long_pairs01.json') or {}
    _v = _long.get('verdict', {})
    mo.vstack([mo.md(f'### Pairs 0 and 1 x 300 steps: `{_v.get("overall", "NO VERDICT")}` (pre-registered tiers; measurement, no cause claimed)\n\n'
                     f'{_v.get("explanation", "")}\n\n{_v.get("limitation", "")}'),
               mo.md('```\n' + _result['out'] + _result['err'][-500:] + '\n```'),
               mo.md('Per pair (final D, tiers, PNG metrics, steps 1..3, validity):\n```json\n'
                     + json.dumps({'new_tiers': _v.get('new_tiers'), 'old_tiers': _v.get('old_tiers'),
                                   'validity': _long.get('validity'),
                                   'per_pair': {p: {k: r.get(k) for k in ('old', 'new', 'rel_diff_new_old', 'stored_lo', 'stored_hi',
                                                                         'png_old_vs_new', 'png_linf_vs_source', 'dev_steps_1_to_3_old_new')}
                                                for p, r in (_long.get('per_pair') or {}).items()}}, indent=1)[:9000] + '\n```')])
    return


# ---------------------------------------------------------------------------------------------------------- S6
@app.cell
def _(mo):
    diag_ok = mo.ui.switch(label='I confirm S2 passed and I want the step-1 tensor diagnostic (loads the CLIPs three times, four with the contiguous dump; each load reads about 6.7 GB of cache; estimate up to 10 min, not measured; the first load of a fresh sandbox also downloads the checkpoints)')
    diag_contig = mo.ui.switch(label='also dump the new code with the raw DataLoader layout (contiguous NCHW; layout experiment, one more dump, about 1 min)')
    diag_btn = mo.ui.run_button(label='S6 - step-1 dumps: old, old repeat, new (Exp27 layout) and the comparisons')
    diag_retry = mo.ui.run_button(label='retry S6 after a failure (max 2 attempts)')
    mo.vstack([mo.md('## S6 - step-1 tensor diagnostic (run it right after S2; off until confirmed)\n\nSeparate script `molab_control/diagnose_step1.py`: imports each '
                     'code base read-only and calls its public functions in the order of the attack loop; it patches nothing. Dumps: `dump_old` and '
                     '`dump_old_repeat` (the old code twice, the run-to-run noise of this GPU), `dump_orert` (the new code; the source/target are '
                     'handed over by the real function `exp27_layout`, the layout the old loader produces) and, if the second switch is on, '
                     '`dump_contiguous` (the raw DataLoader layout). Comparisons: `cmp_old_vs_orert` (expected: identical), `cmp_old_vs_old` (noise), '
                     'optional `cmp_old_vs_contiguous`. Each dump also stores the strides of source, target, target views, views and delta. '
                     'Press `dump_contiguous` BEFORE the first S6 press: a finished job is never relaunched. A failure here does not affect S3a-S5.'), diag_ok, diag_contig, diag_btn, diag_retry])
    return diag_btn, diag_contig, diag_ok, diag_retry


@app.cell
def _(H, diag_btn, diag_contig, diag_ok, diag_retry, mo):
    mo.stop(not (diag_btn.value or diag_retry.value), mo.md('_S6 not started._'))
    mo.stop(not diag_ok.value, mo.md('Switch is off: refused.'))
    mo.stop(not H.env_ok(), mo.md('STOP: the S2 CUDA check has not passed.'))
    mo.stop(not (H.CTRL / 'diagnose_step1.py').exists(), mo.md('STOP: the bundle is not unpacked (S1b).'))
    _status = H.start_job('diag', H.diag_command(H.ROOT / 'out_diag', contiguous=bool(diag_contig.value)), H.ROOT,
                          retry=bool(diag_retry.value), label=H.ENV_LABEL)
    mo.md(f'diag job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, json, mo, refresh):
    refresh
    _status = H.job_status('diag')
    _text = f'**diag state `{_status["state"]}`** rc=`{_status.get("rc", "")}`\n\n```\n' + H.tail_text(H.LOGS / 'diag.log', 8) + '\n```'
    if _status['state'] == 'done':
        for _name in ('cmp_old_vs_orert', 'cmp_old_vs_old', 'cmp_old_vs_contiguous'):
            _cmp = H.read_json(H.ROOT / 'out_diag' / f'{_name}.json')
            if _cmp is None:
                continue
            _bad = [r for r in _cmp.get('rows', []) if r.get('identical') is False][:6]
            _text += (f'\n\n`{_name}`: first divergent item = `{_cmp.get("first_divergent")}`, all identical = `{_cmp.get("all_identical")}`, '
                      f'divergent quantities = `{_cmp.get("divergent_groups")}`'
                      + '\n```json\n' + json.dumps(_bad, indent=1)[:1500] + '\n```')
        for _name in ('dump_old', 'dump_old_repeat', 'dump_orert', 'dump_contiguous'):
            _meta = (H.read_json(H.ROOT / 'out_diag' / f'{_name}.json') or {}).get('meta')
            if _meta:
                _text += f'\n\n`{_name}` meta: ' + json.dumps({k: _meta.get(k) for k in ('layout', 'source_strides', 'target_strides', 'target_views_strides', 'views_strides', 'delta_strides', 'cudnn_allow_tf32', 'matmul_allow_tf32', 'tf32_after_run', 'tf32_changed_by_code')})
    mo.md(_text)
    return


# ---------------------------------------------------------------------------------------------------------- S7
@app.cell
def _(mo):
    export_btn = mo.ui.run_button(label='S7 - build the small results zip and show the inline download (sha256 printed)')
    mo.vstack([mo.md('## S7 - export\n\nThe sandbox can be reclaimed and a marimo `.py` file does **not** store cell output, '
                     'so the browser download is the only durable copy. Right after S7: click the download link, save the zip '
                     'locally, compute `Get-FileHash -Algorithm SHA256 orert_control_results.zip` on your machine and compare it '
                     'with the sha256 printed below BEFORE doing anything else. The Hugging Face cache is never included.'), export_btn])
    return (export_btn,)


@app.cell
def _(H, export_btn, mo):
    mo.stop(not export_btn.value, mo.md('_Press S7 when the stages you wanted are finished._'))
    _data = H.export_zip()
    _digest = H.hashlib.sha256(_data).hexdigest()
    mo.stop(len(_data) > 8_000_000, mo.md(f'Results zip is {len(_data)} bytes (> 8 MB); not embedded. Report.'))
    _names = H.zipfile.ZipFile(H.io.BytesIO(_data)).namelist()      # member names only, never contents
    mo.vstack([mo.md(f'**results zip**: `{len(_data)}` bytes, sha256 `{_digest}`. Download it NOW (the zip is not saved on disk '
                     'in the sandbox, only offered here) and verify the sha256 locally.'),
               mo.md(f'Members: `{len(_names)}`' + (f' (first 400 shown)' if len(_names) > 400 else '')
                     + '\n```\n' + '\n'.join(_names[:400]) + '\n```'),
               mo.download(data=_data, filename='orert_control_results.zip', mimetype='application/zip',
                           label='Download orert_control_results.zip')])
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _rows = [H.board_row(name) for name in H.JOBS]
    mo.vstack([mo.md('### Job board'), mo.ui.table(_rows, selection=None)])
    return


if __name__ == '__main__':
    app.run()
