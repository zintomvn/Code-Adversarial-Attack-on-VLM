# /// script
# [tool.marimo]
# name = "ORERT pairs 200-249"
# version = "0.1.0"
# ///
import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium", app_title="ORERT pairs 200-249")


# ---------------------------------------------------------------------------------------------------------- intro
@app.cell
def _():
    import marimo as mo

    mo.md(r'''# ORERT attack, image pairs 200-249, on MoLab (21/12/2026)

**Research objective.** Generate the ORERT (ERT200 configuration of Exp27) adversarial images for the FOA image pairs 200..249 (50 pairs, default
parameters, 300 steps) with the code of `src/ORERT_Attack` exactly as pushed to GitHub (commit pinned below), run through the command of the
README inside a virtual environment. The surrogate CLIPs (B16, B32, Laion g-14) only optimise; the held-out VLMs measure later
(each VLM captions the clean target as its own reference, the judge gpt-4o-mini compares it with its caption of the adversarial image; the LLaVA
caption bank is an attack anchor only). **This notebook does none of the measuring: no caption, no judge, no API key.**

Ladder, every result is labelled with the environment that produced it:
**R0** environment report, **R1** fetch only `src/ORERT_Attack` of the pinned commit with git and verify the sha256 of its 24 files (optional zip fallback, off by default),
**R2** upload and verify the 50 + 50 pair images, **A** the README environment (`conda` python 3.10 if conda exists, else `uv venv --python 3.10`; `pip install -r requirements.txt`; real CUDA kernel probe inside that venv),
**B** only if A failed: a venv that sees the MoLab preinstalled torch stack (tests the code, not the pinned stack), **T0** pixel preflight of the 50 pairs against the caption bank (CPU),
**T** README command on pair 200 with 3 steps (gate for P), **P** the production run of pairs 200..249 (background job, off until a switch is on),
**progress** readout, **E** export (partial or final, in-page downloads under 8 MB each).

Rules: every write is under `/marimo/orert_*`; nothing under `/marimo/exp31*` and no other notebook is touched or stopped; one job at a time (state JSON plus /proc start time);
a stage that fails twice stops. Weights are fetched inside MoLab only (`HF_HOME=/marimo/orert_model_cache`). The attack's own MoLab guard is never bypassed.''')
    return (mo,)


# ---------------------------------------------------------------------------------------------------------- setup
@app.cell
def _(mo):
    import hashlib, io, json, math, os, re, shlex, shutil, statistics, struct, subprocess, sys, time, zipfile, zlib
    from pathlib import Path, PurePosixPath
    from types import SimpleNamespace

    # --- guard: MoLab only (linux + /marimo). No environment variable and no test seam: the tests redirect the base by
    # monkeypatching pathlib.Path and sys.platform around the direct call of this cell function (run_setup in the tests).
    BASE = Path('/marimo')
    if not (sys.platform.startswith('linux') and BASE.is_dir()):
        raise RuntimeError('This notebook runs only on MoLab (linux with /marimo). Refusing to run anywhere else.')

    # --- the pinned code (public repository, only src/ORERT_Attack is fetched)
    PINNED_COMMIT = '32fdcfd42f340623fa472af4a0dc6d778b39f018'
    REPO_URL = 'https://github.com/zintomvn/Code-Adversarial-Attack-on-VLM.git'
    BRANCH = 'research/exp-history-20261212'
    SPARSE_PATH = 'src/ORERT_Attack'

    # BEGIN GENERATED CONSTANTS (build_run_images.py rewrites this block)
    IMAGES_SHA256 = 'f25db9230f782847fafd2260736f712988248c3f82cddd976365cca593fe581e'
    IMAGES_ZIP_BYTES = 12826029
    CODE_ZIP_SHA256 = 'fa90e4314332b6fa973b7ca15ee225555f6da0c84e34ed0adb95dfdd9ce72247'
    CODE_ZIP_BYTES = 288500
    CODE_MANIFEST = {
        'src/ORERT_Attack/.gitignore': 'b0f7ae4cd55d7a0cd8ce896201681970aed702d54c9fad79834543091b0fd6e3',
        'src/ORERT_Attack/ERTAttack.py': '38fe40b86771e66829492e817e8932a6df23634e10b1acca662375f3b0d407f6',
        'src/ORERT_Attack/README.md': 'c74b90a700474cd74e99406704a2f11d5f3f74a2f858f2c1386925e34a24369d',
        'src/ORERT_Attack/blackbox_text_generation.py': 'ab4f62fb396d0f03a57cfd7d1b0984cb667ff57c8aed83b3909779edc930b487',
        'src/ORERT_Attack/ert_transport/__init__.py': '9d4901b9975bcfd2003ad271df637da0b8187208aeb08a2780f5eea2042e30bd',
        'src/ORERT_Attack/ert_transport/losses.py': '8012c34be2672e6f666304743f9eef7a934ade86ef826a4f92d1f665033b476d',
        'src/ORERT_Attack/ert_transport/solver.py': 'b79073ccf72ff3f05195bdd395af3f70a84a8587c214654a9fff95128153fbde',
        'src/ORERT_Attack/ert_transport/structure.py': 'a50aa2124f218d14d602481e20684b5f5624f4ff9463e14ecbae19f0f56208c3',
        'src/ORERT_Attack/generate_adversarial_examples_ERT.py': '817628337125dd4abbc8cfd86d8cf4ec0bf232aac0c6815a0111a791c2423691',
        'src/ORERT_Attack/gpt_evaluate.py': '8535e8ea8db9f53c21186d782d9a195e5ef376cf741172b548580144c62ef193',
        'src/ORERT_Attack/requirements.txt': '9a11737e63bc770d6dc0881af3d3d99202dccba4d463fdd2cb3471b796ec8747',
        'src/ORERT_Attack/requirements_eval.txt': 'e4dac26cea0f7a54472fc42264fb4a7a0e3f5bb6dac4fd9facd69715300e9989',
        'src/ORERT_Attack/resources/captions/caption_bank.json': 'd765cc84693aef16b89c44fcdd63ab6b565855d6da81290f2cc2a0e5e63d9a9e',
        'src/ORERT_Attack/resources/graphs/graph_bank.json': '3acc315f31254c90a041c2cec95439a130a2c3029833594a864861a619e77247',
        'src/ORERT_Attack/resources/images/.gitignore': '240a3e0d37d2e86b614063f5347eb02d4f99ca6c254de6b82871ff8d95532a7d',
        'src/ORERT_Attack/surrogates/FeatureExtractors/Base.py': 'c5a25e1153ef373f00a4c207dc54e5ff363ac5283ed9167bd1a3d87b6097f577',
        'src/ORERT_Attack/surrogates/FeatureExtractors/ClipB16.py': '358e627e3732ca287165b7951d22acc9363be0ad8697577d1bb7820113f921e9',
        'src/ORERT_Attack/surrogates/FeatureExtractors/ClipB32.py': '178647fc1a7de2f26b01b84e291856de39388fa4b83ab8a2d5ab435c774aa119',
        'src/ORERT_Attack/surrogates/FeatureExtractors/ClipLaion.py': '0229d081c75a26e6288709da011428561dcd81b1faecf3bb56eb1077db9f627e',
        'src/ORERT_Attack/surrogates/FeatureExtractors/Ensemble.py': 'e0973a6aae376bf86e4c33672d77c8c3dbc08e4804fc0c602c0c2e98b91d9b9e',
        'src/ORERT_Attack/surrogates/FeatureExtractors/__init__.py': 'caf0232c34e5d24cfe7cd0153ef45f8a215cd3775c120384474c43b4d47228f8',
        'src/ORERT_Attack/surrogates/__init__.py': 'c4687d044999a229eed9a88ca71232e7b3b96930d16e115ef279552e75ab10d2',
        'src/ORERT_Attack/tools/build_banks.py': '75297769d2fe2193ded0cca2504aed94b9d1ef99b2fcc777b2f47bc11f9e0552',
        'src/ORERT_Attack/utils.py': '41211c3d3d86663f174487253e82d426b4b41ccca51fa3213e4fabaed60ed821',
    }
    # END GENERATED CONSTANTS

    PAIR_START, PAIR_END, TEST_PAIR = 200, 250, 200
    CHUNK_MAX = 2 * 1024 * 1024
    EXPORT_CAP = 8_000_000           # in-page download cap per zip (same cap as the control notebook)
    EXPORT_RESERVE = 64_000          # room for manifest.json and zip directory in the greedy split
    EXPORT_EVERY = 10                # finished pairs between two exports (advice shown in the progress view)
    PRIOR_SEC_PER_PAIR = 226         # measured earlier on this GPU model for 300 steps (torch 2.11 stack): prior, not a measurement here
    RUN, UPLOAD, CACHE = BASE / 'orert_run', BASE / 'orert_run_upload', BASE / 'orert_model_cache'
    CODE = RUN / 'code'
    ATTACK = CODE / 'src' / 'ORERT_Attack'
    IMAGES_ROOT = ATTACK / 'resources' / 'images'
    VENV_A, VENV_B = RUN / 'venv_readme', RUN / 'venv_fallback'
    OUT_TEST, OUT_PROD = RUN / 'out_test', RUN / 'out_200_249'
    STATE, LOGS, EXPORT = RUN / 'state', RUN / 'logs', RUN / 'export'
    MIN_FREE_GPU_MIB = 24000         # one attack process (3 CLIPs, 10 views); Exp31 lanes used about 22 GB each
    MIN_FREE_DISK_GB = 10            # the CLIP checkpoints (about 7 GB, estimate)
    MIN_FREE_DISK_ENV_GB = 20        # venv with the pinned torch stack (about 5 GB, estimate) plus checkpoints
    INSTALL_TIMEOUT = 2700           # seconds, pip/uv install of requirements.txt
    JOBS = ('env_a', 'test', 'prod')
    ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
    ENV_LABELS = {'A': 'readme-venv', 'B': 'venv-system-site-packages'}
    B_NOTE = ('FALLBACK STACK: results of this environment test the code on the MoLab preinstalled torch stack, not the pinned stack '
              '(torch 2.6.0, transformers 4.49.0) of requirements.txt; the README documents this.')
    CORE_B = ('torch', 'torchvision', 'numpy', 'transformers')
    SMALL_B = {'tqdm': 'tqdm', 'PIL': 'pillow', 'accelerate': 'accelerate', 'safetensors': 'safetensors',
               'huggingface_hub': 'huggingface-hub', 'tokenizers': 'tokenizers'}
    PNG_SIG, PNG_IEND = b'\x89PNG\r\n\x1a\n', b'\x00\x00\x00\x00IEND\xaeB`\x82'
    A_UNFIXABLE = re.compile(r'No matching distribution|Could not find a version that satisfies|No solution found when resolving|ResolutionImpossible'
                             r'|unsatisfiable|no wheels? with a matching|not supported on this platform|Requested python .* not found', re.I)
    FLOAT = r'[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)'
    STEP_RE = re.compile(rf'pair:(\d+) step:(\d+) G:({FLOAT}) O:({FLOAT}) L_E:({FLOAT}) L_R:({FLOAT}) D:({FLOAT})')
    FINAL_RE = re.compile(rf'pair:(\d+) linf:({FLOAT}) quantized_linf:({FLOAT}) D:({FLOAT})')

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

    def utc_now():
        return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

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

    # --- background jobs: one process per name, state json (pid + /proc start time), exit-code file, log file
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

    def archive_previous_attempt(name, out_dir=None, move_output=True):
        """Before a new attempt: move the old log to <name>.attempt<N>.log. With move_output the old output dir also moves to
        <out_dir>.attempt<N> (test stage: a failed attempt's PNG must not be read as a pass). The production run passes
        move_output=False: its finished PNGs stay in place because the attack skips a pair whose PNG exists (resume)."""
        _, _, log_path = job_files(name)
        safe(log_path)
        moved = {}
        out_dir = safe(out_dir) if out_dir is not None and move_output else None
        if not log_path.exists() and (out_dir is None or not out_dir.exists()):
            return moved
        index = 1
        while safe(LOGS / f'{name}.attempt{index}.log').exists() or (
                out_dir is not None and safe(out_dir.parent / f'{out_dir.name}.attempt{index}').exists()):
            index += 1
        if log_path.exists():
            target = safe(LOGS / f'{name}.attempt{index}.log')
            os.replace(safe(log_path), target)
            moved['log'] = str(target)
        if out_dir is not None and out_dir.exists():
            target = safe(out_dir.parent / f'{out_dir.name}.attempt{index}')
            os.replace(out_dir, target)
            moved['output'] = str(target)
        return moved

    def launch_env(extra=None):
        """Environment of a job. ERT_ALLOW_NON_MOLAB is removed: the guard of the attack code is never bypassed."""
        env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HOME=str(CACHE), HF_HUB_CACHE=str(CACHE / 'hub'),
                   HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', PIP_DISABLE_PIP_VERSION_CHECK='1',
                   UV_CACHE_DIR=str(RUN / 'uv_cache'), UV_PYTHON_INSTALL_DIR=str(RUN / 'uv_python'), UV_HTTP_TIMEOUT='300',
                   UV_LINK_MODE='copy', PIP_CACHE_DIR=str(RUN / 'pip_cache'), CONDA_PKGS_DIRS=str(RUN / 'conda_pkgs'), **(extra or {}))
        env.pop('ERT_ALLOW_NON_MOLAB', None)
        return env

    def launch_job(name, command, cwd, out_dir=None, move_output=True, retry=False, label='', meta_extra=None):
        """Start `command` (a shell string) detached. Never starts a second process while one is alive, never re-runs a finished
        job, a failed job only on explicit retry and at most twice in total."""
        status = job_status(name)
        if status['state'] in ('running', 'done'):
            return {**status, 'launched': False, 'note': f'{status["state"]}: not launched again'}
        if status['state'] in ('failed', 'died'):
            if not retry:
                return {**status, 'launched': False, 'note': 'failed earlier; use the retry button of this stage (max 2 attempts), otherwise report and do not retry'}
            if status.get('attempts', 1) >= 2:
                return {**status, 'launched': False, 'note': 'STOP: failed twice, report instead of improvising'}
        meta_path, exit_path, log_path = job_files(name)
        for path in (meta_path, exit_path, log_path):
            safe(path)
        LOGS.mkdir(parents=True, exist_ok=True)
        STATE.mkdir(parents=True, exist_ok=True)
        if exit_path.exists():
            exit_path.unlink()
        archived = archive_previous_attempt(name, out_dir, move_output)
        wrapped = f'( {command} ) ; echo $? > {shlex.quote(str(exit_path))}'
        with open(log_path, 'wb') as handle:   # fresh log for this attempt (the old one was archived above)
            handle.write(f'\n=== {name} start {utc_now()} {label} ===\n'.encode())
            handle.flush()
            process = subprocess.Popen(['sh', '-c', wrapped], stdout=handle, stderr=subprocess.STDOUT, cwd=str(cwd),
                                       env=launch_env(), start_new_session=True)
        meta = {'pid': process.pid, 'pid_start': proc_start(process.pid), 'command': command, 'cwd': str(cwd),
                'label': label, 'started_utc': utc_now(), 'started_epoch': time.time(),
                'attempts': status.get('attempts', 0) + 1, 'archived_previous': archived, **(meta_extra or {})}
        write_json(meta_path, meta)
        return {**meta, 'state': 'running', 'launched': True}

    def other_running(name, proc_root='/proc'):
        """Names of the other jobs that are alive: one process at a time (GPU, disk, no concurrency noise)."""
        return [other for other in JOBS if other != name and job_status(other, proc_root)['state'] == 'running']

    def start_job(name, command, cwd, out_dir=None, move_output=True, retry=False, label='', proc_root='/proc', need_gpu=True,
                  min_disk_gb=MIN_FREE_DISK_GB, meta_extra=None):
        """launch_job behind the gates: serial lock, free GPU memory (GPU jobs), free disk. Returns a dict with 'note'."""
        busy = other_running(name, proc_root)
        if busy:
            return {'launched': False, 'state': 'blocked', 'note': f'STOP: job(s) {busy} are still running; one job at a time.'}
        if need_gpu:
            free = gpu_free_mib()
            if free is not None and free < MIN_FREE_GPU_MIB:
                return {'launched': False, 'state': 'blocked',
                        'note': f'STOP: {free} MiB GPU memory free < {MIN_FREE_GPU_MIB}; report, do not kill anything.'}
        if free_disk_gb() < min_disk_gb:
            return {'launched': False, 'state': 'blocked', 'note': f'STOP: {free_disk_gb():.1f} GB disk free < {min_disk_gb}.'}
        smi = run_cmd(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw',
                       '--format=csv'], timeout=30)
        write_json(STATE / f'{name}.gpu_before.json', {'nvidia_smi': smi['out'], 'time': utc_now()})
        return launch_job(name, command, cwd, out_dir=out_dir, move_output=move_output, retry=retry, label=label, meta_extra=meta_extra)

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

    def job_env(name):
        """The environment a job was LAUNCHED in (label and python stored in its state json), never the one that is selected now:
        results are labelled with the environment that produced them even if another environment passes later."""
        meta = read_json(job_files(name)[0]) or {}
        if meta.get('env_label') and meta.get('env_python'):
            return {'label': meta['env_label'], 'python': meta['env_python']}
        return None

    def env_note(label):
        return B_NOTE if label == ENV_LABELS['B'] else ''

    # --- PNG helpers without PIL (header and trailer checks, pixel hash with a small decoder when PIL is absent)
    def png_info(path):
        data = Path(path).read_bytes()
        info = {'bytes': len(data), 'complete': False, 'valid': False}
        if len(data) < 45 or not data.startswith(PNG_SIG) or data[12:16] != b'IHDR':
            return info
        info['width'], info['height'] = struct.unpack('>II', data[16:24])
        info['bit_depth'], info['color_type'], info['interlace'] = data[24], data[25], data[28]
        info['complete'] = data.endswith(PNG_IEND)
        info['rgb8'] = info['bit_depth'] == 8 and info['color_type'] == 2 and info['interlace'] == 0
        info['valid'] = bool(info['complete'] and info['rgb8'] and info['width'] == 224 and info['height'] == 224)
        return info

    def decode_png_rgb8(data):
        """Pixels (H*W*3 bytes) of an 8-bit RGB non-interlaced PNG; used only when PIL is not importable."""
        width, height = struct.unpack('>II', data[16:24])
        pos, idat = 8, []
        while pos < len(data):
            length = struct.unpack('>I', data[pos:pos + 4])[0]
            kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
            pos += 12 + length
            if kind == b'IDAT':
                idat.append(body)
            elif kind == b'IEND':
                break
        raw = zlib.decompress(b''.join(idat))
        stride, bpp, out, prev = width * 3, 3, bytearray(), bytearray(width * 3)
        for row in range(height):
            start = row * (stride + 1)
            kind, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                up = prev[i]
                if kind == 1:
                    line[i] = (line[i] + left) & 255
                elif kind == 2:
                    line[i] = (line[i] + up) & 255
                elif kind == 3:
                    line[i] = (line[i] + ((left + up) >> 1)) & 255
                elif kind == 4:
                    upleft = prev[i - bpp] if i >= bpp else 0
                    p = left + up - upleft
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - upleft)
                    line[i] = (line[i] + (left if pa <= pb and pa <= pc else up if pb <= pc else upleft)) & 255
                elif kind != 0:
                    raise ValueError(f'unknown PNG filter {kind}')
            out += line
            prev = line
        return bytes(out)

    def png_rgb_sha256(path):
        """sha256 of the 224x224x3 uint8 RGB bytes of a saved PNG (the pixel hash the caption bank uses for images)."""
        try:
            from PIL import Image
            import numpy as np
            with Image.open(path) as image:
                pixels = np.ascontiguousarray(np.asarray(image.convert('RGB'), dtype=np.uint8)).tobytes()
        except ImportError:
            pixels = decode_png_rgb8(Path(path).read_bytes())
        return hashlib.sha256(pixels).hexdigest()

    # --- code: fetch, verify
    def verify_code_tree(root=None):
        """Every file of CODE_MANIFEST must exist with the pinned sha256; nothing else may exist under src/ORERT_Attack except
        resources/images content and __pycache__ (a stray .py would be code that was never pinned)."""
        root = Path(root) if root is not None else CODE
        missing, mismatch, extra = [], [], []
        for rel, digest in CODE_MANIFEST.items():
            path = root / rel
            if not path.is_file():
                missing.append(rel)
            elif sha256_file(path) != digest:
                mismatch.append(rel)
        base = root / SPARSE_PATH
        if base.is_dir():
            for path in sorted(base.rglob('*')):
                if not path.is_file():
                    continue
                rel = path.relative_to(root).as_posix()
                if rel in CODE_MANIFEST or '__pycache__' in rel.split('/') or rel.startswith(f'{SPARSE_PATH}/resources/images/'):
                    continue
                extra.append(rel)
        return {'ok': bool(CODE_MANIFEST) and not (missing or mismatch or extra), 'files': len(CODE_MANIFEST),
                'missing': missing, 'mismatch': mismatch, 'extra': extra}

    def clone_code(run=None):
        """git clone of the pinned branch, sparse src/ORERT_Attack only, HEAD must equal the pinned commit, every file must match
        the manifest. No silent fallback: a missing git, a failed clone, a wrong HEAD or a hash mismatch is reported and stops."""
        run = run or run_cmd
        steps = []
        git_env = dict(os.environ, GIT_TERMINAL_PROMPT='0')

        def step(name, argv, timeout=300):
            result = run(argv, timeout=timeout, env=git_env)
            steps.append({'step': name, 'argv': argv, 'rc': result['rc'], 'out': result['out'][-300:], 'err': result['err'][-300:]})
            return result

        def finish(ok, note, head=None, method=None):
            verdict = {'ok': ok, 'note': note, 'head': head, 'method': method, 'steps': steps, 'time': utc_now()}
            write_json(STATE / 'code_verified.json', verdict)
            return verdict

        if step('git version', ['git', '--version'])['rc'] != 0:
            return finish(False, 'git is not available in this sandbox. STOP and report (the optional zip fallback exists, off by default).')
        method = 'git clone --branch'
        if CODE.exists():
            head = step('rev-parse (existing)', ['git', '-C', str(CODE), 'rev-parse', 'HEAD'])['out'].strip() or None
            tree = verify_code_tree()
            if tree['ok'] and (head == PINNED_COMMIT or head is None):
                return finish(True, f'{CODE} already holds the verified code; nothing changed.', head, 'existing tree')
            return finish(False, f'{CODE} already exists but does not verify (head={head}, tree={json.dumps(tree)[:300]}). Not touched; report.', head)
        safe(CODE).parent.mkdir(parents=True, exist_ok=True)
        cloned = step('clone', ['git', 'clone', '--depth', '1', '--branch', BRANCH, '--filter=blob:none', '--sparse', REPO_URL, str(CODE)])
        if cloned['rc'] != 0:
            shutil.rmtree(safe(CODE), ignore_errors=True)    # the half-made clone of this call only
            return finish(False, 'git clone failed. STOP and report the stderr above; no other source is tried.')
        if step('sparse-checkout', ['git', '-C', str(CODE), 'sparse-checkout', 'set', SPARSE_PATH])['rc'] != 0:
            return finish(False, 'git sparse-checkout failed. STOP and report.')
        head = step('rev-parse', ['git', '-C', str(CODE), 'rev-parse', 'HEAD'])['out'].strip()
        if head != PINNED_COMMIT:
            # the branch moved after the pin: fetch the pinned commit itself (still the pinned commit, verified below)
            method = 'git fetch pinned sha'
            step('fetch pinned', ['git', '-C', str(CODE), 'fetch', '--depth', '1', 'origin', PINNED_COMMIT])
            step('checkout pinned', ['git', '-C', str(CODE), 'checkout', '--detach', PINNED_COMMIT])
            head = step('rev-parse', ['git', '-C', str(CODE), 'rev-parse', 'HEAD'])['out'].strip()
        if head != PINNED_COMMIT:
            return finish(False, f'HEAD is {head}, not the pinned {PINNED_COMMIT}. STOP and report.', head, method)
        tree = verify_code_tree()
        if not tree['ok']:
            return finish(False, f'sha256 check against the manifest failed: {json.dumps(tree)[:500]}. STOP and report.', head, method)
        return finish(True, f'HEAD = pinned commit and all {tree["files"]} files match the manifest.', head, method)

    def code_ok():
        """Live check (a few hundred KB hashed): the recorded verdict must be ok and the tree must still verify."""
        record = read_json(STATE / 'code_verified.json')
        return bool(record and record.get('ok') and verify_code_tree()['ok'])

    # --- upload / assemble (2 MiB parts, sha256 on every part and on the whole)
    def assemble_parts(upload_dir, manifest_name, part_prefix, expected_sha, out_name, expected_size=None):
        manifest = read_json(Path(upload_dir) / manifest_name)
        if manifest is None or manifest.get('schema') != 'orert-bundle-parts-v1':
            raise ValueError(f'{manifest_name} missing or wrong schema')
        if manifest['original_sha256'] != expected_sha:
            raise ValueError(f'manifest sha {manifest["original_sha256"][:12]} differs from the notebook constant {expected_sha[:12]}')
        data, offset = b'', 0
        for part in sorted(manifest['parts'], key=lambda row: row['index']):
            if not re.fullmatch(rf'{part_prefix}\.part\d{{2}}', part['name']):
                raise ValueError(f'unexpected part name {part["name"]}')
            blob = (Path(upload_dir) / part['name']).read_bytes()
            if part['offset'] != offset or len(blob) != part['size'] or hashlib.sha256(blob).hexdigest() != part['sha256']:
                raise ValueError(f'part {part["name"]} has the wrong offset, size or sha256')
            data += blob
            offset += len(blob)
        if hashlib.sha256(data).hexdigest() != expected_sha or len(data) != manifest['original_size']:
            raise ValueError('assembled zip does not match the sha256 constant of this notebook')
        if expected_size is not None and len(data) != expected_size:
            raise ValueError(f'assembled zip has {len(data)} bytes, the notebook expects {expected_size}')
        target = safe(Path(upload_dir) / out_name)
        target.write_bytes(data)
        return {'path': str(target), 'bytes': len(data), 'sha256': expected_sha, 'parts': len(manifest['parts'])}

    def save_uploads(files, pattern):
        UPLOAD.mkdir(parents=True, exist_ok=True)
        saved, refused = [], []
        for item in files:
            if not re.fullmatch(pattern, item.name) or len(item.contents) > CHUNK_MAX:
                refused.append(item.name)
                continue
            safe(UPLOAD / item.name).write_bytes(item.contents)
            saved.append((item.name, len(item.contents)))
        return saved, refused

    IMAGE_NAME = re.compile(r'(bigscale/nips17/(\d+)\.png|target_images/1/(\d+)\.jpg)')

    def extract_images(zip_path):
        """Fail closed: bad names, ids outside 200..249, weights/secrets, a hash different from the manifest, an existing file whose
        content differs. Images go to resources/images/{bigscale/nips17,target_images/1} (the ImageFolder roots of the attack)."""
        written = skipped = 0
        with zipfile.ZipFile(zip_path) as archive:
            if archive.testzip() is not None:
                raise ValueError('zip CRC failure')
            manifest = json.loads(archive.read('manifest.json'))
            if manifest.get('schema') != 'orert-run-images-v1' or manifest.get('weights_included') is not False \
                    or manifest.get('secrets_included') is not False:
                raise ValueError('unexpected images bundle schema or weight policy')
            if manifest['pairs'] != list(range(PAIR_START, PAIR_END)):
                raise ValueError('the images bundle does not hold exactly pairs 200..249')
            if set(archive.namelist()) != set(manifest['files']) | {'manifest.json'} or len(manifest['files']) != 2 * (PAIR_END - PAIR_START):
                raise ValueError('zip members differ from the manifest')
            for name, digest in manifest['files'].items():
                found = IMAGE_NAME.fullmatch(name)
                pid = int(found.group(2) or found.group(3)) if found else -1
                if not found or not PAIR_START <= pid < PAIR_END:
                    raise ValueError(f'unsafe or foreign member {name}')
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f'member sha256 mismatch {name}')
                target = safe(IMAGES_ROOT.joinpath(*PurePosixPath(name).parts))
                if target.exists():
                    if sha256_file(target) != digest:
                        raise FileExistsError(f'{target} exists with different content; not overwritten')
                    skipped += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                written += 1
        write_json(STATE / 'images_manifest.json', {'schema': 'orert-run-images-v1', 'zip_sha256': IMAGES_SHA256, 'files': manifest['files'],
                                                      'rgb_sha256': manifest.get('rgb_sha256', {})})
        return {'files': len(manifest['files']), 'written': written, 'already_present': skipped, 'root': str(IMAGES_ROOT)}

    def images_check():
        """Live check of the 100 image files (13 MB hashed) against the manifest written at unpack, and of the ImageFolder layout."""
        record = read_json(STATE / 'images_manifest.json')
        if not record or record.get('zip_sha256') != IMAGES_SHA256:
            return {'ok': False, 'note': 'images not unpacked (R2)'}
        bad = [name for name, digest in record['files'].items()
               if not (IMAGES_ROOT / name).is_file() or sha256_file(IMAGES_ROOT / name) != digest]
        extra = []
        for folder in ('bigscale', 'target_images'):
            root = IMAGES_ROOT / folder
            entries = sorted(path.relative_to(IMAGES_ROOT).as_posix() for path in root.rglob('*') if path.is_file()) if root.is_dir() else []
            extra += [entry for entry in entries if entry not in record['files']]
        classes = {folder: sorted(p.name for p in (IMAGES_ROOT / folder).glob('*') if p.is_dir())
                   for folder in ('bigscale', 'target_images') if (IMAGES_ROOT / folder).is_dir()}
        layout_ok = classes == {'bigscale': ['nips17'], 'target_images': ['1']}
        return {'ok': not bad and not extra and layout_ok, 'bad': bad[:5], 'extra': extra[:5], 'classes': classes, 'files': len(record['files'])}

    def extract_code_zip(zip_path):
        """Optional fallback (git archive of the pinned commit): members must be exactly the manifest files, each with its sha256."""
        written = 0
        with zipfile.ZipFile(zip_path) as archive:
            if archive.testzip() is not None:
                raise ValueError('zip CRC failure')
            names = [n for n in archive.namelist() if not n.endswith('/')]
            if set(names) != set(CODE_MANIFEST):
                raise ValueError(f'zip files differ from the manifest: extra {sorted(set(names) - set(CODE_MANIFEST))[:3]}, '
                                 f'missing {sorted(set(CODE_MANIFEST) - set(names))[:3]}')
            for name in names:
                member = PurePosixPath(name)
                if member.is_absolute() or '..' in member.parts:
                    raise ValueError(f'unsafe member {name}')
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != CODE_MANIFEST[name]:
                    raise ValueError(f'member sha256 mismatch {name}')
                target = safe(CODE.joinpath(*member.parts))
                if target.exists():
                    if sha256_file(target) != CODE_MANIFEST[name]:
                        raise FileExistsError(f'{target} exists with different content; not overwritten')
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                written += 1
        tree = verify_code_tree()
        write_json(STATE / 'code_verified.json', {'ok': tree['ok'], 'note': 'code zip fallback (git archive of the pinned commit)', 'head': None,
                                                   'method': 'zip fallback', 'tree': tree, 'time': utc_now()})
        return {'written': written, 'tree': tree}

    # --- environment ladder
    def env_python(label):
        return (VENV_A if label == ENV_LABELS['A'] else VENV_B) / 'bin' / 'python'

    def tools():
        return {name: shutil.which(name) for name in ('git', 'conda', 'uv')}

    def env_a_command(tool, tool_path):
        """The README environment: python 3.10 (conda if it exists, else uv) and `pip install -r requirements.txt`."""
        venv, py = shlex.quote(str(VENV_A)), shlex.quote(str(VENV_A / 'bin' / 'python'))
        req, tool_q = shlex.quote(str(ATTACK / 'requirements.txt')), shlex.quote(str(tool_path))
        if tool == 'conda':
            create = f'timeout 900 {tool_q} create -y -p {venv} python=3.10'
            install = f'timeout {INSTALL_TIMEOUT} {py} -m pip install -r {req}'
            freeze = f'{py} -m pip freeze'
        elif tool == 'uv':
            create = f'timeout 900 {tool_q} venv --python 3.10 {venv}'
            install = f'timeout {INSTALL_TIMEOUT} {tool_q} pip install --python {py} -r {req}'
            freeze = f'{tool_q} pip freeze --python {py}'
        else:
            raise ValueError('neither conda nor uv is available')
        return (f'set -e; rm -rf {venv}; echo "[A] tool={tool}"; {create}; echo "[A] install"; {install}; echo "[A] freeze"; {freeze}; '
                'echo "[A] done"')

    PROBE_SCRIPT = r'''
import json, os, sys
r = {"python": sys.version.split()[0], "executable": sys.executable, "prefix": sys.prefix}
try:
    env_dir = os.path.realpath(sys.argv[1])
    r["inside_env"] = os.path.realpath(sys.prefix) == env_dir
    r["env_dir"] = env_dir
    import torch
    r["torch"] = torch.__version__
    r["torch_file"] = os.path.realpath(torch.__file__)
    r["torch_cuda"] = torch.version.cuda
    r["cuda_available"] = bool(torch.cuda.is_available())
    for name in ("torchvision", "transformers", "numpy", "PIL", "huggingface_hub", "tokenizers", "safetensors", "accelerate", "tqdm"):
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
            r["kernels_ok"] = bool(a.grad is not None and x.grad is not None and a.grad.is_cuda)
        except Exception as error:
            r["kernels_ok"] = False
            r["kernel_error"] = repr(error)[:400]
    r["ok"] = bool(r.get("cuda_available") and r.get("kernels_ok") and r.get("inside_env"))
except Exception as error:
    r["ok"] = False
    r["error"] = repr(error)[:400]
print("PROBE_JSON " + json.dumps(r))
'''

    def probe_env(label, run=None):
        """Real CUDA probe INSIDE the environment (matmul, conv, attention, resized_crop forward and backward on the GPU; a CPU
        fallback is not a pass). Writes state/env_<label>.json."""
        run = run or run_cmd
        letter = 'A' if label == ENV_LABELS['A'] else 'B'
        venv = VENV_A if letter == 'A' else VENV_B
        python = venv / 'bin' / 'python'
        script = safe(STATE / 'probe_cuda.py')
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(PROBE_SCRIPT, encoding='utf-8')
        result = run([str(python), str(script), str(venv)], timeout=900)
        report = None
        for line in result['out'].splitlines():
            if line.startswith('PROBE_JSON '):
                report = json.loads(line[len('PROBE_JSON '):])
        if report is None:
            report = {'ok': False, 'error': 'probe did not print a result', 'stderr_tail': result['err'][-600:], 'rc': result['rc']}
        if letter == 'A' and not str(report.get('python', '')).startswith('3.10.'):
            report['ok'] = False
            report['python_note'] = 'the README environment must be python 3.10'
        report['label'] = label
        report['python_path'] = str(python)
        report['note'] = B_NOTE if letter == 'B' else 'README environment (pinned requirements.txt)'
        write_json(STATE / f'env_{label}.json', report)
        return report

    def env_report(label):
        return read_json(STATE / f'env_{label}.json')

    def a_failure_rule():
        """Why B may start, or None. Rules: (1) the install finished and the CUDA probe did not pass (deterministic, a retry cannot fix it);
        (2) the install job failed twice; (3) the install job failed once and its log shows a pip/uv resolution error (no matching distribution,
        no wheel for this python or platform) that a retry cannot fix. A single failure with another cause (network, timeout) asks for one retry first."""
        status = job_status('env_a')
        if status['state'] == 'done':
            report = env_report(ENV_LABELS['A'])
            return 'probe did not pass' if report is not None and not report.get('ok') else None
        if status['state'] in ('failed', 'died'):
            if status.get('attempts', 1) >= 2:
                return 'install failed twice'
            if A_UNFIXABLE.search(tail_text(LOGS / 'env_a.log', 300)):
                return 'install failed with a resolution error (a retry cannot fix it)'
        return None

    def a_failed():
        return a_failure_rule() is not None

    def chosen_env():
        """A if its install job finished and its probe passed, else B if its probe passed, else None."""
        for letter in ('A', 'B'):
            report = env_report(ENV_LABELS[letter])
            if letter == 'A' and job_status('env_a')['state'] != 'done':
                continue                      # a probe report left over from an earlier install does not count while a new install runs
            if report and report.get('ok'):
                return {'label': ENV_LABELS[letter], 'python': report['python_path'], 'report': report}
        return None

    def setup_fallback(run=None):
        """B: python -m venv --system-site-packages (the MoLab preinstalled stack visible inside an isolated venv). When the notebook
        kernel python is itself a venv, its site-packages are not 'system' packages, so a .pth file adds them. Only small
        missing packages are installed (no dependencies, never torch/torchvision/numpy/transformers)."""
        run = run or run_cmd
        steps = []
        venv, python = safe(VENV_B), VENV_B / 'bin' / 'python'

        def step(name, argv, timeout=600):
            result = run(argv, timeout=timeout)
            steps.append({'step': name, 'rc': result['rc'], 'out': result['out'][-300:], 'err': result['err'][-300:]})
            return result

        shutil.rmtree(venv, ignore_errors=True)
        if step('venv', [sys.executable, '-m', 'venv', '--system-site-packages', '--without-pip', str(venv)])['rc'] != 0:
            uv = shutil.which('uv')
            if uv is None or step('uv venv', [uv, 'venv', '--system-site-packages', '--python', sys.executable, str(venv)])['rc'] != 0:
                return {'ok': False, 'steps': steps, 'note': 'could not create the fallback venv'}
        check = (f'import importlib.util as u, json; print("MODS " + json.dumps({{n: u.find_spec(n) is not None for n in '
                 f'{list(CORE_B) + list(SMALL_B)!r}}}))')

        def modules():
            out = step('module check', [str(python), '-c', check])['out']
            for line in out.splitlines():
                if line.startswith('MODS '):
                    return json.loads(line[5:])
            return {}

        mods = modules()
        if not mods.get('torch'):
            import site, sysconfig
            wanted = [*site.getsitepackages(), sysconfig.get_paths().get('purelib', ''), sysconfig.get_paths().get('platlib', '')]
            stack = sorted({p for p in wanted if p and (Path(p) / 'torch').is_dir()})
            if not stack:
                return {'ok': False, 'steps': steps, 'note': 'the notebook python has no torch to expose to the venv'}
            lib = next(iter(sorted((venv / 'lib').glob('python*'))), None)
            if lib is None:
                return {'ok': False, 'steps': steps, 'note': 'fallback venv has no lib/python* folder'}
            (lib / 'site-packages').mkdir(parents=True, exist_ok=True)
            (lib / 'site-packages' / 'orert_stack.pth').write_text('\n'.join(stack) + '\n', encoding='utf-8')
            steps.append({'step': 'pth', 'paths': stack})
            mods = modules()
        core_missing = [name for name in CORE_B if not mods.get(name)]
        if core_missing:
            return {'ok': False, 'steps': steps, 'note': f'core packages not visible in the fallback venv: {core_missing}'}
        small_missing = [SMALL_B[name] for name in SMALL_B if not mods.get(name)]
        if small_missing:
            uv = shutil.which('uv')
            if uv is None:
                return {'ok': False, 'steps': steps, 'note': f'missing small packages {small_missing} and no uv to install them'}
            if step('install small', [uv, 'pip', 'install', '--no-deps', '--python', str(python), *small_missing], timeout=900)['rc'] != 0:
                return {'ok': False, 'steps': steps, 'note': f'could not install {small_missing}'}
            mods = modules()
            if [name for name in SMALL_B if not mods.get(name)]:
                return {'ok': False, 'steps': steps, 'note': 'small packages still missing after the install'}
        return {'ok': True, 'steps': steps, 'installed_small': small_missing}

    # --- commands of the stages
    def attack_command(python, extra, output):
        return (f'{shlex.quote(str(python))} -u generate_adversarial_examples_ERT.py {extra} --allow_downloads '
                f'--output {shlex.quote(str(output))}')

    def test_command(python):
        """The README command with three steps on pair 200: only the pair range, steps and log_every differ from the defaults."""
        return attack_command(python, f'--pair_start {TEST_PAIR} --pair_end {TEST_PAIR + 1} --steps 3 --log_every 1', OUT_TEST)

    def prod_command(python):
        """Defaults (300 steps, log_every 10, every other parameter) for pairs 200..249."""
        return attack_command(python, f'--pair_start {PAIR_START} --pair_end {PAIR_END}', OUT_PROD)

    # --- image-side scripts run with the python of the chosen environment (CPU)
    PREFLIGHT_SCRIPT = r'''
import hashlib, json, sys
attack, cle, tgt, start, end, caption, graph = sys.argv[1:8]
sys.path.insert(0, attack)
import torchvision
import torchvision.transforms as transforms
import generate_adversarial_examples_ERT as g
import utils as U
start, end = int(start), int(end)
ids = list(range(start, end))
transform_fn = transforms.Compose([
    transforms.Resize(224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
    transforms.Lambda(lambda img: img.convert("RGB")), transforms.Lambda(lambda img: g.to_tensor(img))])
src = g.ImageFolderWithPaths(cle, transform=transform_fn, pair_ids=ids)
tgt = g.ImageFolderWithPaths(tgt, transform=transform_fn, pair_ids=ids)
bank = U.load_caption_bank(caption)["pairs"]
graphs = U.load_graphs(graph)["pairs"]
bad = []
for i, pair in enumerate(ids):
    entry = bank[str(pair)]
    for role, dataset in (("source", src), ("target", tgt)):
        image = dataset[i][0]
        if entry[role]["rgb_sha256"] != U.rgb_sha256(image):
            bad.append(f"{pair}/{role}")
    try:
        U.check_graph(graphs[str(pair)], entry, pair)
    except Exception as error:
        bad.append(f"{pair}/graph: {error!r}"[:120])
print("PREFLIGHT_JSON " + json.dumps({"ok": not bad, "pairs": len(ids), "bad": bad[:20]}))
'''

    CHECK_PNG_SCRIPT = r'''
import json, sys
attack, adv_path, src_path = sys.argv[1:4]
sys.path.insert(0, attack)
import numpy as np
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import generate_adversarial_examples_ERT as g
result = {"exists": False}
try:
    adv = Image.open(adv_path)
    result.update(exists=True, mode=adv.mode, size=list(adv.size))
    transform_fn = transforms.Compose([
        transforms.Resize(224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
        transforms.Lambda(lambda img: img.convert("RGB")), transforms.Lambda(lambda img: g.to_tensor(img))])
    source = transform_fn(Image.open(src_path)).permute(1, 2, 0).numpy().astype("float64")
    pixels = np.asarray(adv.convert("RGB"), dtype="float64")
    result["linf_vs_source"] = float(np.abs(pixels - source).max())
    result["ok"] = bool(adv.mode == "RGB" and list(adv.size) == [224, 224] and result["linf_vs_source"] <= 16.0)
except Exception as error:
    result["ok"] = False
    result["error"] = repr(error)[:300]
print("CHECK_JSON " + json.dumps(result))
'''

    def run_script(python, source, args, name, timeout=900, run=None):
        run = run or run_cmd
        script = safe(STATE / name)
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(source, encoding='utf-8')
        done = run([str(python), str(script), *[str(a) for a in args]], timeout=timeout, cwd=str(ATTACK) if ATTACK.is_dir() else None)
        return done

    def last_json(text, tag):
        found = None
        for line in text.splitlines():
            if line.startswith(tag + ' '):
                found = json.loads(line[len(tag) + 1:])
        return found

    def preflight(env, run=None):
        """T0: the pixel hashes of the 50 pairs, computed with the attack's own loader code in the chosen environment, against the
        caption bank (the attack would raise on the first mismatch, possibly hours into the run)."""
        done = run_script(env['python'], PREFLIGHT_SCRIPT,
                          [ATTACK, IMAGES_ROOT / 'bigscale', IMAGES_ROOT / 'target_images', PAIR_START, PAIR_END,
                           ATTACK / 'resources/captions/caption_bank.json', ATTACK / 'resources/graphs/graph_bank.json'], 'preflight_pixels.py', run=run)
        report = last_json(done['out'], 'PREFLIGHT_JSON') or {'ok': False, 'error': 'no result', 'stderr_tail': done['err'][-500:], 'rc': done['rc']}
        report.update(env_label=env['label'], python=env['python'], time=utc_now())
        write_json(STATE / 'preflight.json', report)
        return report

    def preflight_ok(env):
        record = read_json(STATE / 'preflight.json')
        return bool(env and record and record.get('ok') and record.get('env_label') == env['label'] and record.get('python') == env['python'])

    # --- test stage evaluation
    def parse_log(text):
        text = ANSI.sub('', text).replace('\r', '\n')
        steps = {}
        for found in STEP_RE.finditer(text):
            pair, step = int(found.group(1)), int(found.group(2))
            steps[(pair, step)] = {key: float(found.group(i)) for key, i in (('G', 3), ('O', 4), ('L_E', 5), ('L_R', 6), ('D', 7))}
        finals = {int(f.group(1)): {'linf': float(f.group(2)), 'quantized_linf': float(f.group(3)), 'D': float(f.group(4))}
                  for f in FINAL_RE.finditer(text)}
        return {'steps': steps, 'finals': finals, 'traceback': 'Traceback (most recent call last)' in text}

    def evaluate_test(rc, log_text, png_report, env):
        parsed = parse_log(log_text)
        rows = {step: values for (pair, step), values in parsed['steps'].items() if pair == TEST_PAIR}
        finite = bool(rows) and all(math.isfinite(v) for values in rows.values() for v in values.values())
        final = parsed['finals'].get(TEST_PAIR)
        checks = {'rc_is_0': rc == 0, 'no_traceback': not parsed['traceback'], 'steps_1_2_3_logged': sorted(rows) == [1, 2, 3],
                  'G_O_LE_LR_D_finite': finite,
                  'final_line_ok': bool(final and math.isfinite(final['D']) and final['quantized_linf'] <= 16.0),
                  'png_valid_rgb_224_linf_le_16': bool(png_report and png_report.get('ok'))}
        result = {'ok': all(checks.values()), 'checks': checks, 'steps': {str(k): v for k, v in sorted(rows.items())}, 'final': final,
                  'png': png_report, 'env_label': env['label'] if env else None, 'python': env['python'] if env else None,
                  'command': test_command(env['python']) if env else None, 'note': env_note(env['label']) if env else '', 'time': utc_now()}
        write_json(STATE / 'test_result.json', result)
        return result

    def test_ok(env):
        record = read_json(STATE / 'test_result.json')
        return bool(env and record and record.get('ok') and record.get('env_label') == env['label'] and record.get('python') == env['python'])

    def check_test_png(env, run=None):
        done = run_script(env['python'], CHECK_PNG_SCRIPT, [ATTACK, OUT_TEST / 'img' / 'nips17' / f'{TEST_PAIR}.png',
                          IMAGES_ROOT / 'bigscale' / 'nips17' / f'{TEST_PAIR}.png'], 'check_png.py', run=run)
        return last_json(done['out'], 'CHECK_JSON') or {'ok': False, 'exists': False, 'error': 'no result', 'stderr_tail': done['err'][-400:]}

    # --- production: resume hygiene and progress
    def finished_pairs(out_dir):
        folder = Path(out_dir) / 'img' / 'nips17'
        done, invalid = [], []
        for pair in range(PAIR_START, PAIR_END):
            path = folder / f'{pair}.png'
            if path.is_file():
                (done if png_info(path)['valid'] else invalid).append(pair)
        return done, invalid

    def quarantine_invalid(out_dir):
        """Before a relaunch: a truncated or malformed PNG would be skipped by the resume rule, so it is moved aside and recomputed."""
        _, invalid = finished_pairs(out_dir)
        moved = []
        for pair in invalid:
            source = safe(Path(out_dir) / 'img' / 'nips17' / f'{pair}.png')
            target = safe(Path(str(out_dir) + '.invalid') / f'{pair}.png')
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            moved.append(pair)
        return moved

    def progress_summary(mtimes, started, now, total=PAIR_END - PAIR_START, prior=PRIOR_SEC_PER_PAIR):
        """done = finished PNGs; rate from the PNG times of this attempt (median gap), else the first pair (includes model loading),
        else the prior. Every ETA is an estimate."""
        done = len(mtimes)
        this = sorted(m for m in mtimes if started is not None and m >= started)
        if len(this) >= 2:
            gaps = [b - a for a, b in zip(this, this[1:])]
            rate, basis = statistics.median(gaps), f'median of {len(gaps)} measured gaps between finished pairs'
        elif len(this) == 1:
            rate, basis = this[0] - started, 'time to the first pair of this attempt (includes loading the CLIPs)'
        else:
            rate, basis = float(prior), f'prior {prior} s/pair measured earlier on this GPU model (no pair of this attempt yet)'
        remaining = max(total - done, 0)
        return {'done': done, 'total': total, 'remaining': remaining, 'sec_per_pair': rate, 'basis': basis,
                'eta_seconds': remaining * rate, 'elapsed_seconds': (now - started) if started is not None else None}

    def hms(seconds):
        seconds = int(max(seconds, 0))
        return f'{seconds // 3600}h{(seconds % 3600) // 60:02d}m'

    def progress_view():
        status = job_status('prod')
        done, invalid = finished_pairs(OUT_PROD)
        mtimes = [(OUT_PROD / 'img' / 'nips17' / f'{pair}.png').stat().st_mtime for pair in done]
        started = status.get('started_epoch')
        summary = progress_summary(mtimes, started, time.time())
        steps = re.findall(r'pair:(\d+) step:(\d+)', tail_text(LOGS / 'prod.log', 40))
        last = read_json(STATE / 'last_export.json') or {}
        since = len(done) - int(last.get('png_count', 0))
        env = job_env('prod')
        return {'state': status['state'], 'attempts': status.get('attempts', 0), 'rc': status.get('rc', ''), 'finished_pairs': done,
                'env_label': env['label'] if env else None, 'env_note': env_note(env['label']) if env else '',
                'invalid_pngs': invalid, 'last_step_line': steps[-1] if steps else None, 'summary': summary,
                'since_last_export': since, 'export_advice': since >= EXPORT_EVERY or (len(done) == PAIR_END - PAIR_START and since > 0)}

    # --- export (partial or final)
    def export_members():
        """Finished PNGs (valid, complete) with sha256 and the pixel hash of the saved PNG, plus logs and state of the run."""
        members, invalid = [], []
        done, bad = finished_pairs(OUT_PROD)
        invalid += bad
        for pair in done:
            path = OUT_PROD / 'img' / 'nips17' / f'{pair}.png'
            data = path.read_bytes()
            members.append({'arc': f'img/nips17/{pair}.png', 'data': data, 'kind': 'png', 'pair': pair,
                            'rgb_sha256': png_rgb_sha256(path)})
        meta = []
        for folder, pattern, tag in ((LOGS, '*.log', 'logs'), (STATE, '*.json', 'state'), (STATE, '*.exit', 'state')):
            for path in sorted(folder.glob(pattern)) if folder.exists() else []:
                data = path.read_bytes()
                if path.suffix == '.log' and len(data) > 4_000_000:    # tqdm bars make the log long but they deflate about tenfold
                    data = data[-4_000_000:]
                meta.append({'arc': f'{tag}/{path.name}', 'data': data, 'kind': tag})
        for path in sorted((OUT_TEST / 'img' / 'nips17').glob('*.png')) if (OUT_TEST / 'img' / 'nips17').exists() else []:
            meta.append({'arc': f'out_test/img/nips17/{path.name}', 'data': path.read_bytes(), 'kind': 'test_png'})
        for member in meta + members:
            if member['arc'].lower().endswith(('.safetensors', '.bin', '.pt', '.pth', '.env')):
                raise ValueError(f'refusing to export {member["arc"]}')
        return meta + members, done, invalid

    def pack_zip(group, index, count, base_manifest):
        manifest = {**base_manifest, 'zip_index': index + 1, 'zip_count': count,
                    'files': [{'name': m['arc'], 'bytes': len(m['data']), 'sha256': hashlib.sha256(m['data']).hexdigest(),
                               **({'pair': m['pair'], 'rgb_sha256': m['rgb_sha256']} if m['kind'] == 'png' else {})} for m in group]}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for member in group:
                archive.writestr(zipfile.ZipInfo(member['arc'], (2026, 12, 21, 0, 0, 0)), member['data'], zipfile.ZIP_DEFLATED)
            archive.writestr(zipfile.ZipInfo('manifest.json', (2026, 12, 21, 0, 0, 0)),
                             json.dumps(manifest, indent=1, sort_keys=True), zipfile.ZIP_DEFLATED)
        return buffer.getvalue()

    def build_export_zips(members, base_manifest, cap=EXPORT_CAP, reserve=EXPORT_RESERVE):
        """Greedy split in order into zips of at most `cap` bytes (verified on the real zip bytes; an over-cap zip is split further).
        Returns [{'name', 'data', 'sha256', 'bytes', 'members', 'pairs'}]."""
        groups, current, size = [], [], 0
        for member in members:
            if len(member['data']) > cap - reserve:
                raise ValueError(f'{member["arc"]} alone is {len(member["data"])} bytes, over the {cap} cap')
            if current and size + len(member['data']) > cap - reserve:
                groups.append(current)
                current, size = [], 0
            current.append(member)
            size += len(member['data'])
        if current or not groups:
            groups.append(current)       # an export with nothing finished still carries the logs, the state and the manifest
        while True:
            blobs = [pack_zip(group, i, len(groups), base_manifest) for i, group in enumerate(groups)]
            over = [i for i, blob in enumerate(blobs) if len(blob) > cap]
            if not over:
                break
            index = over[0]
            if len(groups[index]) < 2:
                raise ValueError('a single member does not fit under the cap')
            half = len(groups[index]) // 2
            groups[index:index + 1] = [groups[index][:half], groups[index][half:]]
        pairs_all = sorted(m['pair'] for m in members if m['kind'] == 'png')
        label = f'{pairs_all[0]}-{pairs_all[-1]}' if pairs_all else 'none'
        return [{'name': f'orert_pairs_{label}_n{len(pairs_all):02d}_zip{i + 1:02d}of{len(groups):02d}.zip', 'data': blob,
                 'sha256': hashlib.sha256(blob).hexdigest(), 'bytes': len(blob), 'members': len(group) + 1,
                 'pairs': sorted(m['pair'] for m in group if m['kind'] == 'png')}
                for i, (group, blob) in enumerate(zip(groups, blobs))]

    def export_run():
        members, done, invalid = export_members()
        env = job_env('prod')            # the environment the production job was launched in, not the one selected now
        prod = read_json(job_files('prod')[0]) or {}
        base = {'schema': 'orert-run-export-v1', 'created_utc': utc_now(), 'pair_range': [PAIR_START, PAIR_END],
                'pinned_commit': PINNED_COMMIT, 'env_label': env['label'] if env else None, 'python': env['python'] if env else None,
                'env_note': env_note(env['label']) if env else '', 'command': prod.get('command'), 'finished_pairs': done, 'invalid_pngs': invalid,
                'pending_pairs': [p for p in range(PAIR_START, PAIR_END) if p not in done],
                'rgb_sha256_note': 'sha256 of the 224x224x3 uint8 RGB bytes of the saved PNG'}
        zips = build_export_zips(members, base)
        EXPORT.mkdir(parents=True, exist_ok=True)
        for item in zips:
            safe(EXPORT / item['name']).write_bytes(item['data'])
        write_json(STATE / 'last_export.json', {'time': utc_now(), 'png_count': len(done),
                                                'zips': [{k: item[k] for k in ('name', 'sha256', 'bytes')} for item in zips]})
        return zips, done, invalid

    H = SimpleNamespace(**{k: v for k, v in locals().items() if k not in ('mo', 'SimpleNamespace')})
    return (H,)


@app.cell
def _(H, mo):
    # Read-only note about the sandbox (nothing is created, changed or deleted). A NEW notebook should find nothing; a reopened notebook of
    # this run finds its own folder (resume).
    mo.md((f'`{H.RUN}` already exists in this sandbox. If this is a freshly imported notebook, STOP and report this message before pressing anything. '
           'If you are resuming this run, continue with the progress and export cells.') if H.RUN.exists() else
          f'Sandbox check: `{H.RUN}` does not exist yet (fresh sandbox, OK to continue).')
    return


@app.cell
def _(H, mo):
    refresh = mo.ui.refresh(options=['10s', '30s', '1m', '5m'], default_interval='30s')
    mo.vstack([mo.md('Auto-refresh of the read-only views below:'), refresh])
    return (refresh,)


# ---------------------------------------------------------------------------------------------------------- R0
@app.cell
def _(mo):
    env_btn = mo.ui.run_button(label='R0 - environment report (nvidia-smi, python, git, conda, uv, disk)')
    env_btn
    return (env_btn,)


@app.cell
def _(H, env_btn, mo):
    mo.stop(not env_btn.value, mo.md('_Press R0. Short, no model, no GPU context in this kernel._'))
    _gpu = H.run_cmd(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap', '--format=csv'], timeout=30)
    _smi = H.run_cmd(['nvidia-smi'], timeout=30)
    _py = H.run_cmd([H.sys.executable, '-c',
                     'import sys,json\nr={"python":sys.version.split()[0],"executable":sys.executable}\n'
                     'for n in ("torch","torchvision","transformers","numpy","PIL","huggingface_hub","tokenizers","tqdm"):\n'
                     ' try:\n  m=__import__(n); r[n]=getattr(m,"__version__","?")\n'
                     ' except Exception as e: r[n]="MISSING "+repr(e)[:80]\nprint(json.dumps(r))'], timeout=120)
    _versions = {name: H.run_cmd([path, '--version'], timeout=30)['out'].strip()[:80] if path else None for name, path in H.tools().items()}
    _report = {'gpu_csv': _gpu['out'], 'nvidia_smi': _smi['out'][-2500:], 'kernel_python': _py['out'].strip(), 'tools': H.tools(),
               'tool_versions': _versions, 'free_disk_gb': round(H.free_disk_gb(), 1), 'free_gpu_mib': H.gpu_free_mib()}
    H.write_json(H.STATE / 'env_report.json', _report)
    _warn = []
    if _report['free_gpu_mib'] is not None and _report['free_gpu_mib'] < H.MIN_FREE_GPU_MIB:
        _warn.append(f'STOP: only {_report["free_gpu_mib"]} MiB of GPU memory is free (need {H.MIN_FREE_GPU_MIB}); another process uses the GPU. Report, do not kill anything.')
    if _report['free_disk_gb'] < H.MIN_FREE_DISK_ENV_GB:
        _warn.append(f'STOP: only {_report["free_disk_gb"]} GB of disk is free (need {H.MIN_FREE_DISK_ENV_GB} for the venv and the checkpoints).')
    if not _report['tools']['git']:
        _warn.append('git is missing: R1 will fail (use the optional zip fallback only if the operator allows it).')
    if not (_report['tools']['conda'] or _report['tools']['uv']):
        _warn.append('neither conda nor uv found: stage A cannot create the README environment.')
    mo.vstack([mo.md('### R0 environment report (saved to `state/env_report.json`)'),
               mo.md('```\n' + _gpu['out'] + '\n```'), mo.md('```\n' + _smi['out'][-2500:] + '\n```'),
               mo.md('Kernel python packages:\n```json\n' + _py['out'].strip() + '\n```\nTools: `' + H.json.dumps(_report['tools']) + '` versions `' + H.json.dumps(_versions) + '`'),
               mo.md(f'Free disk {_report["free_disk_gb"]} GB; free GPU {_report["free_gpu_mib"]} MiB.'),
               mo.md('**' + ' '.join(_warn) + '**' if _warn else 'Gates for GPU memory and disk: OK.')])
    return


# ---------------------------------------------------------------------------------------------------------- R1
@app.cell
def _(H, mo):
    clone_btn = mo.ui.run_button(label='R1 - git clone (sparse, only src/ORERT_Attack) of the pinned commit and verify 24 sha256')
    use_zip = mo.ui.switch(label='OPTIONAL fallback (OFF by default): use an uploaded code zip (git archive of the pinned commit) instead of git. Only if the operator says so after R1 failed.')
    zip_uploader = mo.ui.file(kind='area', multiple=True, label='Drop code_zip.partNN and CODE_PARTS_MANIFEST.json (each <= 2 MiB)')
    zip_save = mo.ui.run_button(label='R1z-a - save the uploaded code parts')
    zip_unpack = mo.ui.run_button(label='R1z-b - assemble, verify and unpack the code zip')
    mo.vstack([mo.md(f'## R1 - the code\n\nPinned commit `{H.PINNED_COMMIT}` on branch `{H.BRANCH}` of the public repository. Git only; if git is missing or the clone fails the stage reports and stops.'),
               clone_btn, mo.md('### Optional zip fallback (off by default)'), use_zip, zip_uploader, zip_save, zip_unpack])
    return clone_btn, use_zip, zip_save, zip_unpack, zip_uploader


@app.cell
def _(H, clone_btn, mo):
    mo.stop(not clone_btn.value, mo.md('_Press R1 after R0._'))
    _result = H.clone_code()
    _rows = [f'{s["step"]}: rc={s.get("rc")} {s.get("out", "").strip()[:160]} {s.get("err", "").strip()[:200]}' for s in _result['steps'] if 'rc' in s]
    mo.md(f'### R1 `{"OK" if _result["ok"] else "FAILED"}`: {_result["note"]}\n\nhead `{_result.get("head")}`, method `{_result.get("method")}`\n\n```\n' + '\n'.join(_rows) + '\n```')
    return


@app.cell
def _(H, mo, use_zip, zip_save, zip_uploader):
    mo.stop(not zip_save.value, mo.md('_Optional zip fallback not used._'))
    mo.stop(not use_zip.value, mo.md('Switch is off: refused.'))
    _saved, _refused = H.save_uploads(zip_uploader.value, r'code_zip\.part\d{2}|CODE_PARTS_MANIFEST\.json')
    mo.md(f'Saved: `{_saved}`. Refused (name or size): `{_refused}`.')
    return


@app.cell
def _(H, mo, use_zip, zip_unpack):
    mo.stop(not zip_unpack.value, mo.md('_Optional zip fallback not used._'))
    mo.stop(not use_zip.value, mo.md('Switch is off: refused.'))
    try:
        _assembled = H.assemble_parts(H.UPLOAD, 'CODE_PARTS_MANIFEST.json', 'code_zip', H.CODE_ZIP_SHA256, 'code_fallback.zip', H.CODE_ZIP_BYTES)
        _out = H.extract_code_zip(_assembled['path'])
        _msg = mo.md(f'Code zip OK, tree ok = `{_out["tree"]["ok"]}`, written `{_out["written"]}`.')
    except Exception as _error:
        _msg = mo.md(f'**Code zip FAILED, stop and report:** `{type(_error).__name__}: {_error}`')
    _msg
    return


# ---------------------------------------------------------------------------------------------------------- R2
@app.cell
def _(H, mo):
    uploader = mo.ui.file(kind='area', multiple=True, label='Drop run_images.partNN and PARTS_MANIFEST.json (each <= 2 MiB)')
    save_btn = mo.ui.run_button(label='R2a - save the uploaded parts to /marimo/orert_run_upload')
    unpack_btn = mo.ui.run_button(label='R2b - assemble, verify sha256, unpack the 50 + 50 images into the attack resources')
    mo.vstack([mo.md(f'## R2 - pair images 200..249 (2 MiB parts)\n\nImages go to `resources/images/bigscale/nips17/<i>.png` (sources) and `resources/images/target_images/1/<i>.jpg` (targets), the two ImageFolder roots of the attack. Needs R1.'),
               uploader, save_btn, unpack_btn])
    return save_btn, unpack_btn, uploader


@app.cell
def _(H, mo, save_btn, uploader):
    mo.stop(not save_btn.value, mo.md('_Upload the parts, then press R2a._'))
    _saved, _refused = H.save_uploads(uploader.value, r'run_images\.part\d{2}|PARTS_MANIFEST\.json')
    mo.md(f'Saved: `{_saved}`. Refused (name or size): `{_refused}`. Present now: `{sorted(p.name for p in H.UPLOAD.glob("*"))}`')
    return


@app.cell
def _(H, mo, unpack_btn):
    mo.stop(not unpack_btn.value, mo.md('_Press R2b after R2a._'))
    mo.stop(not H.code_ok(), mo.md('STOP: R1 has not passed (the code tree is not verified).'))
    try:
        _assembled = H.assemble_parts(H.UPLOAD, 'PARTS_MANIFEST.json', 'run_images', H.IMAGES_SHA256, 'run_images.zip', H.IMAGES_ZIP_BYTES)
        _extracted = H.extract_images(_assembled['path'])
        _check = H.images_check()
        H.write_json(H.STATE / 'images.json', {'assembled': _assembled, 'extracted': _extracted, 'check': _check})
        _out = mo.md('Images OK. ```json\n' + H.json.dumps({'assembled': _assembled, 'extracted': _extracted, 'check': _check}, indent=1) + '\n```')
    except Exception as _error:
        _out = mo.md(f'**R2 FAILED, stop and report:** `{type(_error).__name__}: {_error}`')
    _out
    return


# ---------------------------------------------------------------------------------------------------------- A
@app.cell
def _(H, mo):
    a_btn = mo.ui.run_button(label='A1 - README environment: create python 3.10 env and pip install -r requirements.txt (background job; estimate 5-25 min, not measured)')
    a_retry = mo.ui.run_button(label='retry A1 after a failure (max 2 attempts; a kernel-probe failure in A2 is deterministic, do not retry it, go to B)')
    a_probe = mo.ui.run_button(label='A2 - CUDA kernel probe INSIDE the README venv (matmul, conv, attention, resized_crop with backward on the GPU)')
    mo.vstack([mo.md('## A - the README environment (`readme-venv`)\n\n`conda create -n ORERTAttack python=3.10` + `pip install -r requirements.txt` when conda exists; otherwise `uv venv --python 3.10` + `uv pip install -r requirements.txt` into `/marimo/orert_run/venv_readme`. A passes only if the install and the probe pass. **Known risk, not a prediction:** torch 2.6.0 cu124 may have no kernel for the Blackwell GPU; the probe decides.'),
               a_btn, a_retry, a_probe])
    return a_btn, a_probe, a_retry


@app.cell
def _(H, a_btn, a_retry, mo):
    mo.stop(not (a_btn.value or a_retry.value), mo.md('_A1 not started. Needs R1 and R2._'))
    mo.stop(not H.code_ok(), mo.md('STOP: R1 has not passed.'))
    mo.stop(not H.images_check()['ok'], mo.md('STOP: R2 has not passed.'))
    _later = [n for n in ('test', 'prod') if H.job_status(n)['state'] != 'not_started']
    mo.stop(bool(_later), mo.md(f'STOP: the {_later} job(s) already started in the current environment. A new A install would change the environment under results that were '
                                'already labelled; a result must stay with the environment that produced it. Report instead of reinstalling.'))
    _tools = H.tools()
    _tool = 'conda' if _tools['conda'] else ('uv' if _tools['uv'] else None)
    mo.stop(_tool is None, mo.md('**STOP and report: neither conda nor uv is available; the README environment cannot be created.**'))
    _status = H.start_job('env_a', H.env_a_command(_tool, _tools[_tool]), H.ATTACK, retry=bool(a_retry.value), need_gpu=False,
                          min_disk_gb=H.MIN_FREE_DISK_ENV_GB, label=f'ENV A: README environment via {_tool}')
    if _status.get('launched'):
        H.safe(H.STATE / f'env_{H.ENV_LABELS["A"]}.json').unlink(missing_ok=True)   # a new install invalidates an older probe report
    mo.md(f'env_a job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}')
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _status = H.job_status('env_a')
    mo.md(f'**env_a state `{_status["state"]}`** rc=`{_status.get("rc", "")}` attempts=`{_status.get("attempts", 0)}`\n\n```\n' + H.tail_text(H.LOGS / 'env_a.log', 14) + '\n```')
    return


@app.cell
def _(H, a_probe, mo):
    mo.stop(not a_probe.value, mo.md('_A2 not started. Run it when the env_a job is `done`._'))
    mo.stop(H.job_status('env_a')['state'] != 'done', mo.md('STOP: the env_a install job is not `done`.'))
    mo.stop(any(H.job_status(n)['state'] != 'not_started' for n in ('test', 'prod')), mo.md('STOP: a test or production job already started; the probe would change which environment is selected.'))
    mo.stop(bool(H.other_running(None)), mo.md('STOP: another job is running.'))
    _report = H.probe_env(H.ENV_LABELS['A'])
    _keys = ('ok', 'label', 'python', 'executable', 'inside_env', 'torch', 'torch_cuda', 'torch_file', 'transformers', 'numpy', 'tokenizers', 'huggingface_hub', 'device',
             'capability', 'arch_list', 'cuda_available', 'kernels_ok', 'kernel_error', 'error', 'python_note')
    mo.md('```\n' + H.json.dumps({k: _report.get(k) for k in _keys}, indent=1) + '\n```\n'
          + ('**A passed: label `readme-venv`.**' if _report.get('ok') else '**A did NOT pass. Report the text above; stage B is now offered.**'))
    return


# ---------------------------------------------------------------------------------------------------------- B
@app.cell
def _(H, mo):
    b_btn = mo.ui.run_button(label='B - ONLY IF A FAILED: venv with --system-site-packages (MoLab preinstalled torch stack) + CUDA probe')
    mo.vstack([mo.md('## B - fallback `venv-system-site-packages` (only if A failed)\n\n`python -m venv --system-site-packages` so the preinstalled torch 2.11 stack is visible inside an isolated venv; only missing small packages are installed (no torch, torchvision, numpy or transformers). ' + H.B_NOTE), b_btn])
    return (b_btn,)


@app.cell
def _(H, b_btn, mo):
    mo.stop(not b_btn.value, mo.md('_B not started._'))
    mo.stop(not H.a_failed(), mo.md('Refused: stage B is offered only after A failed: the A probe did not pass, or the install failed twice, or it failed with a pip/uv resolution error that a retry cannot fix. Retry A1 once for a network or timeout failure.'))
    mo.stop(bool(H.other_running(None)), mo.md('STOP: another job is running.'))
    _built = H.setup_fallback()
    _report = H.probe_env(H.ENV_LABELS['B']) if _built['ok'] else {'ok': False, 'error': _built['note']}
    if not _built['ok']:
        H.write_json(H.STATE / f'env_{H.ENV_LABELS["B"]}.json', {**_report, 'label': H.ENV_LABELS['B'], 'python_path': str(H.VENV_B / 'bin' / 'python')})
    _keys = ('ok', 'label', 'python', 'inside_env', 'torch', 'torch_cuda', 'torch_file', 'transformers', 'numpy', 'device', 'capability', 'kernels_ok', 'kernel_error', 'error')
    mo.md('Setup steps:\n```\n' + '\n'.join(f'{s["step"]}: rc={s.get("rc", "")} {s.get("err", "")[:120]}' for s in _built['steps']) + '\n```\n```\n'
          + H.json.dumps({k: _report.get(k) for k in _keys}, indent=1) + '\n```\n' + H.B_NOTE
          + ('\n\n**B passed: label `venv-system-site-packages`.**' if _report.get('ok') else '\n\n**B did NOT pass: STOP and report.**'))
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _env = H.chosen_env()
    mo.md('### Selected environment: ' + (f'`{_env["label"]}` python `{_env["python"]}` torch `{_env["report"].get("torch")}` {H.B_NOTE if _env["label"] == H.ENV_LABELS["B"] else ""}'
                                          if _env else '_none yet (A, or B after A failed)_'))
    return


# ---------------------------------------------------------------------------------------------------------- T0 and T
@app.cell
def _(H, mo):
    pre_btn = mo.ui.run_button(label='T0 - pixel preflight of the 50 pairs against the caption bank (CPU, chosen environment)')
    mo.vstack([mo.md('## T0 - pixel preflight\n\nRuns the attack loader code of the chosen environment on pairs 200..249 and compares the pixel hashes with `caption_bank.json` (and the graph checks). The attack would stop at the first mismatch; this finds it before a long run.'), pre_btn])
    return (pre_btn,)


@app.cell
def _(H, mo, pre_btn):
    mo.stop(not pre_btn.value, mo.md('_T0 not started._'))
    _env = H.chosen_env()
    mo.stop(_env is None, mo.md('STOP: no environment passed (A or B).'))
    mo.stop(not (H.code_ok() and H.images_check()['ok']), mo.md('STOP: R1 or R2 has not passed.'))
    _report = H.preflight(_env)
    mo.md('```\n' + H.json.dumps(_report, indent=1) + '\n```\n' + ('**T0 passed.**' if _report.get('ok') else '**T0 FAILED: stop and report.**'))
    return


@app.cell
def _(H, mo):
    t_btn = mo.ui.run_button(label='T - README command on pair 200, 3 steps (background; the first run downloads the 3 pinned CLIP checkpoints, estimate 10-25 min, not measured)')
    t_retry = mo.ui.run_button(label='retry T after a failure (max 2 attempts)')
    t_eval = mo.ui.run_button(label='T-check - evaluate the finished test (rc, log lines, PNG, Linf)')
    mo.vstack([mo.md('## T - test of the README command\n\n`python generate_adversarial_examples_ERT.py --pair_start 200 --pair_end 201 --steps 3 --log_every 1 --allow_downloads --output <out_test>`, run from the code folder in the selected environment. Pass = rc 0, valid 224x224 RGB PNG with Linf <= 16, no Traceback, finite G, O, L_E, L_R, D. Gate for P.'),
               t_btn, t_retry, t_eval])
    return t_btn, t_eval, t_retry


@app.cell
def _(H, mo, t_btn, t_retry):
    mo.stop(not (t_btn.value or t_retry.value), mo.md('_T not started._'))
    _env = H.chosen_env()
    mo.stop(_env is None, mo.md('STOP: no environment passed (A or B).'))
    mo.stop(not (H.code_ok() and H.images_check()['ok']), mo.md('STOP: R1 or R2 has not passed.'))
    mo.stop(not H.preflight_ok(_env), mo.md('STOP: T0 has not passed for this environment.'))
    _status = H.start_job('test', H.test_command(_env['python']), H.ATTACK, out_dir=H.OUT_TEST, move_output=True, retry=bool(t_retry.value),
                          label=f'test of the README command (pair 200, 3 steps) in {_env["label"]}',
                          meta_extra={'env_label': _env['label'], 'env_python': _env['python']})
    mo.md(f'test job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}\n\nenvironment label: `{_env["label"]}` {H.env_note(_env["label"])}')
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _status = H.job_status('test')
    mo.md(f'**test state `{_status["state"]}`** rc=`{_status.get("rc", "")}` attempts=`{_status.get("attempts", 0)}`\n\n```\n' + H.tail_text(H.LOGS / 'test.log', 14) + '\n```')
    return


@app.cell
def _(H, mo, t_eval):
    mo.stop(not t_eval.value, mo.md('_T-check not started._'))
    _status = H.job_status('test')
    mo.stop(_status['state'] not in ('done', 'failed'), mo.md(f'The test job is `{_status["state"]}`; wait for `done` or `failed`.'))
    _env = H.job_env('test')           # the environment the test job was launched in
    mo.stop(_env is None, mo.md('STOP: the test job has no recorded environment.'))
    _png = H.check_test_png(_env)
    _log = (H.LOGS / 'test.log').read_text(encoding='utf-8', errors='replace') if (H.LOGS / 'test.log').exists() else ''
    _result = H.evaluate_test(_status.get('rc', -1), _log, _png, _env)
    mo.vstack([mo.md(f'### T `{"PASSED" if _result["ok"] else "FAILED"}` in environment `{_result["env_label"]}`\n\n{_result["note"]}'),
               mo.md('Checks:\n```json\n' + H.json.dumps(_result['checks'], indent=1) + '\n```\nFinal and PNG:\n```json\n' + H.json.dumps({'final': _result['final'], 'png': _result['png']}, indent=1) + '\n```'),
               mo.md('Log tail:\n```\n' + H.tail_text(H.LOGS / 'test.log', 25) + '\n```')])
    return


# ---------------------------------------------------------------------------------------------------------- P
@app.cell
def _(H, mo):
    p_ok = mo.ui.switch(label='I confirm T passed and I want the PRODUCTION run of pairs 200..249 (50 pairs x 300 steps, default parameters; about 3.1 h at the earlier 226 s/pair, an ESTIMATE from another stack)')
    p_btn = mo.ui.run_button(label='P - start the production run (background job; resumes finished pairs)')
    p_retry = mo.ui.run_button(label='retry P after a failure or a died job (max 2 attempts in total; finished PNGs are kept)')
    mo.vstack([mo.md('## P - production\n\n`python generate_adversarial_examples_ERT.py --pair_start 200 --pair_end 250 --allow_downloads --output /marimo/orert_run/out_200_249` (defaults: 300 steps, log_every 10, every other parameter at its default), run from the code folder in the environment that passed T. The attack skips a pair whose PNG exists, so a relaunch resumes; a truncated PNG is moved aside before a relaunch.'),
               p_ok, p_btn, p_retry])
    return p_btn, p_ok, p_retry


@app.cell
def _(H, mo, p_btn, p_ok, p_retry):
    mo.stop(not (p_btn.value or p_retry.value), mo.md('_P not started._'))
    mo.stop(not p_ok.value, mo.md('Switch is off: refused.'))
    _env = H.chosen_env()
    mo.stop(_env is None, mo.md('STOP: no environment passed (A or B).'))
    mo.stop(not (H.code_ok() and H.images_check()['ok']), mo.md('STOP: R1 or R2 has not passed (or a file changed).'))
    mo.stop(not H.preflight_ok(_env), mo.md('STOP: T0 has not passed for this environment.'))
    mo.stop(not H.test_ok(_env), mo.md('STOP: T has not passed in this environment (run T and T-check first).'))
    mo.stop(H.job_env('test') != {'label': _env['label'], 'python': _env['python']}, mo.md('STOP: the test job ran in another environment than the selected one; P runs only in the environment recorded by the passing T job.'))
    _quarantined = H.quarantine_invalid(H.OUT_PROD) if H.OUT_PROD.exists() and H.job_status('prod')['state'] != 'running' else []
    _status = H.start_job('prod', H.prod_command(_env['python']), H.ATTACK, out_dir=H.OUT_PROD, move_output=False, retry=bool(p_retry.value),
                          label=f'production run of pairs 200-249 (300 steps) in {_env["label"]}',
                          meta_extra={'env_label': _env['label'], 'env_python': _env['python']})
    mo.md(f'prod job: `{_status.get("state")}` (launched={_status.get("launched")}) {_status.get("note", "")}\n\nenvironment label: `{_env["label"]}` {H.env_note(_env["label"])}; quarantined truncated PNGs: `{_quarantined}`')
    return


# ---------------------------------------------------------------------------------------------------------- progress
@app.cell
def _(H, mo, refresh):
    refresh
    _view = H.progress_view()
    _s = _view['summary']
    mo.md(f'### Progress of P: `{_view["state"]}` rc=`{_view["rc"]}` attempts=`{_view["attempts"]}` environment `{_view["env_label"]}` {_view["env_note"]}\n\n'
          f'finished pairs **{_s["done"]} / {_s["total"]}**; last step line (pair, step) `{_view["last_step_line"]}`; '
          f'elapsed `{H.hms(_s["elapsed_seconds"]) if _s["elapsed_seconds"] is not None else "n/a"}`; '
          f'ETA (ESTIMATE) `{H.hms(_s["eta_seconds"])}` at `{_s["sec_per_pair"]:.0f}` s/pair, basis: {_s["basis"]}\n\n'
          f'finished since the last export: `{_view["since_last_export"]}`' + (' -- **EXPORT NOW (E)**' if _view['export_advice'] else '')
          + (f'\n\nmalformed PNGs (not counted): `{_view["invalid_pngs"]}`' if _view['invalid_pngs'] else '')
          + '\n\nLast log lines:\n```\n' + H.tail_text(H.LOGS / 'prod.log', 6) + '\n```')
    return


# ---------------------------------------------------------------------------------------------------------- E
@app.cell
def _(H, mo):
    export_btn = mo.ui.run_button(label='E - export the finished PNGs, logs and state as zip(s) under 8 MB each with in-page download (sha256 printed); allowed any time')
    mo.vstack([mo.md('## E - export (partial or final)\n\nThe sandbox can be reclaimed and a marimo `.py` file does **not** store cell output: the browser download is the only durable copy. '
                     f'Export after about every {H.EXPORT_EVERY} finished pairs and at the end. Each zip holds the valid PNGs, a `manifest.json` (per file sha256, pair id, rgb_sha256 of the saved PNG, size), and, in the first zip, logs and state. If everything does not fit under 8 MB the export is split into numbered zips; download every one and compare each sha256 locally.'), export_btn])
    return (export_btn,)


@app.cell
def _(H, export_btn, mo):
    mo.stop(not export_btn.value, mo.md('_Press E when you want a copy._'))
    try:
        _zips, _done, _invalid = H.export_run()
    except Exception as _error:
        mo.stop(True, mo.md(f'**Export FAILED:** `{type(_error).__name__}: {_error}`'))
    _rows = [f'{z["name"]}  {z["bytes"]} bytes  sha256 {z["sha256"]}  members {z["members"]}  pairs {z["pairs"][:1]}..{z["pairs"][-1:]} ({len(z["pairs"])})' for z in _zips]
    mo.vstack([mo.md(f'**{len(_zips)} zip(s)** for {len(_done)} finished pairs (malformed PNGs left out: `{_invalid}`). Download NOW and verify the sha256 locally (`Get-FileHash -Algorithm SHA256`).'),
               mo.md('```\n' + '\n'.join(_rows) + '\n```'),
               mo.vstack([mo.download(data=z['data'], filename=z['name'], mimetype='application/zip', label=f'Download {z["name"]}') for z in _zips])])
    return


@app.cell
def _(H, mo, refresh):
    refresh
    _rows = [H.board_row(name) for name in H.JOBS]
    _gates = [{'gate': 'R1 code verified', 'ok': H.code_ok()}, {'gate': 'R2 images verified', 'ok': H.images_check()['ok']},
              {'gate': 'environment', 'ok': (H.chosen_env() or {}).get('label', False)}]
    _env = H.chosen_env()
    _gates += [{'gate': 'T0 preflight', 'ok': H.preflight_ok(_env)}, {'gate': 'T test', 'ok': H.test_ok(_env)}]
    mo.vstack([mo.md('### Job board and gates'), mo.ui.table(_rows, selection=None), mo.ui.table(_gates, selection=None)])
    return


if __name__ == '__main__':
    app.run()
