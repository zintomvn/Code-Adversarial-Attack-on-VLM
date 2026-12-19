# Exp29 N1000 (pairs 500..999) core library (pure Python, standard library only). It is embedded verbatim in the marimo notebook
# exp29_n1000_run.py (build_n1000.py keeps the copy in sync) and is also written to /marimo/exp29/code_n1000/ so that the
# detached supervisor imports the very same code. Nothing here touches a network, a GPU or a model: Drive access goes through the
# small FsspecDrive adapter, process access through subprocess in exp29_run.py.
#
# Evidence labels: everything about Google Drive and MoLab behaviour is UNVERIFIED until the gates G1/G4 pass on MoLab.
import hashlib
import io
import json
import math
import os
import re
import statistics
import struct
import sys
import threading
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

# BEGIN GENERATED CONSTANTS (build_n1000.py rewrites this block)
INPUTS_ZIP_NAME = 'exp29_pairs500_999.zip'
INPUTS_ZIP_SHA256 = 'eea2afde77984b9e6d7c243cc015839c527fd6b18f46fd3d5802a7dc8ff9d4d9'
INPUTS_ZIP_BYTES = 121618247
CODE_MANIFEST = {
 "src/ORERT_Attack/.gitignore": "b0f7ae4cd55d7a0cd8ce896201681970aed702d54c9fad79834543091b0fd6e3",
 "src/ORERT_Attack/ERTAttack.py": "38fe40b86771e66829492e817e8932a6df23634e10b1acca662375f3b0d407f6",
 "src/ORERT_Attack/README.md": "c74b90a700474cd74e99406704a2f11d5f3f74a2f858f2c1386925e34a24369d",
 "src/ORERT_Attack/blackbox_text_generation.py": "ab4f62fb396d0f03a57cfd7d1b0984cb667ff57c8aed83b3909779edc930b487",
 "src/ORERT_Attack/ert_transport/__init__.py": "9d4901b9975bcfd2003ad271df637da0b8187208aeb08a2780f5eea2042e30bd",
 "src/ORERT_Attack/ert_transport/losses.py": "8012c34be2672e6f666304743f9eef7a934ade86ef826a4f92d1f665033b476d",
 "src/ORERT_Attack/ert_transport/solver.py": "b79073ccf72ff3f05195bdd395af3f70a84a8587c214654a9fff95128153fbde",
 "src/ORERT_Attack/ert_transport/structure.py": "a50aa2124f218d14d602481e20684b5f5624f4ff9463e14ecbae19f0f56208c3",
 "src/ORERT_Attack/generate_adversarial_examples_ERT.py": "817628337125dd4abbc8cfd86d8cf4ec0bf232aac0c6815a0111a791c2423691",
 "src/ORERT_Attack/gpt_evaluate.py": "8535e8ea8db9f53c21186d782d9a195e5ef376cf741172b548580144c62ef193",
 "src/ORERT_Attack/requirements.txt": "9a11737e63bc770d6dc0881af3d3d99202dccba4d463fdd2cb3471b796ec8747",
 "src/ORERT_Attack/requirements_eval.txt": "e4dac26cea0f7a54472fc42264fb4a7a0e3f5bb6dac4fd9facd69715300e9989",
 "src/ORERT_Attack/resources/captions/caption_bank.json": "d765cc84693aef16b89c44fcdd63ab6b565855d6da81290f2cc2a0e5e63d9a9e",
 "src/ORERT_Attack/resources/graphs/graph_bank.json": "3acc315f31254c90a041c2cec95439a130a2c3029833594a864861a619e77247",
 "src/ORERT_Attack/resources/images/.gitignore": "240a3e0d37d2e86b614063f5347eb02d4f99ca6c254de6b82871ff8d95532a7d",
 "src/ORERT_Attack/surrogates/FeatureExtractors/Base.py": "c5a25e1153ef373f00a4c207dc54e5ff363ac5283ed9167bd1a3d87b6097f577",
 "src/ORERT_Attack/surrogates/FeatureExtractors/ClipB16.py": "358e627e3732ca287165b7951d22acc9363be0ad8697577d1bb7820113f921e9",
 "src/ORERT_Attack/surrogates/FeatureExtractors/ClipB32.py": "178647fc1a7de2f26b01b84e291856de39388fa4b83ab8a2d5ab435c774aa119",
 "src/ORERT_Attack/surrogates/FeatureExtractors/ClipLaion.py": "0229d081c75a26e6288709da011428561dcd81b1faecf3bb56eb1077db9f627e",
 "src/ORERT_Attack/surrogates/FeatureExtractors/Ensemble.py": "e0973a6aae376bf86e4c33672d77c8c3dbc08e4804fc0c602c0c2e98b91d9b9e",
 "src/ORERT_Attack/surrogates/FeatureExtractors/__init__.py": "caf0232c34e5d24cfe7cd0153ef45f8a215cd3775c120384474c43b4d47228f8",
 "src/ORERT_Attack/surrogates/__init__.py": "c4687d044999a229eed9a88ca71232e7b3b96930d16e115ef279552e75ab10d2",
 "src/ORERT_Attack/tools/build_banks.py": "75297769d2fe2193ded0cca2504aed94b9d1ef99b2fcc777b2f47bc11f9e0552",
 "src/ORERT_Attack/utils.py": "41211c3d3d86663f174487253e82d426b4b41ccca51fa3213e4fabaed60ed821"
}
G6_BRIDGE = {}
# END GENERATED CONSTANTS

PINNED_COMMIT = '32fdcfd42f340623fa472af4a0dc6d778b39f018'
REPO_URL = 'https://github.com/zintomvn/Code-Adversarial-Attack-on-VLM.git'
BRANCH = 'research/exp-history-20261212'
SPARSE_PATH = 'src/ORERT_Attack'
DRIVE_ROOT_FILE_ID = '1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2'
DRIVE_BASE = 'Exp29_N1000'
RANGE_START, RANGE_END = 500, 1000
CHUNK_SIZE = 25
JUDGE_MODEL = 'gpt-4o-mini'
VLM_LOCAL = ('qwen3_vl', 'internvl', 'gemma4_e4b')
VLM_ALL = ('qwen3_vl', 'internvl', 'gemma4_e4b', 'gpt54')
EVAL_PACKAGES = {'bitsandbytes': '0.51.0', 'accelerate': '1.16.0', 'sentencepiece': '0.2.3'}
SOFT_HOURS, TERM_HOURS, END_HOURS = 10.5, 11.0, 11.5     # no new chunk / SIGTERM of our attack / final audit and exit
SEC_PER_PAIR_PRIOR = 250                                  # admission uses 250 s (226 s measured, plus a margin)
ADMIT_RESERVE_SEC = 900
UPLOAD_PAUSE_AFTER_SEC = 600                              # continuous upload failure that turns into PAUSED_STORAGE
BACKOFF_CAP_SEC = 600
PNG_SIG, PNG_IEND = b'\x89PNG\r\n\x1a\n', b'\x00\x00\x00\x00IEND\xaeB`\x82'
ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
FLOAT = r'[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)'
STEP_RE = re.compile(rf'pair:(\d+) step:(\d+) G:({FLOAT}) O:({FLOAT}) L_E:({FLOAT}) L_R:({FLOAT}) D:({FLOAT})')
FINAL_RE = re.compile(rf'pair:(\d+) linf:({FLOAT}) quantized_linf:({FLOAT}) D:({FLOAT})')
SECRET_RE = re.compile(r'sk-[A-Za-z0-9_\-]{16,}')
LANES = {
    'A': {'key': 'A', 'range': (500, 625), 'attack': True, 'eval': False},
    'B': {'key': 'B', 'range': (625, 750), 'attack': True, 'eval': False},
    'C': {'key': 'C', 'range': (750, 875), 'attack': True, 'eval': False},
    'D': {'key': 'D', 'range': (875, 1000), 'attack': True, 'eval': False},
    'SINGLE': {'key': 'S', 'range': (500, 1000), 'attack': True, 'eval': True},
    'EVAL': {'key': 'E', 'range': (500, 1000), 'attack': False, 'eval': True},
}


# ------------------------------------------------------------------------------------------------------------- basics
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def utc_now(epoch=None):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(epoch if epoch is not None else time.time()))


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception:
        return None


def make_cfg(base, lane, test=False):
    """All paths of one notebook/lane. Every write of the notebook stays under <base>/exp29 (see safe)."""
    if lane not in LANES:
        raise ValueError(f'LANE must be one of {sorted(LANES)}, got {lane!r}')
    spec = LANES[lane]
    base = Path(base)
    root = base / 'exp29'
    lane_dir = root / f'lane_{spec["key"]}'
    code = lane_dir / 'code'
    start, end = spec['range']
    return SimpleNamespace(
        base=base, root=root, lane=lane, key=spec['key'], lane_dir=lane_dir, attack_allowed=spec['attack'], eval_allowed=spec['eval'],
        code=code, attack=code / 'src' / 'ORERT_Attack', images_root=code / 'src' / 'ORERT_Attack' / 'resources' / 'images',
        out=lane_dir / ('g4_out' if test else 'out'), out_test=lane_dir / 'out_test', eval_in=lane_dir / ('eval_in_g4' if test else 'eval_in'),
        state=lane_dir / ('state_g4' if test else 'state'), logs=lane_dir / 'logs', queue=lane_dir / ('queue_g4' if test else 'queue'),
        code_n500=root / 'code_n1000', cache=root / 'model_cache', pair_start=start, pair_end=end,
        drive_base=DRIVE_BASE + ('/_g4test' if test else ''), chunk_size=2 if test else CHUNK_SIZE, test=test,
        python=sys.executable, attack_script='generate_adversarial_examples_ERT.py',
        blackbox_script='blackbox_text_generation.py', judge_script='gpt_evaluate.py')


def safe(cfg, path):
    """A write target must be under <base>/exp29 and must not mention exp31 (a notebook that is not ours)."""
    text = os.path.abspath(str(path))
    root = os.path.abspath(str(cfg.root))
    if not (text == root or text.startswith(root + os.sep)) or 'exp31' in text:
        raise PermissionError(f'refusing to touch {text}')
    return Path(text)


def write_json(cfg, path, obj):
    target = safe(cfg, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, target)


def write_bytes_atomic(cfg, path, data):
    target = safe(cfg, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + '.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, target)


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


# ------------------------------------------------------------------------------------------------------------- secrets
def redact_text(text, secrets=()):
    """Remove anything that looks like an OpenAI key (and any exact secret value) from text that may leave the sandbox."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, '[REDACTED]')
    return SECRET_RE.sub('[REDACTED]', text)


def has_secret(data, secrets=()):
    text = data.decode('utf-8', 'replace') if isinstance(data, (bytes, bytearray)) else str(data)
    return bool(SECRET_RE.search(text)) or any(secret and secret in text for secret in secrets)


def read_env_key(paths, name='OPENAI_API_KEY', environ=None):
    """Value of `name` from the environment, else from the first .env file that defines it. Returns (value or None, source label).
    The value is never printed or logged by any caller: only 'present yes/no' is shown."""
    environ = os.environ if environ is None else environ
    if environ.get(name):
        return environ[name], 'environment'
    for path in paths:
        try:
            text = Path(path).read_text(encoding='utf-8')
        except Exception:
            continue
        for line in text.splitlines():
            line = line.strip()
            if line.startswith('export '):
                line = line[7:].strip()
            if line.startswith(name + '='):
                value = line[len(name) + 1:].strip().strip('"').strip("'")
                if value:
                    return value, f'.env file ({Path(path).name})'
    return None, None


# ------------------------------------------------------------------------------------------------------------- lanes and chunks
def chunk_grid(lo, hi, size=CHUNK_SIZE, origin=RANGE_START):
    """Chunks on the global grid origin + k*size, cut to [lo, hi). kk is the 1-based global chunk number (01..20 for 500..999).
    Entries: {'kk', 'a', 'b'} with b EXCLUSIVE. The grid is the same for lanes A, B, C, D and SINGLE, so names never depend on the lane."""
    chunks, a = [], lo
    while a < hi:
        index = (a - origin) // size
        end = min(origin + (index + 1) * size, hi)
        chunks.append({'kk': index + 1, 'a': a, 'b': end})
        a = end
    return chunks


def chunk_base_name(kk, a, b_excl):
    return f'ckpt_{kk:02d}_p{a}-{b_excl - 1}'


def pending_in_chunk(chunk, done):
    return [pair for pair in range(chunk['a'], chunk['b']) if pair not in done]


def attack_drive_dir(cfg):
    return f'{cfg.drive_base}/attack_{cfg.key}'


# ------------------------------------------------------------------------------------------------------------- deadlines
def proc_fields(pid, proc_root='/proc'):
    try:
        return (Path(proc_root) / str(int(pid)) / 'stat').read_text().rsplit(')', 1)[1].split()
    except Exception:
        return None


def proc_start(pid, proc_root='/proc'):
    fields = proc_fields(pid, proc_root)
    return fields[19] if fields is not None and len(fields) > 19 else None


def pid_alive(pid, start=None, proc_root='/proc'):
    """Alive = exists, not a zombie and (when a start time was stored) the same process: a reused pid has another starttime."""
    fields = proc_fields(pid, proc_root)
    if fields is None or fields[0] == 'Z':
        return False
    if start is not None and (len(fields) <= 19 or fields[19] != str(start)):
        return False
    return True


def sandbox_t0(proc_root='/proc', now=None, clk_tck=100):
    """T0 = the EARLIEST of (now - /proc/uptime) and the start time of /proc/1 (seconds since epoch). Conservative: the deadlines
    are counted from the oldest plausible sandbox start. Returns (t0, details) or (None, details) when /proc is unreadable."""
    now = time.time() if now is None else now
    details = {}
    candidates = []
    try:
        uptime = float((Path(proc_root) / 'uptime').read_text().split()[0])
        details['uptime_s'] = uptime
        candidates.append(now - uptime)
        boot = now - uptime
        fields = proc_fields(1, proc_root)
        if fields is not None and len(fields) > 19:
            started = boot + int(fields[19]) / clk_tck
            details['proc1_age_s'] = now - started
            candidates.append(started)
    except Exception as error:
        details['error'] = type(error).__name__
    if not candidates:
        return None, details
    return min(candidates), details


def deadline_phase(now, t0):
    """run -> drain (10h30: no new chunk) -> term (11h00: SIGTERM our attack, checkpoint the finished pairs) -> exit (11h30)."""
    age = now - t0
    if age < SOFT_HOURS * 3600:
        return 'run'
    if age < TERM_HOURS * 3600:
        return 'drain'
    if age < END_HOURS * 3600:
        return 'term'
    return 'exit'


def admit_pairs(now, t0, n_pending, sec_per_pair=SEC_PER_PAIR_PRIOR, reserve=ADMIT_RESERVE_SEC):
    """Number of pairs that may start now: now + n * sec_per_pair + reserve <= T0 + 10h30. 0 means drain."""
    budget = t0 + SOFT_HOURS * 3600 - now - reserve
    return max(0, min(int(n_pending), int(budget // sec_per_pair)))


# ------------------------------------------------------------------------------------------------------------- PNG helpers
def png_info(path_or_bytes):
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
    info = {'bytes': len(data), 'complete': False, 'valid': False}
    if len(data) < 45 or not data.startswith(PNG_SIG) or data[12:16] != b'IHDR':
        return info
    info['width'], info['height'] = struct.unpack('>II', data[16:24])
    info['bit_depth'], info['color_type'], info['interlace'] = data[24], data[25], data[28]
    info['complete'] = data.endswith(PNG_IEND)
    info['rgb8'] = info['bit_depth'] == 8 and info['color_type'] == 2 and info['interlace'] == 0
    info['valid'] = bool(info['complete'] and info['rgb8'] and info['width'] == 224 and info['height'] == 224)
    return info


def make_png(width=224, height=224, seed=0):
    """A real 8-bit RGB PNG (pure Python) for the Drive probe and for tests."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows += bytes(((x * 3 + seed) % 256, (y * 5 + seed * 7) % 256, (x + y + seed * 13) % 256))

    def chunk(kind, body):
        crc = zlib.crc32(kind + body) & 0xffffffff
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', crc)

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return PNG_SIG + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(bytes(rows), 6)) + chunk(b'IEND', b'')


def decode_png_rgb8(data):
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


def png_rgb_sha256(data):
    """sha256 of the 224x224x3 uint8 RGB bytes of a PNG (the pixel hash the caption bank uses); PIL when present."""
    try:
        from PIL import Image
        import numpy as np
        with Image.open(io.BytesIO(data)) as image:
            pixels = np.ascontiguousarray(np.asarray(image.convert('RGB'), dtype=np.uint8)).tobytes()
    except ImportError:
        pixels = decode_png_rgb8(data)
    return hashlib.sha256(pixels).hexdigest()


# ------------------------------------------------------------------------------------------------------------- log parsing and sanity
def parse_log(text):
    text = ANSI.sub('', text).replace('\r', '\n')
    steps = {}
    for found in STEP_RE.finditer(text):
        pair, step = int(found.group(1)), int(found.group(2))
        steps[(pair, step)] = {key: float(found.group(i)) for key, i in (('G', 3), ('O', 4), ('L_E', 5), ('L_R', 6), ('D', 7))}
    finals = {int(f.group(1)): {'linf': float(f.group(2)), 'quantized_linf': float(f.group(3)), 'D': float(f.group(4))}
              for f in FINAL_RE.finditer(text)}
    return {'steps': steps, 'finals': finals, 'traceback': 'Traceback (most recent call last)' in text}


class LogWatcher:
    """Incremental reader of a chunk log: current pair/step, per-pair D (step 1 and last), sanity events (ABORT stops, ALERT reports)."""

    def __init__(self, path, clock=time.time):
        self.path, self.clock, self.offset, self.buffer = Path(path), clock, 0, ''
        self.pairs, self.events, self.final_times, self.current = {}, [], {}, (None, None)
        self.slow_streak = 0

    def poll(self):
        new_events = []
        if not self.path.exists():
            return new_events
        with open(self.path, 'rb') as stream:
            stream.seek(self.offset)
            data = stream.read()
            self.offset += len(data)
        self.buffer += ANSI.sub('', data.decode('utf-8', 'replace')).replace('\r', '\n')
        *lines, self.buffer = self.buffer.split('\n')
        for line in lines:
            new_events += self.feed(line)
        return new_events

    def feed(self, line):
        events = []
        if 'Traceback (most recent call last)' in line:
            events.append(('ABORT', 'traceback in the attack log'))
        found = STEP_RE.search(line)
        if found:
            pair, step = int(found.group(1)), int(found.group(2))
            values = {key: float(found.group(i)) for key, i in (('G', 3), ('O', 4), ('L_E', 5), ('L_R', 6), ('D', 7))}
            self.current = (pair, step)
            record = self.pairs.setdefault(pair, {})
            if not all(math.isfinite(v) for v in values.values()):
                events.append(('ABORT', f'pair {pair} step {step}: a value of G/O/L_E/L_R/D is not finite'))
            if step == 1:
                record['d_first'] = values['D']
            record['d_last'] = values['D']
            record['last_step'] = step
        found = FINAL_RE.search(line)
        if found:
            pair = int(found.group(1))
            linf, quant, distance = float(found.group(2)), float(found.group(3)), float(found.group(4))
            record = self.pairs.setdefault(pair, {})
            record.update({'linf': linf, 'quantized_linf': quant, 'd_final': distance, 'done': True})
            now = self.clock()
            if self.final_times:
                gap = now - max(self.final_times.values())
                record['sec'] = gap
                self.slow_streak = self.slow_streak + 1 if gap > 400 else 0
                if self.slow_streak >= 3:
                    events.append(('ALERT', 'more than 400 s per pair in 3 consecutive pairs'))
            self.final_times[pair] = now
            if not (math.isfinite(distance) and math.isfinite(quant)):
                events.append(('ABORT', f'pair {pair}: final line not finite'))
            if quant > 16.0 or linf > 16.0 + 1e-6:
                events.append(('ABORT', f'pair {pair}: quantized_linf {quant} / linf {linf} exceeds 16'))
            first = record.get('d_first')
            if first is not None and distance >= first:
                events.append(('ALERT', f'pair {pair}: final D {distance:.4f} >= first D {first:.4f}'))
            if distance > 0.30:
                events.append(('ALERT', f'pair {pair}: final D {distance:.4f} > 0.30'))
        self.events += events
        return events

    def median_sec(self, last=5):
        gaps = [self.pairs[p]['sec'] for p in sorted(self.final_times, key=self.final_times.get) if 'sec' in self.pairs[p]]
        return statistics.median(gaps[-last:]) if gaps else None


# ------------------------------------------------------------------------------------------------------------- Drive adapter
class DriveError(RuntimeError):
    pass


class FsspecDrive:
    """Thin adapter over an fsspec filesystem (gdrive_fsspec on MoLab, memory:// in the tests). Paths are posix, relative to the
    root of the filesystem plus `prefix`. Reads and writes always move whole objects; nothing is deleted or overwritten by us."""

    def __init__(self, fs, prefix=''):
        self.fs, self.prefix = fs, prefix.strip('/')

    def _p(self, path):
        path = path.strip('/')
        return f'{self.prefix}/{path}' if self.prefix else path

    def makedirs(self, path):
        self.fs.makedirs(self._p(path), exist_ok=True)

    def write(self, path, data):
        target = self._p(path)
        if hasattr(self.fs, 'pipe_file'):
            self.fs.pipe_file(target, data)
        else:
            with self.fs.open(target, 'wb') as stream:
                stream.write(data)

    def read(self, path):
        target = self._p(path)
        if hasattr(self.fs, 'cat_file'):
            return bytes(self.fs.cat_file(target))
        with self.fs.open(target, 'rb') as stream:
            return stream.read()

    def ls(self, path):
        """Base names in a folder ([] when the folder does not exist). May contain a name twice (Drive allows duplicates)."""
        try:
            rows = self.fs.ls(self._p(path), detail=False)
        except FileNotFoundError:
            return []
        names = []
        for row in rows:
            text = row['name'] if isinstance(row, dict) else str(row)
            names.append(PurePosixPath(text.rstrip('/')).name)
        return names


def drive_probe(drive, session, tag, base=DRIVE_BASE, clock=time.time):
    """G1: write a real PNG zip + manifest, close, read the whole object back, compare sha256 and CRC, ls shows exactly one file,
    write an ack and read it back. Returns {'ok': bool, ...}; never raises for a storage failure."""
    started = clock()
    result = {'ok': False, 'tag': tag, 'session': session, 'steps': []}
    try:
        png = make_png(224, 224, seed=len(tag))
        manifest = {'schema': 'exp29-probe-v1', 'tag': tag, 'session': session, 'png_sha256': sha256_bytes(png)}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
            archive.writestr('probe.png', png)
            archive.writestr('manifest.json', json.dumps(manifest, sort_keys=True))
        blob = buffer.getvalue()
        folder = f'{base}/probe/{session}'
        name = f'probe_{tag}.zip'
        drive.makedirs(folder)
        drive.write(f'{folder}/{name}', blob)
        result['steps'].append('written')
        back = drive.read(f'{folder}/{name}')
        if back != blob or sha256_bytes(back) != sha256_bytes(blob):
            result['error'] = 'readback differs from the written object'
            return result
        with zipfile.ZipFile(io.BytesIO(back)) as archive:
            if archive.testzip() is not None or png_info(archive.read('probe.png'))['valid'] is not True:
                result['error'] = 'zip CRC or PNG check failed after readback'
                return result
        result['steps'].append('readback_sha_crc')
        if drive.ls(folder).count(name) != 1:
            result['error'] = 'ls does not show exactly one probe file'
            return result
        ack = {'name': name, 'sha256': sha256_bytes(blob), 'bytes': len(blob), 'utc': utc_now()}
        drive.write(f'{folder}/probe_{tag}.ack.json', json.dumps(ack, sort_keys=True).encode())
        if json.loads(drive.read(f'{folder}/probe_{tag}.ack.json')) != ack:
            result['error'] = 'ack readback differs'
            return result
        result['steps'].append('ack_readback')
        result.update(ok=True, seconds=round(clock() - started, 2), sha256=ack['sha256'], bytes=len(blob))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {str(error)[:200]}'
    return result


# ------------------------------------------------------------------------------------------------------------- chunk zips
def build_chunk_zip(kk, a, b_excl, png_by_pair, extra_files, meta):
    """Zip of the finished PNGs of one chunk (stored, fixed order) plus log slices, with manifest.json (sha256 of every member and
    per-pair facts). Returns (bytes, manifest). Members are sorted so the same inputs give the same bytes."""
    files = {}
    for pair in sorted(png_by_pair):
        files[f'img/nips17/{pair}.png'] = png_by_pair[pair]
    for name in sorted(extra_files):
        files[name] = extra_files[name]
    manifest = {'schema': 'exp29-chunk-v1', 'kk': kk, 'range': [a, b_excl], 'pairs': sorted(png_by_pair),
                'files': {n: {'sha256': sha256_bytes(d), 'bytes': len(d)} for n, d in files.items()},
                'created_utc': utc_now(), **meta}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 12, 19, 0, 0, 0)), data)
        archive.writestr(zipfile.ZipInfo('manifest.json', (2026, 12, 19, 0, 0, 0)), json.dumps(manifest, indent=1, sort_keys=True))
    return buffer.getvalue(), manifest


def verify_chunk_zip(data, expected_sha=None, expected_bytes=None, allowed_pairs=None):
    """Independent check used after every upload readback and at every restore. Returns {'ok', 'errors', 'pairs': {pair: png_bytes},
    'manifest'}. A PNG is accepted only when its member sha256 equals the manifest, it is a complete 224x224 RGB8 PNG, and its
    name/pair id is inside allowed_pairs (when given)."""
    result = {'ok': False, 'errors': [], 'pairs': {}, 'manifest': None}
    if expected_sha is not None and sha256_bytes(data) != expected_sha:
        result['errors'].append('zip sha256 differs from the ack')
        return result
    if expected_bytes is not None and len(data) != expected_bytes:
        result['errors'].append('zip size differs from the ack')
        return result
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.testzip() is not None:
                result['errors'].append('zip CRC failure')
                return result
            manifest = json.loads(archive.read('manifest.json'))
            if manifest.get('schema') != 'exp29-chunk-v1':
                result['errors'].append('unexpected manifest schema')
                return result
            result['manifest'] = manifest
            for name, row in manifest['files'].items():
                member = archive.read(name)
                if sha256_bytes(member) != row['sha256'] or len(member) != row['bytes']:
                    result['errors'].append(f'member sha256/size mismatch {name}')
                    continue
                found = re.fullmatch(r'img/nips17/(\d+)\.png', name)
                if not found:
                    continue
                pair = int(found.group(1))
                if allowed_pairs is not None and pair not in allowed_pairs:
                    result['errors'].append(f'pair {pair} outside the allowed range')
                    continue
                if not png_info(member)['valid']:
                    result['errors'].append(f'pair {pair}: PNG incomplete or not 224x224 RGB8')
                    continue
                result['pairs'][pair] = member
    except Exception as error:
        result['errors'].append(f'{type(error).__name__}: {str(error)[:120]}')
    result['ok'] = not result['errors']
    return result


# ------------------------------------------------------------------------------------------------------------- uploader
class Uploader:
    """Queue directory -> Drive with the protocol: write, close, READ BACK the whole object, compare sha256 (and CRC for zips),
    ls shows the name once, write the ack, READ BACK the ack. Only then is an item ACKED. Never deletes or overwrites a Drive object:
    a name that already holds different bytes gets a new suffix. Retry with backoff 1, 2, 4 ... capped at 10 minutes; 10 minutes of
    continuous failure of a chunk/pair item turn into PAUSED_STORAGE (reported, the retries go on)."""

    def __init__(self, drive, queue_dir, clock=time.time, sleep=time.sleep, log=lambda text: None):
        self.drive, self.queue, self.clock, self.sleep, self.log = drive, Path(queue_dir), clock, sleep, log
        self.queue.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    # queue files: <id>.item.json (meta), <id>.data (bytes), <id>.fail.json (retry state), <id>.acked.json (local ack copy)
    def enqueue(self, kind, dest_dir, name, data, extra=None):
        with self.lock:
            item_id = f'{int(self.clock() * 1000):013d}_{sha256_bytes(dest_dir.encode() + name.encode() + data)[:10]}'
            meta = {'id': item_id, 'kind': kind, 'dest': dest_dir, 'name': name, 'sha256': sha256_bytes(data), 'bytes': len(data),
                    'created_utc': utc_now(), 'created_epoch': self.clock(), **(extra or {})}
            (self.queue / f'{item_id}.data').write_bytes(data)
            tmp = self.queue / f'{item_id}.item.json.tmp'
            tmp.write_text(json.dumps(meta, sort_keys=True), encoding='utf-8')
            os.replace(tmp, self.queue / f'{item_id}.item.json')
            return item_id

    def pending(self):
        rows = []
        for path in sorted(self.queue.glob('*.item.json')):
            item_id = path.name[:-len('.item.json')]
            if (self.queue / f'{item_id}.acked.json').exists():
                continue
            meta = read_json(path)
            if meta:
                rows.append(meta)
        return rows

    def acked(self):
        return [read_json(p) for p in sorted(self.queue.glob('*.acked.json')) if read_json(p)]

    def _fail_state(self, item_id):
        return read_json(self.queue / f'{item_id}.fail.json') or {'attempts': 0, 'first_fail': None, 'next_try': 0}

    def stats(self):
        now = self.clock()
        pending = self.pending()
        important = [m for m in pending if m['kind'] in ('chunk', 'pair')]
        paused = False
        for meta in important:
            state = self._fail_state(meta['id'])
            if state['first_fail'] is not None and now - state['first_fail'] >= UPLOAD_PAUSE_AFTER_SEC:
                paused = True
        ages = [now - m.get('created_epoch', now) for m in important]
        return {'queued': len(pending), 'queued_chunks': sorted({m['kk'] for m in important if m['kind'] == 'chunk'}),
                'oldest_unacked_age_s': max(ages) if ages else 0, 'paused_storage': paused,
                'acked_total': len(self.acked())}

    def upload_item(self, meta):
        """One attempt. Returns the ack dict, or raises DriveError (nothing is acknowledged on any error)."""
        item_id, dest, name = meta['id'], meta['dest'], meta['name']
        data = (self.queue / f'{item_id}.data').read_bytes()
        if sha256_bytes(data) != meta['sha256'] or len(data) != meta['bytes']:
            raise DriveError('local queue file changed after it was enqueued')
        self.drive.makedirs(dest)
        final_name = meta.get('final_name') or name
        existing = self.drive.ls(dest)
        if final_name in existing:
            try:
                same = sha256_bytes(self.drive.read(f'{dest}/{final_name}')) == meta['sha256']
            except Exception:
                same = False
            if not same:
                stem, dot, ext = name.rpartition('.')
                suffix = 2
                while f'{stem}_r{suffix}.{ext}' in existing:
                    suffix += 1
                final_name = f'{stem}_r{suffix}.{ext}'
        path = f'{dest}/{final_name}'
        if final_name not in existing:
            self.drive.write(path, data)
        back = self.drive.read(path)
        if len(back) != len(data) or sha256_bytes(back) != meta['sha256']:
            raise DriveError('readback sha256 differs from the local object')
        if name.endswith('.zip'):
            check = verify_chunk_zip(back) if meta['kind'] == 'chunk' else {'ok': True}
            if not check['ok']:
                raise DriveError('readback zip failed verification: ' + '; '.join(check['errors'])[:160])
            with zipfile.ZipFile(io.BytesIO(back)) as archive:
                if archive.testzip() is not None:
                    raise DriveError('readback zip CRC failure')
        if meta['kind'] in ('pair',) and not png_info(back)['valid']:
            raise DriveError('readback PNG invalid')
        if self.drive.ls(dest).count(final_name) != 1:
            raise DriveError('ls does not show the uploaded name exactly once')
        ack = {'schema': 'exp29-ack-v1', 'name': final_name, 'dest': dest, 'kind': meta['kind'], 'sha256': meta['sha256'],
               'bytes': meta['bytes'], 'utc': utc_now(), **{k: meta[k] for k in ('kk', 'pairs', 'session', 'lane', 'rgb_sha256', 'model') if k in meta}}
        ack_name = final_name.rsplit('.', 1)[0] + '.ack.json'
        blob = json.dumps(ack, sort_keys=True).encode()
        self.drive.write(f'{dest}/{ack_name}', blob)
        if json.loads(self.drive.read(f'{dest}/{ack_name}')) != ack:
            raise DriveError('ack readback differs')
        return ack

    def step(self, max_items=50):
        """Try every pending item whose retry time has come. Returns number of items acked in this call."""
        done = 0
        for meta in self.pending()[:max_items]:
            item_id = meta['id']
            state = self._fail_state(item_id)
            if self.clock() < state['next_try']:
                continue
            try:
                ack = self.upload_item(meta)
            except Exception as error:
                state['attempts'] += 1
                state['first_fail'] = state['first_fail'] if state['first_fail'] is not None else self.clock()
                state['next_try'] = self.clock() + min(BACKOFF_CAP_SEC, 2 ** (state['attempts'] - 1))
                state['last_error'] = f'{type(error).__name__}: {redact_text(str(error))[:160]}'
                (self.queue / f'{item_id}.fail.json').write_text(json.dumps(state), encoding='utf-8')
                self.log(f'upload failed {meta["name"]} attempt {state["attempts"]}: {state["last_error"]}')
                if meta['kind'] == 'aux' and state['attempts'] >= 10:
                    (self.queue / f'{item_id}.acked.json').write_text(json.dumps({'dropped': True, **state}), encoding='utf-8')
                continue
            (self.queue / f'{item_id}.acked.json').write_text(json.dumps(ack, sort_keys=True), encoding='utf-8')
            data_file = self.queue / f'{item_id}.data'
            if data_file.exists():
                data_file.unlink()            # only AFTER the ack readback
            fail = self.queue / f'{item_id}.fail.json'
            if fail.exists():
                fail.unlink()
            done += 1
        return done

    def can_start_chunk(self, kk):
        """Backpressure: chunk k+2 may not start while chunk k is un-ACKed, and nothing starts while storage is paused."""
        stats = self.stats()
        if stats['paused_storage']:
            return False
        return all(pending_kk > kk - 2 for pending_kk in stats['queued_chunks'])


class UploaderThread(threading.Thread):
    def __init__(self, uploader, interval=5.0, clock=time.time):
        super().__init__(name='exp29_uploader', daemon=True)
        self.uploader, self.interval, self.stop_flag = uploader, interval, threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                self.uploader.step()
            except Exception:
                pass
            self.stop_flag.wait(self.interval)

    def stop(self):
        self.stop_flag.set()


# ------------------------------------------------------------------------------------------------------------- restore
def restore_from_drive(drive, base, allowed_pairs, target_dir, dir_prefixes=('attack_',)):
    """Rebuild the verified set of pairs from Drive. Sources: every <base>/attack_*/ *.ack.json (chunk zips and per-pair mirrors).
    A pair counts only when (1) the object's sha256 equals its ack, (2) for a chunk zip the member sha256 equals the manifest,
    (3) the PNG is complete 224x224 RGB8, (4) the pair is in allowed_pairs. Existing local PNGs are never overwritten by a different
    version; an invalid local file is replaced. Returns {'done': set, 'sources': {pair: [ack names]}, 'rejected': [...], 'conflicts': [...]}"""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report = {'done': set(), 'sources': {}, 'rejected': [], 'conflicts': [], 'written': 0, 'already_local': 0}
    for folder in sorted(set(drive.ls(base))):
        if not any(folder.startswith(prefix) for prefix in dir_prefixes):
            continue
        for sub in ('', 'pair'):
            directory = f'{base}/{folder}' + (f'/{sub}' if sub else '')
            for name in sorted(set(drive.ls(directory))):
                if not name.endswith('.ack.json'):
                    continue
                try:
                    ack = json.loads(drive.read(f'{directory}/{name}'))
                    blob = drive.read(f'{ack["dest"]}/{ack["name"]}')
                    if sha256_bytes(blob) != ack['sha256'] or len(blob) != ack['bytes']:
                        raise DriveError('object differs from its ack (sha256 or size)')
                    if ack['kind'] == 'chunk':
                        check = verify_chunk_zip(blob, allowed_pairs=allowed_pairs)
                        if not check['ok']:
                            raise DriveError('; '.join(check['errors'])[:160])
                        found = check['pairs']
                    elif ack['kind'] == 'pair':
                        pair = int(ack['pairs'][0])
                        if not png_info(blob)['valid'] or pair not in allowed_pairs:
                            raise DriveError('pair mirror PNG invalid or outside the range')
                        found = {pair: blob}
                    else:
                        continue
                except Exception as error:
                    report['rejected'].append({'ack': f'{directory}/{name}', 'reason': f'{type(error).__name__}: {str(error)[:160]}'})
                    continue
                for pair, png in found.items():
                    path = target_dir / f'{pair}.png'
                    if path.is_file() and png_info(path)['valid']:
                        if sha256_file(path) != sha256_bytes(png):
                            report['conflicts'].append({'pair': pair, 'ack': name})
                        report['already_local'] += 1
                    else:
                        path.write_bytes(png)
                        report['written'] += 1
                    report['done'].add(pair)
                    report['sources'].setdefault(pair, []).append(name)
    return report


def scan_local_pngs(out_dir, pairs):
    """(done, invalid): valid complete PNGs of `pairs` under out_dir/img/nips17 and those that exist but are broken."""
    folder = Path(out_dir) / 'img' / 'nips17'
    done, invalid = [], []
    for pair in pairs:
        path = folder / f'{pair}.png'
        if path.is_file():
            (done if png_info(path)['valid'] else invalid).append(pair)
    return done, invalid


def quarantine_invalid(cfg, out_dir, pairs):
    """Before the CLI runs again: a truncated PNG would be skipped by its resume rule (it only tests that the file exists)."""
    _, invalid = scan_local_pngs(out_dir, pairs)
    moved = []
    for pair in invalid:
        source = safe(cfg, Path(out_dir) / 'img' / 'nips17' / f'{pair}.png')
        target = safe(cfg, Path(str(out_dir) + '.invalid') / f'{pair}.png')
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)
        moved.append(pair)
    return moved
