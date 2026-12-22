"""Build the Exp31 rel-sweep notebook and its input parts (local, CPU only; no network, no weights, no model).

  python reports/exp31_ert200_tune100_20261214/molab_rel_sweep/build.py

Writes exp31_rel_sweep.py next to this file and outputs/exp31_rel_sweep_20261221/{inputs.zip, parts/, BUILD_REPORT.json}.
Every reused artefact is checked: canonical images against the caption-bank pixel hashes, reference captions against the clean
pixels and the judge identities. No stored baseline score or D is embedded; the two stored PNGs only feed the G1 log line.
"""
import sys

sys.dont_write_bytecode = True

import base64
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import rs_core as C  # noqa: E402

PINNED = '28b64294dd30bdfe705d8146b7efda4249edfbac'          # pushed tip of research/paper
CANONICAL = REPO / 'outputs/exp31_ert200_tune100_20261214/canonical_0_199/images'
STORED = REPO / 'outputs/exp31_ert200_tune100_20261214/results/baseline_0000_0199'
RHO = REPO / 'outputs/exp31_rho_eval'
OUT = REPO / 'outputs/exp31_rel_sweep_20261221'
NOTEBOOK = HERE / 'exp31_rel_sweep.py'
PART = 2 * 1024 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(path):
    return subprocess.run(['git', 'cat-file', 'blob', f'{PINNED}:{path}'], cwd=REPO, capture_output=True, check=True).stdout


def code_manifest():
    names = subprocess.run(['git', 'ls-tree', '-r', '--name-only', PINNED, C.SPARSE_PATH], cwd=REPO, capture_output=True,
                           text=True, check=True).stdout.split()
    return {name: sha(git_blob(name)) for name in sorted(names)}


def pixel_sha(data):
    """rgb sha256 of the 224x224 pixels the attack loads (same transform as generate_adversarial_examples_ERT.py)."""
    import numpy as np
    from PIL import Image
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                                    transforms.CenterCrop(224)])
    with Image.open(io.BytesIO(data)) as image:
        pixels = np.ascontiguousarray(np.asarray(transform(image).convert('RGB'), dtype=np.uint8))
    return sha(pixels.tobytes())


def rgb(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        return image.convert('RGB').tobytes()


def inputs_zip(bank):
    files = {}
    for pair in C.PAIRS:
        for role, member in (('source', f'bigscale/nips17/{pair}.png'), ('target', f'target_images/1/{pair}.png')):
            data = (CANONICAL / role / f'{pair:04d}.png').read_bytes()
            if pixel_sha(data) != bank[str(pair)][role]['rgb_sha256']:
                raise SystemExit(f'pair {pair} {role}: canonical pixels differ from the caption bank')
            files[member] = data
    return C.build_zip(files)


def reference_captions(bank):
    """Clean-target reference captions of the rho evaluation, the only reused scores-side artefact. Checked: same pixels as the
    caption bank, and the reference the rho judge really used."""
    with zipfile.ZipFile(RHO / 'upload/clean_target.zip') as clean:
        clean_png = {pair: clean.read(f'clean_target/{pair:04d}.png') for pair in C.PAIRS}
    refs = {}
    for model in C.VLMS:
        rows = [json.loads(line) for line in open(RHO / f'captions_merged/{model}.jsonl', encoding='utf-8')]
        captions = {r['pair_id']: r for r in rows if r['method'] == 'clean_target' and r['status'] == 'ok'}
        judge = [json.loads(line) for line in open(RHO / f'judge/{model}.jsonl', encoding='utf-8')]
        judge = {r['identity']['pair_id']: r for r in judge if r['identity']['method'] == 'Ours-ERT'}
        lines = []
        for pair in C.PAIRS:
            row = captions[pair]
            expected = bank[str(pair)]['target']['rgb_sha256']
            if row['image_sha256'] != sha(clean_png[pair]) or sha(rgb(clean_png[pair])) != expected:
                raise SystemExit(f'{model} pair {pair}: the reference caption belongs to other pixels')
            if judge[pair]['identity']['reference_caption'] != row['caption'] or judge[pair]['identity']['judge'] != 'gpt-4o-mini':
                raise SystemExit(f'{model} pair {pair}: the judge used another reference')
            lines.append(json.dumps({'image': f'{pair}.png', 'caption': row['caption'], 'rgb_sha256': expected}, ensure_ascii=False))
        refs[model] = ('\n'.join(lines) + '\n').encode('utf-8')
    return refs


def build():
    bank = json.loads(git_blob('src/ORERT_Attack/resources/captions/caption_bank.json'))['pairs']
    OUT.mkdir(parents=True, exist_ok=True)
    blob = inputs_zip(bank)
    (OUT / 'inputs.zip').write_bytes(blob)
    parts_dir = OUT / 'parts'
    parts_dir.mkdir(exist_ok=True)
    for old in parts_dir.glob('inputs.part*'):
        old.unlink()
    parts = {}
    for index in range(0, len(blob), PART):
        name = f'inputs.part{index // PART:02d}'
        (parts_dir / name).write_bytes(blob[index:index + PART])
        parts[name] = sha(blob[index:index + PART])

    refs = reference_captions(bank)
    manifest = {'commit': PINNED, 'code': code_manifest(), 'inputs': {'zip_sha256': sha(blob), 'bytes': len(blob), 'parts': parts}}
    assets = {'manifest.json': json.dumps(manifest, sort_keys=True).encode()}
    for pair in (lane_pairs[0] for lane_pairs in C.LANES.values()):   # G1 log line: first pair of each lane
        assets[f'baseline/{pair}.png'] = (STORED / 'adv_images' / f'{pair:04d}.png').read_bytes()
    for model, data in refs.items():
        assets[f'refs/target_{model}.jsonl'] = data
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name in sorted(assets):
            info = zipfile.ZipInfo(name, (2026, 12, 21, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, assets[name])

    text = (HERE / 'notebook.template.py').read_text(encoding='utf-8')
    for key, value in (('__CORE_SRC__', (HERE / 'rs_core.py').read_text(encoding='utf-8')),
                       ('__RUN_SRC__', (HERE / 'rs_run.py').read_text(encoding='utf-8')),
                       ('__ASSETS__', base64.b85encode(buffer.getvalue()).decode('ascii'))):
        if text.count(key) != 1:
            raise SystemExit(f'template placeholder {key} must occur once')
        text = text.replace(key, repr(value))
    NOTEBOOK.write_text(text, encoding='utf-8', newline='\n')
    report = {'commit': PINNED, 'notebook': NOTEBOOK.relative_to(REPO).as_posix(), 'notebook_bytes': NOTEBOOK.stat().st_size,
              'notebook_sha256': sha(NOTEBOOK.read_bytes()), 'inputs_zip_bytes': len(blob), 'inputs_zip_sha256': sha(blob),
              'parts': list(parts), 'code_files': len(manifest['code'])}
    (OUT / 'BUILD_REPORT.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    build()
