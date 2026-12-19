"""Exp29 N1000 build (pairs 500..999) (CPU only, no model, no network): inputs zip + parts, CODE_MANIFEST of the pinned commit, and the marimo notebook.

    python build_n1000.py            # builds everything and rewrites the generated constants block of exp29_core.py

Outputs: outputs/exp29_n1000_20261219/{exp29_pairs500_999.zip, .sha256, parts/, BUILD_REPORT.json} and exp29_n1000_run.py next to this file.
The pixel check uses the same preprocessing as the attack (shorter side 224 BICUBIC antialias, CenterCrop 224) against caption_bank.json.
"""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import exp29_core as C  # noqa: E402

OUT = ROOT / 'outputs' / 'exp29_n1000_20261219'
SRC_IMG = ROOT / 'datasets' / 'resources' / 'images'
BANK = ROOT / 'src' / 'ORERT_Attack' / 'resources' / 'captions' / 'caption_bank.json'
PART = 2 * 1024 * 1024


def pixel_hashes(pairs):
    import numpy as np
    from PIL import Image
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True), transforms.CenterCrop(224)])
    out = {}
    for pair in pairs:
        row = {}
        for role, path in (('source', SRC_IMG / 'bigscale' / 'nips17' / f'{pair}.png'), ('target', SRC_IMG / 'target_images' / '1' / f'{pair}.jpg')):
            with Image.open(path) as image:
                crop = transform(image.convert('RGB'))
            row[role] = hashlib.sha256(np.ascontiguousarray(np.asarray(crop.convert('RGB'), dtype=np.uint8)).tobytes()).hexdigest()
        out[pair] = row
    return out


def build_inputs():
    pairs = list(range(C.RANGE_START, C.RANGE_END))
    bank = json.loads(BANK.read_text(encoding='utf-8'))['pairs']
    observed = pixel_hashes(pairs)
    bad = [(p, r) for p in pairs for r in ('source', 'target') if bank[str(p)][r]['rgb_sha256'] not in (None, observed[p][r])]
    if bad:
        raise SystemExit(f'pixel hash mismatch with caption_bank.json: {bad[:5]}')
    files = {}
    for pair in pairs:
        files[f'bigscale/nips17/{pair}.png'] = (SRC_IMG / 'bigscale' / 'nips17' / f'{pair}.png').read_bytes()
        files[f'target_images/1/{pair}.jpg'] = (SRC_IMG / 'target_images' / '1' / f'{pair}.jpg').read_bytes()
    manifest = {'schema': 'exp29-inputs-v1', 'pairs': [pairs[0], pairs[-1] + 1], 'rgb_checked_against': 'caption_bank.json (orert-caption-bank-v1)',
                'files': {n: {'sha256': C.sha256_bytes(d), 'bytes': len(d)} for n, d in files.items()}}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            archive.writestr(zipfile.ZipInfo(name, (2026, 12, 19, 0, 0, 0)), files[name])
        archive.writestr(zipfile.ZipInfo('manifest.json', (2026, 12, 19, 0, 0, 0)), json.dumps(manifest, indent=1, sort_keys=True))
    blob = buffer.getvalue()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / C.INPUTS_ZIP_NAME).write_bytes(blob)
    sha = C.sha256_bytes(blob)
    (OUT / (C.INPUTS_ZIP_NAME + '.sha256')).write_text(f'{sha}  {C.INPUTS_ZIP_NAME}\n')
    parts_dir = OUT / 'parts'
    parts_dir.mkdir(exist_ok=True)
    for old in parts_dir.glob('*'):
        old.unlink()
    parts = {}
    for index in range(0, len(blob), PART):
        name = f'exp29_inputs.part{index // PART:03d}'
        (parts_dir / name).write_bytes(blob[index:index + PART])
        parts[name] = C.sha256_bytes(blob[index:index + PART])
    (parts_dir / 'PARTS_MANIFEST.json').write_text(json.dumps({'zip_sha256': sha, 'zip_bytes': len(blob), 'parts': parts}, indent=1, sort_keys=True))
    return {'zip_sha256': sha, 'zip_bytes': len(blob), 'members': len(files) + 1, 'parts': len(parts), 'pixel_checked_pairs': len(pairs)}


def code_manifest():
    names = subprocess.run(['git', '-C', str(ROOT), 'ls-tree', '-r', '--name-only', C.PINNED_COMMIT, '--', C.SPARSE_PATH], capture_output=True, text=True, check=True).stdout.split('\n')
    manifest = {}
    for name in filter(None, names):
        blob = subprocess.run(['git', '-C', str(ROOT), 'show', f'{C.PINNED_COMMIT}:{name}'], capture_output=True, check=True).stdout
        manifest[name] = C.sha256_bytes(blob)
    return manifest


def rewrite_constants(info, manifest):
    text = (HERE / 'exp29_core.py').read_text(encoding='utf-8')
    block = ('# BEGIN GENERATED CONSTANTS (build_n1000.py rewrites this block)\n'
             f"INPUTS_ZIP_NAME = {C.INPUTS_ZIP_NAME!r}\nINPUTS_ZIP_SHA256 = {info['zip_sha256']!r}\nINPUTS_ZIP_BYTES = {info['zip_bytes']}\n"
             f'CODE_MANIFEST = {json.dumps(manifest, indent=1, sort_keys=True)}\nG6_BRIDGE = {{}}\n# END GENERATED CONSTANTS')
    new = re.sub(r'# BEGIN GENERATED CONSTANTS.*?# END GENERATED CONSTANTS', lambda m: block, text, flags=re.S)
    (HERE / 'exp29_core.py').write_text(new, encoding='utf-8')


def build_notebook():
    template = (HERE / 'exp29_n1000_run.template.py').read_text(encoding='utf-8')
    core = (HERE / 'exp29_core.py').read_text(encoding='utf-8')
    run = (HERE / 'exp29_run.py').read_text(encoding='utf-8')
    notebook = template.replace('__CORE_SRC__', repr(core)).replace('__RUN_SRC__', repr(run))
    path = HERE / 'exp29_n1000_run.py'
    path.write_text(notebook, encoding='utf-8')
    return path


if __name__ == '__main__':
    info = build_inputs()
    manifest = code_manifest()
    rewrite_constants(info, manifest)
    notebook = build_notebook()
    report = {**info, 'code_files': len(manifest), 'pinned_commit': C.PINNED_COMMIT, 'notebook': str(notebook),
              'notebook_sha256': C.sha256_file(notebook), 'notebook_bytes': notebook.stat().st_size,
              'core_sha256': C.sha256_file(HERE / 'exp29_core.py'), 'run_sha256': C.sha256_file(HERE / 'exp29_run.py')}
    (OUT / 'BUILD_REPORT.json').write_text(json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps(report, indent=1))
