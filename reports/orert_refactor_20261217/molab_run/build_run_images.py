"""Build the upload material of the ORERT pairs 200-249 MoLab run (local, CPU, no network, no weights, no model, no key).

Writes only under outputs/orert_molab_run_20261221/ and rewrites (a) the GENERATED CONSTANTS block of orert_molab_run.py and
(b) the build-values block of RUN_STEPS_run_vi.md.

1. Code manifest: sha256 of every file of src/ORERT_Attack at the pinned commit, read with `git cat-file blob` (no checkout, no
   line-ending filter). The notebook verifies the sparse clone against it.
2. Images zip (run_images.zip): ONLY pairs 200..249, 50 source PNG (bigscale/nips17/<i>.png) and 50 target JPG (target_images/1/<i>.jpg), with the
   local sha256 of every file and a pixel check: the 224x224 RGB bytes the attack sees (same transform as generate_adversarial_examples_ERT.py)
   are hashed and compared with rgb_sha256 of resources/captions/caption_bank.json. Split into 2 MiB parts (run_images.partNN) with PARTS_MANIFEST.json.
3. Optional code fallback (off by default in the notebook): `git archive` zip of src/ORERT_Attack at the pinned commit in 2 MiB parts
   (code_zip.partNN, CODE_PARTS_MANIFEST.json), verified against the manifest.

Run from the repository root:  python reports/orert_refactor_20261217/molab_run/build_run_images.py
The python must have torch, torchvision, numpy and PIL (CPU only; the pixel check imports the attack's own loader code).
"""
import sys

sys.dont_write_bytecode = True      # importing the attack loader for the pixel check must not leave __pycache__ in src/ORERT_Attack

import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PINNED = '32fdcfd42f340623fa472af4a0dc6d778b39f018'
ATTACK_REL = 'src/ORERT_Attack'
PAIRS = list(range(200, 250))
SRC_DIR = REPO / 'datasets/resources/images/bigscale/nips17'
TGT_DIR = REPO / 'datasets/resources/images/target_images/1'
OUT = REPO / 'outputs/orert_molab_run_20261221'
NOTEBOOK = HERE / 'orert_molab_run.py'
STEPS_MD = HERE / 'RUN_STEPS_run_vi.md'
CHUNK = 2 * 1024 * 1024
ZIP_DATE = (2026, 12, 21, 0, 0, 0)
FORBIDDEN = ('.safetensors', '.bin', '.pt', '.pth', '.env')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args, binary=False):
    done = subprocess.run(['git', *args], cwd=REPO, capture_output=True, check=True)
    return done.stdout if binary else done.stdout.decode('utf-8')


def code_manifest():
    if git('cat-file', '-t', PINNED).strip() != 'commit':
        raise SystemExit(f'{PINNED} is not a commit of this repository')
    names = git('ls-tree', '-r', '--name-only', PINNED, ATTACK_REL).split()
    return {name: sha(git('cat-file', 'blob', f'{PINNED}:{name}', binary=True)) for name in sorted(names)}


def working_tree_matches(manifest):
    """Information only: does the working tree of src/ORERT_Attack equal the pinned commit (after the CRLF checkout of this Windows clone is
    normalised; a Linux clone gets the LF blobs the manifest hashes)."""
    return {name: (REPO / name).is_file() and sha((REPO / name).read_bytes().replace(b'\r\n', b'\n')) == digest
            for name, digest in manifest.items()}


def pixel_hashes():
    """rgb sha256 of each pair's source and target exactly as the attack's loader produces them (CPU)."""
    sys.path.insert(0, str(REPO / ATTACK_REL))
    import torchvision
    import torchvision.transforms as transforms
    from PIL import Image
    import generate_adversarial_examples_ERT as attack
    import utils as attack_utils
    transform_fn = transforms.Compose([
        transforms.Resize(224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.Lambda(lambda img: img.convert('RGB')),
        transforms.Lambda(lambda img: attack.to_tensor(img)),
    ])
    bank = json.loads((REPO / ATTACK_REL / 'resources/captions/caption_bank.json').read_text(encoding='utf-8'))['pairs']
    graphs = json.loads((REPO / ATTACK_REL / 'resources/graphs/graph_bank.json').read_text(encoding='utf-8'))['pairs']
    rows = {}
    for pair in PAIRS:
        entry = bank[str(pair)]
        if str(pair) not in graphs:
            raise SystemExit(f'pair {pair} is not in graph_bank.json')
        row = {}
        for role, path in (('source', SRC_DIR / f'{pair}.png'), ('target', TGT_DIR / f'{pair}.jpg')):
            with Image.open(path) as image:
                digest = attack_utils.rgb_sha256(transform_fn(image))
            if entry[role]['rgb_sha256'] != digest:
                raise SystemExit(f'pair {pair} {role}: pixel hash differs from the caption bank')
            row[f'{role}_rgb_sha256'] = digest
        rows[str(pair)] = row
    return rows


def build_images_zip():
    files, members = {}, {}
    for pair in PAIRS:
        for name, path in ((f'bigscale/nips17/{pair}.png', SRC_DIR / f'{pair}.png'), (f'target_images/1/{pair}.jpg', TGT_DIR / f'{pair}.jpg')):
            if not path.is_file():
                raise SystemExit(f'missing {path}')
            data = path.read_bytes()
            members[name] = data
            files[name] = sha(data)
    for name in members:
        if name.lower().endswith(FORBIDDEN):
            raise SystemExit(f'forbidden member {name}')
    rgb = pixel_hashes()
    manifest = {'schema': 'orert-run-images-v1', 'weights_included': False, 'secrets_included': False, 'pairs': PAIRS,
                'source_dir': 'datasets/resources/images/bigscale/nips17', 'target_dir': 'datasets/resources/images/target_images/1',
                'rgb_check': 'attack loader transform (Resize 224 bicubic, CenterCrop 224, RGB) hashed with utils.rgb_sha256 == caption_bank.json for all 100 images',
                'files': files, 'rgb_sha256': rgb}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, ZIP_DATE)
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            archive.writestr(info, members[name])
        info = zipfile.ZipInfo('manifest.json', ZIP_DATE)
        info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
        archive.writestr(info, json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    return buffer.getvalue(), manifest


def write_parts(data, folder, prefix, original_name, manifest_name):
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob('*'):
        old.unlink()
    rows = []
    for index, start in enumerate(range(0, len(data), CHUNK)):
        chunk = data[start:start + CHUNK]
        name = f'{prefix}.part{index:02d}'
        (folder / name).write_bytes(chunk)
        rows.append({'name': name, 'index': index, 'offset': start, 'size': len(chunk), 'sha256': sha(chunk)})
    (folder / manifest_name).write_text(json.dumps(
        {'schema': 'orert-bundle-parts-v1', 'original_name': original_name, 'original_size': len(data),
         'original_sha256': sha(data), 'chunk_size': CHUNK, 'parts': rows}, indent=2) + '\n', encoding='utf-8')
    assert b''.join((folder / r['name']).read_bytes() for r in rows) == data
    return rows


def build_code_zip(manifest):
    data = git('-c', 'core.autocrlf=false', '-c', 'core.eol=lf', 'archive', '--format=zip', PINNED, ATTACK_REL, binary=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [n for n in archive.namelist() if not n.endswith('/')]
        if set(names) != set(manifest):
            raise SystemExit('git archive members differ from the manifest')
        for name in names:
            if sha(archive.read(name)) != manifest[name]:
                raise SystemExit(f'git archive member {name} differs from the blob')
    return data


def patch_notebook(constants):
    text = NOTEBOOK.read_text(encoding='utf-8')
    block = ['    # BEGIN GENERATED CONSTANTS (build_run_images.py rewrites this block)',
             f"    IMAGES_SHA256 = '{constants['images_sha256']}'",
             f"    IMAGES_ZIP_BYTES = {constants['images_bytes']}",
             f"    CODE_ZIP_SHA256 = '{constants['code_zip_sha256']}'",
             f"    CODE_ZIP_BYTES = {constants['code_zip_bytes']}",
             '    CODE_MANIFEST = {']
    block += [f"        '{name}': '{digest}'," for name, digest in constants['code_manifest'].items()]
    block += ['    }', '    # END GENERATED CONSTANTS']
    pattern = re.compile(r'    # BEGIN GENERATED CONSTANTS.*?    # END GENERATED CONSTANTS', re.S)
    text, count = pattern.subn(lambda _: '\n'.join(block), text)
    if count != 1:
        raise SystemExit('generated-constants block not found exactly once in the notebook')
    NOTEBOOK.write_text(text, encoding='utf-8', newline='\n')
    return sha(NOTEBOOK.read_bytes())


def patch_steps(values):
    if not STEPS_MD.exists():
        return
    text = STEPS_MD.read_text(encoding='utf-8')
    rows = '\n'.join(f'| {k} | `{v}` |' for k, v in values.items())
    block = f'<!-- BEGIN build-values -->\n| Giá trị | Nội dung |\n|---|---|\n{rows}\n<!-- END build-values -->'
    text, count = re.subn(r'<!-- BEGIN build-values -->.*?<!-- END build-values -->', lambda _: block, text, flags=re.S)
    if count != 1:
        raise SystemExit('build-values block not found exactly once in RUN_STEPS_run_vi.md')
    STEPS_MD.write_text(text, encoding='utf-8', newline='\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = code_manifest()
    tree = working_tree_matches(manifest)
    images, images_manifest = build_images_zip()
    images_sha = sha(images)
    (OUT / 'run_images.zip').write_bytes(images)
    (OUT / 'run_images.zip.sha256').write_text(f'{images_sha}  run_images.zip\n', encoding='utf-8')
    image_parts = write_parts(images, OUT / 'parts', 'run_images', 'run_images.zip', 'PARTS_MANIFEST.json')
    code = build_code_zip(manifest)
    code_sha = sha(code)
    (OUT / 'code_fallback.zip').write_bytes(code)
    code_parts = write_parts(code, OUT / 'code_fallback_parts', 'code_zip', 'code_fallback.zip', 'CODE_PARTS_MANIFEST.json')
    notebook_sha = patch_notebook({'images_sha256': images_sha, 'images_bytes': len(images), 'code_zip_sha256': code_sha,
                                   'code_zip_bytes': len(code), 'code_manifest': manifest})
    report = {'pinned_commit': PINNED, 'code_files': len(manifest), 'working_tree_equals_pinned_commit_modulo_crlf': all(tree.values()),
              'images_zip': {'path': str(OUT / 'run_images.zip'), 'bytes': len(images), 'sha256': images_sha,
                             'members': len(images_manifest['files']) + 1, 'pairs': [PAIRS[0], PAIRS[-1]],
                             'parts': [(r['name'], r['size'], r['sha256']) for r in image_parts],
                             'raw_image_bytes': sum((SRC_DIR / f'{p}.png').stat().st_size + (TGT_DIR / f'{p}.jpg').stat().st_size for p in PAIRS)},
              'code_fallback_zip': {'bytes': len(code), 'sha256': code_sha, 'parts': [(r['name'], r['size'], r['sha256']) for r in code_parts]},
              'rgb_check': 'all 100 images equal rgb_sha256 of caption_bank.json (attack loader transform)',
              'notebook': {'path': str(NOTEBOOK), 'sha256': notebook_sha, 'bytes': NOTEBOOK.stat().st_size}}
    (OUT / 'BUILD_REPORT.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    patch_steps({'commit pinned': PINNED, 'run_images.zip bytes': f"{len(images):,}".replace(',', '.'),
                 'run_images.zip sha256': images_sha, 'run_images parts': ', '.join(f'{r["name"]} ({r["size"]})' for r in image_parts),
                 'code_fallback.zip bytes': f"{len(code):,}".replace(',', '.'), 'code_fallback.zip sha256': code_sha,
                 'notebook sha256 (orert_molab_run.py)': notebook_sha})
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
