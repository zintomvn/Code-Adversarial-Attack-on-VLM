"""Build Exp26 inputs, the code+inputs bundle zip, the single-file marimo runner and the one-cell notebook.

Run from anywhere: python src/exp/exp26_cert/build_bundle.py
Local and offline: reads local files only; never downloads or loads weights.
Outputs (ignored folder): outputs/exp26_cert_20261212/
  inputs/inputs.json, inputs/images/<role>/<pair>.png, inputs/reference/<pair>/adv.png,
  inputs/reference/<pair>/trajectory_steps.jsonl, exp26_bundle.zip, h57_ops_cur_zz<UTC>_exp26.py,
  exp26_molab_notebook.py, BUILD_MANIFEST.json
Also writes src/exp/exp26_cert/COPIES_SHA256.json (byte identity of the copied base files).
"""
import base64
import hashlib
import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINAL = REPO / 'src/exp/exp15_18_support_optimization'
OUT = REPO / 'outputs/exp26_cert_20261212'
INPUT_ZIP = REPO / 'outputs/v5/dev100_clean_inputs.zip'
CAPTION_BANK = REPO / 'outputs/v5/eda_h57_llava_dev100_caption_bank.json'
INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'
REFERENCE_ROOT = Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_attack_complete/'
                      'production/E16_OSRT_feasible_pixels/E16_OSRT_feasible_pixels')

PAIRS = tuple(range(20))
REFERENCE_STEPS = (1, 50, 100, 150, 200, 250, 300)
COPIED = ('core.py', 'models.py', 'vendor/historical_ladder.py', 'vendor/ladder.py')
CODE_FILES = ('attack.py', 'transport.py', 'surrogates26.py', 'graphs.json', 'analyze.py', 'heldout.py',
              'supervisor.py', 'core.py', 'models.py', 'vendor/historical_ladder.py', 'vendor/ladder.py')
ZIP_DATE = (2026, 12, 12, 0, 0, 0)
TAG_FLOOR = '20261211T160000Z'  # the runner tag must sort after the last Exp19 runner
NOTEBOOK_SOURCE = '''import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from glob import glob
    exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read())
    return


if __name__ == "__main__":
    app.run()
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_copies():
    rows = {}
    for name in COPIED:
        original = (ORIGINAL / name).read_bytes()
        copy = (HERE / name).read_bytes()
        rows[name] = dict(original_sha256=sha(original), copy_sha256=sha(copy), identical=original == copy)
    if not all(r['identical'] for r in rows.values()):
        raise SystemExit('Copied base files are not byte-identical to the originals')
    (HERE / 'COPIES_SHA256.json').write_text(json.dumps(dict(
        note='Byte-identical copies of src/exp/exp15_18_support_optimization files (core, models, vendor ladders)',
        files=rows), indent=2) + '\n', encoding='utf-8', newline='\n')
    return rows


def build_inputs(inputs_dir):
    raw = INPUT_ZIP.read_bytes()
    bank_raw = CAPTION_BANK.read_bytes()
    if sha(raw) != INPUT_SHA or sha(bank_raw) != BANK_SHA:
        raise SystemExit('Input zip or caption bank SHA mismatch')
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_raw)['rows']}
    graphs = json.loads((HERE / 'graphs.json').read_text(encoding='utf-8'))
    document = dict(schema='exp26-inputs-v1', input_zip_sha256=INPUT_SHA, caption_bank_sha256=BANK_SHA,
                    pairs={}, reference={}, reference_trajectory_sha256={})
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for pid in PAIRS:
            entry = {}
            for role in ('source', 'target'):
                row = bank[(pid, role)]
                if row['status'] != 'complete' or sha(row['caption'].encode()) != row['caption_sha256']:
                    raise SystemExit(f'Caption bank check failed {pid}/{role}')
                member = f'images/{role}/{pid:04d}.png'
                data = archive.read(member)
                with Image.open(io.BytesIO(data)) as image:
                    rgb = np.asarray(image.convert('RGB')).copy()
                if rgb.shape != (224, 224, 3) or sha(rgb.tobytes()) != row['crop_rgb_sha256']:
                    raise SystemExit(f'RGB sha mismatch {pid}/{role}')
                relative = f'images/{role}/{pid:04d}.png'
                target = inputs_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                entry[role] = dict(png=relative, png_sha256=sha(data), rgb_sha256=row['crop_rgb_sha256'],
                                   member=member, caption=row['caption'], caption_sha256=row['caption_sha256'],
                                   bank_id=row['id'])
            if entry['target']['caption'] != graphs['pairs'][str(pid)]['target_caption']:
                raise SystemExit(f'graphs.json target caption differs from the caption bank for pair {pid}')
            # Exp16 reference: stored adversarial image and the trajectory rows at the stated steps
            reference_dir = inputs_dir / 'reference' / f'{pid:04d}'
            reference_dir.mkdir(parents=True, exist_ok=True)
            adv_bytes = (REFERENCE_ROOT / f'{pid:04d}' / 'adv.png').read_bytes()
            (reference_dir / 'adv.png').write_bytes(adv_bytes)
            entry['exp16_adv_png'] = dict(png=f'reference/{pid:04d}/adv.png', png_sha256=sha(adv_bytes))
            trajectory = REFERENCE_ROOT / f'{pid:04d}' / 'trajectory.jsonl'
            raw_rows = trajectory.read_bytes()
            document['reference_trajectory_sha256'][str(pid)] = sha(raw_rows)
            by_step = {}
            kept_lines = []
            for line in raw_rows.decode('utf-8').splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if record['pair_id'] != pid:
                    raise SystemExit(f'Reference pair mismatch in {trajectory}')
                if int(record['step']) in REFERENCE_STEPS:
                    kept_lines.append(line)
                    by_step[str(record['step'])] = dict(G=record['raw_losses']['G'], O=record['raw_losses']['O'],
                                                        D=record['fixed_distance_after'])
            missing = [s for s in map(str, REFERENCE_STEPS) if s not in by_step]
            if missing:
                raise SystemExit(f'Reference steps missing for pair {pid}: {missing}')
            (reference_dir / 'trajectory_steps.jsonl').write_text('\n'.join(kept_lines) + '\n', encoding='utf-8', newline='\n')
            document['pairs'][str(pid)] = entry
            document['reference'][str(pid)] = by_step
    (inputs_dir / 'inputs.json').write_text(json.dumps(document, indent=2, allow_nan=False) + '\n',
                                            encoding='utf-8', newline='\n')
    return document


def build_zip(zip_path, inputs_dir):
    members = {}
    for name in CODE_FILES:
        members[f'code/{name}'] = (HERE / name).read_bytes()
    if not (HERE / 'COPIES_SHA256.json').exists():
        check_copies()
    members['code/COPIES_SHA256.json'] = (HERE / 'COPIES_SHA256.json').read_bytes()
    for path in sorted(inputs_dir.rglob('*')):
        if path.is_file():
            members['inputs/' + str(path.relative_to(inputs_dir)).replace('\\', '/')] = path.read_bytes()
    manifest = dict(schema='exp26-bundle-v1', files={k: dict(sha256=sha(v), bytes=len(v))
                                                       for k, v in members.items()})
    members['BUNDLE_MANIFEST.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, members[name])
    data = buffer.getvalue()
    zip_path.write_bytes(data)
    return data, manifest


def build_runner(zip_data, tag, output):
    template = (HERE / 'runner_template.py').read_text(encoding='utf-8')  # universal newlines: CRLF becomes LF
    encoded = base64.b64encode(zip_data).decode('ascii')
    lines = [encoded[i:i + 100] for i in range(0, len(encoded), 100)]
    body = '\n'.join(lines)
    text = (template.replace('__E26_ZIP_SHA256__', sha(zip_data))
            .replace('__E26_UTC_TAG__', tag)
            .replace('__E26_ZIP_B64__', body))
    compile(text, str(output), 'exec')
    with output.open('w', encoding='utf-8', newline='\n') as stream:  # LF endings, never CRLF
        stream.write(text)
    return text


def main():
    check_copies()
    OUT.mkdir(parents=True, exist_ok=True)
    inputs_dir = OUT / 'inputs'
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    inputs_dir.mkdir(parents=True)
    build_inputs(inputs_dir)
    zip_path = OUT / 'exp26_bundle.zip'
    zip_data, manifest = build_zip(zip_path, inputs_dir)
    tag = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    if not tag > TAG_FLOOR:
        raise SystemExit(f'UTC tag {tag} does not sort after {TAG_FLOOR}')
    runner_path = OUT / f'h57_ops_cur_zz{tag}_exp26.py'
    build_runner(zip_data, tag, runner_path)
    for stale in OUT.glob('h57_ops_cur_zz*_exp26.py'):  # only the newest runner stays; older ones move to old/
        if stale != runner_path:
            (OUT / 'old').mkdir(exist_ok=True)
            stale.replace(OUT / 'old' / stale.name)
    notebook_path = OUT / 'exp26_molab_notebook.py'
    notebook_path.write_text(NOTEBOOK_SOURCE, encoding='utf-8', newline='\n')
    report = dict(bundle_zip=zip_path.name, bundle_sha256=sha(zip_data), bundle_bytes=len(zip_data),
                  runner=runner_path.name, runner_sha256=sha(runner_path.read_bytes()),
                  runner_bytes=runner_path.stat().st_size, notebook=notebook_path.name,
                  notebook_sha256=sha(notebook_path.read_bytes()), utc_tag=tag, files=manifest['files'])
    (OUT / 'BUILD_MANIFEST.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(bundle=report['bundle_zip'], bundle_sha256=report['bundle_sha256'],
                          runner=report['runner'], runner_sha256=report['runner_sha256'],
                          runner_bytes=report['runner_bytes'], notebook_sha256=report['notebook_sha256'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
