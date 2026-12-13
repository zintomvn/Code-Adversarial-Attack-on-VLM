"""Build the Exp27 graphs, inputs, the code+inputs bundle zip, the single-file marimo runner and the one-cell notebook.

Run from anywhere: python src/exp/exp27_ert_transfer/build_bundle.py
Local and offline: reads local files only (the FOA input zip, the LLaVA caption bank, the frozen graphs, the Exp26
base); never downloads or loads weights and never calls a model or a judge.
Outputs (ignored folder): outputs/exp27_ert_transfer_20261212/
  inputs/inputs.json, inputs/images/<role>/<pair>.png, exp27_bundle.zip, h57_ops_cur_zz<UTC>_exp27.py,
  exp27_molab_notebook.py, BUILD_MANIFEST.json
Writes (source folder): graphs.json (from reports/exp27_ert_transfer_20261212/graphs_20_59.json, checked against the
caption bank) and COPIES_SHA256.json (byte identity of the copied base files against Exp26 and Exp15-18).
"""
import base64
import hashlib
import io
import json
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP26 = REPO / 'src/exp/exp26_cert'
EXP15_18_VENDOR = REPO / 'src/exp/exp15_18_support_optimization/vendor'
OUT = REPO / 'outputs/exp27_ert_transfer_20261212'
REPORT = REPO / 'reports/exp27_ert_transfer_20261212'
GRAPHS_SOURCE = REPORT / 'graphs_20_59.json'
INPUT_ZIP = REPO / 'outputs/v5/dev100_clean_inputs.zip'
CAPTION_BANK = REPO / 'outputs/v5/eda_h57_llava_dev100_caption_bank.json'
INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'
EVAL_PROTOCOL_SHA = 'bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72'

PAIRS = tuple(range(20, 60))
LANES = {'a': tuple(range(20, 60, 3)), 'b': tuple(range(21, 60, 3)), 'c': tuple(range(22, 60, 3))}
# name in this folder -> original file it must be byte-identical to
COPIED = {
    'core.py': EXP26 / 'core.py',
    'models.py': EXP26 / 'models.py',
    'transport.py': EXP26 / 'transport.py',
    'surrogates26.py': EXP26 / 'surrogates26.py',
    'vendor/historical_ladder.py': EXP26 / 'vendor/historical_ladder.py',
    'vendor/ladder.py': EXP26 / 'vendor/ladder.py',
    'vendor/eval_protocol_v32.py': EXP15_18_VENDOR / 'eval_protocol_v32.py',
}
CODE_FILES = ('attack.py', 'transport.py', 'surrogates26.py', 'graphs.json', 'core.py', 'models.py',
              'vendor/historical_ladder.py', 'vendor/ladder.py', 'vendor/eval_protocol_v32.py', 'analyze.py',
              'heldout.py', 'captions.py', 'judge.py', 'supervisor.py')
ZIP_DATE = (2026, 12, 12, 0, 0, 0)
TAG_FLOOR = '20261212T032700Z'  # the runner tag must sort after the Exp26 recovery probe runner
STOPWORDS = frozenset(('a', 'an', 'the', 'of', 'in', 'on', 'with', 'and', 'to', 'at', 'by', 'for', 'is', 'are',
                       'its', 'his', 'her', 'their', 'it'))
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
    for name, original_path in COPIED.items():
        original = original_path.read_bytes()
        copy = (HERE / name).read_bytes()
        rows[name] = dict(original=str(original_path.relative_to(REPO)).replace('\\', '/'),
                          original_sha256=sha(original), copy_sha256=sha(copy), identical=original == copy)
    if not all(r['identical'] for r in rows.values()):
        raise SystemExit('Copied base files are not byte-identical to the originals')
    (HERE / 'COPIES_SHA256.json').write_text(json.dumps(dict(
        note=('Byte-identical copies. Exp26 files come from src/exp/exp26_cert (Exp26 was run on MoLab); '
              'vendor/eval_protocol_v32.py comes from src/exp/exp15_18_support_optimization/vendor'),
        files=rows), indent=2) + '\n', encoding='utf-8', newline='\n')
    return rows


def _words(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def validate_graphs(graphs, bank_rows):
    """Errors (empty when valid). bank_rows: {(pair_id, role): row} from the LLaVA caption bank.
    Checks per pair: the target caption equals the bank caption (sha too); >= 2 entities; >= 1 edge; edge indices in
    range with first != second; every entity's content words occur in the target caption (paraphrase allowed)."""
    errors = []
    for pid in PAIRS:
        entry = graphs.get('pairs', {}).get(str(pid))
        if entry is None:
            errors.append(f'pair {pid}: missing')
            continue
        row = bank_rows.get((pid, 'target'))
        if row is None or row.get('status') != 'complete':
            errors.append(f'pair {pid}: no complete target caption in the bank')
            continue
        if entry.get('target_caption') != row['caption'] or sha(row['caption'].encode()) != row['caption_sha256']:
            errors.append(f'pair {pid}: target_caption differs from the bank')
        entities = entry.get('entities', [])
        edges = entry.get('edges', [])
        if len(entities) < 2:
            errors.append(f'pair {pid}: fewer than 2 entities')
        if len(edges) < 1:
            errors.append(f'pair {pid}: no edge')
        for edge in edges:
            first, second = edge[0], edge[1]
            if not (0 <= first < len(entities) and 0 <= second < len(entities) and first != second):
                errors.append(f'pair {pid}: edge index out of range {edge}')
        caption_words = set(_words(row['caption']))
        for name in entities:
            content = [w for w in _words(name) if w not in STOPWORDS]
            if not content or any(w not in caption_words for w in content):
                errors.append(f'pair {pid}: entity not explicit in the caption: {name!r}')
    return errors


def build_graphs(output=HERE / 'graphs.json'):
    """graphs.json for pairs 20..59 from the frozen source, each entry with the exact bank caption. Raises when invalid."""
    source_raw = GRAPHS_SOURCE.read_bytes()
    source = json.loads(source_raw)
    bank_raw = CAPTION_BANK.read_bytes()
    if sha(bank_raw) != BANK_SHA:
        raise SystemExit('Caption bank SHA mismatch')
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_raw)['rows']}
    pairs = {}
    for pid in PAIRS:
        entry = source[str(pid)]
        pairs[str(pid)] = dict(target_caption=bank[(pid, 'target')]['caption'], entities=entry['entities'],
                               edges=entry['edges'])
    graphs = dict(schema='exp27-graphs-v1',
                  note=('Frozen entity-relation graphs (DESIGN_vi.md section 2). Entities and edges are written by hand '
                        'from the independent LLaVA target captions of the bank; indices refer to entities; edge = '
                        '[entity_i, entity_j, relation], undirected in the loss. Only what the caption states explicitly.'),
                  pairs=pairs,
                  provenance=dict(source='reports/exp27_ert_transfer_20261212/graphs_20_59.json',
                                  source_sha256=sha(source_raw), caption_bank_sha256=BANK_SHA))
    errors = validate_graphs(graphs, bank)
    if errors:
        raise SystemExit('graphs invalid: ' + '; '.join(errors[:10]))
    output.write_text(json.dumps(graphs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    return graphs


def build_inputs(inputs_dir):
    raw = INPUT_ZIP.read_bytes()
    bank_raw = CAPTION_BANK.read_bytes()
    if sha(raw) != INPUT_SHA or sha(bank_raw) != BANK_SHA:
        raise SystemExit('Input zip or caption bank SHA mismatch')
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_raw)['rows']}
    graphs = json.loads((HERE / 'graphs.json').read_text(encoding='utf-8'))
    document = dict(schema='exp27-inputs-v1', input_zip_sha256=INPUT_SHA, caption_bank_sha256=BANK_SHA, pairs={})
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
            document['pairs'][str(pid)] = entry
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
    manifest = dict(schema='exp27-bundle-v1', files={k: dict(sha256=sha(v), bytes=len(v))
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
    text = (template.replace('__E27_ZIP_SHA256__', sha(zip_data))
            .replace('__E27_UTC_TAG__', tag)
            .replace('__E27_ZIP_B64__', body))
    compile(text, str(output), 'exec')
    with output.open('w', encoding='utf-8', newline='\n') as stream:  # LF endings, never CRLF
        stream.write(text)
    return text


def main():
    check_copies()
    graphs_path = HERE / 'graphs.json'
    build_graphs(graphs_path)
    OUT.mkdir(parents=True, exist_ok=True)
    inputs_dir = OUT / 'inputs'
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    inputs_dir.mkdir(parents=True)
    build_inputs(inputs_dir)
    zip_path = OUT / 'exp27_bundle.zip'
    zip_data, manifest = build_zip(zip_path, inputs_dir)
    tag = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    if not tag > TAG_FLOOR:
        raise SystemExit(f'UTC tag {tag} does not sort after {TAG_FLOOR}')
    runner_path = OUT / f'h57_ops_cur_zz{tag}_exp27.py'
    build_runner(zip_data, tag, runner_path)
    for stale in OUT.glob('h57_ops_cur_zz*_exp27.py'):  # only the newest runner stays; older ones move to old/
        if stale != runner_path:
            (OUT / 'old').mkdir(exist_ok=True)
            stale.replace(OUT / 'old' / stale.name)
    notebook_path = OUT / 'exp27_molab_notebook.py'
    notebook_path.write_text(NOTEBOOK_SOURCE, encoding='utf-8', newline='\n')
    report = dict(bundle_zip=zip_path.name, bundle_sha256=sha(zip_data), bundle_bytes=len(zip_data),
                  runner=runner_path.name, runner_sha256=sha(runner_path.read_bytes()),
                  runner_bytes=runner_path.stat().st_size, notebook=notebook_path.name,
                  notebook_sha256=sha(notebook_path.read_bytes()), utc_tag=tag,
                  graphs_sha256=sha(graphs_path.read_bytes()), files=manifest['files'])
    (OUT / 'BUILD_MANIFEST.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8',
                                             newline='\n')
    print(json.dumps(dict(bundle=report['bundle_zip'], bundle_sha256=report['bundle_sha256'],
                          runner=report['runner'], runner_sha256=report['runner_sha256'],
                          runner_bytes=report['runner_bytes'], notebook_sha256=report['notebook_sha256'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
