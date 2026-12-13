"""Build the Exp28 bundle (v2: 100 pairs, four VLMs, MPC bundled): graphs, inputs, the verified MPC images, PRAF baseline tree,
code+inputs zip, one-cell notebook and the single-file runner.

Run: python src/exp/exp28_head2head/build_bundle.py

Local and offline by design: reads local files only (the FOA input zip, the LLaVA caption bank, the frozen graph reports,
the Exp27 inputs and judge rows, the saved MPC200 images in outputs/exp28_head2head_20261212/inputs/mpc_adv/, the Gemma
reference files of datasets/h57_mpc200_pack, the upstream PRAF-Attack tree). It never downloads or loads weights, never runs
the attack or a baseline, never calls an API. The saved MPC images are READ and verified here, never written or deleted.

Writes: src/exp/exp28_head2head/graphs.json and COPIES_SHA256.json (source folder);
        outputs/exp28_head2head_20261212/: inputs/images, inputs/inputs.json, inputs/exp27_reference/ (rebuilt),
        inputs/mpc_adv/ (read only), PATCHES/ (PRAF only), exp28_bundle.zip, h57_ops_cur_zz<UTC>_exp28.py,
        exp28_molab_notebook.py, BUILD_MANIFEST.json. Earlier runner files of this build are DELETED, not moved.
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

from protocol import GRAPH_EXPLICITNESS_EXCEPTIONS  # exact entity strings exempt from the explicitness rule (pair 11 only)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP26_GRAPHS = REPO / 'src/exp/exp26_cert/graphs.json'
EXP27 = REPO / 'src/exp/exp27_ert_transfer'
EXP27_OUT = REPO / 'outputs/exp27_ert_transfer_20261212'
OUT = REPO / 'outputs/exp28_head2head_20261212'
MPC_BUNDLE = OUT / 'inputs' / 'mpc_adv'           # saved MPC200 images + mpc_manifest.json (created by the main session)
REPORTS = REPO / 'reports'
GRAPHS_20_59 = REPORTS / 'exp27_ert_transfer_20261212/graphs_20_59.json'
GRAPHS_60_99 = REPORTS / 'exp28_head2head_20261212/graphs_60_99.json'
INPUT_ZIP = REPO / 'outputs/v5/dev100_clean_inputs.zip'
CAPTION_BANK = REPO / 'outputs/v5/eda_h57_llava_dev100_caption_bank.json'
UPSTREAM_PRAF = REPO / 'src/PRAF-Attack'
GEMMA_REFERENCE = REPO / 'datasets/h57_mpc200_pack'
GEMMA_FILES = {
    'h57_mpc200_victim_captioner_v1.py': 'b5d225b8fa6b0f8a79bbd8b53eef27ea8fa6618a3709a172340f691b65b32150',
    'h57_mpc200_gemma_override_v1.py': '286f20a12b7da1f01727d11d6ba112f4eb17b891f3bb74189f0a56a05ed71be8',
    'h57_mpc200_gemma_caption_sidecar_v1.json': None,
}
INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'
PAIRS = tuple(range(0, 100))
MPC_EPSILON = 16
ZIP_DATE = (2026, 12, 12, 0, 0, 0)
INPUTS_SCHEMA = 'exp27-inputs-v1'   # attack.py load_inputs checks this name; the layout is unchanged from Exp27 on purpose
GRAPHS_SCHEMA = 'exp28-graphs-v2'
BUNDLE_SCHEMA = 'exp28-bundle-v2'
STALE_RUNNER = re.compile(r'h57_ops_cur_zz\d{8}T\d{6}Z_exp28\.py')

# ERT base: byte-identical copies of the Exp27 files (attack.py is Exp27 attack.py, arm E27C_10V_ERT, untouched).
COPIED = {
    'attack.py': EXP27 / 'attack.py',
    'core.py': EXP27 / 'core.py',
    'models.py': EXP27 / 'models.py',
    'transport.py': EXP27 / 'transport.py',
    'surrogates26.py': EXP27 / 'surrogates26.py',
    'vendor/historical_ladder.py': EXP27 / 'vendor/historical_ladder.py',
    'vendor/ladder.py': EXP27 / 'vendor/ladder.py',
    'vendor/eval_protocol_v32.py': EXP27 / 'vendor/eval_protocol_v32.py',
}
EXP26_ORIGIN = {'core.py', 'models.py', 'transport.py', 'surrogates26.py', 'vendor/historical_ladder.py',
                'vendor/ladder.py'}
# Exp28 modules (plus the ERT base) that run inside MoLab from the bundle code/ folder.
CODE_FILES = ('attack.py', 'core.py', 'models.py', 'transport.py', 'surrogates26.py', 'vendor/historical_ladder.py',
              'vendor/ladder.py', 'vendor/eval_protocol_v32.py', 'protocol.py', 'methods.py', 'receipts.py',
              'heldout.py', 'captions.py', 'gemma_captioner.py', 'judge.py', 'analyze.py', 'supervisor.py',
              'baseline_launch.py', 'ert_launch.py')
PRAF_FILES = ('1_PRAF-Attack.py', 'utils.py', 'config_schema.py', 'config/ensemble_5models.yaml')
PRAF_DIRS = ('surrogates',)
NOTEBOOK_SOURCE = '''import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from glob import glob
    exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read(), globals())
    return


if __name__ == "__main__":
    app.run()
'''
STOPWORDS = frozenset(('a', 'an', 'the', 'of', 'in', 'on', 'with', 'and', 'to', 'at', 'by', 'for', 'is', 'are',
                       'its', 'his', 'her', 'their', 'it'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rel(path, base):
    return path.relative_to(base).as_posix()


def tree_files(folder):
    folder = Path(folder)
    return sorted(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')


def check_copies():
    rows = {}
    for name, original_path in COPIED.items():
        original = original_path.read_bytes()
        copy = (HERE / name).read_bytes()
        origin = 'src/exp/exp26_cert (via exp27)' if name in EXP26_ORIGIN else 'src/exp/exp27_ert_transfer'
        rows[name] = dict(original=rel(original_path, REPO), original_sha256=sha(original), copy_sha256=sha(copy),
                          identical=original == copy, origin=origin)
    if not all(r['identical'] for r in rows.values()):
        raise SystemExit('Copied base files are not byte-identical to their originals')
    text = json.dumps(dict(note=('Byte-identical copies of the Exp27 ERT base (attack.py = Exp27 attack.py, arm '
                                 'E27C_10V_ERT). Exp26 origin for core, models, transport, surrogates26 and vendor/ladder '
                                 'files; vendor/eval_protocol_v32.py is the Exp15-18 file (sha bef7693a...).'),
                           files=rows), indent=2) + '\n'
    (HERE / 'COPIES_SHA256.json').write_text(text, encoding='utf-8', newline='\n')
    return rows


def _words(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def validate_graphs(graphs, bank_rows, pairs=PAIRS):
    """Errors (empty when valid). bank_rows: {(pair_id, role): row} from the LLaVA caption bank.
    Per pair: the target caption equals the bank caption (sha too); at least 2 entities; at least 1 edge; edge indices in
    range with first != second; every entity's content words occur in the target caption (paraphrase allowed)."""
    errors = []
    for pid in pairs:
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
        exempt = GRAPH_EXPLICITNESS_EXCEPTIONS.get(pid, {})
        for name in entities:
            if name in exempt:          # exact strings of the reviewed exceptions for this pair only (protocol.py)
                continue
            content = [w for w in _words(name) if w not in STOPWORDS]
            if not content or any(w not in caption_words for w in content):
                errors.append(f'pair {pid}: entity not explicit in the caption: {name!r}')
    return errors


def load_bank():
    raw = CAPTION_BANK.read_bytes()
    if sha(raw) != BANK_SHA:
        raise SystemExit('Caption bank SHA mismatch')
    return {(r['pair_id'], r['role']): r for r in json.loads(raw)['rows']}


def build_graphs(output):
    """graphs.json for pairs 0..99: 0..19 from the Exp26 graphs (wrapped under 'pairs'), 20..59 from the Exp27 report and
    60..99 from the Exp28 report (both top-level maps). Each entry carries the exact bank caption. Raises when invalid."""
    raw_0 = EXP26_GRAPHS.read_bytes()
    raw_a = GRAPHS_20_59.read_bytes()
    raw_b = GRAPHS_60_99.read_bytes()
    exp26 = json.loads(raw_0)
    exp26_pairs = exp26.get('pairs', exp26)
    source = {**{k: v for k, v in exp26_pairs.items() if int(k) <= 19}, **json.loads(raw_a), **json.loads(raw_b)}
    bank = load_bank()
    pairs = {}
    for pid in PAIRS:
        entry = source[str(pid)]
        pairs[str(pid)] = dict(target_caption=bank[(pid, 'target')]['caption'], entities=entry['entities'],
                               edges=entry['edges'])
    graphs = dict(schema=GRAPHS_SCHEMA,
                  note=('Frozen entity-relation graphs (DESIGN_vi.md section 2). Entities and edges are written by hand '
                        'from the independent LLaVA target captions of the bank; indices refer to entities; edge = '
                        '[entity_i, entity_j, relation]. Only what the caption states explicitly. Pairs 0..19 are the '
                        'Exp26 graphs (checked against the bank), 20..59 the Exp27 graphs, 60..99 the Exp28 graphs; '
                        'the reviewer checks them by hand in GRAPH_REVIEW.csv before launch.'),
                  pairs=pairs,
                  provenance=dict(source_0_19=rel(EXP26_GRAPHS, REPO), source_0_19_sha256=sha(raw_0),
                                  source_20_59=rel(GRAPHS_20_59, REPO), source_20_59_sha256=sha(raw_a),
                                  source_60_99=rel(GRAPHS_60_99, REPO), source_60_99_sha256=sha(raw_b),
                                  caption_bank_sha256=BANK_SHA))
    errors = validate_graphs(graphs, bank, PAIRS)
    if errors:
        raise SystemExit('graphs invalid: ' + '; '.join(errors[:10]))
    output.write_text(json.dumps(graphs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    return graphs


def build_inputs(inputs_dir, graphs):
    """inputs/images/<role>/NNNN.png (pairs 0..99, bytes from the FOA input zip) and inputs/inputs.json (schema
    exp27-inputs-v1, the layout attack.py reads). Returns the document."""
    raw = INPUT_ZIP.read_bytes()
    if sha(raw) != INPUT_SHA:
        raise SystemExit('Input zip SHA mismatch')
    bank = load_bank()
    document = dict(schema=INPUTS_SCHEMA, exp28_cohort='FOA pairs 0..99', input_zip_sha256=INPUT_SHA,
                    caption_bank_sha256=BANK_SHA, pairs={})
    identity = {}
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
                target = inputs_dir / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                if pid <= 59:
                    old = EXP27_OUT / 'inputs' / member
                    identity[f'{pid:04d}/{role}'] = old.exists() and old.read_bytes() == data
                entry[role] = dict(png=member, png_sha256=sha(data), rgb_sha256=row['crop_rgb_sha256'], member=member,
                                   caption=row['caption'], caption_sha256=row['caption_sha256'], bank_id=row['id'])
            if entry['target']['caption'] != graphs['pairs'][str(pid)]['target_caption']:
                raise SystemExit(f'graphs.json target caption differs from the caption bank for pair {pid}')
            document['pairs'][str(pid)] = entry
    document['exp27_identity_20_59'] = dict(checked=len(identity), all_identical=all(identity.values()))
    (inputs_dir / 'inputs.json').write_text(json.dumps(document, indent=2, allow_nan=False) + '\n', encoding='utf-8',
                                            newline='\n')
    return document


def verify_mpc_bundle(bundle_dir, source_dir):
    """The saved MPC200 images (read only). Each PNG must hash to its mpc_manifest.json row, be RGB 224x224 and have
    quantized linf <= 16 against the clean source of the same pair. Returns the record; raises SystemExit on any failure."""
    manifest_bytes = (bundle_dir / 'mpc_manifest.json').read_bytes()
    rows = json.loads(manifest_bytes)
    listed = [row['pair_id'] for row in rows]
    if len(listed) != len(set(listed)) or sorted(listed) != list(PAIRS):
        raise SystemExit('mpc_manifest.json must list the cohort pairs 0..99 exactly once')
    report, max_linf = [], 0
    for row in sorted(rows, key=lambda item: item['pair_id']):
        pid = row['pair_id']
        data = (bundle_dir / f'{pid:04d}.png').read_bytes()
        if sha(data) != row['sha256']:
            raise SystemExit(f'MPC image sha256 differs from the manifest for pair {pid}')
        with Image.open(io.BytesIO(data)) as image:
            if image.mode != 'RGB' or image.size != (224, 224) or list(row.get('size', [])) != [224, 224]:
                raise SystemExit(f'MPC image for pair {pid} is not an RGB 224x224 PNG')
            adv = np.asarray(image.convert('RGB'), dtype=np.int16).copy()
        with Image.open(source_dir / f'{pid:04d}.png') as image:
            source = np.asarray(image.convert('RGB'), dtype=np.int16).copy()
        linf = int(np.abs(adv - source).max())
        if linf > MPC_EPSILON:
            raise SystemExit(f'MPC image for pair {pid} has linf {linf} > {MPC_EPSILON}')
        max_linf = max(max_linf, linf)
        report.append(dict(pair_id=pid, png_sha256=sha(data), linf=linf))
    return dict(manifest_sha256=sha(manifest_bytes), count=len(report), max_linf=max_linf, epsilon=MPC_EPSILON,
                rows=report)


def copy_exp27_reference(inputs_dir):
    """Exp27's judge rows (the two Exp27 VLMs; identity arm E27C_10V_ERT is the reproducibility reference of the analysis)."""
    rows = {}
    for model in ('qwen3_vl', 'internvl'):
        source = EXP27_OUT / 'judge_export' / 'judge' / f'{model}.jsonl'
        if not source.exists():
            raise SystemExit(f'Exp27 judge rows missing: {rel(source, REPO)}')
        data = source.read_bytes()
        target = inputs_dir / 'exp27_reference' / f'judge_{model}.jsonl'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        rows[model] = dict(sha256=sha(data), bytes=len(data))
    return rows


def gemma_reference_members():
    """The MPC200 Gemma reader, its config-pin override and sidecar, copied for provenance (the bundle never imports them:
    the reader needs h57_victim_caption_runner_v1.py, which is not in this workspace; see gemma_captioner.py)."""
    members, record = {}, {}
    for name, expected in GEMMA_FILES.items():
        data = (GEMMA_REFERENCE / name).read_bytes()
        if expected is not None and sha(data) != expected:
            raise SystemExit(f'{name} sha256 differs from the value the override pins')
        members[f'code/reference_gemma/{name}'] = data
        record[name] = dict(sha256=sha(data), bytes=len(data))
    return members, record


def build_baselines(stage):
    """Verbatim upstream PRAF files (baselines/praf), the compat tree (praf_compat) and the diff records. Returns
    (members, records, wandb_ok). MPCAttack has no baseline tree: its saved images are bundled instead."""
    import compat_rules
    members = {}
    for name in PRAF_FILES:
        members[f'code/baselines/praf/{name}'] = (UPSTREAM_PRAF / name).read_bytes()
    for folder in PRAF_DIRS:
        for path in tree_files(UPSTREAM_PRAF / folder):
            members[f'code/baselines/praf/{rel(path, UPSTREAM_PRAF)}'] = path.read_bytes()
    praf_root = stage / 'praf_compat'
    records = compat_rules.build_praf_compat(praf_root)
    for path in tree_files(praf_root):
        members[f'code/baselines/praf_compat/{rel(path, praf_root)}'] = path.read_bytes()
    wandb_ok = compat_rules.check_wandb_unused_on_attack_path(
        (UPSTREAM_PRAF / '1_PRAF-Attack.py').read_text(encoding='utf-8'),
        (UPSTREAM_PRAF / 'utils.py').read_text(encoding='utf-8'))
    for record in records:
        name = record['upstream'].replace('/', '__') + '.diff'
        members[f'code/PATCHES/{name}'] = (record['diff'] or '').encode('utf-8')
    members['code/PATCHES/records.json'] = (json.dumps(records, indent=2, sort_keys=True) + '\n').encode('utf-8')
    return members, records, wandb_ok


def bundle_members(inputs_dir, baseline_members, graphs_bytes, copies_bytes, gemma_members):
    members = {}
    for name in CODE_FILES:
        members[f'code/{name}'] = (HERE / name).read_bytes()
    members['code/graphs.json'] = graphs_bytes
    members['code/COPIES_SHA256.json'] = copies_bytes
    members.update(gemma_members)
    members.update(baseline_members)
    for path in tree_files(inputs_dir):
        members['inputs/' + rel(path, inputs_dir)] = path.read_bytes()
    return members


def write_zip(zip_path, members):
    manifest = dict(schema=BUNDLE_SCHEMA,
                    files={k: dict(sha256=sha(v), bytes=len(v)) for k, v in sorted(members.items())})
    everything = dict(members)
    everything['code/BUNDLE_MANIFEST.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(everything):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, everything[name])
    data = buffer.getvalue()
    zip_path.write_bytes(data)
    return data, manifest


def build_runner(zip_data, tag, output):
    template = (HERE / 'runner_template.py').read_text(encoding='utf-8')  # universal newlines: CRLF becomes LF
    encoded = base64.b64encode(zip_data).decode('ascii')
    body = '\n'.join(encoded[i:i + 100] for i in range(0, len(encoded), 100))
    text = (template.replace('__E28_ZIP_SHA256__', sha(zip_data)).replace('__E28_UTC_TAG__', tag)
            .replace('__E28_ZIP_B64__', body))
    compile(text, str(output), 'exec')
    with output.open('w', encoding='utf-8', newline='\n') as stream:  # LF endings, never CRLF
        stream.write(text)
    return text


def name_floor():
    """Largest existing h57_ops_cur_* file name in the Exp27 output folder. The Exp28 runner name must sort after it."""
    names = [p.name for p in EXP27_OUT.glob('h57_ops_cur_*')]
    return max(names) if names else ''


def clear_built_inputs(inputs_dir):
    """Removes only what this builder writes (images/, inputs.json, exp27_reference/). mpc_adv/ is never touched."""
    for name in ('images', 'exp27_reference'):
        target = inputs_dir / name
        if target.exists():
            shutil.rmtree(target)
    if (inputs_dir / 'inputs.json').exists():
        (inputs_dir / 'inputs.json').unlink()
    inputs_dir.mkdir(parents=True, exist_ok=True)


def explicitness_record(graphs):
    """The exceptions as written in protocol.py, and the entities of the built graph that use them (BUILD_MANIFEST)."""
    record = {}
    for pid, exempt in sorted(GRAPH_EXPLICITNESS_EXCEPTIONS.items()):
        record[str(pid)] = dict(entities=sorted(exempt), reasons=dict(sorted(exempt.items())),
                                used_by_graph=[n for n in graphs['pairs'][str(pid)]['entities'] if n in exempt])
    return record


def main():
    if not MPC_BUNDLE.is_dir():
        raise SystemExit(f'saved MPC bundle folder is missing: {rel(MPC_BUNDLE, REPO)}')
    copies = check_copies()
    graphs = build_graphs(HERE / 'graphs.json')
    OUT.mkdir(parents=True, exist_ok=True)
    inputs_dir = OUT / 'inputs'
    clear_built_inputs(inputs_dir)
    document = build_inputs(inputs_dir, graphs)
    reference = copy_exp27_reference(inputs_dir)
    mpc = verify_mpc_bundle(MPC_BUNDLE, inputs_dir / 'images' / 'source')
    gemma_members, gemma_record = gemma_reference_members()
    stage = OUT / '_stage'
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    baseline_members, records, wandb_ok = build_baselines(stage)
    if not wandb_ok:
        raise SystemExit('PRAF wandb premise failed: the attack path touches wandb; the compat patch is not valid')
    members = bundle_members(inputs_dir, baseline_members, (HERE / 'graphs.json').read_bytes(),
                             (HERE / 'COPIES_SHA256.json').read_bytes(), gemma_members)
    zip_path = OUT / 'exp28_bundle.zip'
    zip_data, manifest = write_zip(zip_path, members)
    tag = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    runner_name = f'h57_ops_cur_zz{tag}_exp28.py'
    floor = name_floor()
    if not runner_name > floor:
        raise SystemExit(f'runner {runner_name} does not sort after {floor}')
    runner_path = OUT / runner_name
    build_runner(zip_data, tag, runner_path)
    removed = []
    for stale in OUT.glob('h57_ops_cur_zz*_exp28.py'):   # earlier runners of this build: deleted so they cannot be launched
        if stale != runner_path and STALE_RUNNER.fullmatch(stale.name):
            stale.unlink()
            removed.append(stale.name)
    old_folder = OUT / 'old'
    if old_folder.exists():
        shutil.rmtree(old_folder)
        removed.append('old/')
    notebook_path = OUT / 'exp28_molab_notebook.py'
    notebook_path.write_text(NOTEBOOK_SOURCE, encoding='utf-8', newline='\n')
    patches_dir = OUT / 'PATCHES'
    shutil.rmtree(patches_dir, ignore_errors=True)
    patches_dir.mkdir(parents=True)
    for record in records:
        (patches_dir / (record['upstream'].replace('/', '__') + '.diff')).write_text(
            record['diff'] or '', encoding='utf-8', newline='\n')
    shutil.rmtree(stage)
    report = dict(schema=BUNDLE_SCHEMA, bundle_zip=zip_path.name, bundle_sha256=sha(zip_data), bundle_bytes=len(zip_data),
                  runner=runner_name, runner_sha256=sha(runner_path.read_bytes()),
                  runner_bytes=runner_path.stat().st_size, runner_name_floor=floor,
                  notebook=notebook_path.name, notebook_sha256=sha(notebook_path.read_bytes()), utc_tag=tag,
                  graphs_sha256=sha((HERE / 'graphs.json').read_bytes()), graph_sources=graphs['provenance'],
                  copies_identical={k: v['identical'] for k, v in copies.items()},
                  input_zip_sha256=document['input_zip_sha256'], caption_bank_sha256=document['caption_bank_sha256'],
                  exp27_identity_20_59=document['exp27_identity_20_59'], exp27_reference=reference,
                  mpc_bundle=dict(folder=rel(MPC_BUNDLE, REPO), manifest_sha256=mpc['manifest_sha256'],
                                  images=mpc['count'], max_linf=mpc['max_linf'], epsilon=mpc['epsilon']),
                  gemma_reference=gemma_record, removed_stale_runners=removed,
                  graph_explicitness_exceptions=explicitness_record(graphs),
                  wandb_unused_on_attack_path=wandb_ok, patches=sorted(r['upstream'] for r in records),
                  bundle_files=len(manifest['files']))
    (OUT / 'BUILD_MANIFEST.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8',
                                             newline='\n')
    print(json.dumps(dict(runner=runner_name, runner_sha256=report['runner_sha256'],
                          runner_bytes=report['runner_bytes'], bundle_sha256=report['bundle_sha256'],
                          bundle_bytes=report['bundle_bytes'], notebook_sha256=report['notebook_sha256'],
                          mpc_images=mpc['count'], mpc_max_linf=mpc['max_linf'], removed=removed)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
