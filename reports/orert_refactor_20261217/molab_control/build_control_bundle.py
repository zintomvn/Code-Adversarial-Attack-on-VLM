"""Build the ORERT MoLab CONTROL bundle (local, CPU, no network, no weights, no model).

Writes only under outputs/orert_molab_control_20261220/ (control_bundle.zip, .sha256, parts/, BUILD_REPORT.json) and rewrites
the BUNDLE_SHA256 constant of orert_molab_control.py and the sha256/size quoted in RUN_STEPS_control_vi.md.

Members of the zip
  (a) every member of outputs/orert_molab_20261217/orert_bundle.zip (byte for byte, banks not regenerated) except its
      manifest.json, which is kept as molab/orert_bundle_manifest_20261217.json, and except the two files listed in
      OVERRIDDEN_FROM_REPO (Round 6, 18/12: generate_adversarial_examples_ERT.py with exp27_layout and the README sentence), which
      are taken from the repository;
  (b) control/old_code/: the ORIGINAL Exp28 ERT code, byte-identical copies of src/exp/exp28_head2head/{ert_launch,attack,
      transport,core,models,surrogates26}.py, graphs.json, COPIES_SHA256.json and vendor/{ladder,historical_ladder}.py (the
      full import closure of ert_launch.py -> attack.py: core, models, transport, surrogates26, vendor/*; nothing else);
  (c) control/inputs/: inputs.json (schema exp27-inputs-v1, pairs 0, 1, 49 only) and images/{source,target}/NNNN.png, built with
      the logic of build_bundle.build_inputs of Exp28 (FOA input zip and LLaVA caption bank, both pinned by sha256);
  (d) molab_control/compare_control.py, molab_control/diagnose_step1.py and molab_control/reference_long_pairs01.json (stored final D
      of pairs 0 and 1 with source file and sha256 per value, built by build_long_reference.py; used by the optional S5c).
The pairs are checked: graphs.json (Exp28/Exp31 audited graphs) against src/ORERT_Attack/resources/graphs/graph_bank.json,
captions against the ORERT caption bank, RGB hashes against the ORERT caption bank, PNG bytes against the existing Exp28 inputs.

Run from the repository root:  python reports/orert_refactor_20261217/molab_control/build_control_bundle.py
"""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OLD_BUNDLE = REPO / 'outputs/orert_molab_20261217/orert_bundle.zip'
OLD_BUNDLE_SHA = '784a95f0451f91c2bf34bb99a3fb426cb9e5e0d5babac6a59c1d921d1c32ca68'
EXP28 = REPO / 'src/exp/exp28_head2head'
EXP28_INPUTS = REPO / 'outputs/exp28_head2head_20261212/inputs'
INPUT_ZIP = REPO / 'outputs/v5/dev100_clean_inputs.zip'
CAPTION_BANK = REPO / 'outputs/v5/eda_h57_llava_dev100_caption_bank.json'
INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'
ATTACK_PY_SHA = '50b5dd89d39ad1476230ade533e1c0d825614bb2bf8a8c71a1a888e48e762af4'
GRAPH_BANK = REPO / 'src/ORERT_Attack/resources/graphs/graph_bank.json'
ORERT_CAPTION_BANK = REPO / 'src/ORERT_Attack/resources/captions/caption_bank.json'
OUT = REPO / 'outputs/orert_molab_control_20261220'
NOTEBOOK = HERE / 'orert_molab_control.py'
STEPS_MD = HERE / 'RUN_STEPS_control_vi.md'
PAIRS = (0, 1, 49)
CHUNK = 2 * 1024 * 1024
ZIP_DATE = (2026, 12, 18, 0, 0, 0)
# Round 6: these members of the 17/12 base bundle changed in the repository (exp27_layout) and are read from there
OVERRIDDEN_FROM_REPO = ('src/ORERT_Attack/generate_adversarial_examples_ERT.py', 'src/ORERT_Attack/README.md')
FORBIDDEN = ('.safetensors', '.bin', '.pt', '.pth', '.env')
OLD_CODE = ('ert_launch.py', 'attack.py', 'transport.py', 'core.py', 'models.py', 'surrogates26.py', 'graphs.json',
            'COPIES_SHA256.json', 'vendor/ladder.py', 'vendor/historical_ladder.py')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def old_bundle_members():
    data = OLD_BUNDLE.read_bytes()
    if sha(data) != OLD_BUNDLE_SHA:
        raise SystemExit('outputs/orert_molab_20261217/orert_bundle.zip is not the expected bundle')
    members = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            blob = archive.read(name)
            members['molab/orert_bundle_manifest_20261217.json' if name == 'manifest.json' else name] = blob
    return members


def old_code_members():
    copies = json.loads((EXP28 / 'COPIES_SHA256.json').read_text(encoding='utf-8'))['files']
    members = {}
    for name in OLD_CODE:
        blob = (EXP28 / name).read_bytes()
        if name in copies and copies[name]['copy_sha256'] != sha(blob):
            raise SystemExit(f'{name} differs from COPIES_SHA256.json')
        members[f'control/old_code/{name}'] = blob
    if sha(members['control/old_code/attack.py']) != ATTACK_PY_SHA:
        raise SystemExit('attack.py is not the Exp27 attack.py recorded in the receipt')
    return members


def graph_equality():
    """graphs.json of the old code against graph_bank.json for the control pairs (caption, entities, edges)."""
    old = json.loads((EXP28 / 'graphs.json').read_text(encoding='utf-8'))['pairs']
    new = json.loads(GRAPH_BANK.read_text(encoding='utf-8'))['pairs']
    report = {}
    for pair in PAIRS:
        a, b = old.get(str(pair)), new.get(str(pair))
        if a is None:
            raise SystemExit(f'graphs.json has no pair {pair}')
        report[str(pair)] = {'target_caption_equal': a['target_caption'] == b['target_caption'],
                             'entities_equal': a['entities'] == b['entities'],
                             'edges_equal': [list(e) for e in a['edges']] == [list(e) for e in b['edges']],
                             'n_entities': len(a['entities']), 'n_edges': len(a['edges'])}
    report['all_equal'] = all(v['target_caption_equal'] and v['entities_equal'] and v['edges_equal']
                              for k, v in report.items() if k != 'all_equal')
    return report


def build_inputs():
    """Same logic as exp28_head2head/build_bundle.build_inputs, restricted to PAIRS (reads the FOA zip and the bank)."""
    import numpy as np
    from PIL import Image
    raw = INPUT_ZIP.read_bytes()
    if sha(raw) != INPUT_SHA:
        raise SystemExit('Input zip SHA mismatch')
    bank_raw = CAPTION_BANK.read_bytes()
    if sha(bank_raw) != BANK_SHA:
        raise SystemExit('Caption bank SHA mismatch')
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_raw)['rows']}
    graphs = json.loads((EXP28 / 'graphs.json').read_text(encoding='utf-8'))['pairs']
    orert_bank = json.loads(ORERT_CAPTION_BANK.read_text(encoding='utf-8'))['pairs']
    existing = json.loads((EXP28_INPUTS / 'inputs.json').read_text(encoding='utf-8'))
    document = dict(schema='exp27-inputs-v1', control_cohort=f'FOA pairs {list(PAIRS)} (subset of exp28 inputs.json)',
                    input_zip_sha256=INPUT_SHA, caption_bank_sha256=BANK_SHA, pairs={})
    members, identity = {}, {}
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
                if row['crop_rgb_sha256'] != orert_bank[str(pid)][role]['rgb_sha256'] or \
                        row['caption'] != orert_bank[str(pid)][role]['caption']:
                    raise SystemExit(f'ORERT caption bank differs from the LLaVA bank for {pid}/{role}')
                old_png = EXP28_INPUTS / member
                identity[f'{pid:04d}/{role}'] = old_png.exists() and old_png.read_bytes() == data
                members[f'control/inputs/{member}'] = data
                entry[role] = dict(png=member, png_sha256=sha(data), rgb_sha256=row['crop_rgb_sha256'], member=member,
                                   caption=row['caption'], caption_sha256=row['caption_sha256'], bank_id=row['id'])
            if entry['target']['caption'] != graphs[str(pid)]['target_caption']:
                raise SystemExit(f'graphs.json target caption differs from the caption bank for pair {pid}')
            if entry != existing['pairs'][str(pid)]:
                raise SystemExit(f'inputs entry for pair {pid} differs from outputs/exp28_head2head_20261212/inputs.json')
            document['pairs'][str(pid)] = entry
    members['control/inputs/inputs.json'] = (json.dumps(document, indent=2, allow_nan=False) + '\n').encode('utf-8')
    return members, {'png_identical_to_exp28_inputs': identity, 'entries_equal_to_exp28_inputs_json': True}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    members = old_bundle_members()
    base_names = set(members)
    base_hashes = {name: sha(members[name]) for name in OVERRIDDEN_FROM_REPO}
    for name in OVERRIDDEN_FROM_REPO:
        if name not in members:
            raise SystemExit(f'{name} is not a member of the base bundle')
        members[name] = (REPO / name).read_bytes()
    members.update(old_code_members())
    input_members, input_report = build_inputs()
    members.update(input_members)
    graphs = graph_equality()
    for name in ('compare_control.py', 'diagnose_step1.py', 'reference_long_pairs01.json'):
        members[f'molab_control/{name}'] = (HERE / name).read_bytes()
    for name in members:
        if name.lower().endswith(FORBIDDEN):
            raise SystemExit(f'forbidden member {name}')
    manifest = {'schema': 'orert-molab-control-bundle-v1', 'weights_included': False, 'secrets_included': False,
                'test_pairs': list(PAIRS), 'control_pairs': [0, 1], 'long_pair': 49, 'long_pairs_0_1': [0, 1],
                'base_bundle': {'name': 'orert_bundle.zip', 'sha256': OLD_BUNDLE_SHA, 'members_reused': len(base_names),
                                'members_overridden_from_repo': {name: {'base_sha256': base_hashes[name],
                                                                        'bundle_sha256': sha(members[name])}
                                                                 for name in OVERRIDDEN_FROM_REPO}},
                'old_code': {'folder': 'control/old_code', 'attack_py_sha256': ATTACK_PY_SHA,
                             'files': list(OLD_CODE), 'source': 'src/exp/exp28_head2head (byte-identical copies)'},
                'inputs': {'input_zip_sha256': INPUT_SHA, 'caption_bank_sha256': BANK_SHA, **input_report},
                'graph_equality_graphs_json_vs_graph_bank_json': graphs,
                'files': {name: sha(blob) for name, blob in sorted(members.items())}}
    archive_path = OUT / 'control_bundle.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, members[name])
        info = zipfile.ZipInfo('manifest.json', ZIP_DATE)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode())
    data = archive_path.read_bytes()
    digest = sha(data)
    if len(data) >= 5 * 1000 * 1000:
        raise SystemExit(f'bundle is {len(data)} bytes, limit 5 MB')
    (OUT / 'control_bundle.zip.sha256').write_text(f'{digest}  control_bundle.zip\n', encoding='utf-8')
    parts_dir = OUT / 'parts'
    parts_dir.mkdir(exist_ok=True)
    for old in parts_dir.glob('*'):
        old.unlink()
    rows = []
    for index, start in enumerate(range(0, len(data), CHUNK)):
        chunk = data[start:start + CHUNK]
        name = f'control_bundle.part{index:02d}'
        (parts_dir / name).write_bytes(chunk)
        rows.append({'name': name, 'index': index, 'offset': start, 'size': len(chunk), 'sha256': sha(chunk)})
    (parts_dir / 'PARTS_MANIFEST.json').write_text(json.dumps(
        {'schema': 'orert-bundle-parts-v1', 'original_name': 'control_bundle.zip', 'original_size': len(data),
         'original_sha256': digest, 'chunk_size': CHUNK, 'parts': rows}, indent=2) + '\n', encoding='utf-8')
    assert b''.join((parts_dir / r['name']).read_bytes() for r in rows) == data
    for path, patterns in ((NOTEBOOK, [(r"BUNDLE_SHA256 = '[0-9a-f]{64}'", f"BUNDLE_SHA256 = '{digest}'")]),
                           (STEPS_MD, [(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])', digest)])):
        if not path.exists():
            continue
        text = path.read_text(encoding='utf-8')
        for pattern, replacement in patterns:
            text, count = re.subn(pattern, replacement, text)
            if count < 1:
                raise SystemExit(f'sha256 pattern not found in {path.name}')
        if path == STEPS_MD:
            text, count = re.subn(r'\(([0-9.]+) byte', f'({len(data):,}'.replace(',', '.') + ' byte', text)
            if count != 1:
                raise SystemExit('size not found exactly once in RUN_STEPS_control_vi.md')
        path.write_text(text, encoding='utf-8')
    report = {'zip': str(archive_path), 'bytes': len(data), 'sha256': digest, 'members': len(members) + 1,
              'parts': [(r['name'], r['size'], r['sha256']) for r in rows], 'graph_equality': graphs,
              'inputs': input_report}
    (OUT / 'BUILD_REPORT.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
