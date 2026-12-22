"""Offline packaging only; never imports a model library or reads credentials."""
import hashlib
import json
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = REPO / 'outputs/exp32_ablation100_20261219'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = REPO / 'outputs/exp28_head2head_20261212/exp28_bundle.zip'
    with zipfile.ZipFile(source) as archive:
        members = {n: archive.read(n) for n in archive.namelist()
                   if n.startswith(('code/', 'inputs/')) and not n.endswith('/')}
    for name in ('attack.py', 'core.py', 'models.py', 'transport.py', 'surrogates26.py',
                 'vendor/ladder.py', 'vendor/historical_ladder.py'):
        assert members['code/' + name] == (REPO / 'src/exp/exp27_ert_transfer' / name).read_bytes(), name
    document = json.loads(members['inputs/inputs.json'])
    assert len(document['pairs']) == 100
    assert document['schema'] == 'exp27-inputs-v1'
    graphs = json.loads(members['code/graphs.json'])
    assert all(graphs['pairs'][p]['target_caption'] == row['target']['caption'] for p, row in document['pairs'].items())
    members['run_attack.py'] = (HERE / 'run_attack.py').read_bytes()
    members['metadata/ERT_EXPECTED_IMAGE_HASHES.json'] = (REPO / 'reports/exp28_head2head_20261212/ERT_EXPECTED_IMAGE_HASHES.json').read_bytes()
    manifest = {'schema': 'exp32-ablation100-v2', 'authorized_pairs': list(range(100)),
                'arms': ['E27A_10V', 'E27B_10V_OT'], 'judge': 'gpt-4o',
                'files': {n: hashlib.sha256(b).hexdigest() for n, b in members.items()}}
    members['BUNDLE_MANIFEST.json'] = json.dumps(manifest, indent=1, sort_keys=True).encode()
    output = OUT / 'exp32_bundle.zip'
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            assert not name.endswith(('.pt', '.pth', '.safetensors', '.bin', '.env'))
            archive.writestr(name, data)
    data = output.read_bytes()
    parts = []
    chunk_size = 512 * 1024
    for index, start in enumerate(range(0, len(data), chunk_size)):
        payload = data[start:start + chunk_size]
        name = f'exp32_bundle.part{index:02d}'
        (OUT / name).write_bytes(payload)
        parts.append(dict(name=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    report = dict(bundle_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), parts=parts,
                  attack_source_byte_identical=True, input_pairs=100, new_attacks=200)
    (OUT / 'PARTS_MANIFEST.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
