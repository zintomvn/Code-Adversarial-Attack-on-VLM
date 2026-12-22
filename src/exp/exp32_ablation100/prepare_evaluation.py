"""Recover the user-approved Exp31 baseline, audit all400 images, and persist identities.

This prepares evaluation only. It never loads a model or regenerates an attack.
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path


def main():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise RuntimeError('Recovery is restricted to MoLab')
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_attack import ROOT, Store
    from pipeline import assemble_artifacts, local_attacks
    from eval_runner import artifact_items

    digest = lambda data: hashlib.sha256(data).hexdigest()
    store = Store()
    inputs = json.loads((ROOT / 'inputs/inputs.json').read_bytes())
    graphs = json.loads((ROOT / 'code/graphs.json').read_bytes())['pairs']
    parameters = dict(ENTITY_MASS=.6, HEAT_TAU=.5, LAMBDA_REL=.5, REL_COST=.5,
                      RHO_LOCAL=.3, SCENE_MASS=.4)
    expected, audit = {}, []
    for name in ('baseline_0000_0049.zip', 'baseline_0050_0199.zip'):
        print('RECOVERY_READING', name, flush=True)
        raw = store.fs.cat_file('exp31-longrun-v2/archives/' + name)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for member in archive.namelist():
                if not member.endswith('/receipt.json'):
                    continue
                receipt = json.loads(archive.read(member))
                pair = int(receipt['pair_id'])
                if pair not in range(100):
                    continue
                identity = receipt['identity']
                row = inputs['pairs'][str(pair)]
                assert receipt['status'] == 'complete' and receipt['config'] == 'baseline'
                assert identity['arm'] == 'E27C_10V_ERT' and identity['steps'] == 300
                assert identity['seed'] == 2023 and identity['parameters'] == parameters
                assert (identity['epsilon'], identity['alpha'], identity['momentum'], identity['views']) == (16, 1., 0., 10)
                assert identity['bank_sha256'] == inputs['caption_bank_sha256']
                for role in ('source', 'target'):
                    assert identity[role + '_rgb_sha256'] == row[role]['rgb_sha256']
                    assert identity[role + '_caption_sha256'] == row[role]['caption_sha256']
                code = identity.get('frozen_source_sha256', identity.get('base_file_sha256'))
                for filename in ('attack.py', 'models.py', 'core.py', 'transport.py', 'surrogates26.py',
                                 'vendor/ladder.py', 'vendor/historical_ladder.py'):
                    assert code[filename] == digest((ROOT / 'code' / filename).read_bytes()), filename
                graph_hashes = [digest(json.dumps(graphs[str(pair)], sort_keys=True, ensure_ascii=ascii_,
                                                 separators=separators).encode())
                                for ascii_ in (True, False) for separators in (None, (',', ':'))]
                assert identity['graph_sha256'] in graph_hashes
                png = archive.read(member.rsplit('/', 1)[0] + '/adv.png')
                sha = digest(png)
                assert sha == receipt['adv_sha256']
                adv = np.asarray(Image.open(io.BytesIO(png)).convert('RGB'), dtype=np.int16)
                src = np.asarray(Image.open(ROOT / 'inputs' / row['source']['png']).convert('RGB'), dtype=np.int16)
                linf = int(abs(adv - src).max())
                assert adv.shape == (224, 224, 3) and linf <= 16
                assert pair not in expected, ('duplicate ERT', pair)
                folder = ROOT / 'recovered/E27C_10V_ERT' / f'{pair:04d}'
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'adv.png').write_bytes(png)
                (folder / 'receipt.json').write_text(json.dumps(receipt))
                expected[pair] = sha
                audit.append(dict(pair_id=pair, archive=name, sha256=sha, linf=linf,
                                  source_target_bank_graph_parameters_frozen_code_match=True))
        print('RECOVERY_AUDITED', len(expected), flush=True)
    assert set(expected) == set(range(100))
    authority = dict(provenance='Exp31 baseline',
                     authorization='User approved100 Exp31 baseline ERT and fresh joint evaluation',
                     expected_images=[dict(pair_id=p, sha256=expected[p]) for p in range(100)])
    authority_path = ROOT / 'metadata/ERT_ACCEPTED_IMAGE_HASHES.json'
    authority_path.parent.mkdir(parents=True, exist_ok=True)
    authority_path.write_text(json.dumps(authority, indent=1))
    (ROOT / 'ERT_SELECTED_BASELINE_AUDIT.json').write_text(json.dumps(audit, indent=1))
    frozen = dict(files={name: digest((ROOT / name).read_bytes())
                         for name in ('metadata/ERT_ACCEPTED_IMAGE_HASHES.json', 'inputs/inputs.json')})
    (ROOT / 'EVALUATION_FROZEN_MANIFEST.json').write_text(json.dumps(frozen, indent=1))
    manifest, counts, missing = assemble_artifacts(ROOT, local_attacks(ROOT))
    assert manifest is not None and not missing, counts
    assert len(artifact_items(ROOT)) == 500
    for name in ('metadata/ERT_ACCEPTED_IMAGE_HASHES.json', 'ERT_SELECTED_BASELINE_AUDIT.json',
                 'EVALUATION_FROZEN_MANIFEST.json', 'EVALUATION_ARTIFACTS.json'):
        store.write_verified('evaluation/assets/' + name, (ROOT / name).read_bytes())
    print('EVALUATION_400_IMAGES_PASS', counts, 'OWN_CLEAN_REFERENCES', 100, flush=True)


if __name__ == '__main__':
    main()
