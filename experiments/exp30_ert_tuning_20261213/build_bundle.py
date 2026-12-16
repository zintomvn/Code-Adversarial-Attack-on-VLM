"""Offline exp30 packaging: data/code only; never imports or loads a model."""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'src/exp/exp28_head2head'
INPUTS = ROOT/'outputs/exp28_head2head_20261212/inputs'
OUT = ROOT/'outputs/exp30_ert_tuning_20261213'
BASE_FILES = ('attack.py', 'core.py', 'models.py', 'transport.py', 'surrogates26.py',
              'graphs.json', 'vendor/historical_ladder.py', 'vendor/ladder.py')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def build():
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    files = {f'base/{name}': (BASE/name).read_bytes() for name in BASE_FILES}
    for name in ('pilot.py', 'run_pilot.py', 'summarize.py'):
        files[f'code/{name}'] = (HERE/name).read_bytes()
    original = json.loads((INPUTS/'inputs.json').read_bytes())
    document = dict(original)
    document['pairs'] = {str(p): original['pairs'][str(p)] for p in range(20, 28)}
    graphs = json.loads(files['base/graphs.json'])
    for pair, row in document['pairs'].items():
        if graphs['pairs'][pair]['target_caption'] != row['target']['caption']:
            raise ValueError(f'Graph caption mismatch {pair}')
        for role in ('source', 'target'):
            item = row[role]
            path = Path(item['png'])
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe input member')
            data = (INPUTS/path).read_bytes()
            if sha(data) != item['png_sha256'] or sha(item['caption'].encode()) != item['caption_sha256']:
                raise ValueError(f'Input hash mismatch {pair}/{role}')
            with Image.open(io.BytesIO(data)) as image:
                if image.size != (224, 224) or sha(image.convert('RGB').tobytes()) != item['rgb_sha256']:
                    raise ValueError(f'RGB mismatch {pair}/{role}')
            files[f'inputs/{path.as_posix()}'] = data
    files['inputs/inputs.json'] = (json.dumps(document, indent=2)+'\n').encode()
    manifest = dict(schema='exp30-bundle-v1', files={name: sha(data) for name, data in sorted(files.items())},
                    pairs=list(range(20, 28)), contains_weights=False, contains_api_code=False)
    files['MANIFEST.json'] = (json.dumps(manifest, indent=2)+'\n').encode()
    path = OUT/'exp30_bundle.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 13, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    digest = sha(path.read_bytes())
    notebook = (HERE/'notebook_template.py').read_text(encoding='utf-8')
    notebook = notebook.replace('__BUNDLE_SHA__', digest).replace('__BUNDLE_BASE64__',
                                                               base64.b64encode(path.read_bytes()).decode())
    (OUT/'exp30_molab_notebook.py').write_text(notebook, encoding='utf-8')
    (OUT/'BUILD_MANIFEST.json').write_text(json.dumps(dict(bundle_sha256=digest, **manifest), indent=2)+'\n',
                                         encoding='utf-8')
    print(json.dumps(dict(bundle=str(path), bytes=path.stat().st_size, sha256=digest)))
    return path


if __name__ == '__main__':
    build()
