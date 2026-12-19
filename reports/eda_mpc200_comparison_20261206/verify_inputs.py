"""Offline image/provenance audit; never imports or downloads a model."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]


def transformed(raw):
    image = Image.open(io.BytesIO(raw)).convert('RGB')
    width, height = image.size
    size = (224, int(224 * height / width)) if width < height else (int(224 * width / height), 224)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = round((size[0] - 224) / 2), round((size[1] - 224) / 2)
    return np.array(image.crop((left, top, left + 224, top + 224)))


def audit():
    archive = ROOT / 'outputs/mpc_negative_n200_20261104_r2_final.zip'
    rows = []
    overlap = []
    with ZipFile(archive) as source, ZipFile(ROOT / 'outputs/v5/dev100_clean_inputs.zip') as historical:
        pairs = json.loads(source.read('pairs_200.json'))
        assert len(pairs) == len({p['id'] for p in pairs}) == 200
        for ordinal, pair in enumerate(pairs):
            mpc_id = pair['id']
            images = {}
            for role in ('source', 'target'):
                member = f'cohort/{role}/' + (f'nips17/{mpc_id}.png' if role == 'source' else f'1/{mpc_id}.jpg')
                raw = source.read(member)
                assert hashlib.sha256(raw).hexdigest() == pair[role + '_sha256']
                images[role] = transformed(raw)
            adv = np.array(Image.open(io.BytesIO(source.read(f'mpc_original/img/nips17/{mpc_id}.png'))).convert('RGB'))
            assert adv.shape == images['source'].shape == (224, 224, 3)
            bound = int(np.abs(adv.astype(np.int16) - images['source'].astype(np.int16)).max())
            assert bound <= 16
            rows.append({'ordinal': ordinal, 'mpc_id': mpc_id, 'saved_png_linf': bound})
            member = f'images/source/{int(mpc_id):04d}.png'
            if member in historical.namelist():
                for role in ('source', 'target'):
                    old = np.array(Image.open(io.BytesIO(historical.read(f'images/{role}/{int(mpc_id):04d}.png'))).convert('RGB'))
                    assert np.array_equal(old, images[role]), (mpc_id, role)
                overlap.append(mpc_id)
        command = json.loads(source.read('commands.json'))['original_attack']
        for name, value in (('--steps', '300'), ('--epsilon', '16'), ('--alpha', '1')):
            assert command[command.index(name) + 1] == value
        assert json.loads(source.read('stages/mpc_original_verify_png.json'))['returncode'] == 0
    result = {
        'status': 'passed_offline_images_only',
        'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'n_pairs': len(rows),
        'transform': 'PIL RGB; short-side Resize224 BICUBIC; CenterCrop224',
        'historical_dev100_overlap_ids': overlap,
        'historical_dev100_overlap_count': len(overlap),
        'max_saved_png_linf': max(r['saved_png_linf'] for r in rows),
        'rows': rows,
        'limitations': [
            'No model execution, caption evaluation, or attack effectiveness was tested.',
            'MPC IDs are lexicographic and noncontiguous; ordinal is not image ID.',
            'Prior failed Qwen2.5 evaluation scores must not be used for the three-VLM benchmark.',
        ],
    }
    target = Path(__file__).with_name('offline_input_audit.json')
    target.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))


if __name__ == '__main__':
    audit()
