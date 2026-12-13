"""Prepare the exact saved MPC200 cohort; this module never loads model weights."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def crop224(data):
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert('RGB')
        w, h = image.size
        if w <= h:
            size = (224, int(224 * h / w))
        else:
            size = (int(224 * w / h), 224)
        image = image.resize(size, Image.Resampling.BICUBIC)
        left, top = round((image.width - 224) / 2), round((image.height - 224) / 2)
        image = image.crop((left, top, left + 224, top + 224))
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        return stream.getvalue(), sha(image.tobytes())


def prepare(source, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(source) as archive, ZipFile(output / 'inputs.zip', 'w', ZIP_DEFLATED) as bundle:
        pairs = json.loads(archive.read('pairs_200.json'))
        if len(pairs) != 200 or len({p['id'] for p in pairs}) != 200:
            raise ValueError('Expected exactly 200 unique saved MPC pairs')
        for pid, pair in enumerate(pairs):
            row = dict(pair_id=pid, mpc_id=pair['id'], images={})
            for role in ('source', 'target'):
                member = (f"cohort/source/nips17/{pair['id']}.png" if role == 'source'
                          else f"cohort/target/1/{pair['id']}.jpg")
                raw = archive.read(member)
                if sha(raw) != pair[role + '_sha256']:
                    raise ValueError('MPC clean hash mismatch: ' + member)
                data, rgb_sha = crop224(raw)
                dest = f'images/{role}/{pid:04d}.png'
                bundle.writestr(dest, data)
                path = output / dest
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                row['images'][role] = dict(member=dest, sha256=sha(data), rgb_sha256=rgb_sha,
                                          original_member=member, original_sha256=sha(raw))
            adv = archive.read(f"mpc_original/img/nips17/{pair['id']}.png")
            with Image.open(io.BytesIO(adv)) as image:
                if image.mode != 'RGB' or image.size != (224, 224):
                    raise ValueError('Invalid saved MPC image')
                adv_pixels = image.tobytes()
            with Image.open(output / row['images']['source']['member']) as image:
                linf = max(abs(a-b) for a, b in zip(image.tobytes(), adv_pixels))
            if linf > 16:
                raise ValueError('Saved MPC image exceeds epsilon16')
            dest = output / 'mpc' / f'{pid:04d}.png'
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(adv)
            row['mpc'] = dict(path=str(dest.resolve()), sha256=sha(adv), linf=linf)
            rows.append(row)
        manifest = dict(schema='mpc200-shared-clean-v1', source_archive_sha256=sha(source.read_bytes()),
                        preprocessing='PIL RGB / bicubic Resize(shorter=224) / CenterCrop224', rows=rows)
        bundle.writestr('manifest.json', json.dumps(manifest, indent=2))
    manifest['input_zip_sha256'] = sha((output / 'inputs.zip').read_bytes())
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = prepare(a.archive, a.output)
    print(json.dumps(dict(pairs=len(result['rows']), input_zip_sha256=result['input_zip_sha256'])))
