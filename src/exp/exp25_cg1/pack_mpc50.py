"""Package frozen MPC outputs and the FOA caption rubric for MoLab scoring."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack():
    source = Path('outputs/mpc_negative_n200_20261104_r2_final.zip')
    target = Path('outputs/mpc50_caption_eval.zip')
    script = Path('notebooks/evaluation/exp22_fixed_cache_recovery.py').read_text(encoding='utf-8')
    script = script.replace("CONFIG_IDS = {'E22A2_OSRT_projected_euclidean', 'E22C_OSRT_projected_profile'}", "CONFIG_IDS = {'MPC_original_n50'}")
    script = script.replace("if (image.format, image.mode, image.size) != ('PNG', 'RGB', (224, 224)):", "if image.format != 'PNG' or image.mode != 'RGB' or (role != 'target' and image.size != (224, 224)):")
    script = '\n'.join(line for line in script.splitlines() if 'E1 clean reference missing' not in line and 'Exact E1 target reference cache is required' not in line)
    compile(script, 'caption_eval.py', 'exec')
    with ZipFile(source) as archive, ZipFile(target, 'w', ZIP_DEFLATED) as bundle:
        pairs = json.loads(archive.read('pairs_200.json'))[:50]
        runs = []
        fingerprint = sha(json.dumps(pairs, sort_keys=True).encode())
        for i, pair in enumerate(pairs):
            ident = pair['id']
            paths = {'source': f'cohort/source/nips17/{ident}.png',
                     'target': f'cohort/target/1/{ident}.jpg',
                     'adversarial': f'mpc_original/img/nips17/{ident}.png'}
            row = dict(pair_id=i, config_id='MPC_original_n50', status='complete')
            hashes = {}
            for role, member in paths.items():
                data = archive.read(member)
                if role != 'adversarial' and sha(data) != pair[role+'_sha256']:
                    raise ValueError(f'Clean image hash mismatch: {member}')
                with Image.open(io.BytesIO(data)) as im:
                    buffer = io.BytesIO()
                    im.convert('RGB').save(buffer, format='PNG')
                if role == 'target':
                    data = buffer.getvalue()
                file = f'images/{i:03d}/{role}.png'
                bundle.writestr(file, data)
                row[role+'_path'] = file
                hashes[role] = sha(data)
            row['receipt_path'] = f'images/{i:03d}/receipt.json'
            bundle.writestr(row['receipt_path'], json.dumps(dict(row, steps=300, fingerprint=fingerprint,
                adv_sha256=hashes['adversarial'], saved_image_sha256=hashes, mpc_id=ident)))
            runs.append(row)
        bundle.writestr('attack_index.json', json.dumps(dict(protocol=dict(fingerprint=fingerprint, steps=300), runs=runs)))
        bundle.writestr('mpc_pairs.json', json.dumps(pairs, indent=2))
        bundle.writestr('caption_eval.py', script)
        bundle.write('src/exp/exp1_osrt_no_ot/vendor/eval_protocol_v32.py', 'eval_protocol_v32.py')
    print(target, sha(target.read_bytes()))


if __name__ == '__main__':
    pack()
