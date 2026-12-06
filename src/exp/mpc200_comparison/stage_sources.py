"""Auditable cohort-only adaptation of immutable historical experiment snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


GROUPS = ('exp1_osrt_no_ot', 'exp15_18_support_optimization', 'exp25_cg1')
OLD_INPUT = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
OLD_BANK = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'


def verify_local_dependencies(source):
    required={
        'exp1_osrt_no_ot':('attack.py','core.py','models.py','vendor/ladder.py','vendor/historical_ladder.py'),
        'exp15_18_support_optimization':('attack.py','core.py','models.py','support_ops.py','pixel_diagnostics.py',
                                        'vendor/ladder.py','vendor/historical_ladder.py'),
        'exp25_cg1':('attack.py',),
    }
    inventory={}
    for group,members in required.items():
        for member in members:
            path=source/group/member
            if not path.is_file():raise ValueError('Missing worker dependency: '+str(path))
            raw=path.read_bytes()
            compile(raw.decode('utf-8-sig'),str(path),'exec')
            inventory[group+'/'+member]=sha(raw)
    return inventory


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(source, destination, inputs, bank):
    verify_local_dependencies(source)
    manifest = json.loads((inputs.parent / 'manifest.json').read_text())
    raw_bank = bank.read_bytes()
    bank_data = json.loads(raw_bank)
    identity = bank_data['identity']
    if (identity.get('model') != 'llava-hf/llava-1.5-7b-hf' or
            identity.get('revision') != 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9' or
            identity.get('input_zip_sha256') != manifest['input_zip_sha256']):
        raise ValueError('Caption bank must be the independent pinned LLaVA on this cohort')
    rows = bank_data['rows']
    if len(rows) != 400 or {(r['pair_id'], r['role']) for r in rows} != {
            (p, role) for p in range(200) for role in ('source', 'target')}:
        raise ValueError('Require complete independent LLaVA bank for 200 pairs')
    for row in rows:
        image = manifest['rows'][row['pair_id']]['images'][row['role']]
        if row['status'] != 'complete' or sha(row['caption'].encode()) != row['caption_sha256']:
            raise ValueError('Invalid LLaVA caption record')
        if row['crop_rgb_sha256'] != image['rgb_sha256']:
            raise ValueError('Caption/input RGB identity mismatch')
    changes = {}
    for group in GROUPS:
        for path in (source / group).rglob('*.py'):
            if '__pycache__' in path.parts or 'tests' in path.parts:
                continue
            original = path.read_bytes()
            text = original.decode('utf-8-sig')
            if path.name == 'attack.py' and group != 'exp25_cg1':
                text = text.replace(OLD_INPUT, sha(inputs.read_bytes())).replace(OLD_BANK, sha(raw_bank))
                text = text.replace('range(20)', 'range(200)')
                text = text.replace('fixedFOAn20', 'fixedMPCn200')
            dest = destination / group / path.relative_to(source / group)
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = text.encode('utf8')
            compile(text, str(dest), 'exec')
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError('Refusing to overwrite changed staged source')
            dest.write_bytes(data)
            changes[str(dest.relative_to(destination))] = dict(original_sha256=sha(original), staged_sha256=sha(data))
    record = dict(schema='cohort-only-adapter-v1', changes=changes, pairs=200,
                  input_sha256=sha(inputs.read_bytes()), bank_sha256=sha(raw_bank),
                  algorithm_changes=[], cohort_changes=['input/bank pins', 'pair gate20→200'],
                  packaging_changes=['strip optional UTF-8 BOM before compile/staging'])
    record['local_dependency_sha256']=verify_local_dependencies(destination)
    (destination / 'COHORT_ADAPTER.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('source', 'destination', 'inputs', 'bank'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    stage(a.source, a.destination, a.inputs, a.bank)
