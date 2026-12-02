"""Migrate completed five-arm checkpoints into a new, explicitly scoped MoLab run.

Historical artifacts remain byte-identical. Original trajectory fingerprints are
preserved and linked by migration provenance, rather than rewritten as new runs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone


ARMS = ['B_readout', 'G_dynamic', 'F_fixed', 'F_dynamic', 'M_dynamic']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def fingerprint(protocol):
    data = {key: value for key, value in protocol.items() if key != 'fingerprint'}
    return digest(json.dumps(data, sort_keys=True).encode())


def runtime(device):
    import torch
    return {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(device),
            'gpu_memory_bytes': torch.cuda.get_device_properties(device).total_memory,
            'compute_dtype': 'float32', 'platform': sys.platform}


def checked_copy(source, destination):
    data = source.read_bytes()
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError(f'Existing destination differs: {destination}')
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return digest(data)


def validate_checkpoint(old, arm, pair, receipt, protocol):
    from PIL import Image
    if (receipt.get('status') != 'complete' or receipt.get('steps') != 300
            or receipt.get('config_id') != arm or receipt.get('pair_id') != pair
            or receipt.get('fingerprint') != protocol['fingerprint']):
        raise ValueError(f'Invalid completed receipt {arm}/{pair:04d}')
    paths = {'source': old / 'clean/source' / f'{pair:04d}.png',
             'target': old / 'clean/target' / f'{pair:04d}.png',
             'adversarial': old / arm / f'{pair:04d}/adv.png'}
    pixels = {}
    for role, path in paths.items():
        expected = receipt.get('saved_image_sha256', {}).get(role)
        if expected is None:
            expected = receipt.get('adv_sha256' if role == 'adversarial' else role + '_sha256')
        if expected is None or digest(path.read_bytes()) != expected:
            raise ValueError(f'Image hash mismatch {path}')
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode != 'RGB' or image.size != (224, 224):
                raise ValueError(f'Invalid PNG {path}')
            pixels[role] = image.tobytes()
        expected_rgb = receipt.get('input_rgb_sha256', {}).get(role)
        if expected_rgb and digest(pixels[role]) != expected_rgb:
            raise ValueError(f'Input RGB hash mismatch {path}')
    if max(abs(a-b) for a, b in zip(pixels['source'], pixels['adversarial'])) > 16:
        raise ValueError('Checkpoint exceeds saved PNG budget')
    trajectory = old / arm / f'{pair:04d}/trajectory.jsonl'
    rows = [json.loads(line) for line in trajectory.read_text(encoding='utf-8').splitlines() if line.strip()]
    if ([row.get('step') for row in rows] != list(range(1, 301))
            or any(row.get('fingerprint') != protocol['fingerprint'] for row in rows)
            or any(row.get('arm') != arm or row.get('pair_id') != pair for row in rows)):
        raise ValueError(f'Invalid historical trajectory {trajectory}')
    return paths, trajectory


def migrate(args):
    if not args.molab or sys.platform != 'linux':
        raise RuntimeError('Run this helper only inside MoLab with --molab')
    old, new, code = (path.resolve() for path in (args.old_output, args.new_output, args.code_root))
    if old == new or old in new.parents or new in old.parents:
        raise ValueError('Old and new output directories must be separate siblings')
    if code == new or code in new.parents:
        raise ValueError('Output must be outside the immutable code root')
    old_protocol = read(old / 'protocol.json')
    if old_protocol.get('fingerprint') != fingerprint(old_protocol):
        raise ValueError('Historical protocol fingerprint mismatch')
    if (old_protocol.get('steps') != 300 or old_protocol.get('pair_ids') != list(range(20))
            or set(old_protocol.get('configs', [])) != {'B_OT', *ARMS}):
        raise ValueError('Expected the original six-arm n20 production protocol')
    if digest(args.input_zip.read_bytes()) != old_protocol['input_sha256']:
        raise ValueError('Input ZIP changed')
    if digest(args.caption_bank.read_bytes()) != old_protocol['caption_bank_sha256']:
        raise ValueError('Caption bank changed')
    hashes = {str(path.relative_to(code)).replace('\\', '/'): digest(path.read_bytes())
              for path in sorted(code.rglob('*.py')) if '__pycache__' not in path.parts}
    if hashes != old_protocol['code_sha256']:
        raise ValueError('Original attack code changed; refuse automatic migration')
    if runtime(args.device) != old_protocol['runtime']:
        raise ValueError('Runtime changed; refuse automatic migration')
    if read(code / 'config_n20.json') != old_protocol['config']:
        raise ValueError('Original configuration changed')
    new_protocol = copy.deepcopy(old_protocol)
    new_protocol['configs'] = ARMS
    new_protocol['fingerprint'] = fingerprint(new_protocol)
    new.mkdir(parents=True, exist_ok=True)
    if (new / 'protocol.json').exists() and read(new / 'protocol.json') != new_protocol:
        raise ValueError('New output belongs to another protocol')
    write(new / 'protocol.json', new_protocol)
    index_path = new / 'attack_index.json'
    index = read(index_path) if index_path.exists() else {
        'schema': 'osrt-fg-attack-index-v1', 'protocol': new_protocol, 'runs': []}
    if index.get('protocol') != new_protocol:
        raise ValueError('Destination index protocol mismatch')
    migrated, pending = [], []
    for pair in old_protocol['pair_ids']:
        for arm in ARMS:
            old_receipt_path = old / arm / f'{pair:04d}/receipt.json'
            if not old_receipt_path.exists() or read(old_receipt_path).get('status') != 'complete':
                pending.append({'pair_id': pair, 'arm': arm})
                continue
            receipt = read(old_receipt_path)
            paths, trajectory = validate_checkpoint(old, arm, pair, receipt, old_protocol)
            folder = new / arm / f'{pair:04d}'
            copied = {}
            for role, path in paths.items():
                destination = (new / 'clean' / role / f'{pair:04d}.png' if role != 'adversarial'
                               else folder / 'adv.png')
                checked_copy(path, destination)
                copied[role] = str(destination)
            trajectory_sha = checked_copy(trajectory, folder / 'trajectory.jsonl')
            best = old / arm / f'{pair:04d}/best_anchor.png'
            if best.exists():
                if digest(best.read_bytes()) != receipt.get('best_anchor_sha256'):
                    raise ValueError('Historical diagnostic checkpoint hash mismatch')
                checked_copy(best, folder / 'best_anchor.png')
            audit = old / 'phrase_audit' / f'{pair:04d}.json'
            if audit.exists():
                checked_copy(audit, new / 'phrase_audit' / f'{pair:04d}.json')
            migration = {'old_output': str(old), 'old_fingerprint': old_protocol['fingerprint'],
                         'old_receipt_sha256': digest(old_receipt_path.read_bytes()),
                         'trajectory_sha256': trajectory_sha,
                         'trajectory_original_fingerprint': old_protocol['fingerprint'],
                         'changed_protocol_fields': ['configs', 'fingerprint'],
                         'trajectory_bytes_preserved': True,
                         'trajectory_matches_new_fingerprint': False,
                         'reason': 'User requested skipping further B_OT work; optimization unchanged'}
            migrated_receipt = {**receipt, 'fingerprint': new_protocol['fingerprint'],
                                'migration': migration}
            receipt_path = folder / 'receipt.json'
            if receipt_path.exists() and read(receipt_path) != migrated_receipt:
                raise ValueError('Destination receipt differs; preserve it for review')
            write(receipt_path, migrated_receipt)
            key = arm, pair
            entry = {'config_id': arm, 'pair_id': pair, **migrated_receipt,
                     'source_path': copied['source'], 'target_path': copied['target'],
                     'adversarial_path': copied['adversarial'], 'receipt_path': str(receipt_path)}
            existing = [row for row in index['runs'] if (row['config_id'], row['pair_id']) == key]
            if existing and existing != [entry]:
                raise ValueError('Destination index entry differs')
            if not existing:
                index['runs'].append(entry)
            migrated.append({'pair_id': pair, 'arm': arm, **migration})
            write(index_path, index)
    report = {'schema': 'osrt-fg-scheduling-migration-v1',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'helper_sha256': digest(Path(__file__).read_bytes()),
              'old_fingerprint': old_protocol['fingerprint'],
              'new_fingerprint': new_protocol['fingerprint'],
              'skip_configs': ['B_OT'], 'remaining_configs': ARMS,
              'migrated_count': len(migrated), 'pending_count': len(pending),
              'migrated': migrated, 'pending': pending,
              'verification_scope': 'Receipts, image hashes/PNG budget/300 steps and historical log identity; '
                                    'migrated trajectories retain their original fingerprint'}
    write(new / 'scheduling_migration.json', report)
    command = [sys.executable, str(code / 'attack.py'), '--molab', '--allow-downloads',
               '--input-zip', str(args.input_zip.resolve()), '--caption-bank', str(args.caption_bank.resolve()),
               '--output-dir', str(new), '--config-ids', *ARMS, '--device', args.device,
               '--steps', '300', '--seed', str(old_protocol['seed']),
               '--temperature', str(old_protocol['temperature'])]
    write(new / 'resume_command.json', {'argv': command, 'expected_protocol': new_protocol['fingerprint']})
    print(json.dumps({'migrated': len(migrated), 'pending': len(pending), 'command': command,
                      'new_fingerprint': new_protocol['fingerprint']}), flush=True)
    if args.launch:
        return subprocess.call(command, cwd=code)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('old-output', 'new-output', 'code-root', 'input-zip', 'caption-bank'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--launch', action='store_true')
    raise SystemExit(migrate(parser.parse_args()))


if __name__ == '__main__':
    main()
