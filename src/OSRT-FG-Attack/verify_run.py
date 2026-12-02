"""Independent, standard-library verification of completed OSRT-FG artifacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

ARMS = ('B_OT', 'B_readout', 'G_dynamic', 'F_fixed', 'F_dynamic', 'M_dynamic')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_tree(value, path='row'):
    if isinstance(value, float):
        require(math.isfinite(value), f'Nonfinite value at {path}')
    elif isinstance(value, dict):
        for key, item in value.items():
            finite_tree(item, f'{path}.{key}')
    elif isinstance(value, list):
        for i, item in enumerate(value):
            finite_tree(item, f'{path}[{i}]')


def close(actual, expected, message):
    require(math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9), message)


def paeth(a, b, c):
    prediction = a + b - c
    distances = (abs(prediction-a), abs(prediction-b), abs(prediction-c))
    return (a, b, c)[distances.index(min(distances))]


def rgb_png(path):
    data = Path(path).read_bytes()
    require(data[:8] == b'\x89PNG\r\n\x1a\n', 'Invalid PNG signature')
    offset, compressed, dimensions = 8, bytearray(), None
    while offset < len(data):
        size = struct.unpack_from('>I', data, offset)[0]
        kind = data[offset+4:offset+8]
        payload = data[offset+8:offset+8+size]
        require(len(payload) == size, 'Truncated PNG chunk')
        crc = struct.unpack_from('>I', data, offset+8+size)[0]
        require(zlib.crc32(kind+payload) & 0xffffffff == crc, 'PNG CRC mismatch')
        if kind == b'IHDR':
            width, height, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            require((width, height, depth, color, compression, filtering, interlace) ==
                    (224, 224, 8, 2, 0, 0, 0), 'Expected RGB8 noninterlaced224x224 PNG')
            dimensions = width, height
        elif kind == b'IDAT':
            compressed.extend(payload)
        elif kind == b'IEND':
            break
        offset += size+12
    require(dimensions is not None, 'PNG lacks IHDR')
    width, height = dimensions
    raw = zlib.decompress(compressed)
    stride = width*3
    require(len(raw) == height*(stride+1), 'Wrong PNG pixel payload length')
    pixels, previous = bytearray(), bytearray(stride)
    for y in range(height):
        start = y*(stride+1)
        mode = raw[start]
        require(mode in range(5), 'Unknown PNG row filter')
        row = bytearray(raw[start+1:start+1+stride])
        for x in range(stride):
            a = row[x-3] if x >= 3 else 0
            b = previous[x]
            c = previous[x-3] if x >= 3 else 0
            predictor = (0, a, b, (a+b)//2, paeth(a, b, c))[mode]
            row[x] = (row[x]+predictor) & 255
        pixels.extend(row)
        previous = row
    return bytes(pixels), hashlib.sha256(data).hexdigest()


def check_step(row, arm, pair, step, fingerprint):
    finite_tree(row)
    require((row['arm'], row['config_id'], row['pair_id'], row['step']) ==
            (arm, arm, pair, step), 'Trajectory identity or step order mismatch')
    require(row['fingerprint'] == fingerprint, 'Trajectory fingerprint mismatch')
    require(row['beta'] == 1, 'OSRT beta must remain1')
    require((row['global_view_count'], row['fg_view_count']) == (10, 5), 'Wrong view denominators')
    views = row['views']
    require(len(views) == 10, 'Expected10 views')
    require({(v['photo_index'], v['spatial_index']) for v in views} ==
            {(p, s) for p in range(5) for s in range(2)}, 'View schedule missing/duplicated')
    require(sum(v['identity'] for v in views) == 1, 'Expected one identity anchor')
    operations = []
    for view in views:
        require(view['scale'] == (.25, .5, 1., 2., 4.)[view['photo_index']], 'Wrong photometric scale')
        if view['spatial_index'] == 0:
            require(view['source_box'] == [0, 0, 224, 224], 'Full-frame box mismatch')
            require(not view['sit'], 'Unexpected full-frame SIT')
            if view['identity']:
                require(view['photo_index'] == 2 and view['gains'] == [1., 1., 1.] and
                        not view['full_transform'], 'Identity anchor changed')
            else:
                operations.append(view['full_transform']['operation'])
        else:
            for name in ('source_box', 'target_box'):
                top, left, height, width = view[name]
                require(0 <= top <= 224-height and 0 <= left <= 224-width, 'Invalid crop coordinates')
                require(.48 <= height*width/(224*224) <= .92, 'Crop outside broad area band')
            require(len(view['sit']) == 9, 'Expected9 SIT block operations')
        close(sum(view['surrogate_weights']), 3., 'Surrogate weights must sum3')
        require(len(view['components_by_surrogate']) == 3, 'Expected3 surrogate components')
        for component in view['components_by_surrogate']:
            keys = set(component['losses'])
            require({'G', 'O'} <= keys, 'Global/OSRT component missing')
            if arm in ('B_OT', 'B_readout'):
                require(keys == {'G', 'O', 'B'}, 'Baseline component mismatch')
            elif view['spatial_index'] == 1:
                require(keys == {'G', 'O'}, 'Fine-grained contribution on crop')
            else:
                expected = {'G', 'O', 'TG'} if arm == 'G_dynamic' else {'G', 'O', 'TG', 'TL'}
                require(keys == expected, 'Fine-grained full-frame component mismatch')
    require(sorted(operations) == ['blur', 'gamma', 'noise', 'resize'], 'Full-frame transforms missing')
    raw, weighted = row['raw_losses'], row['weighted_losses']
    lambdas = row['applied_lambdas']
    factors = {'G': 1., 'O': 1., 'B': .2, **lambdas}
    require(set(raw) == set(weighted) == {'G', 'O', 'B', 'TG', 'TL'}, 'Loss keys mismatch')
    reconstructed = dict.fromkeys(raw, 0.)
    for view in views:
        for weight, component in zip(view['surrogate_weights'], view['components_by_surrogate']):
            for name, value in component['losses'].items():
                factor = 1/30 if name == 'O' else 1/15 if name in ('TG', 'TL') else weight/10
                reconstructed[name] += factor*value
    for key in raw:
        close(raw[key], reconstructed[key], 'Per-view aggregation mismatch '+key)
        require(row['gradient_raw_l2'][key] >= 0, 'Negative gradient norm')
        close(weighted[key], factors[key]*raw[key], 'Raw/weighted loss mismatch '+key)
        close(row['gradient_weighted_l2'][key], factors[key]*row['gradient_raw_l2'][key],
              'Gradient weighting mismatch '+key)
    close(row['total_loss'], sum(weighted.values()), 'Total loss accounting mismatch')
    require(row['gradient_total_l2'] > 0, 'Zero total gradient')
    absent = ('TG', 'TL') if arm in ('B_OT', 'B_readout') else ('B', 'TL') if arm == 'G_dynamic' else ('B',)
    for name in absent:
        require(raw[name] == 0 and row['gradient_raw_l2'][name] == 0,
                'Inactive loss/gradient contributes '+name)
    if arm in ('G_dynamic', 'F_dynamic', 'M_dynamic'):
        for key in ('TG', 'TL'):
            require(0 <= lambdas[key] <= 10, 'Dynamic lambda outside cap')
            require(row['gradient_weighted_l2'][key] <= .5*row['gradient_raw_l2']['G']+1e-9,
                    'Dynamic instantaneous norm cap exceeded')
            details = row['balance']['weights'][key]
            expected = 0. if details['inactive_near_zero'] else min(10., details['raw'], details['instant_cap'])
            close(lambdas[key], expected, 'Applied dynamic weight differs from controller')
    require(0 <= row['linf_pixel'] <= 16+1e-6, 'Delta exceeds budget')
    for key in ('gradient_nonzero_pixel_fraction', 'delta_bound_fraction'):
        require(0 <= row[key] <= 1, 'Invalid fraction '+key)
    for key in ('sign_changed_fraction', 'projected_changed_fraction'):
        require(0 <= row['counterfactual_local'][key] <= 1, 'Invalid counterfactual fraction')
    return row['counterfactual_local']['projected_changed_fraction']


def verify(root, pairs, arms, steps):
    root = Path(root)
    errors, pending, completed = [], [], []
    index_path = root/'attack_index.json'
    if not index_path.exists():
        return {'status': 'pending', 'errors': [], 'pending': ['attack_index.json missing'], 'completed_runs': []}
    index = json.loads(index_path.read_text(encoding='utf-8'))
    fingerprint = index.get('protocol', {}).get('fingerprint')
    require(bool(fingerprint), 'Index fingerprint missing')
    require(index['protocol'].get('steps') == steps, 'Requested/index steps mismatch')
    indexed = {}
    expected = {(arm, pair) for arm in arms for pair in pairs}
    for run in index['runs']:
        key = run['config_id'], run['pair_id']
        require(key not in indexed, 'Duplicate attack index run')
        require(key in expected, 'Unexpected attack run outside requested design')
        indexed[key] = run
    for arm, pair in sorted(expected):
        key = f'{arm}/{pair:04d}'
        run = indexed.get((arm, pair))
        if not run or run.get('status') != 'complete':
            pending.append(key)
            continue
        try:
            receipt_path = Path(run['receipt_path'])
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            require(receipt.get('status') == 'complete', 'Incomplete receipt')
            require((receipt['config_id'], receipt['pair_id'], receipt['fingerprint'], receipt['steps']) ==
                    (arm, pair, fingerprint, steps), 'Receipt identity/steps mismatch')
            pixels, hashes = {}, {}
            for role in ('source', 'target', 'adversarial'):
                pixels[role], hashes[role] = rgb_png(run[f'{role}_path'])
                require(receipt['saved_image_sha256'][role] == hashes[role], 'Saved PNG hash mismatch')
                if role in ('source', 'target'):
                    require(receipt['input_rgb_sha256'][role] == hashlib.sha256(pixels[role]).hexdigest(),
                            'Clean RGB provenance mismatch')
            require(receipt['adv_sha256'] == hashes['adversarial'], 'Adversarial hash mismatch')
            budget = max(abs(a-b) for a,b in zip(pixels['source'], pixels['adversarial']))
            require(budget <= 16, 'PNG exceeds16/255 budget')
            trajectory = receipt_path.parent/'trajectory.jsonl'
            rows = [json.loads(line) for line in trajectory.read_text(encoding='utf-8').splitlines() if line.strip()]
            require(len(rows) == steps, 'Missing or extra trajectory steps')
            changed = [check_step(row, arm, pair, i+1, fingerprint) for i,row in enumerate(rows)]
            completed.append({'arm': arm, 'pair_id': pair, 'steps': len(rows), 'png_linf_pixel': budget,
                              'local_projected_changed_fraction_mean': sum(changed)/len(changed)})
        except (ValueError, KeyError, OSError, TypeError, struct.error, zlib.error) as error:
            errors.append({'run': key, 'error': f'{type(error).__name__}: {error}'})
    return {'status': 'failed' if errors else 'pending' if pending else 'complete',
            'expected_runs': len(expected), 'verified_run_count': len(completed),
            'expected_steps_per_run': steps, 'fingerprint': fingerprint,
            'errors': errors, 'pending': pending, 'completed_runs': completed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', type=int, default=list(range(20)))
    parser.add_argument('--config-ids', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    require(args.steps > 0 and len(set(args.pairs)) == len(args.pairs) and bool(args.pairs), 'Invalid design counts')
    require(len(set(args.config_ids)) == len(args.config_ids), 'Duplicate arms')
    try:
        result = verify(args.output_dir, args.pairs, args.config_ids, args.steps)
    except (ValueError, KeyError, OSError, TypeError) as error:
        result = {'status': 'failed', 'errors': [f'{type(error).__name__}: {error}'], 'pending': []}
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(encoded, encoding='utf-8')
    print(encoded)
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
