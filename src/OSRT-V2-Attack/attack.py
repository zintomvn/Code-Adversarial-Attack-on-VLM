"""MoLab-only 2 x 3 OSRT-V2 experiment runner; no victim feedback in attack."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

from augment import photometric, sit, spatial_views
from core import (beta_weight, dynamic_weights, gradient_cosine, orthogonal_source,
                  project_delta, representation, unit)

SCALES = (.25, .5, 1., 2., 4.)
CONFIG_IDS = tuple(f'{representation}_{weighting}' for representation in ('concat', 'text')
                   for weighting in ('temporal', 'distance', 'gradient'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def molab_guard(acknowledged):
    # Explicit location acknowledgement is required in addition to Linux+CUDA.
    # Import/CPU tensor unit tests do not call this or instantiate any model.
    if not acknowledged or sys.platform != 'linux':
        raise RuntimeError('Model execution is restricted to MoLab Linux; pass --molab inside MoLab')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('MoLab CUDA GPU required')


def seed_for(seed, pair, step, purpose):
    return int.from_bytes(hashlib.sha256(f'{seed}:{pair}:{step}:{purpose}'.encode()).digest()[:4], 'big')


def read_inputs(path, bank_path, pairs):
    import numpy as np
    import torch
    from PIL import Image
    bank = json.loads(bank_path.read_bytes())
    if bank.get('model') != 'llava-hf/llava-1.5-7b-hf':
        raise ValueError('Expected independent LLaVA caption bank')
    if bank.get('revision') != 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9':
        raise ValueError('LLaVA bank revision mismatch')
    result = []
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read('audit_manifest.json'))
        if [row['pair_id'] for row in manifest['pairs']] != list(range(50)):
            raise ValueError('Expected exact FOA pair IDs0000..0049')
        for row in manifest['pairs']:
            pid = row['pair_id']
            if pid not in pairs:
                continue
            images, captions, receipts = {}, {}, {}
            for role in ('source', 'target'):
                member = row['images'][role]['path']
                raw = archive.read(member)
                digest = sha(raw)
                if digest != row['images'][role]['sha256'] or bank['rows'][member]['image_sha256'] != digest:
                    raise ValueError(f'Image/bank hash mismatch {member}')
                with Image.open(io.BytesIO(raw)) as image:
                    if image.mode != 'RGB' or image.size != (224, 224):
                        raise ValueError(member)
                    array = np.asarray(image).copy()
                images[role] = torch.from_numpy(array).permute(2, 0, 1).float()[None]
                captions[role] = [caption['text'] for caption in bank['rows'][member]['captions']]
                if len(captions[role]) != 5 or len(set(captions[role])) != 5:
                    raise ValueError('Exactly five distinct captions needed')
                receipts[role] = {'member': member, 'sha256': digest, 'rgb_sha256': sha(array.tobytes())}
            result.append({'pair_id': pid, 'images': images, 'captions': captions, 'inputs': receipts})
    if {row['pair_id'] for row in result} != set(pairs):
        raise ValueError('Requested pair missing')
    return result


def image_save(tensor, path):
    from PIL import Image
    pixels = tensor.detach().clamp(0, 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)
    return sha(path.read_bytes())


def verify_saved_delta(path, source, epsilon=16):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as image:
        pixels = torch.from_numpy(np.asarray(image.convert('RGB')).copy()).permute(2, 0, 1)[None]
    maximum = int((pixels.short() - source.detach().cpu().short()).abs().max())
    if maximum > epsilon:
        raise ValueError(f'Saved PNG violates pixel budget: {maximum}>{epsilon}')
    return maximum


def encode_targets(models, row, device):
    import torch
    source, target = (row['images'][role].to(device) for role in ('source', 'target'))
    cache = []
    with torch.no_grad():
        for model in models:
            source_centroid, _ = model.text(row['captions']['source'])
            target_centroid, tokens = model.text(row['captions']['target'])
            source_global, _ = model.image(source)
            target_global, target_patches = model.image(target)
            fused_source = unit(.6 * source_global + .4 * source_centroid)
            fixed_target = unit(.6 * target_global + .4 * target_centroid)
            cache.append({'centroid': target_centroid, 'tokens': tokens, 'source': fused_source,
                          'fixed_target': fixed_target, 'target_image': target_global,
                          'target_patches': target_patches})
    return source, target, cache


def fixed_distance(models, pixels, cache):
    import torch
    with torch.no_grad():
        distances = [float(1 - (model.image(pixels)[0] * target['fixed_target']).sum())
                     for model, target in zip(models, cache)]
    return sum(distances) / len(distances), distances


def attack_pair(models, source, target, cache, config_id, pair_id, args, directory):
    import torch
    kind, controller = config_id.split('_')
    delta = torch.zeros_like(source, requires_grad=True)
    initial_distance, _ = fixed_distance(models, source, cache)
    previous_distance, best_distance = initial_distance, initial_distance
    best_image = source.detach().clone()
    histories = [None] * len(SCALES)
    began = time.perf_counter()
    trace = directory / 'trajectory.jsonl'
    overshoot_count = 0
    for step in range(args.steps):
        rng_seed = seed_for(args.seed, pair_id, step, 'views')
        torch.manual_seed(rng_seed)
        torch.cuda.manual_seed_all(rng_seed)
        source_views = spatial_views(source + delta, seed_for(args.seed, pair_id, step, 'source'))
        with torch.no_grad():
            target_views = spatial_views(target, seed_for(args.seed, pair_id, step, 'target'))
            target_features = []
            for target_view, _ in target_views:
                features = []
                for model, cached in zip(models, cache):
                    image, patches = model.image(target_view)
                    local, _ = representation(image, patches, cached['tokens'], kind, args.temperature)
                    fused = unit(.6 * image + .4 * cached['centroid'])
                    features.append((fused, local, orthogonal_source(cached['source'], fused)))
                target_features.append(features)
        g_global, g_local, g_osr = (torch.zeros_like(source) for _ in range(3))
        raw_global = raw_local = raw_osr = 0.
        weighted_global = weighted_local = 0.
        view_logs = []
        for photo_index, scale in enumerate(SCALES):
            photo_rng = random.Random(seed_for(args.seed, pair_id, step, f'photo:{photo_index}'))
            gains = [photo_rng.uniform(.5, 1.5) for _ in range(3)]
            # As in the original worker, each photometric copy maintains its own
            # global->crop dynamic-weight history. Global diagnostic has no grad.
            with torch.no_grad():
                full_view = photometric(source + delta, scale, gains)
                rewards = []
                for model, cached, target_data in zip(models, cache, target_features[0]):
                    image, patches = model.image(full_view)
                    local, _ = representation(image, patches, cached['tokens'], kind, args.temperature)
                    rewards.append(float((image * target_data[0]).sum() + .2 * (local * target_data[1]).sum()))
                dynamic_weights(rewards, histories[photo_index])
                histories[photo_index] = rewards
            for spatial_index, (spatial, box) in enumerate(source_views):
                identity = spatial_index == 0 and scale == 1.
                if identity:
                    view, transform_log, used_gains = spatial, [], [1., 1., 1.]
                else:
                    view = photometric(spatial, scale, gains)
                    used_gains = gains
                    if spatial_index:
                        view, transform_log = sit(view, random.Random(seed_for(
                            args.seed, pair_id, step, f'sit:{photo_index}:{spatial_index}')))
                    else:
                        transform_log = []
                component_gradients, scalar_rows, rewards = [], [], []
                for index, (model, cached) in enumerate(zip(models, cache)):
                    image, patches = model.image(view)
                    local, caption_readouts = representation(image, patches, cached['tokens'], kind,
                                                             args.temperature)
                    fused, target_local, direction = target_features[spatial_index][index]
                    global_loss = 1 - (image * fused).sum()
                    local_loss = 1 - (local * target_local).sum()
                    osr_loss = (image * direction).sum()
                    gradients = [torch.autograd.grad(loss, delta, retain_graph=True)[0]
                                 for loss in (global_loss, local_loss, osr_loss)]
                    component_gradients.append(gradients)
                    values = [float(loss.detach()) for loss in (global_loss, local_loss, osr_loss)]
                    scalar_rows.append(values)
                    rewards.append(1 - values[0] + .2 * (1 - values[1]))
                    # Component gradients are detached. Release all surrogate
                    # forward references now; only shared crop/SIT graph remains.
                    del image, patches, local, caption_readouts, global_loss, local_loss, osr_loss
                weights = dynamic_weights(rewards, histories[photo_index])
                histories[photo_index] = rewards
                for weight, gradients, values in zip(weights, component_gradients, scalar_rows):
                    g_global += weight * gradients[0] / 15
                    g_local += .2 * weight * gradients[1] / 15
                    g_osr += gradients[2] / 45
                    weighted_global += weight * values[0] / 15
                    weighted_local += .2 * weight * values[1] / 15
                    raw_global += values[0] / 45
                    raw_local += values[1] / 45
                    raw_osr += values[2] / 45
                view_logs.append({'photo_index': photo_index, 'spatial_index': spatial_index,
                                  'source_box': box, 'target_box': target_views[spatial_index][1],
                                  'scale': scale, 'gains': used_gains, 'identity': identity,
                                  'sit': transform_log, 'surrogate_weights': weights,
                                  'components_by_surrogate': scalar_rows})
        attraction = g_global + g_local
        beta = beta_weight(controller, step, args.steps, 1., previous_distance,
                           initial_distance, attraction, g_osr)
        gradient = attraction + beta * g_osr
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError(f'Nonfinite gradient pair{pair_id} step{step}')
        with torch.no_grad():
            delta.copy_(project_delta(source, delta, gradient))
        distance, surrogate_distances = fixed_distance(models, source + delta, cache)
        overshoot = distance > previous_distance + 1e-8
        overshoot_count += int(overshoot)
        if distance < best_distance:
            best_distance, best_image = distance, (source + delta).detach().clone()
        row = {'step': step + 1, 'elapsed_seconds': time.perf_counter() - began,
               'raw_global_distance': raw_global, 'raw_local_distance': raw_local,
               'raw_osr_cosine': raw_osr, 'weighted_global': weighted_global,
               'weighted_local': weighted_local, 'beta': beta, 'weighted_osr': beta * raw_osr,
               'total_loss': weighted_global + weighted_local + beta * raw_osr,
               'fixed_distance_before': previous_distance, 'fixed_distance_after': distance,
               'fixed_distance_by_surrogate': surrogate_distances, 'best_distance': best_distance,
               'overshoot': overshoot, 'overshoot_count': overshoot_count,
               'gradient_global_l2': float(g_global.norm()), 'gradient_local_l2': float(g_local.norm()),
               'gradient_osr_l2': float(g_osr.norm()), 'gradient_total_l2': float(gradient.norm()),
               'gradient_global_local_cosine': gradient_cosine(g_global, g_local),
               'gradient_attraction_osr_cosine': gradient_cosine(attraction, g_osr),
               'gradient_attraction_total_cosine': gradient_cosine(attraction, gradient),
               'sign_direction_attraction_dot': float((gradient.sign() * attraction).sum()),
               'gradient_nonzero_pixel_fraction': float((gradient.abs().sum(1) > 0).float().mean()),
               'linf_pixel': float(delta.detach().abs().max()),
               'delta_bound_fraction': float((delta.abs() >= 16 - 1e-6).float().mean()),
               'views': view_logs}
        with trace.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        previous_distance = distance
        if (step + 1) % 10 == 0 or step == 0 or step + 1 == args.steps:
            print(json.dumps({'event': 'step', 'config': config_id, 'pair': pair_id,
                              'step': step + 1, 'seconds': row['elapsed_seconds'], 'distance': distance}), flush=True)
    final_sha = image_save(source + delta, directory / 'adv.png')
    best_sha = image_save(best_image, directory / 'best_anchor.png')
    final_linf = verify_saved_delta(directory / 'adv.png', source)
    best_linf = verify_saved_delta(directory / 'best_anchor.png', source)
    return {'adv_sha256': final_sha, 'best_anchor_sha256': best_sha,
            'final_distance': previous_distance, 'initial_distance': initial_distance,
            'best_distance': best_distance, 'overshoot_count': overshoot_count,
            'elapsed_seconds': time.perf_counter() - began, 'steps': args.steps,
            'linf_pixel': float(delta.detach().abs().max()), 'saved_png_linf_pixel': final_linf,
            'best_anchor_saved_png_linf_pixel': best_linf}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--caption-bank', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config-ids', nargs='+', choices=CONFIG_IDS, default=list(CONFIG_IDS))
    parser.add_argument('--pairs', nargs='+', type=int, default=list(range(50)))
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--temperature', type=float, default=.1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    molab_guard(args.molab)
    if args.steps < 1 or args.temperature <= 0:
        raise ValueError('Positive steps and temperature required')
    import torch
    from models import baseline, load_surrogates
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_inputs(args.input_zip, args.caption_bank, args.pairs)
    protocol = {'schema': 'osrt-v2-attack-v1', 'input_sha256': sha(args.input_zip.read_bytes()),
                'caption_bank_sha256': sha(args.caption_bank.read_bytes()), 'steps': args.steps,
                'seed': args.seed, 'temperature': args.temperature, 'epsilon_pixel': 16, 'alpha_pixel': 1,
                'local_weight': .2, 'fusion_image_weight': .6, 'momentum': 0., 'views': 15,
                'configs': args.config_ids, 'pair_ids': args.pairs}
    code_root = Path(__file__).parent
    protocol['code_sha256'] = {str(path.relative_to(code_root)).replace('\\', '/'): sha(path.read_bytes())
                               for path in sorted(code_root.rglob('*.py'))
                               if '__pycache__' not in path.parts}
    protocol['model_revisions'] = {repo: specification[0] for repo, specification
                                   in baseline().CLIP_SNAPSHOTS.items()}
    protocol['fingerprint'] = sha(json.dumps(protocol, sort_keys=True).encode())
    receipt_path = args.output_dir / 'protocol.json'
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != protocol:
        raise ValueError('Output directory belongs to a different protocol')
    atomic_json(receipt_path, protocol)
    models = load_surrogates(args.device, args.allow_downloads)
    index_path = args.output_dir / 'attack_index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {
        'schema': 'osrt-v2-attack-index-v1', 'protocol': protocol, 'runs': []}
    for row in rows:
        source, target, cache = encode_targets(models, row, args.device)
        clean_paths = {}
        for role in ('source', 'target'):
            clean_path = args.output_dir / 'clean' / role / f"{row['pair_id']:04d}.png"
            clean_path.parent.mkdir(parents=True, exist_ok=True)
            image_save(row['images'][role], clean_path)
            clean_paths[role] = str(clean_path.resolve())
        for config_id in args.config_ids:
            directory = args.output_dir / config_id / f"{row['pair_id']:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            receipt_path = directory / 'receipt.json'
            if receipt_path.exists():
                old = json.loads(receipt_path.read_text())
                if old.get('fingerprint') != protocol['fingerprint']:
                    raise ValueError('Pair receipt protocol mismatch')
                if old.get('status') == 'complete' and sha((directory / 'adv.png').read_bytes()) == old['adv_sha256']:
                    # Repair the tiny crash window between pair receipt and index
                    # commit. Rebuilding this row is idempotent and model-free.
                    if not any((run['pair_id'], run['config_id']) == (row['pair_id'], config_id)
                               for run in index['runs']):
                        index['runs'].append({'config_id': config_id, 'pair_id': row['pair_id'],
                            'source_path': clean_paths['source'], 'target_path': clean_paths['target'],
                            'adversarial_path': str((directory / 'adv.png').resolve()),
                            'receipt_path': str(receipt_path.resolve()), **old})
                        atomic_json(index_path, index)
                    continue
            # Interrupted pairs restart from step0 with a fresh trace. They do not
            # claim exact trajectory resume without saving optimizer/RNG state.
            trace = directory / 'trajectory.jsonl'
            if trace.exists():
                trace.rename(directory / f'trajectory_interrupted_{time.time_ns()}.jsonl')
            receipt = {'status': 'running', 'fingerprint': protocol['fingerprint'],
                       'pair_id': row['pair_id'], 'config_id': config_id, 'inputs': row['inputs'],
                       'source_sha256': sha(Path(clean_paths['source']).read_bytes()),
                       'target_sha256': sha(Path(clean_paths['target']).read_bytes()),
                       'input_rgb_sha256': {role: row['inputs'][role]['rgb_sha256']
                                            for role in ('source', 'target')},
                       'models': [{'repo': model.repo, 'revision': model.revision} for model in models]}
            atomic_json(receipt_path, receipt)
            try:
                result = attack_pair(models, source, target, cache, config_id, row['pair_id'], args, directory)
                receipt.update(result, status='complete')
                receipt['saved_image_sha256'] = {'source': receipt['source_sha256'],
                    'target': receipt['target_sha256'], 'adversarial': receipt['adv_sha256']}
            except Exception as error:
                receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
                atomic_json(receipt_path, receipt)
                raise
            atomic_json(receipt_path, receipt)
            index['runs'] = [run for run in index['runs'] if
                             (run['pair_id'], run['config_id']) != (row['pair_id'], config_id)]
            index['runs'].append({'config_id': config_id, 'pair_id': row['pair_id'], 'status': 'complete',
                                  'source_path': clean_paths['source'], 'target_path': clean_paths['target'],
                                  'adversarial_path': str((directory / 'adv.png').resolve()),
                                  'receipt_path': str(receipt_path.resolve()), **result})
            atomic_json(index_path, index)
            print(json.dumps({'event': 'pair_complete', 'config': config_id, 'pair': row['pair_id'],
                              **result}), flush=True)
        del source, target, cache
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
