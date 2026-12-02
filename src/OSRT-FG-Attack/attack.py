"""MoLab-only OSRT fine-grained n20 runner with fixed beta and 10 shared views."""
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

from augment import photometric, sit, spatial_views, full_transform
from core import (dynamic_weights, gradient_cosine, orthogonal_source, project_delta,
                  token_readout, unit, visual_scores, late_scores, ranking_loss, GradientBalance,
                  counterfactual_update)
from phrases import extract, candidates

SCALES = (.25, .5, 1., 2., 4.)
CONFIG_IDS = ('B_OT', 'B_readout', 'G_dynamic', 'F_fixed', 'F_dynamic', 'M_dynamic')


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
    positive = extract(row['captions']['target'], 'target')
    negative, excluded = candidates(positive, row['negative_candidates'])
    if not negative:
        raise ValueError('No negative candidates after lexical filter')
    texts = [p['text'] for p in positive + negative]
    cache = []
    with torch.no_grad():
        for model in models:
            source_centroid, _ = model.text(row['captions']['source'])
            target_centroid, tokens = model.text(row['captions']['target'])
            source_global, _ = model.image(source)
            target_global, target_patches = model.image(target)
            q, groups = model.phrases(texts)
            cache.append({'centroid': target_centroid, 'tokens': tokens,
                          'source': unit(.6*source_global + .4*source_centroid),
                          'fixed_target': unit(.6*target_global + .4*target_centroid),
                          'target_image': target_global, 'target_patches': target_patches,
                          'phrase_q': q, 'phrase_tokens': groups})
        # Semantic overlap screening on every surrogate. This is candidate screening,
        # not a ground-truth statement that these concepts are absent from target.
        n = len(positive)
        keep = []
        semantic_exclusions = []
        for j in range(len(negative)):
            overlaps = [float((c['phrase_q'][:n] @ c['phrase_q'][n+j]).max()) for c in cache]
            if max(overlaps) < .8:
                keep.append(j)
            else:
                semantic_exclusions.append({**negative[j], 'reason': 'semantic_overlap', 'cosines': overlaps})
        if not keep:
            raise ValueError('No negative candidates after semantic filter; audit required')
        keep = keep[:8]
        indices = list(range(n)) + [n+j for j in keep]
        weights = torch.tensor([p['weight'] for p in positive], device=device)
        for c in cache:
            c['phrase_q'] = c['phrase_q'][indices]
            c['phrase_tokens'] = [c['phrase_tokens'][j] for j in indices]
            c['positive_count'], c['positive_weights'] = n, weights
    row['phrase_audit'] = {'policy': 'span_clauses_lexical_jaccard_lt_0.5_semantic_cosine_lt_0.8',
        'ground_truth_status': 'surrogate_screened_candidates_require_grounding_audit',
        'positive': positive, 'negative': [negative[j] for j in keep],
        'excluded': excluded + semantic_exclusions}
    return source, target, cache


def fixed_distance(models, pixels, cache):
    import torch
    with torch.no_grad():
        distances = [float(1 - (model.image(pixels)[0] * target['fixed_target']).sum())
                     for model, target in zip(models, cache)]
    return sum(distances) / len(distances), distances


def attack_pair(models, source, target, cache, config_id, pair_id, args, directory):
    import itertools
    import torch
    from local_ot import clusters, loss as ot_loss
    delta = torch.zeros_like(source, requires_grad=True)
    initial_distance, _ = fixed_distance(models, source, cache)
    previous_distance = best_distance = initial_distance
    best_image = source.detach().clone()
    histories = [None] * 5
    controller = GradientBalance()
    began = time.perf_counter()
    trace = directory / 'trajectory.jsonl'
    overshoot_count = 0
    diagnostic_steps = {1, 50, 100, 150, 200, 250, 300}
    for step in range(args.steps):
        torch.manual_seed(seed_for(args.seed, pair_id, step, 'views'))
        torch.cuda.manual_seed_all(seed_for(args.seed, pair_id, step, 'views'))
        source_views = spatial_views(source+delta, seed_for(args.seed, pair_id, step, 'source'))
        target_views = spatial_views(target, seed_for(args.seed, pair_id, step, 'target'))
        with torch.no_grad():
            target_features = []
            for spatial_index, (target_view, _) in enumerate(target_views):
                features = []
                for index, (model, cached) in enumerate(zip(models, cache)):
                    if config_id == 'B_OT':
                        image, patches, legacy = model.image(target_view, include_legacy=True)
                        local_target = clusters(legacy, seed_for(args.seed, pair_id, step,
                                                        f'ot_target:{spatial_index}:{index}'), role='target')
                    else:
                        image, patches = model.image(target_view)
                        local_target = (token_readout(patches, cached['tokens'])[0]
                                        if config_id == 'B_readout' else None)
                    fused = unit(.6*image + .4*cached['centroid'])
                    features.append((fused, local_target, orthogonal_source(cached['source'], fused)))
                target_features.append(features)
        grads = {name: torch.zeros_like(source) for name in ('G', 'O', 'B', 'TG', 'TL')}
        values = {name: 0. for name in grads}
        view_logs = []
        operations = ['resize', 'blur', 'gamma', 'noise']
        random.Random(seed_for(args.seed, pair_id, step, 'permutation')).shuffle(operations)
        operation_by_photo = dict(zip((0, 1, 3, 4), operations))
        for photo_index, scale in enumerate(SCALES):
            photo_rng = random.Random(seed_for(args.seed, pair_id, step, f'photo:{photo_index}'))
            gains = [photo_rng.uniform(.5, 1.5) for _ in range(3)]
            for spatial_index, (spatial, box) in enumerate(source_views):
                transform_log, full_log = [], {}
                identity = spatial_index == 0 and scale == 1.
                if identity:
                    view, used_gains = spatial, [1., 1., 1.]
                else:
                    view, used_gains = photometric(spatial, scale, gains), gains
                    if spatial_index:
                        # Isolate tensor randomness from model-side k-means.
                        with torch.random.fork_rng(devices=[source.device.index or 0] if source.is_cuda else []):
                            torch.manual_seed(seed_for(args.seed, pair_id, step, f'sit_tensor:{photo_index}'))
                            view, transform_log = sit(view, random.Random(seed_for(
                                args.seed, pair_id, step, f'sit:{photo_index}')))
                    else:
                        view, full_log = full_transform(view, operation_by_photo[photo_index],
                            random.Random(seed_for(args.seed, pair_id, step, f'full:{photo_index}')))
                model_components, rewards, scalar_rows = [], [], []
                for index, (model, cached) in enumerate(zip(models, cache)):
                    if config_id == 'B_OT':
                        image, patches, legacy = model.image(view, include_legacy=True)
                    else:
                        image, patches = model.image(view)
                    fused, target_local, direction = target_features[spatial_index][index]
                    losses = {'G': 1-(image*fused).sum(), 'O': (image*direction).sum()}
                    evidence_log = {}
                    if config_id == 'B_OT':
                        centers = clusters(legacy, seed_for(args.seed, pair_id, step,
                                                      f'ot_adv:{photo_index}:{spatial_index}:{index}'), role='adv')
                        losses['B'] = ot_loss(target_local, centers)
                    elif config_id == 'B_readout':
                        losses['B'] = 1-(token_readout(patches, cached['tokens'])[0]*target_local).sum()
                    elif spatial_index == 0:
                        q, n, weights = cached['phrase_q'], cached['positive_count'], cached['positive_weights']
                        global_scores = (image @ q.T)[0]
                        losses['TG'] = ranking_loss(global_scores, n, weights)
                        evidence_log['global_scores'] = global_scores.detach().tolist()
                        if config_id != 'G_dynamic':
                            if config_id == 'M_dynamic':
                                local_scores, winners = late_scores(patches, cached['phrase_tokens'])
                                evidence_log['patch_winners'] = winners if step+1 in diagnostic_steps else []
                            else:
                                local_scores, attention = visual_scores(patches, q, args.temperature)
                                evidence_log['attention_entropy_mean'] = float(
                                    -(attention*attention.clamp_min(1e-12).log()).sum(-1).mean().detach())
                                if step+1 in diagnostic_steps:
                                    evidence_log['attention'] = attention.detach().cpu().tolist()
                            losses['TL'] = ranking_loss(local_scores, n, weights)
                            evidence_log['local_scores'] = local_scores.detach().tolist()
                    components = {}
                    for name, loss in losses.items():
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError(f'Nonfinite {name} loss')
                        components[name] = torch.autograd.grad(loss, delta, retain_graph=True)[0].detach()
                    scalar_rows.append({'losses': {k: float(v.detach()) for k,v in losses.items()},
                                        'evidence': evidence_log})
                    model_components.append(components)
                    rewards.append(float((image*fused).sum().detach()))
                    del image, patches, losses, components
                    if config_id == 'B_OT':
                        del centers, legacy
                    elif spatial_index == 0 and config_id not in ('B_readout',):
                        del global_scores
                        if config_id != 'G_dynamic':
                            del local_scores
                            if config_id != 'M_dynamic':
                                del attention
                weights = dynamic_weights(rewards, histories[photo_index])
                histories[photo_index] = rewards
                for m, (weight, components) in enumerate(zip(weights, model_components)):
                    for name, grad in components.items():
                        factor = (1/(10*len(models)) if name == 'O' else
                                  1/(5*len(models)) if name in ('TG', 'TL') else weight/10)
                        grads[name] += factor*grad
                        values[name] += factor*scalar_rows[m]['losses'][name]
                view_logs.append({'photo_index': photo_index, 'spatial_index': spatial_index,
                    'source_box': box, 'target_box': target_views[spatial_index][1],
                    'scale': scale, 'gains': used_gains, 'identity': identity,
                    'full_transform': full_log, 'sit': transform_log, 'surrogate_weights': weights,
                    'components_by_surrogate': scalar_rows})
                del model_components, view
        if config_id in ('F_fixed', 'B_OT', 'B_readout'):
            lambdas = {'TG': .2 if config_id == 'F_fixed' else 0.,
                       'TL': .2 if config_id == 'F_fixed' else 0.}
            _, balance_log = controller.weights(grads)
            balance_log['applied_policy'] = 'fixed'
        else:
            lambdas, balance_log = controller.weights(grads)
        factors = {'G': 1., 'O': 1., 'B': .2, **lambdas}
        weighted_grads = {name: factors[name]*g for name,g in grads.items()}
        without = weighted_grads['G'] + weighted_grads['O'] + weighted_grads['TG']
        local = weighted_grads['B'] + weighted_grads['TL']
        gradient = without + local
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError('Nonfinite total gradient')
        cf, hypothetical_without, updated = counterfactual_update(source, delta, without, gradient)
        if step+1 in diagnostic_steps:
            cf['distance_without_local'], _ = fixed_distance(models, source+hypothetical_without, cache)
            cf['distance_with_local'], _ = fixed_distance(models, source+updated, cache)
        with torch.no_grad():
            delta.copy_(updated)
        distance, distances = fixed_distance(models, source+delta, cache)
        overshoot = distance > previous_distance+1e-8
        overshoot_count += int(overshoot)
        if distance < best_distance:
            best_distance, best_image = distance, (source+delta).detach().clone()
        weighted_values = {name: factors[name]*value for name,value in values.items()}
        row = {'pair_id': pair_id, 'arm': config_id, 'config_id': config_id, 'step': step+1,
            'fingerprint': args.fingerprint, 'elapsed_seconds': time.perf_counter()-began,
            'beta': 1., 'raw_losses': values, 'weighted_losses': weighted_values,
            'total_loss': sum(weighted_values.values()), 'balance': balance_log,
            'applied_lambdas': lambdas, 'gradient_raw_l2': {k:float(v.norm()) for k,v in grads.items()},
            'gradient_weighted_l2': {k:float(v.norm()) for k,v in weighted_grads.items()},
            'gradient_total_l2': float(gradient.norm()),
            'gradient_pairs': {a+'_'+b: {'cosine': gradient_cosine(grads[a],grads[b]),
                 'dot': float((grads[a]*grads[b]).sum())} for a,b in itertools.combinations(grads,2)},
            'gradient_total_global_cosine': gradient_cosine(gradient,grads['G']),
            'gradient_total_osrt_cosine': gradient_cosine(gradient,grads['O']),
            'gradient_nonzero_pixel_fraction': float((gradient.abs().sum(1)>0).float().mean()),
            'counterfactual_local': cf, 'fixed_distance_before': previous_distance,
            'fixed_distance_after': distance, 'fixed_distance_by_surrogate': distances,
            'best_distance': best_distance, 'overshoot': overshoot, 'overshoot_count': overshoot_count,
            'linf_pixel': float(delta.detach().abs().max()), 'delta_l2': float(delta.detach().norm()),
            'delta_bound_fraction': float((delta.detach().abs() >= 16-1e-6).float().mean()),
            'views': view_logs, 'global_view_count': 10, 'fg_view_count': 5,
            'active_local_view_count': 10 if config_id in ('B_OT','B_readout') else (0 if config_id == 'G_dynamic' else 5),
            'phrase_positive_count': cache[0]['positive_count'],
            'negative_count': len(cache[0]['phrase_tokens'])-cache[0]['positive_count']}
        with trace.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
            stream.flush()
        previous_distance = distance
        if step == 0 or (step+1)%10 == 0 or step+1 == args.steps:
            print(json.dumps({'event':'step','config':config_id,'pair':pair_id,
                              'step':step+1,'seconds':row['elapsed_seconds'],'distance':distance}),flush=True)
    final_sha = image_save(source+delta,directory/'adv.png')
    best_sha = image_save(best_image,directory/'best_anchor.png')
    return {'adv_sha256':final_sha,'best_anchor_sha256':best_sha,
        'final_distance':previous_distance,'initial_distance':initial_distance,
        'best_distance':best_distance,'overshoot_count':overshoot_count,
        'elapsed_seconds':time.perf_counter()-began,'steps':args.steps,
        'linf_pixel':float(delta.detach().abs().max()),
        'saved_png_linf_pixel':verify_saved_delta(directory/'adv.png',source),
        'best_anchor_saved_png_linf_pixel':verify_saved_delta(directory/'best_anchor.png',source)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--caption-bank', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config-ids', nargs='+', choices=CONFIG_IDS, default=list(CONFIG_IDS))
    parser.add_argument('--pairs', nargs='+', type=int, default=list(range(20)))
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--temperature', type=float, default=.1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    molab_guard(args.molab)
    if len(set(args.pairs)) != len(args.pairs) or any(p < 0 or p >= 50 for p in args.pairs):
        raise ValueError('Pair IDs must be unique within 0..49')
    if args.steps < 1 or args.temperature <= 0:
        raise ValueError('Positive steps and temperature required')
    import torch
    from models import baseline, load_surrogates
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pool_ids = sorted(set(range(20)) | set(args.pairs))
    pool_rows = read_inputs(args.input_zip, args.caption_bank, pool_ids)
    rows = [row for row in pool_rows if row['pair_id'] in args.pairs]
    for row in rows:
        row['negative_candidates'] = [
            {**phrase, 'pair_id': other['pair_id']}
            for other in [row] + [other for other in pool_rows if other is not row]
            for phrase in extract(other['captions']['source' if other is row else 'target'],
                                  'source' if other is row else 'other_target')]

    protocol = {'schema': 'osrt-fg-attack-v1', 'input_sha256': sha(args.input_zip.read_bytes()),
                'caption_bank_sha256': sha(args.caption_bank.read_bytes()), 'steps': args.steps,
                'seed': args.seed, 'temperature': args.temperature, 'epsilon_pixel': 16, 'alpha_pixel': 1,
                'local_weight_baselines': .2, 'fusion_image_weight': .6, 'momentum': 0., 'views': 10,
                'fg_views': 5, 'beta': 1., 'config': json.loads((Path(__file__).parent/'config_n20.json').read_text()),
                'configs': args.config_ids, 'pair_ids': args.pairs,
                'negative_candidate_pool_pair_ids': pool_ids}
    code_root = Path(__file__).parent
    protocol['runtime'] = {'python': sys.version, 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(args.device),
        'gpu_memory_bytes': torch.cuda.get_device_properties(args.device).total_memory,
        'compute_dtype': 'float32', 'platform': sys.platform}
    protocol['code_sha256'] = {str(path.relative_to(code_root)).replace('\\', '/'): sha(path.read_bytes())
                               for path in sorted(code_root.rglob('*.py'))
                               if '__pycache__' not in path.parts}
    protocol['model_revisions'] = {repo: specification[0] for repo, specification
                                   in baseline().CLIP_SNAPSHOTS.items()}
    protocol['fingerprint'] = sha(json.dumps(protocol, sort_keys=True).encode())
    args.fingerprint = protocol['fingerprint']
    receipt_path = args.output_dir / 'protocol.json'
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != protocol:
        raise ValueError('Output directory belongs to a different protocol')
    atomic_json(receipt_path, protocol)
    models = load_surrogates(args.device, args.allow_downloads)
    index_path = args.output_dir / 'attack_index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {
        'schema': 'osrt-fg-attack-index-v1', 'protocol': protocol, 'runs': []}
    for row in rows:
        source, target, cache = encode_targets(models, row, args.device)
        audit_path = args.output_dir / 'phrase_audit' / f"{row['pair_id']:04d}.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(audit_path, row['phrase_audit'])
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
