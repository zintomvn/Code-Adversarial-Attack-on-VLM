"""Regenerate the missing Local OT pairs and measure both arms on frozen clean inputs."""

import argparse
import json
import os
from pathlib import Path
import time

from h57_osrt_layer_sweep import HELDOUT_REPO, load_heldout, load_pairs
from h57_osrt_text_ablation import file_hash, ladder, FOA, write_json


LOCAL = 'local_ot'
A = 'mid1_last_text0.4_beta1'


def generate(args, pairs, bank, osr):
    import numpy as np
    from PIL import Image
    import torch
    import transformers

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = osr.DEVICE
    snapshots = ladder.prepare_snapshots(args.cache)
    base, classes = ladder.load_foa(FOA, snapshots)
    models = [classes[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
    extractor_class, loss_class = ladder.make_ladder_classes(base)
    extractor = extractor_class(models, cluster_number=ladder.CLUSTER_NUMBER)
    components = ladder.arm_components('S2_fused_text')
    scales = osr.PA.SCALE_SETS[osr.SCALE_SET]
    identity = dict(torch=torch.__version__, transformers=transformers.__version__,
                    cuda_device=torch.cuda.get_device_name(0),
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    tf32_cudnn=torch.backends.cudnn.allow_tf32)
    provenance = json.loads((args.out / 'reuse_provenance.json').read_text(encoding='utf-8'))
    if identity != provenance['local_ot_runtime'] or osr.SEED != 0 or osr.STEPS != 300 or ladder.EPSILON != 16:
        raise ValueError('Runtime or attack budget differs from the regenerated Local OT reference.')
    state = dict(runtime=identity, code=file_hash(Path(__file__)), seed=osr.SEED, steps=osr.STEPS,
                 epsilon=ladder.EPSILON, inputs=file_hash(args.inputs / 'manifest.json'),
                 captions=file_hash(args.captions))
    output = args.out / f'{LOCAL}_images'

    for pid, data in pairs.items():
        source_rgb = data['images']['source']
        path = output / f'pair_{pid:04d}.png'
        receipt = path.with_suffix('.json')
        if receipt.is_file():
            prior = json.loads(receipt.read_text(encoding='utf-8'))
            if pid < 20:
                valid = (prior['run'] == provenance['local_ot_reference_receipt']
                         and prior['image_sha256'] == provenance['local_ot_hashes'][str(pid)])
            else:
                valid = prior['run'] == state
            if not valid or file_hash(path) != prior['image_sha256']:
                raise ValueError(f'Local OT checkpoint mismatch for {pid:04d}.')
        elif pid < 20:
            raise ValueError(f'Reused Local OT checkpoint missing for {pid:04d}.')
        else:
            started = time.perf_counter()
            source = ladder.foa_tensor(source_rgb, device)
            target = ladder.foa_tensor(data['images']['target'], device)
            target_text = ladder.text_features(models, snapshots, bank[f'{pid:04d}/target'], device)
            source_text = ladder.text_features(models, snapshots, bank[f'{pid:04d}/source'], device)
            source_features = osr.osr_source_features(ladder, models, source)
            direction = osr.text_aware_source_features(source_features, source_text, ladder.FUSION_LAMBDA)
            losses = [loss_class(models, components, text_features=target_text) for _ in scales]
            crops = osr.seeded_crops(ladder, pid, components, osr.SEED)
            gains = osr.gain_schedule_for(ladder, osr.SEED, pid, osr.STEPS, len(scales))

            def check_step(step, objective, _global, _local, grad, _delta, **kwargs):
                if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
                    raise FloatingPointError(f'Non-finite Local OT gradient for {pid:04d}, step {step}.')
                if step % 50 == 0:
                    print(f'local_ot {pid:04d} step {step}/{osr.STEPS}', flush=True)

            adv, _, _ = osr.attack_photometric(
                ladder, extractor, losses, None, [], source, target, *crops, pid,
                components, scales, gains, osr.STEPS, osr.V2.LAMBDA, on_step=check_step,
                osr_beta=osr.ARM_OSR_BETA['S2PA_OSRT10'], osr_source=direction,
            )
            linf, pixels = ladder.quantized_linf(adv, source_rgb)
            if linf > ladder.EPSILON or not torch.isfinite(adv).all():
                raise ValueError(f'Invalid Local OT image for {pid:04d}.')
            temp = path.with_suffix('.tmp')
            Image.fromarray(pixels).save(temp, format='PNG')
            temp.replace(path)
            write_json(receipt, dict(run=state, image_sha256=file_hash(path), linf=linf))
            print(f'Saved Local OT {pid:04d}, L-inf {linf}, {time.perf_counter() - started:.1f}s',
                  flush=True)
        with Image.open(path) as image:
            actual = np.array(image.convert('RGB'))
        if actual.shape != source_rgb.shape or np.abs(actual.astype('int16') - source_rgb).max() > ladder.EPSILON:
            raise ValueError(f'Local OT epsilon verification failed for {pid:04d}.')


def measure_all(args, pairs, osr):
    import torch.nn.functional as F
    from PIL import Image

    measure = load_heldout(args.cache, osr.DEVICE)
    rows = []
    for pid, data in pairs.items():
        source, target = measure([Image.fromarray(data['images'][role]) for role in ('source', 'target')])
        for arm in (LOCAL, A):
            with Image.open(args.out / f'{arm}_images' / f'pair_{pid:04d}.png') as image:
                feature, = measure([image.convert('RGB')])
            target_cosine = float(F.cosine_similarity(feature, target, dim=0))
            source_cosine = float(F.cosine_similarity(feature, source, dim=0))
            rows.append(dict(arm=arm, pair_id=pid, encoder=HELDOUT_REPO, target_cosine=target_cosine,
                             source_cosine=source_cosine, success=target_cosine > source_cosine))
    ranking = []
    for arm in (LOCAL, A):
        group = [row for row in rows if row['arm'] == arm]
        ranking.append(dict(arm=arm, n=len(group), asr=sum(r['success'] for r in group) / len(group),
                            mean_margin=sum(r['target_cosine'] - r['source_cosine'] for r in group) / len(group)))
    write_json(args.out / 'heldout_asr.json', {'encoder': HELDOUT_REPO, 'ranking': ranking, 'pairs': rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--captions', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('generate', 'measure'), required=True)
    args = parser.parse_args()
    pairs, _ = load_pairs(args.inputs, 50)
    captions = json.loads(args.captions.read_text(encoding='utf-8'))
    bank = captions['rows']
    if (captions['identity']['manifest_sha256'] != file_hash(args.inputs / 'manifest.json')
            or set(bank) != {f'{pid:04d}/{role}' for pid in pairs for role in ('source', 'target')}):
        raise ValueError('Invalid shared LLaVA caption bank for the N50 comparison.')
    offline = {key: os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    import h57_osr_worker_v4 as osr
    for key, value in offline.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    if args.stage == 'generate':
        generate(args, pairs, bank, osr)
    else:
        measure_all(args, pairs, osr)


if __name__ == '__main__':
    main()
