"""Compare saved S2PA_OSRT10 images with a target-caption loss on dev100 IDs 0–19."""

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import h57_foa_harness_ladder_worker_v1 as ladder


HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FOA = HERE / 'foa_ladder_src_v1' / 'foa'
EVAL = ROOT / 'notebooks' / 'attacks' / 'baseline'
BASELINE = ROOT / 'outputs/v5/S2PA_OSRT10_adversarial_images_200/S2PA_OSRT10_images'
ARMS = ('local_ot', 'text_embedding')
PAIRS = tuple(range(20))
MODELS = {
    'InternVL3-8B': ('OpenGVLab/InternVL3-8B-hf', '259a3b64a14623c0ec91a045cb43f7c5af5fa6af'),
    'Qwen3-VL-8B': ('Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'),
    'Gemma-3-4B': ('google/gemma-3-4b-it', '093f9f388b31de276ce2de164bdc2081324b9767'),
}


def make_text_ladder(base, ladder_loss):
    import torch
    import torch.nn.functional as F

    class ProjectedExtractor(base.EnsembleFeatureExtractor_ot):
        def forward(self, image):
            features = {
                i: ladder.projected_global_local(model, image)[0].squeeze(0)
                for i, model in enumerate(self.extractors)
            }
            return features, {}

    class TextLadderLoss(ladder_loss):
        @torch.no_grad()
        def set_ground_truth(self, image):
            self.ground_truth[:] = [
                ladder.FUSION_LAMBDA * ladder.projected_global_local(model, image)[0]
                + (1 - ladder.FUSION_LAMBDA) * text
                for model, text in zip(self.extractors, self.text_features, strict=True)
            ]

        def __call__(self, feature_dict, feature_local_dict, y=None):
            totals = []
            for index, text in enumerate(self.text_features):
                feature = feature_dict[index].unsqueeze(0)
                fused = self.global_term(index, self.ground_truth[index], feature).reshape(())
                text_cosine = F.cosine_similarity(feature, text, dim=-1).reshape(())
                totals.append(fused + ladder.LOCAL_WEIGHT * text_cosine)
            values = torch.stack(totals)
            current = values.detach()
            previous = self.previous_loss_list or list(current.unbind())
            weights = torch.softmax(current / (torch.stack(previous) + 1e-8), dim=0) * len(totals)
            self.previous_loss_list = list(current.unbind())
            return (weights * values).sum()

    return ProjectedExtractor, TextLadderLoss


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_baseline(directory):
    checksums = {name: digest for digest, name in
                 (line.split() for line in (directory / 'SHA256SUMS.txt').read_text().splitlines())}
    paths = {pid: directory / f'pair_{pid:04d}.png' for pid in PAIRS}
    for path in paths.values():
        if file_hash(path) != checksums[path.name]:
            raise ValueError(f'Baseline SHA-256 mismatch for {path}')
    return paths


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def attack_and_score(args, baseline, pairs, source_captions, osr):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError('The S2PA_OSRT10 worker needs a CUDA-enabled PyTorch runtime.')
    device = osr.DEVICE
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    snapshots = ladder.prepare_snapshots(args.cache)
    base, classes = ladder.load_foa(FOA, snapshots)
    models = [classes[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
    local_extractor_class, ladder_loss = ladder.make_ladder_classes(base)
    extractor_class, text_loss = make_text_ladder(base, ladder_loss)
    extractor = extractor_class(models, cluster_number=ladder.CLUSTER_NUMBER)
    local_extractor = local_extractor_class(models, cluster_number=ladder.CLUSTER_NUMBER)
    components = ladder.arm_components('S2_fused_text')
    scales = osr.PA.SCALE_SETS[osr.SCALE_SET]
    arms_to_run = ('text_embedding',) if baseline else ARMS
    image_dirs = {arm: args.out / f'{arm}_images' for arm in arms_to_run}
    for directory in image_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    receipts = args.out / 'text_receipts'
    receipts.mkdir(exist_ok=True)
    run_identity = {
        'code_sha256': file_hash(pathlib.Path(__file__)),
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'cuda_device': torch.cuda.get_device_name(0),
        'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
        'tf32_cudnn': torch.backends.cudnn.allow_tf32,
        'inputs_sha256': file_hash(args.inputs),
        'captions_sha256': file_hash(args.captions),
    }
    rows = []

    for pid in PAIRS:
        data = pairs[pid]
        source_rgb = data['images']['source']
        source = ladder.foa_tensor(source_rgb, device)
        target = ladder.foa_tensor(data['images']['target'], device)
        name = f'pair_{pid:04d}.png'
        image_paths = {arm: directory / name for arm, directory in image_dirs.items()}
        if baseline:
            image_paths['local_ot'] = baseline[pid]
        target_text = ladder.text_features(models, snapshots, data['target_caption'], device)
        source_text = ladder.text_features(models, snapshots, source_captions[pid]['caption'], device)
        source_features = osr.osr_source_features(ladder, models, source)
        osr_source = osr.text_aware_source_features(source_features, source_text, ladder.FUSION_LAMBDA)
        for arm in arms_to_run:
            variant = image_paths[arm]
            receipt = receipts / f'{variant.stem}_{arm}.json'
            if variant.exists() and receipt.exists():
                state = json.loads(receipt.read_text(encoding='utf-8'))
                if state != {'run': run_identity, 'image_sha256': file_hash(variant)}:
                    raise ValueError(f'Output identity mismatch for {variant}. Choose a new --out.')
                continue
            loss_class, attack_extractor = ((ladder_loss, local_extractor) if arm == 'local_ot'
                                            else (text_loss, extractor))
            losses = [loss_class(models, components, text_features=target_text) for _ in scales]
            crops = osr.seeded_crops(ladder, pid, components, osr.SEED)
            gains = osr.gain_schedule_for(ladder, osr.SEED, pid, osr.STEPS, len(scales))

            def check_step(step, objective, global_sim, local_sim, grad, delta, **kwargs):
                if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
                    raise FloatingPointError(f'Non-finite objective or gradient for pair {pid} at step {step}.')
                if step % 50 == 0:
                    print(f'{arm} {pid:04d} step {step}/{osr.STEPS}', flush=True)

            adv, _, _ = osr.attack_photometric(
                ladder, attack_extractor, losses, None, [], source, target, *crops, pid,
                components, scales, gains, osr.STEPS, osr.V2.LAMBDA,
                on_step=check_step, osr_beta=osr.ARM_OSR_BETA['S2PA_OSRT10'], osr_source=osr_source,
            )
            if not torch.isfinite(adv).all():
                raise FloatingPointError(f'Non-finite optimized image for pair {pid}.')
            linf, pixels = ladder.quantized_linf(adv, source_rgb)
            if linf > ladder.EPSILON:
                raise ValueError(f'Pair {pid} exceeds L-inf budget with {linf} pixel levels.')
            temp = variant.with_suffix('.tmp')
            Image.fromarray(pixels).save(temp, format='PNG')
            temp.replace(variant)
            write_json(receipt, {'run': run_identity, 'image_sha256': file_hash(variant)})
            print(f'Generated {arm} {variant.name} with L-inf {linf}', flush=True)

        with torch.no_grad():
            clean_features, _ = extractor(source)
            target_features, _ = extractor(target)
            for arm in ARMS:
                with Image.open(image_paths[arm]) as image:
                    rgb = np.asarray(image.convert('RGB'))
                if rgb.shape != source_rgb.shape or np.abs(rgb.astype('int16') - source_rgb).max() > ladder.EPSILON:
                    raise ValueError(f'{arm} {name} does not match the clean source within epsilon.')
                adv_features, _ = extractor(ladder.foa_tensor(rgb, device))
                for index, name in enumerate(ladder.BACKBONES):
                    feature = adv_features[index]
                    target_score = float(F.cosine_similarity(feature, target_features[index], dim=0))
                    source_score = float(F.cosine_similarity(feature, clean_features[index], dim=0))
                    rows.append(dict(pair_id=pid, arm=arm, surrogate=name, target_cosine=target_score,
                                     source_cosine=source_score, success=target_score > source_score))
    summary = []
    for name in ladder.BACKBONES:
        for arm in ARMS:
            matched = [r for r in rows if r['surrogate'] == name and r['arm'] == arm]
            successes = sum(r['success'] for r in matched)
            summary.append(dict(surrogate=name, arm=arm, successes=successes,
                                n=len(matched), asr=successes / len(matched)))
    write_json(args.out / 'surrogate_asr.json', {
        'rule': 'cos(adversarial, target image) > cos(adversarial, clean source image)',
        'pairs': rows,
        'summary': summary,
    })


def evaluate(args, baseline, pairs, arms=ARMS, model_names=tuple(MODELS), judge_model='gpt-4o'):
    from PIL import Image

    images = {arm: {pid: args.out / f'{arm}_images' / f'pair_{pid:04d}.png' for pid in pairs} for arm in arms}
    if baseline:
        images['local_ot'] = baseline
    missing = [str(path) for paths in images.values() for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} text-loss images, starting with {missing[0]}')
    targets = args.out / 'targets'
    targets.mkdir(parents=True, exist_ok=True)
    for pid in pairs:
        Image.fromarray(pairs[pid]['images']['target']).save(targets / f'pair_{pid:04d}.png')
    for arm, paths in images.items():
        directory = args.out / 'results' / arm
        directory.mkdir(parents=True, exist_ok=True)
        rows = [dict(index=pid, target=str(targets / path.name), adversarial=str(path))
                for pid, path in paths.items()]
        (directory / 'manifest.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    shutil.copyfile(EVAL / 'eval_protocol_v32.py', args.out / 'eval_protocol_v32.py')
    revisions = dict(MODELS.values())
    revisions[MODELS['Gemma-3-4B'][0]] = args.gemma_revision
    settings = {name: dict(provider='huggingface', model_id=model, quantization='nf4')
                for name, (model, _) in MODELS.items()}
    config = dict(methods=list(arms), n=len(pairs), backup_drive=False,
                  drive_prefix='s2pa_osrt10', run_name=args.out.name, model_revisions=revisions,
                  evaluation=dict(model_settings=settings, local_batch_size=1, max_new_tokens=64,
                                  prompt='Describe this image in one concise sentence, no longer than 20 words.',
                                  run_judge=args.stage != 'captions', judge_model=judge_model, judge_workers=4, judge_rpm=12,
                                  judge_tpm=8000, success_threshold=0.3, success_operator='>='))
    write_json(args.out / 'config.json', config)
    (args.out / 'logs').mkdir(exist_ok=True)
    failures = {}
    for name in model_names:
        result = subprocess.run([sys.executable, str(EVAL / 'eval_worker.py'), str(args.out), name])
        if result.returncode:
            failures[name] = result.returncode
    if failures:
        raise RuntimeError(f'Caption generation or judging remains incomplete for {failures}.')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Caption judging uses OPENAI_API_KEY. Use a Hugging Face account with access to Gemma.',
    )
    parser.add_argument('--inputs', type=pathlib.Path, required=True, help='dev100_clean_inputs.zip')
    parser.add_argument('--captions', type=pathlib.Path, required=True,
                        help='eda_h57_llava_dev100_caption_bank.json')
    parser.add_argument('--baseline', type=pathlib.Path, default=BASELINE)
    parser.add_argument('--cache', type=pathlib.Path)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--stage', choices=('attack', 'captions', 'evaluate', 'all'), default='all')
    parser.add_argument('--gemma-revision', default=MODELS['Gemma-3-4B'][1],
                        help='Override the Hugging Face revision for google/gemma-3-4b-it')
    args = parser.parse_args()
    missing = [str(path) for path in (args.inputs, args.captions) if not path.is_file()]
    if missing:
        parser.error('missing dev100 inputs: ' + ', '.join(missing))
    if args.stage in ('attack', 'all') and args.cache is None:
        parser.error('--cache is required for the attack stage')
    # The frozen worker sets these variables on import. Preserve the caller's download settings.
    offline = {key: os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    import h57_osr_worker_v4 as osr
    for key, value in offline.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    args.out = args.out.resolve()
    baseline = verify_baseline(args.baseline.resolve())
    source_captions, _ = osr.load_source_captions(args.captions, PAIRS)
    pairs = osr.V5.load_screen_images(args.inputs, args.captions, PAIRS)
    if args.stage in ('attack', 'all'):
        attack_and_score(args, baseline, pairs, source_captions, osr)
    if args.stage in ('captions', 'evaluate', 'all'):
        evaluate(args, baseline, pairs)


if __name__ == '__main__':
    main()
