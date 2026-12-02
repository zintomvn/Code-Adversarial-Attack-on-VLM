"""Screen CLIP text-layer pooling, text fusion weight, and OSRT beta."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
import os
from pathlib import Path
import time

import h57_osrt_text_ablation as experiment


ladder = experiment.ladder
CLIP_REPOS = tuple(ladder.CLIP_SNAPSHOTS)
RECIPES = (1, 3)
HELDOUT_REPO = 'openai/clip-vit-large-patch14-336'
HELDOUT_REVISION = 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1'
HELDOUT_FILES = {
    'config.json': '51b1c14aabcdf639c4a0370eeda1010b773bbe1df78319c7d0f5882c22ac0ac0',
    'preprocessor_config.json': 'd253881f65322dc546df59cf925a408e5538b8ecb5a1b496cdd36af9992686d4',
    'pytorch_model.bin': 'c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801',
}


def load_heldout(cache, device):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    if HELDOUT_REPO in CLIP_REPOS:
        raise ValueError('The measuring encoder must be held out of the attack ensemble.')
    snapshot = Path(snapshot_download(HELDOUT_REPO, revision=HELDOUT_REVISION, cache_dir=cache,
                                      allow_patterns=list(HELDOUT_FILES)))
    for filename, expected in HELDOUT_FILES.items():
        if experiment.file_hash(snapshot / filename) != expected:
            raise ValueError(f'Held-out CLIP snapshot integrity check failed for {filename}.')
    processor = CLIPImageProcessor.from_pretrained(snapshot, local_files_only=True)
    encoder = CLIPVisionModelWithProjection.from_pretrained(snapshot, use_safetensors=False,
                                                           local_files_only=True)
    encoder = encoder.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def measure(images):
        pixels = processor(images=images, return_tensors='pt').pixel_values.to(device)
        return F.normalize(encoder(pixel_values=pixels).image_embeds.float(), dim=-1)

    return measure


@dataclass(frozen=True)
class Arm:
    middle: int
    text_weight: float
    beta: float

    @property
    def name(self):
        return f'mid{self.middle}_last_text{self.text_weight:g}_beta{self.beta:g}'


def select_layers(depth, middle):
    center = depth // 2
    return (center, depth) if middle == 1 else (center - 1, center, center + 1, depth)


def pool_caption(clip, tokens, recipes):
    import torch
    import torch.nn.functional as F

    text_model = clip.text_model
    ids = tokens['input_ids']
    output = text_model(input_ids=ids, attention_mask=tokens['attention_mask'], output_hidden_states=True)
    depth = len(text_model.encoder.layers)
    if len(output.hidden_states) != depth + 1:
        raise RuntimeError(f'Expected embedding state plus {depth} CLIP layer states.')
    eos = text_model.eos_token_id
    positions = ids.int().argmax(-1) if eos == 2 else ids.eq(eos).int().argmax(-1)
    batch = torch.arange(ids.shape[0], device=ids.device)
    embeddings = {}
    for middle in recipes:
        chosen = [output.hidden_states[index][batch, positions] for index in select_layers(depth, middle)]
        pooled = text_model.final_layer_norm(torch.stack(chosen).mean(0))
        embeddings[middle] = F.normalize(clip.text_projection(pooled).float(), dim=-1)
    return embeddings


def make_global_modules(base, ladder_loss):
    import torch

    extractor_class, _ = experiment.make_text_ladder(base, ladder_loss)

    class GlobalLoss(ladder_loss):
        def __init__(self, models, components, text, text_weight):
            super().__init__(models, components, text_features=text)
            self.text_weight = text_weight

        @torch.no_grad()
        def set_ground_truth(self, image):
            self.ground_truth[:] = [
                (1 - self.text_weight) * ladder.projected_global_local(model, image)[0] + self.text_weight * text
                for model, text in zip(self.extractors, self.text_features, strict=True)
            ]

        def __call__(self, features, _):
            values = torch.stack([
                self.global_term(i, target, features[i][None]).reshape(())
                for i, target in enumerate(self.ground_truth)
            ])
            current = values.detach()
            previous = self.previous_loss_list or list(current.unbind())
            weights = torch.softmax(current / (torch.stack(previous) + 1e-8), dim=0) * len(values)
            self.previous_loss_list = list(current.unbind())
            return (weights * values).sum()

    return extractor_class, GlobalLoss


def load_pairs(inputs, samples):
    import numpy as np
    from PIL import Image

    manifest = json.loads((inputs / 'manifest.json').read_text(encoding='utf-8'))['pairs']
    if tuple(row['pair_id'] for row in manifest) != tuple(range(samples)):
        raise ValueError(f'Expected {samples} ordered pairs with IDs from 0 to {samples - 1}.')
    pairs = {}
    for row in manifest:
        images = {}
        for role in ('source', 'target'):
            path = inputs / row[role]['file']
            if experiment.file_hash(path) != row[role]['sha256']:
                raise ValueError(f'Image hash mismatch for {path}')
            with Image.open(path) as image:
                images[role] = np.array(image.convert('RGB'))
        pairs[row['pair_id']] = {'images': images}
    return pairs, manifest


def sweep(args, pairs, bank, arms, osr):
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    import transformers

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = osr.DEVICE
    snapshots = ladder.prepare_snapshots(args.cache)
    base, classes = ladder.load_foa(experiment.FOA, snapshots)
    models = [classes[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
    measure = load_heldout(args.cache, device)
    _, ladder_loss = ladder.make_ladder_classes(base)
    extractor_class, global_loss = make_global_modules(base, ladder_loss)
    extractor = extractor_class(models, cluster_number=ladder.CLUSTER_NUMBER)
    components = ladder.arm_components('S2_fused_text')
    scales = osr.PA.SCALE_SETS[osr.SCALE_SET]
    embeddings = {key: {recipe: [] for recipe in RECIPES} for key in bank}
    with torch.no_grad():
        for model, repo in zip(models, CLIP_REPOS, strict=True):
            tokenizer = AutoTokenizer.from_pretrained(snapshots[repo], local_files_only=True)
            tokens = tokenizer(list(bank.values()), padding=True, truncation=True,
                               max_length=model.model.text_model.config.max_position_embeddings,
                               return_tensors='pt').to(device)
            representations = pool_caption(model.model, tokens, RECIPES)
            for i, key in enumerate(bank):
                for recipe in RECIPES:
                    embeddings[key][recipe].append(representations[recipe][i:i + 1])
    identity = dict(code=experiment.file_hash(Path(__file__)), inputs=experiment.file_hash(args.inputs / 'manifest.json'),
                    captions=experiment.file_hash(args.captions), torch=torch.__version__,
                    transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                    tf32=[torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32], seed=osr.SEED,
                    heldout=dict(repo=HELDOUT_REPO, revision=HELDOUT_REVISION, files=HELDOUT_FILES))

    def phase(variants, ids, steps, directory):
        rows = []
        for pid in ids:
            images = pairs[pid]['images']
            source = ladder.foa_tensor(images['source'], device)
            target = ladder.foa_tensor(images['target'], device)
            source_global = osr.osr_source_features(ladder, models, source)
            measured_source, measured_target = measure([Image.fromarray(images[role])
                                                         for role in ('source', 'target')])
            gains = osr.gain_schedule_for(ladder, osr.SEED, pid, steps, len(scales))
            for arm in variants:
                output = directory / f'{arm.name}_images'
                output.mkdir(parents=True, exist_ok=True)
                path = output / f'pair_{pid:04d}.png'
                receipt = path.with_suffix('.json')
                provenance = dict(identity=identity, arm=asdict(arm), steps=steps)
                if receipt.exists():
                    expected = dict(provenance, sha256=experiment.file_hash(path))
                    if json.loads(receipt.read_text()) != expected:
                        raise ValueError(f'Checkpoint identity mismatch for {path}.')
                else:
                    started = time.perf_counter()
                    text = embeddings[f'{pid:04d}/target'][arm.middle]
                    source_text = embeddings[f'{pid:04d}/source'][arm.middle]
                    direction = osr.text_aware_source_features(source_global, source_text, 1 - arm.text_weight)
                    losses = [global_loss(models, components, text, arm.text_weight) for _ in scales]
                    crops = osr.seeded_crops(ladder, pid, components, osr.SEED)

                    def on_step(step, objective, _global, _local, grad, _delta, **kwargs):
                        if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
                            raise FloatingPointError(f'Non-finite gradient for {arm.name}, pair {pid}, step {step}.')
                        if step % 100 == 0 or step == steps:
                            print(f'{directory.name} {arm.name} pair {pid:04d} step {step}/{steps}', flush=True)

                    adv, _, _ = osr.attack_photometric(
                        ladder, extractor, losses, None, [], source, target, *crops, pid,
                        components, scales, gains, steps, osr.V2.LAMBDA, on_step=on_step,
                        osr_beta=arm.beta, osr_source=direction,
                    )
                    linf, pixels = ladder.quantized_linf(adv, images['source'])
                    if linf > ladder.EPSILON or not torch.isfinite(adv).all():
                        raise ValueError(f'Invalid optimized image for {arm.name}, pair {pid}.')
                    temp = path.with_suffix('.tmp')
                    Image.fromarray(pixels).save(temp, format='PNG')
                    temp.replace(path)
                    experiment.write_json(receipt, dict(provenance, sha256=experiment.file_hash(path)))
                    print(f'saved {path.relative_to(args.out)} | {time.perf_counter() - started:.1f}s', flush=True)
                with Image.open(path) as image:
                    adv_feature, = measure([image.convert('RGB')])
                target_cos = float(F.cosine_similarity(adv_feature, measured_target, dim=0))
                source_cos = float(F.cosine_similarity(adv_feature, measured_source, dim=0))
                rows.append(dict(arm=arm.name, pair_id=pid, encoder=HELDOUT_REPO,
                                 target_cosine=target_cos, source_cosine=source_cos,
                                 success=target_cos > source_cos))
        scores = []
        for arm in variants:
            group = [row for row in rows if row['arm'] == arm.name]
            scores.append(dict(arm=arm.name, **asdict(arm), n=len(group),
                               asr=sum(row['success'] for row in group) / len(group),
                               mean_margin=sum(row['target_cosine'] - row['source_cosine'] for row in group) / len(group)))
        scores.sort(key=lambda x: (-x['asr'], -x['mean_margin'], x['arm']))
        experiment.write_json(directory / 'heldout_asr.json',
                              {'encoder': identity['heldout'], 'ranking': scores, 'pairs': rows})
        return scores

    screen_dir = args.out / 'screen'
    pair_ids = tuple(pairs)
    screen_ids = pair_ids[:args.screen_pairs]
    ranking = phase(arms, screen_ids, args.screen_steps, screen_dir)
    selected = [next(row['arm'] for row in ranking if row['middle'] == recipe) for recipe in RECIPES]
    finalists = [next(arm for arm in arms if arm.name == name) for name in selected]
    experiment.write_json(args.out / 'selection.json', dict(screen_pairs=list(screen_ids), screen_steps=args.screen_steps,
                          full_steps=args.steps, final_pairs=list(pair_ids), finalists=selected, ranking=ranking))
    print(f'Finalists: {", ".join(selected)}', flush=True)
    phase(finalists, pair_ids, args.steps, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--captions', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--text-weights', type=float, nargs='+', default=(0.2, 0.4, 0.6))
    parser.add_argument('--betas', type=float, nargs='+', default=(0.5, 1.0))
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--screen-pairs', type=int, default=3)
    parser.add_argument('--screen-steps', type=int, default=120)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--stage', choices=('bank', 'attack', 'captions', 'evaluate'), default='attack')
    args = parser.parse_args()
    if not (1 <= args.screen_pairs < args.samples and 1 <= args.screen_steps <= args.steps
            and all(0 <= w <= 1 for w in args.text_weights)
            and all(0 <= beta < float('inf') for beta in args.betas)):
        parser.error('Invalid screening size, steps, text weight, or beta.')
    arms = [Arm(*values) for values in product(RECIPES, sorted(set(args.text_weights)), sorted(set(args.betas)))]
    if len(set(arm.name for arm in arms)) != len(arms):
        parser.error('Text weights or betas produce duplicate configuration names.')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs, manifest = load_pairs(args.inputs, args.samples)
    if args.stage == 'bank':
        from h57_osrt_rebuild_n20 import caption_bank
        if args.captions.resolve() != args.out / 'llava_caption_bank.json':
            parser.error('Bank stage writes to llava_caption_bank.json in --out.')
        caption_bank(args.inputs, manifest, args.out)
        return
    bank_data = json.loads(args.captions.read_text(encoding='utf-8'))
    if bank_data['identity']['manifest_sha256'] != experiment.file_hash(args.inputs / 'manifest.json'):
        raise ValueError('Caption bank does not belong to the prepared image manifest.')
    bank = bank_data['rows']
    if set(bank) != {f'{pid:04d}/{role}' for pid in pairs for role in ('source', 'target')}:
        raise ValueError('Expected the shared caption bank with one caption per clean image.')
    if args.stage in ('captions', 'evaluate'):
        args.gemma_revision = experiment.MODELS['Gemma-3-4B'][1]
        selected = json.loads((args.out / 'selection.json').read_text())['finalists']
        experiment.evaluate(args, None, pairs, arms=selected, model_names=('InternVL3-8B', 'Qwen3-VL-8B'),
                            judge_model='gpt-4o-mini')
        return
    offline = {key: os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    import h57_osr_worker_v4 as osr
    for key, value in offline.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    experiment.write_json(args.out / 'pair_manifest.json', {'pairs': manifest})
    sweep(args, pairs, bank, arms, osr)


if __name__ == '__main__':
    main()
