"""Exp19: E16 control (E19_a1_m0) plus step-size and momentum arms on the frozen OSRT path.

Design and decision rules: reports/exp19_step_momentum_20261211/DESIGN_vi.md.
Implementation contract: reports/exp19_step_momentum_20261211/IMPLEMENTATION_SPEC.md.
Research objective: test whether the optimiser (step size alpha in {1,2} and momentum mu in {0,0.9})
limits the E16 result. The loss, crops, photo views, caption inputs and epsilon=16 are unchanged.
The clean target caption is only the scoring reference used downstream; this script never judges.
"""
import argparse
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import torch  # noqa: E402
from core import unit, orthogonal_source, gradient_cosine  # noqa: E402
from models import load_surrogates, baseline  # noqa: E402

SCHEMA = 'exp19-step-momentum-v1'
ARM_SPECS = {
    'E19_a1_m0': dict(alpha=1.0, momentum=0.0, role='control'),
    'E19_a2_m0': dict(alpha=2.0, momentum=0.0, role='step'),
    'E19_a1_m09': dict(alpha=1.0, momentum=0.9, role='momentum'),
    'E19_a2_m09': dict(alpha=2.0, momentum=0.9, role='step+momentum'),
}
ARMS = tuple(ARM_SPECS)  # control first
CONTROL = 'E19_a1_m0'
DEV_PAIRS = (0, 10, 11, 12, 18)
SCALES = (.25, .5, 1., 2., 4.)
EPSILON = 16
PANEL_CROPS = 4
PANEL_SEED_BASE = 10_000
SHARP_RADII = (1, 2, 4)
SHARP_DRAWS = 4
EFF_WINDOW = 25
SAVE_STEPS = (100, 200)
CODE_FILES = ('attack.py', 'core.py', 'models.py', 'vendor/historical_ladder.py', 'vendor/ladder.py')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


@functools.lru_cache(maxsize=1)
def historical():
    import importlib.util
    spec = importlib.util.spec_from_file_location('historical_ladder', _HERE / 'vendor/historical_ladder.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_weights(rewards, previous=None):
    # Historical positive cosine objective, with the original +1e-8 denominator (copied from E16).
    import numpy as np
    now = [float(value.detach()) for value in rewards]
    old = now if previous is None else previous
    ratios = np.array([value / (prior + 1e-8) for value, prior in zip(now, old)])
    exponent = np.exp(ratios)
    weights = exponent / exponent.sum()
    weights *= 3
    if not bool(np.isfinite(weights).all()):
        raise FloatingPointError('Historical model weighting is nonfinite')
    return weights.tolist(), now


def photo(image, scale, gains):
    return (image * image.new_tensor(gains).reshape(1, 3, 1, 1) * scale).clamp(0, 255)


def e19_update(source, delta, gradient, momentum, alpha, mu):
    """One descent step. Returns (after, direction, new_momentum).

    mu == 0: direction = sign(g) (E16 when alpha == 1).
    mu > 0 : m = mu*m + g / mean(|g|); direction = sign(m). Pixels with g == 0 keep the old
             momentum sign and keep moving. The candidate is delta - alpha*direction; the
             projection is the E16 feasible-pixel projection (eps 16 and valid image domain).
    """
    if mu == 0:
        new_momentum = None
        direction = gradient.sign()
    else:
        previous = torch.zeros_like(gradient) if momentum is None else momentum
        scaled = gradient / gradient.abs().mean().clamp_min(1e-20)
        new_momentum = mu * previous + scaled
        direction = new_momentum.sign()
    candidate = delta - alpha * direction
    lower = torch.maximum(torch.full_like(delta, -EPSILON), -source)
    upper = torch.minimum(torch.full_like(delta, EPSILON), 255 - source)
    after = torch.maximum(lower, torch.minimum(upper, candidate))
    return after, direction, new_momentum


@functools.lru_cache(maxsize=4)
def region_masks(height=224, width=224):
    center = torch.zeros(height, width, dtype=torch.bool)
    center[56:168, 56:168] = True
    border = torch.ones(height, width, dtype=torch.bool)
    border[16:-16, 16:-16] = False
    corners = torch.zeros(height, width, dtype=torch.bool)
    for y, x in ((0, 0), (0, width - 16), (height - 16, 0), (height - 16, width - 16)):
        corners[y:y + 16, x:x + 16] = True
    return dict(center112=center, border16=border, corners16=corners)


def rms_on(tensor, mask=None):
    values = tensor if mask is None else tensor[..., mask]
    return float(values.pow(2).mean().sqrt())


def quantized_linf(source, delta):
    quant = (source + delta).add(.5).clamp(0, 255).floor()
    return float((quant - source).abs().max())


@torch.no_grad()
def panel_views(image, pair, ladder):
    from torchvision.transforms import functional as TF, InterpolationMode
    views = [image]
    for k in range(PANEL_CROPS):
        top, left, h, w = ladder.crop_rectangle(pair, PANEL_SEED_BASE + k, 'adv', 224, 224)
        views.append(TF.resized_crop(image, top, left, h, w, [224, 224], InterpolationMode.BILINEAR,
                                     antialias=True))
    return views


@torch.no_grad()
def panel_values(models, image, pair, ladder, fixed, panel_directions):
    """Frozen 5-view G/O panel. Uses no RNG stream of the optimiser and no histories."""
    views = panel_views(image, pair, ladder)
    g_terms, o_terms = [], []
    for view in views:
        features = [m.image(view)[0] for m in models]
        g_terms.append(sum(float((f * t).sum()) for f, t in zip(features, fixed)))
        o_terms.append(sum(float((f * d).sum()) for f, d in zip(features, panel_directions)) / len(models))
    panel_g = -sum(g_terms) / len(views)
    panel_o = sum(o_terms) / len(views)
    return dict(panel_G=panel_g, panel_O=panel_o, panel_total=panel_g + panel_o)


@torch.no_grad()
def sharpness(models, source, delta, pair, ladder, fixed, panel_directions):
    """Mean panel_total increase under +-r sign noise (private generator per draw)."""
    clean = panel_values(models, source + delta, pair, ladder, fixed, panel_directions)['panel_total']
    result = {}
    for radius in SHARP_RADII:
        gains = []
        for draw in range(SHARP_DRAWS):
            generator = torch.Generator().manual_seed(ladder.step_seed(pair, radius * 10 + draw, 'exp19_sharp'))
            bits = torch.randint(0, 2, tuple(delta.shape), generator=generator).to(delta.dtype) * 2 - 1
            noisy = (source + delta + radius * bits.to(delta.device)).clamp(0, 255)
            gains.append(panel_values(models, noisy, pair, ladder, fixed, panel_directions)['panel_total'] - clean)
        result[f'r{radius}'] = sum(gains) / len(gains)
    return result


def save_image(value, path):
    from PIL import Image
    pixels = value.detach().add(.5).clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return sha(path.read_bytes())


@torch.no_grad()
def single_text(model, text):
    inputs = model.tokenizer([text], padding=True, return_tensors='pt').to(model.device)
    output = model.model.get_text_features(**inputs)
    if hasattr(output, 'pooler_output'):
        output = output.pooler_output
    return unit(output)


def attack_pair(models, source, target, text_target, source_fused, args, pair, directory, arm):
    """Run one arm on one pair. Science is identical to E16 except the optimiser update."""
    if arm not in ARM_SPECS:
        raise ValueError(f'Unknown arm {arm}')
    spec = ARM_SPECS[arm]
    alpha, mu = spec['alpha'], spec['momentum']
    ladder = historical()
    source_crop = ladder.SeededCrop(pair, 'adv', True)
    target_crop = ladder.SeededCrop(pair, 'target', True)
    delta = torch.zeros_like(source, requires_grad=True)
    histories = [None] * len(SCALES)
    momentum = None
    previous_direction = previous_gradient = None
    deltas = deque([torch.zeros_like(source)], maxlen=EFF_WINDOW + 1)
    abs_steps = deque(maxlen=EFF_WINDOW)
    trace = directory / 'trajectory.jsonl'
    began = time.perf_counter()
    with torch.no_grad():
        fixed = [unit(.6 * m.image(target)[0] + .4 * t) for m, t in zip(models, text_target)]
    panel_directions = [orthogonal_source(s, t, epsilon=1e-4) for s, t in zip(source_fused, fixed)]
    saved = {}
    for step in range(args.steps):
        number = step + 1
        source_crop.step = target_crop.step = step
        rng = random.Random(ladder.step_seed(pair, step, 'photo'))
        gains = [[rng.uniform(.5, 1.5) for _ in range(3)] for _ in range(len(SCALES))]
        with torch.no_grad():
            target_view = target_crop(target)
            fused = [unit(.6 * m.image(target_view)[0] + .4 * t) for m, t in zip(models, text_target)]
            directions = [orthogonal_source(s, t, epsilon=1e-4) for s, t in zip(source_fused, fused)]
        gradients = {name: torch.zeros_like(source) for name in ('G', 'O')}
        totals = dict(G=0., O=0.)
        view_gradients = []
        crop_cosines = []
        for index, scale in enumerate(SCALES):
            view = photo(source + delta, scale, gains[index])
            # Full-photo forward first: it feeds the model-weight history, as in E16.
            with torch.no_grad():
                full_rewards = [(m.image(view)[0] * t).sum() for m, t in zip(models, fused)]
                _, histories[index] = model_weights(full_rewards, histories[index])
            cropped = source_crop(view)
            features = [m.image(cropped)[0] for m in models]
            rewards = [(f * t).sum() for f, t in zip(features, fused)]
            weights, histories[index] = model_weights(rewards, histories[index])
            loss_g = -sum(w * r for w, r in zip(weights, rewards))
            loss_o = sum((f * o).sum() for f, o in zip(features, directions)) / 3
            individual = {}
            for name, loss in (('G', loss_g), ('O', loss_o)):
                individual[name] = torch.autograd.grad(loss, delta, retain_graph=True)[0].detach() / 5
                gradients[name] += individual[name]
                totals[name] += float(loss.detach()) / 5
            view_gradients.append(individual['G'] + individual['O'])
            crop_cosines.append([float(r.detach()) for r in rewards])
        gradient = gradients['G'] + gradients['O']
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite update')
        with torch.no_grad():
            before = delta.detach().clone()
            after, direction, momentum = e19_update(source, before, gradient, momentum, alpha, mu)
            delta.copy_(after)
            distance = sum(float(1 - (m.image(source + delta)[0] * t).sum()) for m, t in zip(models, fixed)) / 3
            actual = after - before
            deltas.append(after.clone())
            abs_steps.append(actual.abs())
            masks = region_masks()
            if previous_direction is None:
                sign_flip = None
                cos_prev = None
            else:
                both = (direction != 0) & (previous_direction != 0)
                denominator = float(both.sum())
                sign_flip = (float(((direction != previous_direction) & both).sum()) / denominator
                             if denominator > 0 else None)
                cos_prev = gradient_cosine(gradient, previous_gradient)
            path_efficiency = None
            if number % EFF_WINDOW == 0 and len(deltas) == EFF_WINDOW + 1:
                numerator = float((after - deltas[0]).abs().mean())
                denominator = float(sum(abs_steps).mean())
                path_efficiency = numerator / denominator if denominator > 0 else None
            if number == 1 or number % 10 == 0:
                panel = panel_values(models, source + delta, pair, ladder, fixed, panel_directions)
            else:
                panel = dict(panel_G=None, panel_O=None, panel_total=None)
            if number in SAVE_STEPS:
                saved[f'adv_s{number}'] = save_image(source + delta, directory / f'adv_s{number}.png')
                saved[f'adv_s{number}_path'] = f'adv_s{number}.png'
            row = dict(
                pair_id=pair, config_id=arm, arm=arm, alpha=alpha, momentum=mu, step=number,
                fingerprint=args.fingerprint, elapsed_seconds=time.perf_counter() - began,
                raw_losses=totals, G=totals['G'], O=totals['O'],
                fixed_distance_after=distance, D=distance,
                grad_l2=dict(G=float(gradients['G'].norm()), O=float(gradients['O'].norm()),
                             total=float(gradient.norm())),
                cos_G_O=gradient_cosine(gradients['G'], gradients['O']),
                cos_prev=cos_prev,
                sign_flip_fraction=sign_flip,
                zero_grad_fraction=float((gradient == 0).float().mean()),
                updated_fraction=float((actual != 0).float().mean()),
                path_efficiency_25=path_efficiency,
                rms=rms_on(after),
                rms_center112=rms_on(after, masks['center112']),
                rms_border16=rms_on(after, masks['border16']),
                rms_corner16=rms_on(after, masks['corners16']),
                frac_ge15=float((after.abs() >= 15).float().mean()),
                linf=float(after.abs().max()),
                mean_crop_cosine_per_model=[sum(c[m] for c in crop_cosines) / len(crop_cosines)
                                            for m in range(len(models))],
                **panel)
            previous_direction = direction
            previous_gradient = gradient
        with trace.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
        if step == 0 or number % 10 == 0 or number == args.steps:
            print(json.dumps(dict(event='step', pair=pair, arm=arm, step=number, distance=distance,
                                  seconds=row['elapsed_seconds'])), flush=True)
    final = delta.detach()
    if not bool(((source + final) >= 0).all() and ((source + final) <= 255).all()):
        # E16 projection keeps the valid image domain; a violation here is a bug, not a result.
        raise FloatingPointError('Valid image domain violated')
    linf = float(final.abs().max())
    if linf > EPSILON + 1e-6:
        raise FloatingPointError('Epsilon violated')
    quant = quantized_linf(source, final)
    if quant > EPSILON:
        raise FloatingPointError(f'Quantized linf {quant} exceeds epsilon')
    sharp = sharpness(models, source, final, pair, ladder, fixed, panel_directions)
    final_sha = save_image(source + delta, directory / 'adv.png')
    return dict(steps=args.steps, elapsed_seconds=time.perf_counter() - began, adv_sha256=final_sha,
                linf_pixel=linf, quantized_linf=quant, final_distance=distance, sharpness=sharp,
                saved=saved, alpha=alpha, momentum=mu)


def load_inputs(input_dir, pairs):
    """Read inputs.json and images/ written by build_bundle.py; re-check every hash."""
    import io
    import numpy as np
    from PIL import Image
    document = json.loads((input_dir / 'inputs.json').read_bytes())
    if document.get('schema') != 'exp19-inputs-v1':
        raise ValueError('Unexpected inputs schema')
    rows = []
    for pid in pairs:
        entry = document['pairs'][str(pid)]
        images, captions, inputs = {}, {}, {}
        for role in ('source', 'target'):
            item = entry[role]
            data = (input_dir / item['png']).read_bytes()
            if sha(data) != item['png_sha256']:
                raise ValueError(f'PNG sha mismatch {pid}/{role}')
            with Image.open(io.BytesIO(data)) as image:
                rgb = np.asarray(image.convert('RGB')).copy()
            if rgb.shape != (224, 224, 3) or sha(rgb.tobytes()) != item['rgb_sha256']:
                raise ValueError(f'RGB sha mismatch {pid}/{role}')
            if sha(item['caption'].encode()) != item['caption_sha256']:
                raise ValueError(f'Caption sha mismatch {pid}/{role}')
            images[role] = torch.from_numpy(rgb).permute(2, 0, 1).float()[None]
            captions[role] = item['caption']
            inputs[role] = dict(member=item['member'], sha256=item['png_sha256'], rgb_sha256=item['rgb_sha256'])
        rows.append(dict(pair_id=pid, images=images, inputs=inputs, captions=captions))
    return rows, document


def resume_complete(directory, fingerprint):
    """True when the receipt is complete and adv.png matches it. Raises on a fingerprint change."""
    receipt_path = directory / 'receipt.json'
    if not receipt_path.exists():
        return False
    old = json.loads(receipt_path.read_bytes())
    if old.get('fingerprint') != fingerprint:
        raise ValueError(f'Pair fingerprint differs: {directory}')
    png = directory / 'adv.png'
    return bool(old.get('status') == 'complete' and png.exists() and sha(png.read_bytes()) == old.get('adv_sha256'))


def build_protocol(args, input_sha, root=_HERE):
    return dict(
        schema=SCHEMA,
        research_objective=('Test whether the optimiser (step size alpha in {1,2} and momentum mu in {0,0.9}) '
                            'limits the E16 OSRT result, with the E16 loss, crops, photo views and epsilon=16 unchanged.'),
        input_sha256=input_sha, steps=args.steps,  # pairs and arms are per-lane, kept in receipts only
        arm_specs=ARM_SPECS, epsilon_pixel=EPSILON, scales=list(SCALES), views=5,
        panel=dict(every=10, plus_step=1, crops=PANEL_CROPS, seed_base=PANEL_SEED_BASE),
        sharpness=dict(radii=list(SHARP_RADII), draws=SHARP_DRAWS, seed='step_seed(pair,r*10+d,exp19_sharp)'),
        path_efficiency_window=EFF_WINDOW, seed=2023, local_ot=False,
        code_sha256={name: sha((root / name).read_bytes()) for name in CODE_FILES},
        model_revisions={repo: spec[0] for repo, spec in baseline().CLIP_SNAPSHOTS.items()},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', type=int, default=list(DEV_PAIRS))
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--lane', default='main')
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    if args.steps not in (3, 300):
        raise ValueError('Only 3-step smoke or 300-step endpoint')
    if len(set(args.pairs)) != len(args.pairs) or not set(args.pairs) <= set(DEV_PAIRS):
        raise ValueError('Pairs must be unique members of 0,10,11,12,18')
    args.arms = [arm for arm in ARMS if arm in args.arms]  # control first, fixed order
    if sys.platform != 'linux' or not Path('/marimo').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Pretrained execution is restricted to MoLab (linux + /marimo + cuda)')
    rows, document = load_inputs(args.input_dir, args.pairs)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    protocol = build_protocol(args, document['input_zip_sha256'])
    args.fingerprint = protocol['fingerprint'] = sha(json.dumps(protocol, sort_keys=True).encode())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output_dir / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError('Output protocol differs')
    atomic_json(protocol_path, protocol)
    index_path = args.output_dir / f'attack_index_{args.lane}.json'
    index = dict(protocol_fingerprint=args.fingerprint, lane=args.lane, runs=[])
    models = load_surrogates(args.device, args.allow_downloads)
    for row in rows:
        pair = row['pair_id']
        source, target = (row['images'][r].to(args.device) for r in ('source', 'target'))
        clean = {}
        for role in ('source', 'target'):
            path = args.output_dir / 'clean' / role / f'{pair:04d}.png'
            clean[role] = dict(path=str(path.resolve()), sha256=save_image(row['images'][role], path))
        with torch.no_grad():
            text_target = [single_text(m, row['captions']['target']) for m in models]
            source_fused = [unit(.6 * m.image(source)[0] + .4 * single_text(m, row['captions']['source']))
                            for m in models]
        for arm in args.arms:
            directory = args.output_dir / arm / f'{pair:04d}'
            directory.mkdir(parents=True, exist_ok=True)
            receipt_path = directory / 'receipt.json'
            if resume_complete(directory, args.fingerprint):
                print(json.dumps(dict(event='skip', pair=pair, arm=arm)), flush=True)
            else:
                receipt = dict(status='running', fingerprint=args.fingerprint, arm=arm, pair_id=pair,
                               alpha=ARM_SPECS[arm]['alpha'], momentum=ARM_SPECS[arm]['momentum'],
                               steps=args.steps, inputs=row['inputs'], captions=row['captions'],
                               source_sha256=clean['source']['sha256'], target_sha256=clean['target']['sha256'])
                atomic_json(receipt_path, receipt)
                trace = directory / 'trajectory.jsonl'
                if trace.exists():
                    trace.rename(directory / f'interrupted_{time.time_ns()}.jsonl')
                result = attack_pair(models, source, target, text_target, source_fused, args, pair, directory, arm)
                receipt.update(result, status='complete')
                atomic_json(receipt_path, receipt)
                print(json.dumps(dict(event='pair_complete', pair=pair, arm=arm, adv_sha256=result['adv_sha256'])),
                      flush=True)
            index['runs'] = [r for r in index['runs'] if (r['pair_id'], r['arm']) != (pair, arm)]
            index['runs'].append(dict(arm=arm, pair_id=pair, receipt=str(receipt_path.resolve())))
            atomic_json(index_path, index)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
