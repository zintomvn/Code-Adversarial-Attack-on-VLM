"""DTA-v2 constructor v1 (admission h57_dta_v2_admission_v1, amendment h57_dta_v2_amendment_clip_only_v1).

Arms on the 20 screen pairs:
  F0     the ladder worker's F0 call, unchanged (ladder.ladder_attack).
  DTA2   L = L_FOA(x_adv, crop(T_real)) + LAMBDA * L_FOA(x_adv, crop(V_k)).
         The real target is the anchor on every step. V_k is an SD1.5 img2img variant of the target.
         Both anchors use that step's seeded target-crop rectangle (the crop is drawn and logged once by the
         ladder's SeededCrop for the real target and the same rectangle is applied to V_k), and both losses
         score the same adversarial features (shared view), so DTA2 adds one gradient-free target forward per
         surrogate per step.

k schedule (the exact mapping used): DTA-v1 drew anchor_index = Random(step_seed(pair, step, 'anchor')).randrange(5)
with 0 = real target. DTA-v2 never replaces the real target, so the auxiliary variant is
    k = 1 + Random(step_seed(pair, step, 'anchor')).randrange(4)     # k in {1, 2, 3, 4}
i.e. the same per-pair/per-step seeded stream (same purpose string, same seed derivation), uniform over the four
variants, independent of arm, of the crop stream and of the global numpy/torch streams.

RNG isolation: the aux anchor's k-means ground truth and its two loss calls run inside an isolated RNG context
(numpy, torch, cuda states saved, reseeded from purpose-'aux' seeds, restored). The real-anchor path therefore
consumes exactly the RNG it consumes in F0, so with lambda = 0 the loop is bit-identical to ladder_attack.

Each anchor has its own official FOA loss object (own dynamic-weight history), both called twice per step like the
ladder's single loss (global call, then adversarial-crop call). Only the three construction CLIPs are used; no
held-out encoder, victim or judge is loaded. Pure helpers import without torch for CPU contract tests.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import random
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
LAMBDA = 0.5
K_VARIANTS = 4
ARMS = ('F0', 'DTA2')
AUX_PURPOSE = 'anchor'          # same purpose string as DTA-v1's anchor stream
LADDER10 = (0, 1, 10, 11, 12, 13, 14, 15, 16, 17)
FRESH10 = (2, 3, 4, 5, 6, 7, 8, 9, 18, 19)
SCREEN20 = LADDER10 + FRESH10


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V1 = _load(HERE / 'h57_dta_stageA_worker_v1.py', 'h57_dta_v1_worker_for_v2')
sha256 = V1.sha256
load_ladder = V1.load_ladder
LADDER_WORKER_SHA256 = V1.LADDER_WORKER_SHA256
DEV100_ZIP_SHA256 = V1.DEV100_ZIP_SHA256
CAPTION_BANK_SHA256 = V1.CAPTION_BANK_SHA256


# ---------------------------------------------------------------- pure helpers

def aux_index(ladder, pair_id, step):
    """k in {1..4} for (pair, step). Same seeded stream as DTA-v1's anchor draw; see module docstring."""
    return 1 + random.Random(ladder.step_seed(pair_id, step, AUX_PURPOSE)).randrange(K_VARIANTS)


def aux_schedule(ladder, pair_id, steps=300):
    return [aux_index(ladder, pair_id, step) for step in range(steps)]


def aux_seeds(ladder, pair_id, step):
    """Isolated numpy/torch seeds for the auxiliary anchor's k-means and loss calls."""
    return ladder.step_seed(pair_id, step, 'auxnumpy') % (2 ** 32), ladder.step_seed(pair_id, step, 'auxtorch')


@contextlib.contextmanager
def isolated_rng(np_seed, torch_seed):
    """Run a block under its own numpy/torch(/cuda) RNG state and restore the caller's state afterwards."""
    import numpy as np
    import torch
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np.random.seed(np_seed)
    torch.manual_seed(torch_seed)
    try:
        yield
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def apply_logged_crop(image, rect):
    """Apply the rectangle the ladder's SeededCrop logged ([step, top, left, h, w]) with the same resize."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    _, top, left, h, w = rect
    return TF.resized_crop(image, top, left, h, w, [224, 224], InterpolationMode.BILINEAR, antialias=True)


def choices_sha256(choices):
    return V1.choices_sha256(choices)


def attack_dta2(ladder, extractor, loss_real, loss_aux, image_org, image_tgt, variants, source_crop, target_crop,
                pair_id, components, lam=LAMBDA, steps=300, alpha=None, epsilon=None, on_step=None):
    """ladder_attack body with the auxiliary variant anchor. Returns (adv, aux_choices, aux_trace).

    With lam == 0 the result is bit-identical to ladder.ladder_attack (tested): the auxiliary work runs in an
    isolated RNG context and never touches the real anchor's streams or crop log.
    """
    import numpy as np
    import torch
    alpha = ladder.ALPHA if alpha is None else alpha
    epsilon = ladder.EPSILON if epsilon is None else epsilon
    assert len(variants) == K_VARIANTS
    delta = torch.zeros_like(image_org, requires_grad=True)
    momentum = torch.zeros_like(image_org)
    decay = components['momentum']
    choices, aux_trace = [], []
    for epoch in range(steps):
        np_seed, torch_seed = ladder.rng_seeds(pair_id, epoch)
        np.random.seed(np_seed)
        torch.manual_seed(torch_seed)
        source_crop.step = target_crop.step = epoch
        k = aux_index(ladder, pair_id, epoch)
        choices.append(k)
        with torch.no_grad():
            loss_real.set_ground_truth(target_crop(image_tgt))          # logs the rectangle once
            rect = target_crop.log[-1] if components['target_crop'] else None
            aux_target = variants[k - 1] if rect is None else apply_logged_crop(variants[k - 1], rect)
            with isolated_rng(*aux_seeds(ladder, pair_id, epoch)):
                loss_aux.set_ground_truth(aux_target)
        adv_image = image_org + delta
        adv_features, adv_features_local = extractor(adv_image)
        global_real = loss_real(adv_features, adv_features_local)
        with isolated_rng(*aux_seeds(ladder, pair_id, epoch)):
            global_aux = loss_aux(adv_features, adv_features_local)
        local_sim = None
        aux_value = global_aux
        if components['adv_crop']:
            local_cropped = source_crop(adv_image)
            local_features, local_features_local = extractor(local_cropped)
            local_sim = loss_real(local_features, local_features_local)
            with isolated_rng(*aux_seeds(ladder, pair_id, epoch)):
                aux_value = loss_aux(local_features, local_features_local)
            objective = local_sim + lam * aux_value
        else:
            objective = global_real + lam * aux_value
        grad = torch.autograd.grad(objective, delta, create_graph=False)[0]
        if decay:
            momentum = momentum * decay + grad
            direction = momentum
        else:
            direction = grad
        delta.data = torch.clamp(delta + alpha * torch.sign(direction), min=-epsilon, max=epsilon)
        if (epoch + 1) in ladder.TRACE_STEPS or epoch + 1 == steps:
            aux_trace.append({'step': epoch + 1, 'aux_objective': float(aux_value.detach()), 'k': k})
        if on_step is not None:
            on_step(epoch + 1, objective, global_real, local_sim, grad, delta)
    adv_image = image_org + delta
    return torch.clamp(adv_image / 255.0, 0.0, 1.0), choices, aux_trace


def attack(ladder, arm, extractor, loss, loss_aux, source, target, variants, pair_id, components, steps,
           on_step=None, lam=LAMBDA):
    """One pair/arm attack. F0 is exactly the ladder's call; DTA2 uses attack_dta2.

    Returns (adv, source_crop, target_crop, aux_choices_or_None, aux_trace_or_None).
    """
    source_crop = ladder.SeededCrop(pair_id, 'adv', components['adv_crop'])
    target_crop = ladder.SeededCrop(pair_id, 'target', components['target_crop'])
    if arm == 'F0':
        adv = ladder.ladder_attack(extractor, loss, source, target, source_crop, target_crop, pair_id, components,
                                   steps=steps, on_step=on_step)
        return adv, source_crop, target_crop, None, None
    adv, choices, aux_trace = attack_dta2(ladder, extractor, loss, loss_aux, source, target, variants, source_crop,
                                          target_crop, pair_id, components, lam=lam, steps=steps, on_step=on_step)
    return adv, source_crop, target_crop, choices, aux_trace


# ------------------------------------------------------------------- runtime

def load_screen(path, bank_path, variants_paths, pair_ids=SCREEN20):
    """{pair: {images, target_caption, variants [4 RGB224], fallbacks}} after hash checks.

    variants_paths: one or more variant bundles (ladder10 reused by sha256, fresh10 newly generated); each pair
    must appear in exactly one bundle.
    """
    import numpy as np
    from PIL import Image
    data = pathlib.Path(path).read_bytes()
    assert sha256(data) == DEV100_ZIP_SHA256, 'dev100 inputs hash mismatch'
    bank_bytes = pathlib.Path(bank_path).read_bytes()
    assert sha256(bank_bytes) == CAPTION_BANK_SHA256, 'caption bank hash mismatch'
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_bytes)['rows']}
    vzips, vrows, bundle_sha = [], {}, {}
    for vp in variants_paths:
        vz = zipfile.ZipFile(vp)
        bundle_sha[pathlib.Path(vp).name] = sha256(pathlib.Path(vp).read_bytes())
        for r in json.loads(vz.read('manifest.json'))['rows']:
            assert r['pair_id'] not in vrows, f'pair {r["pair_id"]} in two variant bundles'
            vrows[r['pair_id']] = (vz, r)
        vzips.append(vz)
    pairs = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for pid in pair_ids:
            images = {}
            for role in ('source', 'target'):
                with Image.open(io.BytesIO(z.read(f'images/{role}/{pid:04d}.png'))) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                assert rgb.shape == (224, 224, 3)
                images[role] = rgb
            caption = bank[pid, 'target']
            assert caption['status'] == 'complete' and sha256(caption['caption'].encode()) == caption['caption_sha256']
            vz, row = vrows[pid]
            assert row['target_rgb_sha256'] == sha256(images['target'].tobytes()), f'variant manifest target drift {pid}'
            variants = []
            for entry in row['variants']:
                raw = vz.read(entry['member'])
                assert sha256(raw) == entry['png_sha256']
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                assert rgb.shape == (224, 224, 3) and sha256(rgb.tobytes()) == entry['rgb_sha256']
                variants.append(rgb)
            assert len(variants) == K_VARIANTS
            pairs[pid] = {'images': images, 'target_caption': caption['caption'], 'variants': variants,
                          'fallbacks': [e['safety_filtered_fallback'] for e in row['variants']]}
    return pairs, bundle_sha


def run(args):
    import inspect
    import numpy as np
    import torch
    import torchvision
    ladder = load_ladder(args.ladder_worker)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'schema': 'h57_dta_v2_constructor_v1', 'status': 'running', 'runs': {}, 'lambda': args.lam,
        'counts': {'attack_runs_complete': 0, 'attack_runs_failed': 0, 'surrogate_image_forward_rows': 0,
                   'surrogate_text_forward_rows': 0, 'backwards': 0, 'heldout_rows': 0,
                   'victim_calls': 0, 'judge_calls': 0},
        'attempts': []}
    receipt['attempts'].append({'started': time.time(), 'pid': os.getpid(), 'boot_id': ladder._boot_id(),
                                'steps': args.steps, 'smoke': args.steps != ladder.STEPS})

    def save():
        tmp = receipt_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(receipt_path)

    save()
    try:
        receipt['worker_sha256'] = sha256(pathlib.Path(__file__).read_bytes())
        receipt['v1_worker_sha256'] = sha256(pathlib.Path(V1.__file__).read_bytes())
        receipt['ladder_worker_sha256'] = LADDER_WORKER_SHA256
        receipt['inputs_sha256'] = DEV100_ZIP_SHA256
        receipt['versions'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                               'transformers': __import__('transformers').__version__, 'numpy': np.__version__}
        snapshots = ladder.prepare_snapshots(args.cache)
        Base, backbone_map = ladder.load_foa(args.foa_root, snapshots)
        from kmeans_pytorch import kmeans
        if 'iter_limit' not in inspect.signature(kmeans).parameters:
            raise RuntimeError('kmeans_pytorch without iter_limit; FOA baseline requires the pinned commit')
        import hashlib
        receipt['versions']['kmeans_pytorch_file_sha256'] = hashlib.sha256(
            pathlib.Path(inspect.getfile(kmeans)).read_bytes()).hexdigest()
        device = 'cuda:0'
        torch.backends.cudnn.deterministic = True  # FOA set_environment
        torch.backends.cudnn.benchmark = False
        models = [backbone_map[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
        official_extractor = Base.EnsembleFeatureExtractor_ot(models, cluster_number=ladder.CLUSTER_NUMBER)
        pairs, variants_sha = load_screen(args.inputs, args.captions, args.variants, args.pairs)
        receipt['variants_bundles_sha256'] = variants_sha
        save()
        components = ladder.arm_components('F0')
        for pid in args.pairs:
            data = pairs[pid]
            sid = f'{pid:04d}'
            source = ladder.foa_tensor(data['images']['source'], device)
            target = ladder.foa_tensor(data['images']['target'], device)
            variant_tensors = [ladder.foa_tensor(v, device) for v in data['variants']]
            for arm in args.arms:
                key = f'{sid}/{arm}'
                if receipt['runs'].get(key, {}).get('status') == 'complete':
                    continue
                run_dir = out / 'runs' / sid / arm
                run_dir.mkdir(parents=True, exist_ok=True)
                entry = {'status': 'running', 'components': components, 'arm': arm, 'started': time.time(),
                         'lambda': args.lam if arm == 'DTA2' else 0.0}
                receipt['runs'][key] = entry
                save()
                try:
                    # Verbatim ladder F0 path: set_environment(seed) before each independent pair/arm run.
                    random.seed(ladder.SEED)
                    np.random.seed(ladder.SEED)
                    torch.manual_seed(ladder.SEED)
                    torch.cuda.manual_seed(ladder.SEED)
                    os.environ['PYTHONHASHSEED'] = str(ladder.SEED)
                    assert ladder.uses_official_loss(components)
                    loss = Base.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=ladder.CLUSTER_NUMBER)
                    loss_aux = (Base.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=ladder.CLUSTER_NUMBER)
                                if arm == 'DTA2' else None)
                    entry['loss_class'] = 'official EnsembleFeatureLoss_OT_foa_attack'
                    trace = []
                    per_step_rows = (4 if arm == 'DTA2' else 3) * len(models)

                    def on_step(step, objective, global_sim, local_sim, grad, delta):
                        receipt['counts']['surrogate_image_forward_rows'] += per_step_rows
                        receipt['counts']['backwards'] += 1
                        if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
                            raise FloatingPointError(f'non-finite objective/gradient at step {step}')
                        if step in ladder.TRACE_STEPS or step == args.steps:
                            trace.append({'step': step, 'objective': float(objective.detach()),
                                          'global': float(global_sim.detach()),
                                          'local': None if local_sim is None else float(local_sim.detach()),
                                          'grad_abs_max': float(grad.abs().max()),
                                          'linf_internal': float(delta.detach().abs().max())})
                        if step % 25 == 0:
                            entry['step'] = step
                            save()

                    adv, source_crop, target_crop, choices, aux_trace = attack(
                        ladder, arm, official_extractor, loss, loss_aux, source, target, variant_tensors, pid,
                        components, args.steps, on_step=on_step, lam=args.lam)
                    assert torch.isfinite(adv).all()
                    linf, pixels = ladder.quantized_linf(adv, data['images']['source'])
                    assert linf <= ladder.EPSILON, f'L-inf {linf} > {ladder.EPSILON}'
                    png = run_dir / 'adversarial.png'
                    torchvision.utils.save_image(adv[0], png)  # FOA's own save path
                    from PIL import Image
                    saved = np.asarray(Image.open(png).convert('RGB'))
                    assert np.array_equal(saved, pixels), 'saved PNG differs from rounded tensor'
                    (run_dir / 'trace.json').write_text(json.dumps(trace, indent=2) + '\n')
                    crop_logs = {'adv': source_crop.log, 'target': target_crop.log}
                    (run_dir / 'crops.json').write_text(json.dumps(crop_logs) + '\n')
                    extra = {}
                    if choices is not None:
                        (run_dir / 'aux_choices.json').write_text(json.dumps(choices) + '\n')
                        (run_dir / 'aux_trace.json').write_text(json.dumps(aux_trace, indent=2) + '\n')
                        extra = {'aux_choices_sha256': choices_sha256(choices),
                                 'aux_counts_k1_k4': [choices.count(i) for i in range(1, K_VARIANTS + 1)],
                                 'aux_schedule_matches_seed': choices == aux_schedule(ladder, pid, args.steps),
                                 'aux_fallback_variants': data['fallbacks']}
                    entry.update(status='complete', finished=time.time(), steps=args.steps, linf_saved=linf,
                                 png_sha256=sha256(png.read_bytes()), rgb_sha256=sha256(saved.tobytes()),
                                 crop_log_sha256={k: sha256(json.dumps(v).encode()) if v else None
                                                  for k, v in crop_logs.items()},
                                 final_objective=trace[-1]['objective'] if trace else None, **extra)
                    receipt['counts']['attack_runs_complete'] += 1
                except BaseException as error:
                    entry.update(status='failed', error=repr(error), finished=time.time())
                    receipt['counts']['attack_runs_failed'] += 1
                    save()
                    raise
                save()
        receipt['status'] = 'complete' if all(
            receipt['runs'].get(f'{p:04d}/{a}', {}).get('status') == 'complete'
            for p in args.pairs for a in args.arms) and args.steps == ladder.STEPS else 'partial'
        save()
        if args.zip:
            ladder.package(out, pathlib.Path(args.zip))
    except BaseException as error:
        receipt['status'] = 'failed'
        receipt['error'] = repr(error)
        save()
        raise


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--ladder-worker', required=True, help='frozen h57_foa_harness_ladder_worker_v1.py')
    p.add_argument('--foa-root', required=True)
    p.add_argument('--inputs', required=True, help='dev100_clean_inputs.zip')
    p.add_argument('--captions', required=True, help='eda_h57_llava_dev100_caption_bank.json')
    p.add_argument('--variants', nargs='+', required=True, help='variant bundle(s) covering every pair')
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--pairs', type=int, nargs='+', default=list(SCREEN20))
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    p.add_argument('--steps', type=int, default=300, help='only for a labelled smoke run')
    p.add_argument('--lam', type=float, default=LAMBDA, help='fixed by the admission; smoke runs only')
    p.add_argument('--zip', help='write the sealed constructor archive here after completion')
    args = p.parse_args(argv)
    assert set(args.pairs) <= set(SCREEN20)
    if args.steps != 300 or args.lam != LAMBDA:
        assert 'smoke' in pathlib.Path(args.out).name, 'non-contract settings must write to a *smoke* directory'
    return args


if __name__ == '__main__':
    run(parse())
