"""Photometric-augmentation (PA) constructor v1 (admission h57_adv_photometric_aug_admission_v1).

Arms on the 20 screen pairs (dev100 IDs 0-19):
  F0  the ladder worker's official FOA call, unchanged (ladder.ladder_attack with one FOA loss object).
  PA  F0 with one change: the adversarial view is photometrically augmented before the FOA loss. Each step
      makes n copies of the current adversarial image x_adv = source + delta, one per intensity scale in the
      scale set (full5 = {0.25,0.5,1,2,4}; fallback3 = {0.5,1,2}, off by default, chosen before a run), with
      per-channel gains beta_c ~ U(0.5,1.5) from a per-pair/per-step seeded stream, and
          x' = clamp(scale * beta_c * x_adv, 0, 1)      (unit scale; computed here as clamp(..., 0, 255))
      The FOA loss is evaluated on each copy's global view and on the copy's adversarial crop, and the step's
      objective and gradient are the means over the copies. Target handling, crop rectangles, crop logs, the
      k-means RNG and the three construction surrogates are identical to F0. The saved output is the
      un-augmented adversarial image, exactly as in F0.

Each copy has its own FOA loss object, so every copy keeps its own dynamic-weight history (the global call
and the crop call within one copy share that history, as in F0). The target ground truth is computed once per
step, as in F0, and copied to the other copy objects. The gradient, as in F0, flows through the adversarial
crop term only.

This module optimizes with the three construction CLIPs only. It never loads a held-out encoder, a victim or a
judge. Pure helpers import without torch so the CPU contract tests can check them.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import random
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
SCALE_SETS = {'full5': (0.25, 0.5, 1.0, 2.0, 4.0), 'fallback3': (0.5, 1.0, 2.0)}
DEFAULT_SCALE_SET = 'full5'                  # fallback3 is only ever selected explicitly, before a run
GAIN_LO, GAIN_HI = 0.5, 1.5
PHOTO_PURPOSE = 'photo'
ARMS = ('F0', 'PA')
SCREEN20 = tuple(range(20))
N_LANES = 4


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V1 = _load(HERE / 'h57_dta_stageA_worker_v1.py', 'h57_dta_v1_worker_for_pa')
sha256 = V1.sha256
load_ladder = V1.load_ladder
LADDER_WORKER_SHA256 = V1.LADDER_WORKER_SHA256
DEV100_ZIP_SHA256 = V1.DEV100_ZIP_SHA256


# ---------------------------------------------------------------- pure helpers

def gain_schedule_step(ladder, pair_id, step, n_copies):
    """Per-copy (beta_R, beta_G, beta_B) for one pair/step. Copy-major, channel-minor draw order."""
    rng = random.Random(ladder.step_seed(pair_id, step, PHOTO_PURPOSE))
    return [tuple(rng.uniform(GAIN_LO, GAIN_HI) for _ in range(3)) for _ in range(n_copies)]


def gain_schedule(ladder, pair_id, steps, n_copies):
    return [gain_schedule_step(ladder, pair_id, step, n_copies) for step in range(steps)]


def schedule_sha256(ladder, pair_id, steps, n_copies):
    return sha256(json.dumps(gain_schedule(ladder, pair_id, steps, n_copies)).encode())


def photometric_copy(adv, scale, gains):
    """One photometric copy of a (1, 3, H, W) adversarial image on the 0-255 scale.

    Equal to clamp(scale * beta_c * x, 0, 1) on the unit scale (multiply both sides by 255). The clamp is applied
    to the copy only; the adversarial image itself is not modified.
    """
    import torch
    factor = torch.tensor([float(scale) * float(g) for g in gains], dtype=adv.dtype, device=adv.device)
    return torch.clamp(adv * factor.view(1, 3, 1, 1), 0.0, 255.0)


def share_ground_truth(source, targets):
    """Give the other copies' FOA loss objects the target ground truth computed once by the source object."""
    for dst in targets:
        dst.ground_truth.clear()
        dst.ground_truth.extend(source.ground_truth)
        dst.ground_truth_local.clear()
        dst.ground_truth_local.extend(source.ground_truth_local)


def check_scale_lock(out_dir, requested):
    """The scale set is chosen before a run and then fixed for that output directory."""
    path = pathlib.Path(out_dir) / 'receipt.json'
    if not path.exists():
        return
    recorded = json.loads(path.read_text())['scale_set']
    if recorded != requested:
        raise RuntimeError(f'{out_dir} was started with scale_set={recorded!r}; refusing {requested!r}')


def apply_logged_crop(image, rect):
    """Apply the rectangle SeededCrop logged ([step, top, left, h, w]) with the same resize."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    _, top, left, h, w = rect
    return TF.resized_crop(image, top, left, h, w, [224, 224], InterpolationMode.BILINEAR, antialias=True)


# ------------------------------------------------------------------- attacks

def attack_pa(ladder, extractor, losses, image_org, image_tgt, source_crop, target_crop, pair_id, components,
              scales, gains_by_step, steps=None, alpha=None, epsilon=None, on_step=None):
    """ladder_attack body with n photometric copies of the adversarial view, averaged.

    With scales == [1.0] and gains == (1, 1, 1) on every step, and an adversarial image inside [0, 255], the
    result is bit-identical to ladder.ladder_attack (tested). Returns the saved-form adversarial tensor.
    """
    import numpy as np
    import torch
    steps = ladder.STEPS if steps is None else steps
    alpha = ladder.ALPHA if alpha is None else alpha
    epsilon = ladder.EPSILON if epsilon is None else epsilon
    assert components == ladder.arm_components('F0'), 'PA changes only the photometric copies'
    assert components['adv_crop'] and components['momentum'] == 0.0
    n = len(scales)
    assert n >= 1 and len(losses) == n and len(gains_by_step) >= steps
    delta = torch.zeros_like(image_org, requires_grad=True)
    for epoch in range(steps):
        np_seed, torch_seed = ladder.rng_seeds(pair_id, epoch)
        np.random.seed(np_seed)
        torch.manual_seed(torch_seed)
        source_crop.step = target_crop.step = epoch
        with torch.no_grad():
            losses[0].set_ground_truth(target_crop(image_tgt))      # target path identical to F0
        share_ground_truth(losses[0], losses[1:])
        grad_sum = torch.zeros_like(image_org)
        local_values, global_values = [], []
        rect = None
        for s in range(n):
            view = photometric_copy(image_org + delta, scales[s], gains_by_step[epoch][s])
            features, features_local = extractor(view)
            global_values.append(losses[s](features, features_local).detach())
            del features, features_local
            if s == 0:
                local_view = source_crop(view)                       # draws and logs the step's rectangle
                rect = source_crop.log[-1]
            else:
                local_view = apply_logged_crop(view, rect)           # same rectangle for every copy
            local_features, local_features_local = extractor(local_view)
            local_value = losses[s](local_features, local_features_local)
            grad_sum = grad_sum + torch.autograd.grad(local_value, delta, create_graph=False)[0]
            local_values.append(local_value.detach())
            del local_features, local_features_local, local_value, view, local_view
        grad = grad_sum / n
        objective = torch.stack(local_values).mean()
        global_mean = torch.stack(global_values).mean()
        delta.data = torch.clamp(delta + alpha * torch.sign(grad), min=-epsilon, max=epsilon)
        if on_step is not None:
            on_step(epoch + 1, objective, global_mean, objective, grad, delta)
    adv_image = image_org + delta
    return torch.clamp(adv_image / 255.0, 0.0, 1.0)


def attack(ladder, arm, extractor, losses, source, target, pair_id, components, steps, scales, gains_by_step,
           on_step=None):
    """One pair/arm attack. F0 is exactly the ladder's call; PA uses attack_pa.

    Returns (adv, source_crop, target_crop).
    """
    source_crop = ladder.SeededCrop(pair_id, 'adv', components['adv_crop'])
    target_crop = ladder.SeededCrop(pair_id, 'target', components['target_crop'])
    if arm == 'F0':
        adv = ladder.ladder_attack(extractor, losses[0], source, target, source_crop, target_crop, pair_id,
                                   components, steps=steps, on_step=on_step)
        return adv, source_crop, target_crop
    adv = attack_pa(ladder, extractor, losses, source, target, source_crop, target_crop, pair_id, components,
                    scales, gains_by_step, steps=steps, on_step=on_step)
    return adv, source_crop, target_crop


# ------------------------------------------------------------------- runtime

def load_screen(path, pair_ids=SCREEN20):
    """{pair: {images: {source, target} RGB224}} from the dev100 inputs bundle, after the hash check."""
    import numpy as np
    from PIL import Image
    data = pathlib.Path(path).read_bytes()
    assert sha256(data) == DEV100_ZIP_SHA256, 'dev100 inputs hash mismatch'
    pairs = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for pid in pair_ids:
            images = {}
            for role in ('source', 'target'):
                with Image.open(io.BytesIO(z.read(f'images/{role}/{pid:04d}.png'))) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                assert rgb.shape == (224, 224, 3)
                images[role] = rgb
            pairs[pid] = {'images': images}
    return pairs


def package(out, destination):
    assert not destination.exists(), 'refusing to overwrite a sealed constructor archive'
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix != '.tmp':
                z.write(path, path.relative_to(out).as_posix())
        z.write(__file__, 'provenance/' + pathlib.Path(__file__).name)
        z.write(V1.__file__, 'provenance/' + pathlib.Path(V1.__file__).name)


def run(args):
    import inspect
    import numpy as np
    import torch
    import torchvision
    ladder = load_ladder(args.ladder_worker)
    out = pathlib.Path(args.out)
    check_scale_lock(out, args.scale_set)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'schema': 'h57_pa_constructor_v1', 'status': 'running', 'runs': {}, 'scale_set': args.scale_set,
        'scales': list(args.scales), 'gain_range': [GAIN_LO, GAIN_HI], 'steps_contract': ladder.STEPS,
        'counts': {'attack_runs_complete': 0, 'attack_runs_failed': 0, 'surrogate_image_forward_rows': 0,
                   'surrogate_text_forward_rows': 0, 'backwards': 0, 'heldout_rows': 0,
                   'victim_calls': 0, 'judge_calls': 0},
        'attempts': []}
    receipt['attempts'].append({'started': time.time(), 'pid': os.getpid(), 'boot_id': ladder._boot_id(),
                                'steps': args.steps, 'smoke': args.steps != ladder.STEPS,
                                'scale_set': args.scale_set})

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
        receipt['versions']['kmeans_pytorch_file_sha256'] = sha256(pathlib.Path(inspect.getfile(kmeans)).read_bytes())
        device = args.device
        receipt['device'] = device
        torch.backends.cudnn.deterministic = True  # FOA set_environment
        torch.backends.cudnn.benchmark = False
        models = [backbone_map[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
        official_extractor = Base.EnsembleFeatureExtractor_ot(models, cluster_number=ladder.CLUSTER_NUMBER)
        pairs = load_screen(args.inputs, args.pairs)
        save()
        n = len(args.scales)
        for pid in args.pairs:
            data = pairs[pid]
            sid = f'{pid:04d}'
            source = ladder.foa_tensor(data['images']['source'], device)
            target = ladder.foa_tensor(data['images']['target'], device)
            for arm in args.arms:
                key = f'{sid}/{arm}'
                if receipt['runs'].get(key, {}).get('status') == 'complete':
                    continue
                run_dir = out / 'runs' / sid / arm
                run_dir.mkdir(parents=True, exist_ok=True)
                components = ladder.arm_components('F0')
                copies = n if arm == 'PA' else 1
                entry = {'status': 'running', 'components': components, 'arm': arm, 'started': time.time(),
                         'scales': list(args.scales) if arm == 'PA' else None, 'copies_per_step': copies}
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
                    losses = [Base.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=ladder.CLUSTER_NUMBER)
                              for _ in range(copies)]
                    entry['loss_class'] = 'official EnsembleFeatureLoss_OT_foa_attack, one object per copy'
                    gains_by_step = None
                    if arm == 'PA':
                        gains_by_step = gain_schedule(ladder, pid, args.steps, n)
                        entry['gain_schedule_sha256'] = schedule_sha256(ladder, pid, args.steps, n)
                    trace = []
                    per_step_rows = (1 + 2 * copies) * len(models)   # target (no-grad) + global + crop per copy

                    def on_step(step, objective, global_sim, local_sim, grad, delta):
                        receipt['counts']['surrogate_image_forward_rows'] += per_step_rows
                        receipt['counts']['backwards'] += copies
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

                    adv, source_crop, target_crop = attack(
                        ladder, arm, official_extractor, losses, source, target, pid, components, args.steps,
                        args.scales, gains_by_step, on_step=on_step)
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
                    if gains_by_step is not None:
                        (run_dir / 'gains.json').write_text(json.dumps(gains_by_step) + '\n')
                        extra = {'gains_file_sha256': sha256((run_dir / 'gains.json').read_bytes())}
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
            package(out, pathlib.Path(args.zip))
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
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--pairs', type=int, nargs='+', default=list(SCREEN20))
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    p.add_argument('--scale-set', default=DEFAULT_SCALE_SET, choices=sorted(SCALE_SETS),
                   help='full5 is the admission; fallback3 must be chosen explicitly before the first run')
    p.add_argument('--steps', type=int, default=300, help='only for a labelled smoke run')
    p.add_argument('--device', default='cuda:0', help='the contract runs on cuda:0; cpu is for the smoke test only')
    p.add_argument('--zip', help='write the sealed constructor archive here after completion')
    args = p.parse_args(argv)
    assert set(args.pairs) <= set(SCREEN20)
    args.scales = SCALE_SETS[args.scale_set]
    if args.steps != 300 or args.device != 'cuda:0':
        assert 'smoke' in pathlib.Path(args.out).name, 'non-contract steps or device must write to a *smoke* directory'
    return args


if __name__ == '__main__':
    run(parse())
