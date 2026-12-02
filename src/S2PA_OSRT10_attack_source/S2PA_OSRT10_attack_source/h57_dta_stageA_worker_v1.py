"""Diffusion target augmentation (DTA) stage-A constructor v1
(admission h57_diffusion_target_augmentation_admission_v1).

Arms on dev100 pairs 0-99:
  F0  the ladder worker's F0 path (official FOA fgsm: seeded source+target RandomResizedCrop .5-.9,
      global cosine + 0.2 local OT, 300 steps, eps 16, alpha 1, fp32, batch 1).
  DTA F0 with exactly one change: at each step the image that enters the seeded target crop is drawn
      uniformly from {real target, V1..V4} by a per-pair/per-step seeded stream (purpose 'anchor')
      that is independent of the arm and of the crop and global RNG streams.

Everything else is the ladder worker's code, imported unmodified (hash-pinned): the seeded crop
rectangles, k-means RNG, loss classes, attack loop and save path. This module optimizes with the three
construction CLIPs only; it never loads a held-out encoder, a victim or a judge. Pure helpers import
without torch so CPU contract tests can check them.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import random
import sys
import time
import zipfile

LADDER_WORKER_SHA256 = 'aab6b01d1c3f2133a4f03915720fde573a4de7b29ba968ae3bf8471115ff57c0'
DEV100_ZIP_SHA256 = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
CAPTION_BANK_SHA256 = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'
PAIRS = tuple(range(100))
LADDER10 = (0, 1, 10, 11, 12, 13, 14, 15, 16, 17)
ARMS = ('F0', 'DTA')
K_VARIANTS = 4
VARIANT_SEEDS = (1, 2, 3, 4)
ANCHOR_PURPOSE = 'anchor'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_ladder(path):
    """Import the frozen ladder worker; refuse any other bytes."""
    data = pathlib.Path(path).read_bytes()
    assert sha256(data) == LADDER_WORKER_SHA256, 'ladder worker hash mismatch'
    spec = importlib.util.spec_from_file_location('h57_ladder_worker_frozen', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- pure helpers

def anchor_index(ladder, pair_id, step, n_anchors=K_VARIANTS + 1):
    """Index into [real target, V1..V4], uniform, seeded by (pair, step) only (shared across arms)."""
    rng = random.Random(ladder.step_seed(pair_id, step, ANCHOR_PURPOSE))
    return rng.randrange(n_anchors)


def anchor_schedule(ladder, pair_id, steps=300, n_anchors=K_VARIANTS + 1):
    return [anchor_index(ladder, pair_id, step, n_anchors) for step in range(steps)]


def arm_anchor_count(arm):
    return 1 if arm == 'F0' else K_VARIANTS + 1


class AnchorSwitch:
    """Replaces the target role's SeededCrop for DTA: choose the anchor, then apply the unchanged crop.

    ladder_attack sets .step on the crop object each step and then calls it with the real target;
    the wrapper forwards the step to the inner SeededCrop so crop rectangles are identical to F0's.
    """

    def __init__(self, ladder, inner, pair_id, anchors):
        assert len(anchors) == K_VARIANTS + 1
        self.ladder, self.inner, self.pair_id, self.anchors = ladder, inner, pair_id, list(anchors)
        self.choices = []

    @property
    def step(self):
        return self.inner.step

    @step.setter
    def step(self, value):
        self.inner.step = value

    @property
    def log(self):
        return self.inner.log

    def __call__(self, image):
        assert image is self.anchors[0], 'ladder_attack must pass the real target'
        index = anchor_index(self.ladder, self.pair_id, self.inner.step, len(self.anchors))
        self.choices.append(index)
        return self.inner(self.anchors[index])


def choices_sha256(choices):
    return sha256(json.dumps(list(choices)).encode())


def attack(ladder, arm, extractor, loss, source, target, variants, pair_id, components, steps, on_step=None):
    """One pair/arm attack. F0 is exactly the ladder's call; DTA only swaps in the anchor-choosing target crop."""
    source_crop = ladder.SeededCrop(pair_id, 'adv', components['adv_crop'])
    target_crop = ladder.SeededCrop(pair_id, 'target', components['target_crop'])
    switch = None
    if arm == 'DTA':
        switch = AnchorSwitch(ladder, target_crop, pair_id, [target] + list(variants))
        target_crop = switch
    adv = ladder.ladder_attack(extractor, loss, source, target, source_crop, target_crop, pair_id, components,
                               steps=steps, on_step=on_step)
    return adv, source_crop, target_crop, switch


# ------------------------------------------------------------------- runtime

def load_dev100(path, bank_path, variants_path, pair_ids=PAIRS):
    """Return {pair: {source, target (RGB224), caption, variants [4 RGB224], fallbacks}} after hash checks."""
    import numpy as np
    from PIL import Image
    data = pathlib.Path(path).read_bytes()
    assert sha256(data) == DEV100_ZIP_SHA256, 'dev100 inputs hash mismatch'
    bank_bytes = pathlib.Path(bank_path).read_bytes()
    assert sha256(bank_bytes) == CAPTION_BANK_SHA256, 'caption bank hash mismatch'
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_bytes)['rows']}
    variants_zip = zipfile.ZipFile(variants_path)
    vman = json.loads(variants_zip.read('manifest.json'))
    vrows = {r['pair_id']: r for r in vman['rows']}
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
            row = vrows[pid]
            assert row['target_rgb_sha256'] == sha256(images['target'].tobytes()), f'variant manifest target drift {pid}'
            variants = []
            for entry in row['variants']:
                raw = variants_zip.read(entry['member'])
                assert sha256(raw) == entry['png_sha256']
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                assert rgb.shape == (224, 224, 3) and sha256(rgb.tobytes()) == entry['rgb_sha256']
                variants.append(rgb)
            assert len(variants) == K_VARIANTS
            pairs[pid] = {'images': images, 'target_caption': caption['caption'], 'variants': variants,
                          'fallbacks': [e['safety_filtered_fallback'] for e in row['variants']]}
    return pairs, sha256(pathlib.Path(variants_path).read_bytes())


def run(args):
    import numpy as np
    import torch
    import torchvision
    ladder = load_ladder(args.ladder_worker)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'schema': 'h57_dta_stageA_constructor_v1', 'status': 'running', 'runs': {},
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
        receipt['ladder_worker_sha256'] = LADDER_WORKER_SHA256
        receipt['inputs_sha256'] = DEV100_ZIP_SHA256
        receipt['versions'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                               'transformers': __import__('transformers').__version__, 'numpy': np.__version__}
        snapshots = ladder.prepare_snapshots(args.cache)
        Base, backbone_map = ladder.load_foa(args.foa_root, snapshots)
        import inspect
        from kmeans_pytorch import kmeans
        if 'iter_limit' not in inspect.signature(kmeans).parameters:
            raise RuntimeError('kmeans_pytorch without iter_limit; FOA baseline requires the pinned commit')
        receipt['versions']['kmeans_pytorch_file_sha256'] = sha256(pathlib.Path(inspect.getfile(kmeans)).read_bytes())
        device = 'cuda:0'
        torch.backends.cudnn.deterministic = True  # FOA set_environment
        torch.backends.cudnn.benchmark = False
        models = [backbone_map[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
        official_extractor = Base.EnsembleFeatureExtractor_ot(models, cluster_number=ladder.CLUSTER_NUMBER)
        pairs, variants_sha = load_dev100(args.inputs, args.captions, args.variants, args.pairs)
        receipt['variants_bundle_sha256'] = variants_sha
        save()
        components = ladder.arm_components('F0')  # DTA has no component change: the anchor choice is the only one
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
                entry = {'status': 'running', 'components': components, 'arm': arm, 'started': time.time()}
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
                    entry['loss_class'] = 'official EnsembleFeatureLoss_OT_foa_attack'
                    trace = []

                    def on_step(step, objective, global_sim, local_sim, grad, delta):
                        rows = 3 * len(models) if components['adv_crop'] else 2 * len(models)
                        receipt['counts']['surrogate_image_forward_rows'] += rows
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

                    adv, source_crop, target_crop, switch = attack(
                        ladder, arm, official_extractor, loss, source, target, variant_tensors, pid, components,
                        args.steps, on_step=on_step)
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
                    if switch is not None:
                        (run_dir / 'anchors.json').write_text(json.dumps(switch.choices) + '\n')
                        extra = {'anchor_choices_sha256': choices_sha256(switch.choices),
                                 'anchor_counts': [switch.choices.count(i) for i in range(K_VARIANTS + 1)],
                                 'anchor_schedule_matches_seed': switch.choices == anchor_schedule(
                                     ladder, pid, args.steps)}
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
    p.add_argument('--variants', required=True, help='h57_dta_variants_bundle_v1.zip')
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--pairs', type=int, nargs='+', default=list(PAIRS))
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    p.add_argument('--steps', type=int, default=300, help='only for a labelled smoke run')
    p.add_argument('--zip', help='write the sealed constructor archive here after completion')
    args = p.parse_args(argv)
    assert set(args.pairs) <= set(PAIRS)
    if args.steps != 300:
        assert 'smoke' in pathlib.Path(args.out).name, 'non-contract step counts must write to a *smoke* directory'
    return args


if __name__ == '__main__':
    run(parse())
