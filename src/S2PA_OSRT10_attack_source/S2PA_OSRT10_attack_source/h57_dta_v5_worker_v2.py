"""DTA-v5 constructor worker v2 (admission h57_dta_v5_confirm_admission_v1, amendment_speed): F0 and DTA4A on dev100 IDs 20-59.

v2 change (speed amendment): --mode f0 reads no stage-0 files or variant bundles; F0 uses only the inputs and captions.

Adapted from the DTA-v4 worker (h57_dta_v4_worker_v1.py, sha 322483fc...). Changes from v4, and nothing else:
  - pairs are dev100 IDs 20-59 (V5_PAIRS) instead of the screen pairs 0-19;
  - --seed in {0, 1} sets the attack seed: ladder.SEED = 2023 + seed (seed 0 is the ladder's own SEED). The ladder's
    step_seed() reads that module global, so the per-step crop and aux streams depend on the seed and not on the arm.
    F0 and DTA4A with the same seed therefore share their crop streams;
  - --mode f0 runs the official FOA call (ladder.ladder_attack, the F0 branch of V2.attack), with no aux anchor;
  - the DTA4C (PCGrad) mode and the h57_dta_v4_attack_v1 module are removed; they are not part of DTA-v5.
--mode dta4a is the DTA-v4 DTA4A arm: pair p's four variants come from the stage-0 bundle of its selected strength
(h57_dta_v5_pair_strengths_v1.json), and the attack is V2.attack_dta2 with steps 300 and lambda .5.

run() is a copy of V2.run for these two arms. V2.run writes the literal 'DTA2' into receipt keys, run directories and
entries, so this copy writes DTA4A or F0 instead. An output directory is bound to one (mode, seed) pair.
"""
import argparse
import importlib.util
import inspect
import io
import json
import os
import pathlib
import random
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = 'h57_dta_v5_constructor_v1'
LABELS = {'dta4a': 'DTA4A', 'f0': 'F0'}
V5_PAIRS = tuple(range(20, 60))
SEED_BASE = 2023
SEEDS = (0, 1)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = _load(HERE / 'h57_dta_v2_worker_v1.py', 'h57_dta_v2_worker_for_v5')
PS = _load(HERE / 'h57_dta_v5_pair_strength_v1.py', 'h57_dta_v5_pair_strength_for_worker')
sha256 = V2.sha256


def refuse(message):
    raise SystemExit(f'refused: {message}')


def load_pair_strengths(path, stage0_path):
    """Accept the strength file only if the frozen rule gives exactly its contents from the pinned stage-0 file."""
    stage0_bytes = pathlib.Path(stage0_path).read_bytes()
    data = json.loads(pathlib.Path(path).read_text())
    assert data['source_sha256'] == sha256(stage0_bytes), 'strength file was built from another stage-0 file'
    assert data == PS.build(json.loads(stage0_bytes), sha256(stage0_bytes)), 'strength file differs from the frozen rule'
    return data


def match_bundles(paths, stage0, keys):
    """{key: path} for the stage-0 bundles named by keys, matched by file name. Refuses missing or extra files."""
    names = {stage0['bundles'][k]['name']: k for k in keys}
    matched = {names[pathlib.Path(p).name]: p for p in paths if pathlib.Path(p).name in names}
    assert len(matched) == len(paths) == len(keys), 'variant bundles must be exactly the stage-0 bundles for these keys'
    return {k: matched[k] for k in keys}


def check_pins(bundle_sha, stage0, keys):
    for k in keys:
        pin = stage0['bundles'][k]
        assert bundle_sha[pin['name']] == pin['sha256'], f'bundle {k} differs from its stage-0 pin'


def load_screen_dta4a(inputs, captions, bundles, strengths, pair_ids):
    """Each pair's variants come from its own strength's bundle. The bundles are loaded one at a time because V2's
    loader refuses a pair that appears in two bundles, so the rows are never merged."""
    by_key, shas = {}, {}
    for key, path in bundles.items():
        by_key[key], sha = V2.load_screen(inputs, captions, [path], pair_ids)
        shas.update(sha)
    pairs = {}
    for pid in pair_ids:
        own = by_key[strengths[pid]][pid]
        pairs[pid] = {'images': own['images'], 'target_caption': own['target_caption'],
                      'variants': own['variants'], 'fallbacks': own['fallbacks']}
    return pairs, shas


def load_screen_images(inputs, captions, pair_ids):
    """Source and target RGB224 images and the target caption for F0. The same hash and caption checks as V2.load_screen,
    with no variant bundle read: F0 does not use the variants (DTA-v5 speed amendment)."""
    import numpy as np
    from PIL import Image
    data = pathlib.Path(inputs).read_bytes()
    assert sha256(data) == V2.DEV100_ZIP_SHA256, 'dev100 inputs hash mismatch'
    bank_bytes = pathlib.Path(captions).read_bytes()
    assert sha256(bank_bytes) == V2.CAPTION_BANK_SHA256, 'caption bank hash mismatch'
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_bytes)['rows']}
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
            pairs[pid] = {'images': images, 'target_caption': caption['caption'], 'variants': [], 'fallbacks': []}
    return pairs


def attack_for_mode(args, ladder, extractor, loss, loss_aux, source, target, variants, pid, components, on_step):
    source_crop = ladder.SeededCrop(pid, 'adv', components['adv_crop'])
    target_crop = ladder.SeededCrop(pid, 'target', components['target_crop'])
    if args.mode == 'f0':
        adv = ladder.ladder_attack(extractor, loss, source, target, source_crop, target_crop, pid, components,
                                   steps=args.steps, on_step=on_step)
        return adv, source_crop, target_crop, None, None
    adv, choices, aux_trace = V2.attack_dta2(ladder, extractor, loss, loss_aux, source, target, variants,
                                             source_crop, target_crop, pid, components, lam=args.lam,
                                             steps=args.steps, on_step=on_step)
    return adv, source_crop, target_crop, choices, aux_trace


def run(args):
    import numpy as np
    import torch
    import torchvision
    stage0_bytes = pathlib.Path(args.stage0).read_bytes() if args.stage0 else None
    stage0 = json.loads(stage0_bytes) if stage0_bytes else None
    bundles = None
    strengths = None
    if args.mode == 'dta4a':
        bundles = match_bundles(args.variants, stage0, PS.KEYS)
        plan = load_pair_strengths(args.pair_strengths, args.stage0)
        strengths = {int(p): v['strength_key'] for p, v in plan['per_pair'].items()}
    ladder = V2.load_ladder(args.ladder_worker)
    assert ladder.SEED == SEED_BASE, 'ladder SEED differs from the frozen 2023'
    ladder.SEED = SEED_BASE + args.seed
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label = LABELS[args.mode]
    receipt_path = out / 'receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'schema': SCHEMA, 'status': 'running', 'mode': args.mode, 'arm_label': label, 'seed': args.seed,
        'ladder_seed': ladder.SEED, 'lambda': args.lam if args.mode == 'dta4a' else None, 'runs': {},
        'counts': {'attack_runs_complete': 0, 'attack_runs_failed': 0, 'surrogate_image_forward_rows': 0,
                   'surrogate_text_forward_rows': 0, 'backwards': 0, 'extra_autograd_calls': 0, 'heldout_rows': 0,
                   'victim_calls': 0, 'judge_calls': 0},
        'attempts': []}
    assert (receipt['mode'], receipt['seed']) == (args.mode, args.seed), 'out directory holds another mode or seed'
    receipt['attempts'].append({'started': time.time(), 'pid': os.getpid(), 'boot_id': ladder._boot_id(),
                                'steps': args.steps})

    def save():
        tmp = receipt_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(receipt_path)

    save()
    try:
        receipt['worker_sha256'] = sha256(pathlib.Path(__file__).read_bytes())
        receipt['v2_worker_sha256'] = sha256(pathlib.Path(V2.__file__).read_bytes())
        receipt['v1_worker_sha256'] = sha256(pathlib.Path(V2.V1.__file__).read_bytes())
        receipt['ladder_worker_sha256'] = V2.LADDER_WORKER_SHA256
        receipt['inputs_sha256'] = V2.DEV100_ZIP_SHA256
        receipt['stage0_sha256'] = sha256(stage0_bytes) if stage0_bytes else None
        receipt['versions'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                               'transformers': __import__('transformers').__version__, 'numpy': np.__version__}
        snapshots = ladder.prepare_snapshots(args.cache)
        Base, backbone_map = ladder.load_foa(args.foa_root, snapshots)
        from kmeans_pytorch import kmeans
        if 'iter_limit' not in inspect.signature(kmeans).parameters:
            raise RuntimeError('kmeans_pytorch without iter_limit; FOA baseline requires the pinned commit')
        receipt['versions']['kmeans_pytorch_file_sha256'] = sha256(pathlib.Path(inspect.getfile(kmeans)).read_bytes())
        device = 'cuda:0'
        torch.backends.cudnn.deterministic = True  # FOA set_environment
        torch.backends.cudnn.benchmark = False
        models = [backbone_map[name]().eval().to(device).requires_grad_(False) for name in ladder.BACKBONES]
        official_extractor = Base.EnsembleFeatureExtractor_ot(models, cluster_number=ladder.CLUSTER_NUMBER)
        if args.mode == 'dta4a':
            pairs, variants_sha = load_screen_dta4a(args.inputs, args.captions, bundles, strengths, args.pairs)
            receipt['pair_strengths'] = {str(p): strengths[p] for p in args.pairs}
            receipt['pair_strengths_sha256'] = sha256(pathlib.Path(args.pair_strengths).read_bytes())
            check_pins(variants_sha, stage0, PS.KEYS)
        else:
            pairs = load_screen_images(args.inputs, args.captions, args.pairs)
            variants_sha = {}
        receipt['variants_bundles_sha256'] = variants_sha
        save()
        components = ladder.arm_components('F0')
        for pid in args.pairs:
            data = pairs[pid]
            sid = f'{pid:04d}'
            key = f'{sid}/{label}'
            if receipt['runs'].get(key, {}).get('status') == 'complete':
                continue
            source = ladder.foa_tensor(data['images']['source'], device)
            target = ladder.foa_tensor(data['images']['target'], device)
            variant_tensors = [ladder.foa_tensor(v, device) for v in data['variants']] if args.mode == 'dta4a' else []
            run_dir = out / 'runs' / sid / label
            run_dir.mkdir(parents=True, exist_ok=True)
            entry = {'status': 'running', 'components': components, 'arm': label, 'seed': args.seed,
                     'started': time.time(), 'lambda': args.lam if args.mode == 'dta4a' else None,
                     'strength': strengths[pid] if strengths else None}
            receipt['runs'][key] = entry
            save()
            try:
                # Verbatim V2 seeding before each independent pair run; ladder.SEED carries the attack seed.
                random.seed(ladder.SEED)
                np.random.seed(ladder.SEED)
                torch.manual_seed(ladder.SEED)
                torch.cuda.manual_seed(ladder.SEED)
                os.environ['PYTHONHASHSEED'] = str(ladder.SEED)
                assert ladder.uses_official_loss(components)
                loss = Base.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=ladder.CLUSTER_NUMBER)
                loss_aux = Base.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=ladder.CLUSTER_NUMBER)
                entry['loss_class'] = 'official EnsembleFeatureLoss_OT_foa_attack'
                trace = []

                def on_step(step, objective, global_sim, local_sim, grad, delta):
                    receipt['counts']['surrogate_image_forward_rows'] += 4 * len(models)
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

                adv, source_crop, target_crop, choices, aux_trace = attack_for_mode(
                    args, ladder, official_extractor, loss, loss_aux, source, target, variant_tensors, pid,
                    components, on_step)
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
                if args.mode == 'dta4a':
                    (run_dir / 'aux_choices.json').write_text(json.dumps(choices) + '\n')
                    (run_dir / 'aux_trace.json').write_text(json.dumps(aux_trace, indent=2) + '\n')
                    extra = {'aux_choices_sha256': V2.choices_sha256(choices),
                             'aux_counts_k1_k4': [choices.count(i) for i in range(1, V2.K_VARIANTS + 1)],
                             'aux_schedule_matches_seed': choices == V2.aux_schedule(ladder, pid, args.steps),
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
            receipt['runs'].get(f'{p:04d}/{label}', {}).get('status') == 'complete'
            for p in args.pairs) and args.steps == ladder.STEPS else 'partial'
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
    p.add_argument('--mode', required=True, choices=sorted(LABELS))
    p.add_argument('--seed', type=int, required=True, choices=SEEDS)
    p.add_argument('--ladder-worker', required=True, help='frozen h57_foa_harness_ladder_worker_v1.py')
    p.add_argument('--foa-root', required=True)
    p.add_argument('--inputs', required=True, help='dev100_clean_inputs.zip')
    p.add_argument('--captions', required=True, help='eda_h57_llava_dev100_caption_bank.json')
    p.add_argument('--stage0', required=False, help='h57_dta_v3_stage0_v1.json (DTA-v5 stage-0 stats); pins every bundle')
    p.add_argument('--pair-strengths', help='dta4a only: h57_dta_v5_pair_strengths_v1.json')
    p.add_argument('--variants', nargs='+', required=False,
                   help='dta4a: the four stage-0 bundles; f0 takes none')
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--pairs', type=int, nargs='+', default=list(V5_PAIRS))
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--lam', type=float, default=V2.LAMBDA)
    p.add_argument('--zip', help='write the sealed constructor archive here after completion')
    args = p.parse_args(argv)
    if args.steps != 300:
        refuse('steps must be 300')
    if args.lam != V2.LAMBDA:
        refuse('lambda must be .5')
    if not set(args.pairs) <= set(V5_PAIRS):
        refuse('pairs must be dev100 IDs 20-59')
    if args.mode == 'dta4a':
        if args.pair_strengths is None or args.stage0 is None or not args.variants:
            refuse('dta4a needs --pair-strengths, --stage0 and --variants')
    elif args.pair_strengths is not None or args.stage0 is not None or args.variants:
        refuse('f0 needs no stage-0 files, variants or pair strengths')
    return args


def main(argv=None):
    run(parse(argv))


if __name__ == '__main__':
    main()
