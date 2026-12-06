"""Run unchanged historical LocalOT functions with explicit MPC200 input adapter.

Only selected function definitions are imported from the historical drivers:
their original machine-specific orchestration imports are never evaluated.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace


def functions(path, names, namespace):
    raw = path.read_text(encoding='utf8')
    tree = ast.parse(raw)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in definitions} != set(names):
        raise ValueError('Historical function allowlist missing')
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pairs', nargs='+', type=int, required=True)
    p.add_argument('--steps', type=int, choices=(3, 300), default=300)
    a = p.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').exists():
        raise RuntimeError('LocalOT pretrained execution is restricted to MoLab')
    import numpy as np
    import torch
    from PIL import Image
    code, cohort = a.root / 'code', a.root / 'cohort'
    frozen = code / 'baseline_osrt'
    spec = importlib.util.spec_from_file_location('mpc_local_ladder', code / 'exp1_osrt_no_ot/vendor/ladder.py')
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    pa = dict(random=random, GAIN_LO=.5, GAIN_HI=1.5, PHOTO_PURPOSE='photo')
    functions(frozen / 'h57_pa_worker_v1.py', ['gain_schedule_step', 'gain_schedule', 'photometric_copy',
                                            'share_ground_truth', 'apply_logged_crop'], pa)
    namespace = dict(random=random, PA=SimpleNamespace(**pa), OSR_EPS=1e-4)
    names = ['refuse', 'stream_purpose', 'rng_seeds_for', 'gain_schedule_for', 'seeded_crops',
             'osr_source_features', 'text_aware_source_features', 'osr_direction_and_dot',
             'plain_direction_and_dot', 'osr_mean_cosine', 'osr_penalised_objective', 'attack_photometric']
    functions(frozen / 'h57_osr_worker_v4.py', names, namespace)
    osr = SimpleNamespace(**namespace)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(2023); np.random.seed(2023); torch.manual_seed(2023); torch.cuda.manual_seed_all(2023)
    manifest = json.loads((cohort / 'manifest.json').read_text())
    bank_data = json.loads((cohort / 'llava_bank.json').read_text())
    if bank_data['identity']['model'] != 'llava-hf/llava-1.5-7b-hf':
        raise ValueError('Independent LLaVA bank required')
    bank = {(r['pair_id'], r['role']): r for r in bank_data['rows']}
    # Downloads are handled by prepare_models.py; this call now reads verified cached files.
    snapshots = ladder.prepare_snapshots(a.root / 'hf_cache')
    base, classes = ladder.load_foa(frozen / 'foa_ladder_src_v1/foa', snapshots)
    models = [classes[name]().eval().to('cuda:0').requires_grad_(False) for name in ladder.BACKBONES]
    extractor_class, loss_class = ladder.make_ladder_classes(base)
    extractor = extractor_class(models, cluster_number=10)
    components = ladder.arm_components('S2_fused_text')
    root = a.root / ('smoke/local_ot' if a.steps == 3 else 'attacks/local_ot')
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(cohort_sha256=manifest['input_zip_sha256'], steps=a.steps, seed=0,
                    ladder_seed=2023, local_weight=.2, beta=1.,
                    bank_sha256=hashlib.sha256((cohort/'llava_bank.json').read_bytes()).hexdigest(),
                    source_sha256={str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for directory in (frozen, code/'mpc200_comparison', code/'exp1_osrt_no_ot')
                                   for p in directory.rglob('*.py') if '__pycache__' not in p.parts})
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    index_path = root / 'attack_index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else dict(protocol=dict(
        identity, fingerprint=fingerprint), runs=[])
    if index['protocol']['fingerprint'] != fingerprint:
        raise ValueError('LocalOT identity mismatch')
    for pid in a.pairs:
        pair = manifest['rows'][pid]
        for role in ('source','target'):
            data=(cohort/pair['images'][role]['member']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=pair['images'][role]['sha256']:
                raise ValueError('Current LocalOT clean image changed')
        directory = root / f'{pid:04d}'
        directory.mkdir(exist_ok=True)
        receipt_path = directory / 'receipt.json'
        if receipt_path.exists():
            previous = json.loads(receipt_path.read_text())
            if previous.get('fingerprint') != fingerprint:
                raise ValueError('LocalOT saved receipt fingerprint mismatch')
            if previous.get('status') == 'complete':
                if hashlib.sha256((directory/'adv.png').read_bytes()).hexdigest() != previous['adv_sha256']:
                    raise ValueError('LocalOT completed PNG changed')
                if not any(row['pair_id'] == pid for row in index['runs']):
                    index['runs'].append(dict(config_id='LocalOT_MPC200',pair_id=pid,status='complete',
                        source_path=str(cohort/pair['images']['source']['member']),
                        target_path=str(cohort/pair['images']['target']['member']),
                        adversarial_path=str(directory/'adv.png'),receipt_path=str(receipt_path)))
                    temporary=index_path.with_suffix('.tmp');temporary.write_text(json.dumps(index,indent=2));temporary.replace(index_path)
                continue
        images, pixels = {}, {}
        for role in ('source', 'target'):
            with Image.open(cohort / pair['images'][role]['member']) as image:
                pixels[role] = np.asarray(image.convert('RGB')).copy()
            row = bank[pid, role]
            if (hashlib.sha256(pixels[role].tobytes()).hexdigest() != row['crop_rgb_sha256'] or
                    row['status'] != 'complete' or hashlib.sha256(row['caption'].encode()).hexdigest() != row['caption_sha256']):
                raise ValueError('LocalOT clean/bank identity mismatch')
            images[role] = torch.from_numpy(pixels[role]).permute(2,0,1).float()[None].cuda()
        text = ladder.text_features(models, snapshots, bank[pid,'target']['caption'], 'cuda:0')
        source_text = ladder.text_features(models, snapshots, bank[pid,'source']['caption'], 'cuda:0')
        source_features = osr.osr_source_features(ladder, models, images['source'])
        direction = osr.text_aware_source_features(source_features, source_text, .6)
        losses = [loss_class(models, components, text_features=text) for _ in range(5)]
        crops = osr.seeded_crops(ladder, pid, components, 0)
        gains = osr.gain_schedule_for(ladder, 0, pid, a.steps, 5)
        began = time.monotonic()
        trace = (directory/'trajectory.jsonl').open('w')
        def on_step(step, objective, global_value, local_value, grad, delta, **kw):
            if not torch.isfinite(grad).all() or not torch.isfinite(objective):
                raise FloatingPointError('Nonfinite historical LocalOT')
            row = dict(pair=pid, step=step, objective=float(objective), gradient_norm=float(grad.norm()),
                       linf_pixel=float(delta.abs().max()), elapsed_seconds=time.monotonic()-began)
            trace.write(json.dumps(row)+'\n'); trace.flush()
            if step % 10 == 0 or step == a.steps:
                print(json.dumps(dict(event='local_ot_step', **row)), flush=True)
        adv, _, _ = osr.attack_photometric(ladder, extractor, losses, None, [], images['source'], images['target'],
            *crops, pid, components, (.25,.5,1.,2.,4.), gains, a.steps, .5,
            on_step=on_step, osr_beta=1., osr_source=direction)
        trace.close()
        linf, output = ladder.quantized_linf(adv, pixels['source'])
        if linf > 16:
            raise ValueError('LocalOT image exceeded epsilon16')
        Image.fromarray(output).save(directory/'adv.png')
        adv_sha = hashlib.sha256((directory/'adv.png').read_bytes()).hexdigest()
        receipt = dict(status='complete', fingerprint=fingerprint, config_id='LocalOT_MPC200', pair_id=pid,
                       steps=a.steps, adv_sha256=adv_sha, linf_pixel=linf,
                       saved_image_sha256={**{r:pair['images'][r]['sha256'] for r in ('source','target')},
                                           'adversarial':adv_sha})
        temporary = receipt_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(receipt, indent=2)); temporary.replace(receipt_path)
        index['runs'].append(dict(config_id='LocalOT_MPC200', pair_id=pid, status='complete',
             source_path=str(cohort/pair['images']['source']['member']),
             target_path=str(cohort/pair['images']['target']['member']),
             adversarial_path=str(directory/'adv.png'), receipt_path=str(receipt_path)))
        temporary = index_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(index, indent=2)); temporary.replace(index_path)
        print(json.dumps(dict(event='pair_complete', config='LocalOT_MPC200',pair=pid, steps=a.steps)), flush=True)


if __name__ == '__main__':
    main()
