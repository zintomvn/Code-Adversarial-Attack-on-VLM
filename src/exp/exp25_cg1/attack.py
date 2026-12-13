"""H-CG1 adapter over the unchanged historical Exp1 implementation.

Pixel coordinates are 0..255. No weights or model execution outside MoLab.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

BASE_ROOT = Path(__file__).resolve().parents[1] / 'exp1_osrt_no_ot'
sys.path.insert(0, str(BASE_ROOT))
spec = importlib.util.spec_from_file_location('cg1_base_attack', BASE_ROOT / 'attack.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
torch = base.torch
OPTIONS = None


def projected(delta, gradient, eta):
    # eta=0 MUST bypass projection: historical hidden coordinates need not be pixels.
    return delta.detach().clone() if eta == 0 else (delta.detach() - eta * gradient.sign()).clamp(-16, 16)


def lookahead(delta, model_gradients, query, arm, eta):
    total = sum(model_gradients)
    if arm in ('B', 'B_compute'):
        return total
    if arm == 'A':
        return (total + sum(query(projected(delta, total, eta), list(range(3))))) / 2
    result = torch.zeros_like(delta)
    for r in range(3):
        support = 1.5 * sum(g for m, g in enumerate(model_gradients) if m != r)
        shadow = projected(delta, support, 0 if arm == 'Z' else eta)
        result += support + 3 * query(shadow, [r])[0]
    return result / 6


def rng_state():
    import numpy as np
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    import numpy as np
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        torch.save(state, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    # fsync the directory as well on MoLab/Linux.
    if sys.platform == 'linux':
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


def attack_pair(models, source, target, text_target, source_fused, args, pair, directory):
    opt = OPTIONS
    ladder = base.historical()
    source_crop = ladder.SeededCrop(pair, 'adv', True)
    target_crop = ladder.SeededCrop(pair, 'target', True)
    checkpoint = directory / 'checkpoint.pt'
    delta = torch.zeros_like(source)
    histories = [None] * 5
    start, elapsed, counts = 0, 0., dict(encoder_forward=0, encoder_backward=0)
    identity = dict(fingerprint=args.fingerprint, release=opt.release, pair=pair, arm=opt.arm)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=source.device, weights_only=False)
        if state['identity'] != identity: raise ValueError('Resume identity/source/config mismatch')
        delta, histories = state['delta'], state['histories']
        start, elapsed, counts = state['step'], state['elapsed'], state['counts']
        restore_rng(state['rng'])
    trace = directory / 'trajectory.jsonl'
    # The unchanged Exp1 CLI archives interrupted traces before entering this hook.
    if start and not trace.exists():
        archived = sorted(directory.glob('interrupted_*.jsonl'))
        if archived: trace.write_bytes(archived[-1].read_bytes())
    # Checkpoint is authoritative; remove a row written after an interrupted commit.
    if trace.exists():
        rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
        trace.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['step'] <= start))
    began = time.perf_counter()
    with torch.no_grad():
        fixed = [base.unit(.6*m.image(target)[0]+.4*t) for m,t in zip(models,text_target)]
    # Startup reference encodes are reported separately from per-step compute.
    distance = state['distance'] if checkpoint.exists() else float('nan')
    for step in range(start, args.steps):
        if time.perf_counter()-began >= opt.max_runtime_seconds:
            raise RuntimeError('Runtime budget reached; checkpoint retained for explicit resume')
        source_crop.step = target_crop.step = step
        rng = random.Random(ladder.step_seed(pair, step, 'photo'))
        gains = [[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
        delta = delta.detach().requires_grad_(True)
        with torch.no_grad():
            target_view = target_crop(target)
            fused = [base.unit(.6*m.image(target_view)[0]+.4*t) for m,t in zip(models,text_target)]
            directions = [base.orthogonal_source(s,t,epsilon=1e-4) for s,t in zip(source_fused,fused)]
        counts['encoder_forward'] += 3
        panel, original = [], [torch.zeros_like(delta) for _ in models]
        baseline_arm = opt.arm in ('B', 'Z', 'B_compute')
        baseline_gradients = {name: torch.zeros_like(source) for name in ('G', 'O')}
        losses = dict(G=0.,O=0.)
        for v, scale in enumerate(base.SCALES):
            view = base.photo(source+delta,scale,gains[v])
            with torch.no_grad():
                rewards = [(m.image(view)[0]*t).sum() for m,t in zip(models,fused)]
                full_weights, histories[v] = base.model_weights(rewards,histories[v])
            cropped = source_crop(view)
            features = [m.image(cropped)[0] for m in models]
            rewards = [(f*t).sum() for f,t in zip(features,fused)]
            weights, histories[v] = base.model_weights(rewards,histories[v])
            if baseline_arm:
                # Preserve historical floating-point reduction before sign updates.
                loss_g = -sum(w*r for w,r in zip(weights,rewards))
                loss_o = sum((f*o).sum() for f,o in zip(features,directions))/3
                for name, loss in [('G', loss_g), ('O', loss_o)]:
                    baseline_gradients[name] += torch.autograd.grad(loss,delta,retain_graph=True)[0].detach()/5
                    losses[name] += float(loss.detach())/5
            else:
                for m in range(3):
                    g = -weights[m]*rewards[m]/5
                    o = (features[m]*directions[m]).sum()/15
                    original[m] += torch.autograd.grad(g+o,delta,retain_graph=True)[0].detach()
                    losses['G'] += float(g.detach()); losses['O'] += float(o.detach())
            panel.append(dict(scale=scale,gains=gains[v],weights=weights,full_weights=full_weights,
                              source_box=source_crop.log[-1],target_box=target_crop.log[-1]))
        counts['encoder_forward'] += 30
        counts['encoder_backward'] += 30 if baseline_arm else 15

        def query(shadow, indices):
            shadow = shadow.detach().requires_grad_(True)
            result = [torch.zeros_like(shadow) for _ in indices]
            for v, row in enumerate(panel):
                cropped = source_crop(base.photo(source+shadow,row['scale'],row['gains']))
                for j,m in enumerate(indices):
                    f = models[m].image(cropped)[0]
                    loss = (-row['weights'][m]*(f*fused[m]).sum() + (f*directions[m]).sum()/3)/5
                    result[j] += torch.autograd.grad(loss,shadow,retain_graph=j+1<len(indices))[0].detach()
                    counts['encoder_forward'] += 1; counts['encoder_backward'] += 1
            return result

        gradient = (baseline_gradients['G'] + baseline_gradients['O']) if baseline_arm else lookahead(delta,original,query,opt.arm,opt.eta_pixel)
        if not torch.isfinite(gradient).all(): raise FloatingPointError('Nonfinite CG1 gradient')
        delta = base.update(source,delta,gradient).detach()
        with torch.no_grad():
            distance = sum(float(1-(m.image(source+delta)[0]*t).sum()) for m,t in zip(models,fixed))/3
        counts['encoder_forward'] += 3
        row = dict(step=step+1,pair_id=pair,config_id=base.ARM,raw_losses=losses,views=panel,
                   fixed_distance_after=distance,gradient_total_l2=float(gradient.norm()),
                   linf_pixel=float(delta.abs().max()),counts=dict(counts),
                   elapsed_seconds=elapsed+time.perf_counter()-began)
        if baseline_arm:
            row['gradient_raw_l2'] = {k: float(g.norm()) for k,g in baseline_gradients.items()}
        with trace.open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
        save_checkpoint(checkpoint,dict(identity=identity,step=step+1,delta=delta,histories=histories,
                        panel=panel,rng=rng_state(),counts=dict(counts),elapsed=row['elapsed_seconds'],
                        distance=distance,
                        optimizer=dict(alpha_pixel=1,epsilon_pixel=16,eta_pixel=opt.eta_pixel,momentum=0)))
        print(json.dumps(dict(event='checkpoint',**row)),flush=True)
    return dict(steps=args.steps,elapsed_seconds=elapsed+time.perf_counter()-began,
                adv_sha256=base.save_image(source+delta,directory/'adv.png'),
                linf_pixel=float(delta.abs().max()),final_distance=distance,counts=counts)


def main():
    global OPTIONS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--arm',choices=('B','Z','A','M','B_compute'),required=True)
    parser.add_argument('--eta-pixel',type=float,default=1.)
    parser.add_argument('--max-runtime-seconds',type=float,required=True)
    parser.add_argument('--persistent-root',type=Path,required=True)
    OPTIONS, remaining = parser.parse_known_args()
    if OPTIONS.eta_pixel < 0 or OPTIONS.max_runtime_seconds <= 0: raise ValueError('Invalid budget/eta')
    output = Path(remaining[remaining.index('--output-dir')+1]).resolve()
    if not output.is_relative_to(OPTIONS.persistent_root.resolve()): raise ValueError('Output must be on declared persistent storage')
    roots = [BASE_ROOT, Path(__file__).parent]
    sources = {str(p.relative_to(root.parent)):base.sha(p.read_bytes()) for root in roots for p in root.rglob('*.py') if '__pycache__' not in p.parts}
    config = dict(arm=OPTIONS.arm,eta_pixel=OPTIONS.eta_pixel,sources=sources,base_input=base.INPUT_SHA,base_bank=base.BANK_SHA)
    OPTIONS.release = base.sha(json.dumps(config,sort_keys=True).encode())
    output.mkdir(parents=True,exist_ok=True)
    manifest = output/'cg1_release.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config: raise ValueError('Release/config mismatch')
    base.atomic_json(manifest,config)
    base.ARM = 'CG1_'+OPTIONS.arm
    base.attack_pair = attack_pair
    sys.argv = [sys.argv[0],*remaining]
    return base.main()


if __name__ == '__main__':
    raise SystemExit(main())
