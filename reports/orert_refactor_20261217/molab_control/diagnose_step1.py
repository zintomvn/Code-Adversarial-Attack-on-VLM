"""Optional S6 diagnostic: dump the intermediate tensors of step 1 of one pair, for the OLD Exp28/Exp27 ERT code and for the
NEW src/ORERT_Attack, to find the first quantity that differs. One process per code base (their module names collide).

Nothing in either code base is modified or monkeypatched: this script imports the code read-only and CALLS its public
functions in the order of the attack loop (the loop body of step 0 is repeated here, for the ERT arm only):

  old  : ert_launch.load_attack()/widen() -> attack.py, models.load_surrogates, surrogates26.wrap, attack.load_inputs
  new  : generate_adversarial_examples_ERT.get_args/build_clip_models, ERTAttack.*, ert_transport, utils loaders

Order of the dump: input images, per-model text anchors, per-model context (fixed target, fused source, entity structure),
step-1 target views, tbar/obar, views, features, G and O, transport plans, L_E and L_R, pixel gradients of G/O/L, the sign
update and D. Each item stores shape, sha256 of the float32 bytes, the norm and, up to 12000 elements, the values.
Input layout (new code only, `--layout`): the old loader hands over torch.from_numpy(rgb).permute(2, 0, 1).float()[None]
(strides (3, 1, 672, 3)); the DataLoader of the new code gives contiguous NCHW (150528, 50176, 224, 1). Default `exp27` calls the REAL
function generate_adversarial_examples_ERT.exp27_layout on the loader batch, i.e. exactly what run_attack does; `contiguous` is the
raw DataLoader batch and `channels_last` the torch.channels_last layout (150528, 1, 672, 3); both are kept as layout experiments
(MoLab S6, 18/12: they select other cuDNN kernels, they are not the code under test). `--code old` takes no `--layout`.
Step 1 also dumps the gradients of G, O and L at the views (step1.grad_x_g, grad_x_o, grad_x_l), so the convolution backward can be
told apart from the pull-back to the pixels (pixel_*).

`--fake` replaces the CLIP models by a tiny random CPU surrogate so that both call sequences can be exercised without any
weight (self test only; the numbers are meaningless).

Usage (cwd anything):
  python diagnose_step1.py --code old --code-dir <.../control/old_code> --inputs <.../control/inputs> --pair 0 --output d_old.json
  python diagnose_step1.py --code new --code-dir <.../src/ORERT_Attack> --pair 0 --output d_new.json [--layout contiguous|channels_last]
Compare:  python compare_control.py dumps --a d_old.json --b d_new.json --output cmp.json
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

VALUE_LIMIT = 12000


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--code', choices=('old', 'new'), required=True)
    parser.add_argument('--code-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, default=None, help='old code only: folder with inputs.json')
    parser.add_argument('--pair', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--layout', choices=('exp27', 'contiguous', 'channels_last'), default=None,
                        help='new code only: memory layout of the source and target tensors; default exp27 = '
                             'generate_adversarial_examples_ERT.exp27_layout (what run_attack does)')
    parser.add_argument('--allow-downloads', action='store_true')
    parser.add_argument('--fake', action='store_true', help='CPU self test with a random surrogate (no weights)')
    args = parser.parse_args(argv)
    if args.code == 'old' and args.inputs is None:
        parser.error('--inputs is required for --code old')
    if args.code == 'old' and args.layout is not None:
        parser.error('--layout applies to the new code only')
    if args.code == 'new' and args.layout is None:
        args.layout = 'exp27'
    if args.fake:
        args.device = 'cpu'
    args.code_dir, args.output = args.code_dir.resolve(), args.output.resolve()   # the new code path does os.chdir
    if args.inputs is not None:
        args.inputs = args.inputs.resolve()
    return args


# ----------------------------------------------------------------------------------------------- recording
class Recorder:
    def __init__(self):
        self.order, self.items, self.meta = [], {}, {}

    def add(self, name, value):
        import torch
        tensor = value.detach() if hasattr(value, 'detach') else torch.tensor(float(value))
        flat = tensor.float().cpu().contiguous()
        item = {'shape': list(flat.shape), 'dtype': str(tensor.dtype).replace('torch.', ''),
                'sha256': hashlib.sha256(flat.numpy().tobytes()).hexdigest(), 'norm': float(flat.double().norm())}
        if flat.numel() <= VALUE_LIMIT:
            item['values'] = flat.flatten().tolist()
        self.order.append(name)
        self.items[name] = item

    def add_list(self, name, values):
        for index, value in enumerate(values):
            self.add(f'{name}.{index}', value)


# ----------------------------------------------------------------------------------------------- fake surrogate
def make_fake_surrogates(count=3):
    import torch
    import torch.nn.functional as F
    from collections import namedtuple
    from torch import nn
    Encoded = namedtuple('Encoded', 'global_ full patches')

    def unit(v):
        return F.normalize(v.float(), dim=-1, eps=1e-8)

    class FakeSurrogate(nn.Module):
        def __init__(self, seed, width=24, dim=16):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.kernel = nn.Parameter(torch.randn(width, 3, 16, 16, generator=g) * 0.05, requires_grad=False)
            self.proj = nn.Parameter(torch.randn(width, dim, generator=g), requires_grad=False)
            self.dense_proj = nn.Parameter(torch.randn(width, dim, generator=g), requires_grad=False)
            self.dim, self.seed = dim, seed

        def _embed(self, text):
            seed = int(hashlib.sha256(f'{self.seed}|{text}'.encode()).hexdigest()[:8], 16)
            return unit(torch.randn(self.dim, generator=torch.Generator().manual_seed(seed)))

        def encode(self, pixels):
            x = pixels.clamp(0, 255) / 255 - 0.5
            tokens = F.conv2d(x, self.kernel, stride=16).flatten(2).transpose(1, 2)
            full = torch.tanh(torch.cat([tokens.mean(1, keepdim=True), tokens], 1) * 3)
            return Encoded(unit(full[:, 0] @ self.proj), full, full[:, 1:])

        @torch.no_grad()
        def dense(self, full):
            return unit(full @ self.dense_proj)[:, 1:]

        @torch.no_grad()
        def text(self, phrases):
            return torch.stack([self._embed(p) for p in phrases])

        @torch.no_grad()
        def single_text(self, caption):
            return self._embed(caption)

    return [FakeSurrogate(seed=11 + 7 * i) for i in range(count)]


# ----------------------------------------------------------------------------------------------- the two adapters
def run_old(args, rec):
    import torch
    sys.path.insert(0, str(args.code_dir))
    import ert_launch
    module = ert_launch.widen(ert_launch.load_attack(args.code_dir / 'attack.py'))
    T = module.T
    rows, document = module.load_inputs(args.inputs, [args.pair])
    graphs = module.load_graphs(args.code_dir / 'graphs.json')
    graph = graphs['pairs'][str(args.pair)]
    row = rows[0]
    if args.fake:
        models = make_fake_surrogates()   # already exposes encode/dense/text/single_text, so no wrap()
    else:
        models = module.wrap(module.load_surrogates(args.device, args.allow_downloads))
    source, target = (row['images'][r].to(args.device) for r in ('source', 'target'))
    rec.meta.update(source_strides=list(source.stride()), source_contiguous=source.is_contiguous(),
                    target_strides=list(target.stride()))
    rec.add('input.source', source)
    rec.add('input.target', target)
    with torch.no_grad():
        text = dict(target=[m.single_text(row['captions']['target']) for m in models],
                    source=[m.single_text(row['captions']['source']) for m in models],
                    entities=[m.text([f'a photo of {e}' for e in graph['entities']]) for m in models],
                    background=[module.unit(m.text(list(module.BACKGROUND_PROMPTS)).mean(0)) for m in models])
    rec.add_list('text.target', text['target'])
    rec.add_list('text.source', text['source'])
    rec.add_list('text.entities', text['entities'])
    rec.add_list('text.background', text['background'])
    context = module.prepare_context(models, source, target, text, args.pair, graph)
    rec.add_list('ctx.fixed', [c['fixed'] for c in context['models']])
    rec.add_list('ctx.source_fused', [c['source_fused'] for c in context['models']])
    rec.add_list('ctx.entity_centre', [c['entity'].centre for c in context['models']])
    rec.add_list('ctx.entity_z', [c['entity'].z for c in context['models']])
    rec.add_list('ctx.entity_q', [c['entity'].q for c in context['models']])
    count, pair, step = len(models), args.pair, 0
    delta = torch.zeros_like(source, requires_grad=True)
    rec.meta['delta_strides'] = list(delta.stride())
    with torch.no_grad():
        target_views = module.target_views(target, pair, step)
        rec.meta['target_views_strides'] = list(target_views.stride())
        rec.add('step1.target_views', target_views)
    tbar, obar = module.target_directions(models, context, target, pair, step)
    rec.add_list('step1.tbar', tbar)
    rec.add_list('step1.obar', obar)
    views = module.build_views(source, delta, pair, step)
    rec.meta['views_strides'] = list(views.stride())
    rec.add('step1.views', views)
    x = views.detach().requires_grad_(True)
    encoded = [m.encode(x) for m in models]
    features = [e.global_ for e in encoded]
    rec.add_list('step1.features', features)
    loss_g = -sum((f * t).sum(-1).mean() for f, t in zip(features, tbar))
    loss_o = sum((f * o).sum(-1).mean() for f, o in zip(features, obar)) / count
    rec.add('step1.G', loss_g)
    rec.add('step1.O', loss_o)
    inputs = [x] + [e.full for e in encoded]
    grad_x_g = torch.autograd.grad(loss_g, inputs, retain_graph=True)[0]
    grad_x_o = torch.autograd.grad(loss_o, inputs, retain_graph=True)[0]
    rec.add('step1.grad_x_g', grad_x_g)
    rec.add('step1.grad_x_o', grad_x_o)
    pixel_g = torch.autograd.grad(views, delta, grad_outputs=grad_x_g, retain_graph=True)[0]
    pixel_o = torch.autograd.grad(views, delta, grad_outputs=grad_x_o, retain_graph=True)[0]
    base = pixel_g + pixel_o
    rec.add('step1.pixel_g', pixel_g)
    rec.add('step1.pixel_o', pixel_o)
    a_detached = [T.unit(e.patches.detach() - context['models'][i]['entity'].centre) for i, e in enumerate(encoded)]
    rects = module.adv_rects(pair, step)
    plans = []
    for i in range(count):
        item = context['models'][i]
        positions = T.view_positions(T.patch_positions(item['side'], device=a_detached[i].device), rects)
        plans.append(T.solve_plan(a_detached[i], positions, item['entity'], patch_exponent=T.PATCH_EXPONENT_CERT,
                                  relation=True))
    rec.add_list('step1.plan', plans)
    a_grad = [T.unit(e.patches - context['models'][i]['entity'].centre) for i, e in enumerate(encoded)]
    nodes = [context['models'][i]['entity'] for i in range(count)]
    local_e = sum(T.local_energy(a_grad[i], nodes[i].z, plans[i].detach()).mean() for i in range(count)) / count
    local_r = sum(T.relation_loss(a_grad[i], nodes[i].z, plans[i].detach(), nodes[i].edges).mean()
                  for i in range(count)) / count
    rec.add('step1.L_E', local_e)
    rec.add('step1.L_R', local_r)
    local_total = local_e + T.LAMBDA_REL * local_r
    grad_x_l = torch.autograd.grad(local_total, x, retain_graph=True)[0]
    rec.add('step1.grad_x_l', grad_x_l)
    pixel_l = torch.autograd.grad(views, delta, grad_outputs=grad_x_l, retain_graph=True)[0]
    rec.add('step1.pixel_l', pixel_l)
    total = module.local_mix(base, pixel_l)
    with torch.no_grad():
        direction = torch.sign(total)
        after = module.project_update(source, delta.detach().clone(), direction)
        rec.add('step1.direction', direction)
        rec.add('step1.delta_after', after)
        rec.add('step1.D', module.distance_to_fixed(models, source + after, [c['fixed'] for c in context['models']]))


def run_new(args, rec):
    import torch
    import torch.utils.data
    sys.path.insert(0, str(args.code_dir))
    os.chdir(args.code_dir)
    import generate_adversarial_examples_ERT as gen
    import ERTAttack as A
    import ert_transport as T
    from utils import load_caption_bank, load_graphs
    options = gen.get_args(['--pair_start', str(args.pair), '--pair_end', str(args.pair + 1), '--steps', '3',
                            '--device', args.device] + (['--allow_downloads'] if args.allow_downloads else []))
    gen.set_seed(options.seed)
    pair = args.pair
    transform = gen.transforms.Compose([
        gen.transforms.Resize(options.input_res, interpolation=gen.torchvision.transforms.InterpolationMode.BICUBIC),
        gen.transforms.CenterCrop(options.input_res),
        gen.transforms.Lambda(lambda img: img.convert('RGB')), gen.transforms.Lambda(lambda img: gen.to_tensor(img))])
    loaded = []
    for path in (options.cle_data_path, options.tgt_data_path):
        dataset = gen.ImageFolderWithPaths(path, transform=transform, pair_ids=[pair])
        loaded.append(next(iter(torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)))[0])
    if args.layout == 'exp27':
        if not hasattr(gen, 'exp27_layout'):
            raise SystemExit('--layout exp27 needs generate_adversarial_examples_ERT.exp27_layout, which this code base does not '
                             'have; use --layout contiguous for a code base without it')
        source, target = (gen.exp27_layout(image).to(options.device) for image in loaded)
    else:
        source, target = (image.to(options.device) for image in loaded)
        if args.layout == 'channels_last':
            source = source.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)
    rec.meta.update(source_strides=list(source.stride()), source_contiguous=source.is_contiguous(), layout=args.layout,
                    target_strides=list(target.stride()))
    rec.add('input.source', source)
    rec.add('input.target', target)
    graph = load_graphs(options.graph_path)['pairs'][str(pair)]
    entry = load_caption_bank(options.caption_path)['pairs'][str(pair)]
    if args.fake:
        from surrogates import EnsembleFeatureExtractorORERT
        models = EnsembleFeatureExtractorORERT(make_fake_surrogates(), lam=options.lam)
    else:
        models, _ = gen.build_clip_models(options)
    text = A.build_text(models, dict(source=entry['source']['caption'], target=entry['target']['caption']), graph)
    rec.add_list('text.target', text['target'])
    rec.add_list('text.source', text['source'])
    rec.add_list('text.entities', text['entities'])
    rec.add_list('text.background', text['background'])
    context = A.prepare_context(models, source, target, text, pair, graph, options)
    rec.add_list('ctx.fixed', [c['fixed'] for c in context['models']])
    rec.add_list('ctx.source_fused', [c['source_fused'] for c in context['models']])
    rec.add_list('ctx.entity_centre', [c['entity'].centre for c in context['models']])
    rec.add_list('ctx.entity_z', [c['entity'].z for c in context['models']])
    rec.add_list('ctx.entity_q', [c['entity'].q for c in context['models']])
    count, step = len(models), 0
    delta = torch.zeros_like(source, requires_grad=True)
    rec.meta['delta_strides'] = list(delta.stride())
    with torch.no_grad():
        target_views = A.target_views(target, pair, step, options)
        rec.meta['target_views_strides'] = list(target_views.stride())
        rec.add('step1.target_views', target_views)
    tbar, obar = A.target_directions(models, context, target, pair, step, options)
    rec.add_list('step1.tbar', tbar)
    rec.add_list('step1.obar', obar)
    views = A.build_views(source, delta, pair, step, options)
    rec.meta['views_strides'] = list(views.stride())
    rec.add('step1.views', views)
    x = views.detach().requires_grad_(True)
    encoded = [m.encode(x) for m in models]
    features = [e.global_ for e in encoded]
    rec.add_list('step1.features', features)
    loss_g = -sum((f * t).sum(-1).mean() for f, t in zip(features, tbar))
    loss_o = sum((f * o).sum(-1).mean() for f, o in zip(features, obar)) / count
    rec.add('step1.G', loss_g)
    rec.add('step1.O', loss_o)
    grad_x_g = torch.autograd.grad(loss_g, x, retain_graph=True)[0]
    grad_x_o = torch.autograd.grad(loss_o, x, retain_graph=True)[0]
    rec.add('step1.grad_x_g', grad_x_g)
    rec.add('step1.grad_x_o', grad_x_o)
    pixel_g = torch.autograd.grad(views, delta, grad_outputs=grad_x_g, retain_graph=True)[0]
    pixel_o = torch.autograd.grad(views, delta, grad_outputs=grad_x_o, retain_graph=True)[0]
    base = pixel_g + pixel_o
    rec.add('step1.pixel_g', pixel_g)
    rec.add('step1.pixel_o', pixel_o)
    rects = A.adv_rects(pair, step, options)
    plans = []
    for i in range(count):
        item = context['models'][i]
        a_detached = T.unit(encoded[i].patches.detach() - item['entity'].centre)
        positions = T.view_positions(T.patch_positions(item['side'], device=a_detached.device), rects, options.input_res)
        plans.append(T.solve_plan(a_detached, positions, item['entity'], adv_relax=options.adv_relax,
                                  sinkhorn_eps=options.sinkhorn_eps, sinkhorn_iters=options.sinkhorn_iters,
                                  rel_cost=options.rel_cost, rel_rounds=options.rel_rounds))
    rec.add_list('step1.plan', plans)
    a_grad = [T.unit(e.patches - context['models'][i]['entity'].centre) for i, e in enumerate(encoded)]
    nodes = [context['models'][i]['entity'] for i in range(count)]
    local_e = sum(T.local_energy(a_grad[i], nodes[i].z, plans[i].detach()).mean() for i in range(count)) / count
    local_r = sum(T.relation_loss(a_grad[i], nodes[i].z, plans[i].detach(), nodes[i].edges).mean()
                  for i in range(count)) / count
    rec.add('step1.L_E', local_e)
    rec.add('step1.L_R', local_r)
    local_total = local_e + options.lambda_rel * local_r
    grad_x_l = torch.autograd.grad(local_total, x, retain_graph=True)[0]
    rec.add('step1.grad_x_l', grad_x_l)
    pixel_l = torch.autograd.grad(views, delta, grad_outputs=grad_x_l, retain_graph=True)[0]
    rec.add('step1.pixel_l', pixel_l)
    total = A.local_mix(base, pixel_l, options.rho)
    with torch.no_grad():
        direction = torch.sign(total)
        after = A.project_update(source, delta.detach().clone(), direction, options.epsilon, options.alpha)
        rec.add('step1.direction', direction)
        rec.add('step1.delta_after', after)
        rec.add('step1.D', A.distance_to_fixed(models, source + after, [c['fixed'] for c in context['models']]))


def tf32_flags(torch):
    return {'cudnn_allow_tf32': bool(torch.backends.cudnn.allow_tf32),
            'matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
            'float32_matmul_precision': torch.get_float32_matmul_precision()}


def main(argv=None):
    args = get_args(argv)
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rec = Recorder()
    rec.meta = {'code': args.code, 'pair': args.pair, 'fake': args.fake, 'layout': args.layout or 'old_loader', 'device': args.device,
                'torch': torch.__version__}
    rec.meta.update(tf32_flags(torch))                 # before the code under test is imported
    if torch.cuda.is_available() and not args.fake:
        rec.meta['gpu'] = torch.cuda.get_device_name(0)
    (run_old if args.code == 'old' else run_new)(args, rec)
    # again after the imported code has run: a flag that code under test sets at import or at run time shows as a difference
    after = tf32_flags(torch)
    rec.meta['tf32_after_run'] = after
    rec.meta['tf32_changed_by_code'] = any(rec.meta[key] != value for key, value in after.items())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'schema': 'orert-control-step1-dump-v1', 'meta': rec.meta, 'order': rec.order,
                                       'items': rec.items}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'dump': str(args.output), 'items': len(rec.order), 'meta': rec.meta}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
