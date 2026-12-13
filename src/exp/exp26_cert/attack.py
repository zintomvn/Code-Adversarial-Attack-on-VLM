"""Exp26 CERT: 10 spatial views, entity-relation local transport, first-order conflict cost (OSR-safe).

Design and rules: reports/exp26_cert_20261212/DESIGN_vi.md.
Implementation contract: reports/exp26_cert_20261212/IMPLEMENTATION_SPEC.md (binding).
Research objective: on the twenty FOA pairs 0 through 19, test whether 10 spatial views, entity-relation
transport and a first-order conflict cost optimise the loss and the gradient better than Exp16 (loss G+O with
the Exp16 photo and crop views, epsilon 16, feasible-pixel projection). The clean target caption is only a
scoring reference used downstream; this script never calls a caption model or a judge.

Arms (fixed order): E26A_10V (no local), E26B_10V_OT (balanced k-means nodes), E26C_10V_ERT (entity-relation
transport), E26D_10V_CERT (C plus the conflict penalty). Diagnostics never change delta, the RNG or the update.
"""
import argparse
import functools
import hashlib
import io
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
import torch.nn.functional as F  # noqa: E402
from core import unit, orthogonal_source, gradient_cosine  # noqa: E402
from models import load_surrogates, baseline  # noqa: E402
import transport as T  # noqa: E402
from surrogates26 import wrap  # noqa: E402

SCHEMA = 'exp26-cert-v1'
ARM_SPECS = {
    'E26A_10V': dict(local=None, role='10 views, no local term'),
    'E26B_10V_OT': dict(local='ot', role='balanced transport to k-means nodes, local L_E only'),
    'E26C_10V_ERT': dict(local='ert', role='entity-relation transport, L_E + 0.5 L_R'),
    'E26D_10V_CERT': dict(local='cert', role='C plus first-order conflict penalty in the transport cost'),
}
ARMS = tuple(ARM_SPECS)
DEV_PAIRS = tuple(range(20))
N_VIEWS = 10
SCALES = (.25, .5, 1., 2., 4.) * 2
EPSILON = 16
INPUT_RES = 224
PANEL_CROPS = 4
PANEL_SEED_BASE = 10_000
EFF_WINDOW = 25
SAVE_STEPS = (100, 200)
DIAG_EVERY = 10
PANEL_EVERY = 25
REFERENCE_STEPS = (1, 50, 100, 150, 200, 250, 300)
BACKGROUND_PROMPTS = ('a photo of something', 'a photo of the background', 'a blurry photo',
                      'a photo of a texture')
GRAPHS_NAME = 'graphs.json'
CODE_FILES = ('attack.py', 'transport.py', 'surrogates26.py', GRAPHS_NAME, 'core.py', 'models.py',
              'vendor/historical_ladder.py', 'vendor/ladder.py')
ROW_FIELDS = ('pair_id', 'arm', 'step', 'fingerprint', 'elapsed_seconds', 'G', 'O', 'L_E', 'L_R', 'L', 'D',
              'grad_l2', 'cos_GO', 'cos_GL', 'cos_OL', 'cos_baseL', 'cos_prev', 'sign_flip_fraction',
              'updated_fraction', 'zero_grad_fraction', 'path_efficiency_25', 'rms', 'frac_ge15', 'linf',
              'transport', 'er_panel', 'fixed_panel', 'views_diagnostic', 'crop_cosine_per_model')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


@functools.lru_cache(maxsize=1)
def ladder():
    """The Exp16 ladder module (step_seed, crop_rectangle), loaded from the vendored copy."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('exp26_historical_ladder', _HERE / 'vendor/historical_ladder.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_graphs(path=_HERE / GRAPHS_NAME):
    return json.loads(Path(path).read_text(encoding='utf-8'))


# ----------------------------------------------------------------------------------------- views and rectangles

def photo_gains(pair, step):
    """Ten views x three uniform gains. The first five views equal Exp16's draws (same stream, same order)."""
    rng = random.Random(ladder().step_seed(pair, step, 'photo'))
    return [[rng.uniform(.5, 1.5) for _ in range(3)] for _ in range(N_VIEWS)]


def adv_rects(pair, step):
    """View 0 equals Exp16's adversarial crop. Independent of the arm."""
    return [ladder().crop_rectangle(pair, step, 'adv' if v == 0 else f'adv_v{v}') for v in range(N_VIEWS)]


def target_rects(pair, step):
    return [ladder().crop_rectangle(pair, step, 'target' if v == 0 else f'target_v{v}') for v in range(N_VIEWS)]


def photo(image, scale, gains):
    return (image * image.new_tensor(gains).reshape(1, 3, 1, 1) * scale).clamp(0, 255)


def crop(image, rect):
    from torchvision.transforms import functional as TF, InterpolationMode
    top, left, h, w = rect
    return TF.resized_crop(image, top, left, h, w, [INPUT_RES, INPUT_RES], InterpolationMode.BILINEAR,
                           antialias=True)


def build_views(source, delta, pair, step):
    """[N_VIEWS, 3, 224, 224]; photo of source + delta first, then the crop, as in Exp16. Depends on pair and step."""
    gains = photo_gains(pair, step)
    rects = adv_rects(pair, step)
    return torch.cat([crop(photo(source + delta, SCALES[v], gains[v]), rects[v]) for v in range(N_VIEWS)], 0)


def target_views(target, pair, step):
    return torch.cat([crop(target, rect) for rect in target_rects(pair, step)], 0)


def coverage_fraction(rects):
    mask = torch.zeros(INPUT_RES, INPUT_RES, dtype=torch.bool)
    for top, left, h, w in rects:
        mask[top:top + h, left:left + w] = True
    return float(mask.float().mean())


def project_update(source, delta, direction):
    """Exp16 feasible-pixel projection with alpha 1: eps 16 and the valid image domain."""
    lower = torch.maximum(torch.full_like(delta, -EPSILON), -source)
    upper = torch.minimum(torch.full_like(delta, EPSILON), 255 - source)
    return torch.maximum(lower, torch.minimum(upper, delta - direction))


def quantized_linf(source, delta):
    quant = (source + delta).add(.5).clamp(0, 255).floor()
    return float((quant - source).abs().max())


def rms_on(tensor):
    return float(tensor.pow(2).mean().sqrt())


def save_image(value, path):
    from PIL import Image
    pixels = value.detach().add(.5).clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return sha(path.read_bytes())


# ----------------------------------------------------------------------------------------- per-pair context

def patch_side(model_tokens):
    side = math.isqrt(model_tokens)
    if side * side != model_tokens:
        raise ValueError(f'Patch count {model_tokens} is not a square grid')
    return side


@torch.no_grad()
def prepare_context(models, source, target, text, pair, graph):
    """Everything constant over the steps of one pair. models: Surrogate26 list.
    text: dict(target=[[D]], source=[[D]], entities=[[E, D]], background=[[D]]), one entry per model."""
    entities = graph['entities']
    edges = [tuple(e[:2]) for e in graph['edges']]
    context = dict(pair=pair, source=source, target=target, models=[], entities=entities, edges=edges,
                   text_target=text['target'])
    for index, model in enumerate(models):
        enc_target = model.encode(target)
        enc_source = model.encode(source)
        fixed = unit(.6 * enc_target.global_[0] + .4 * text['target'][index])
        source_fused = unit(.6 * enc_source.global_[0] + .4 * text['source'][index])
        directions = orthogonal_source(source_fused, fixed, epsilon=1e-4)
        dense = model.dense(enc_target.full)[0]
        tokens_target = enc_target.patches[0]
        tokens_source = enc_source.patches[0]
        side = patch_side(tokens_target.shape[0])
        entity = T.build_structure(tokens_target, tokens_source, dense, text['entities'][index],
                                   text['background'][index], side, edges)
        kmeans = T.build_kmeans_structure(tokens_target, tokens_source)
        context['models'].append(dict(fixed=fixed, source_fused=source_fused, directions=directions,
                                      entity=entity, kmeans=kmeans, side=side,
                                      pos_full=T.patch_positions(side, device=source.device)[None],
                                      dense=dense))
    return context


@torch.no_grad()
def target_directions(models, context, target, pair, step):
    """Per-step target and direction, shared by all views (no gradient)."""
    views = target_views(target, pair, step)
    tbar, obar = [], []
    for index, model in enumerate(models):
        features = model.encode(views).global_
        fused = unit(.6 * features + .4 * context['text_target'][index])
        target_vector = unit(fused.mean(0))
        tbar.append(target_vector)
        obar.append(orthogonal_source(context['models'][index]['source_fused'], target_vector, epsilon=1e-4))
    return tbar, obar


# ----------------------------------------------------------------------------------------- panels and diagnostics

@torch.no_grad()
def distance_to_fixed(models, image, fixed):
    """Exp16's fixed_distance_after on the full image, mean over the surrogates."""
    return sum(1 - float((m.encode(image).global_[0] * f).sum()) for m, f in zip(models, fixed)) / len(models)


@torch.no_grad()
def er_values(models, image, context):
    """Entity-relation panel on one full image, T as arm C (no conflict). Averaged over the surrogates."""
    entity_rows, edge_rows = [], []
    for index, model in enumerate(models):
        item = context['models'][index]
        structure = item['entity']
        a = T.unit(model.encode(image).patches - structure.centre)
        plan = T.solve_plan(a, item['pos_full'], structure, patch_exponent=T.PATCH_EXPONENT_CERT, relation=True)
        nodes, edges = T.entity_recovery_vectors(a, structure.z, plan, structure.edges, structure.entity_count)
        entity_rows.append(nodes[0])
        edge_rows.append(edges[0])
    return dict(entity_cos=[float(v) for v in torch.stack(entity_rows).mean(0)],
                edge_cos=[float(v) for v in torch.stack(edge_rows).mean(0)])


@torch.no_grad()
def write_er_references(models, context, row, input_dir, output_dir, fingerprint):
    """Save the identical source/target/Exp16 panel used by every arm of one pair."""
    import numpy as np
    from PIL import Image
    reference = row.get('reference')
    if not reference:
        raise ValueError(f"Missing Exp16 image reference for pair {row['pair_id']}")
    data = (input_dir / reference['png']).read_bytes()
    if sha(data) != reference['png_sha256']:
        raise ValueError('Exp16 reference image SHA mismatch')
    with Image.open(io.BytesIO(data)) as image:
        rgb = np.asarray(image.convert('RGB')).copy()
    if rgb.shape != (224, 224, 3):
        raise ValueError('Exp16 reference image must be RGB 224x224')
    exp16 = torch.from_numpy(rgb).permute(2, 0, 1).float()[None].to(context['source'].device)
    result = dict(pair_id=row['pair_id'], fingerprint=fingerprint,
                  exp16_png_sha256=reference['png_sha256'],
                  source=er_values(models, context['source'], context),
                  target=er_values(models, context['target'], context),
                  exp16=er_values(models, exp16, context))
    atomic_json(output_dir / 'er' / f"{row['pair_id']:04d}" / 'er_reference.json', result)
    return result


@torch.no_grad()
def fixed_panel(models, image, pair, context):
    """Frozen five views (full image plus four frozen crops), as Exp19's panel_values."""
    views = [image]
    for k in range(PANEL_CROPS):
        views.append(crop(image, ladder().crop_rectangle(pair, PANEL_SEED_BASE + k, 'adv', INPUT_RES, INPUT_RES)))
    g_terms, o_terms = [], []
    for view in views:
        features = [m.encode(view).global_[0] for m in models]
        g_terms.append(sum(float((f * t).sum()) for f, t in zip(features, [c['fixed'] for c in context['models']])))
        o_terms.append(sum(float((f * c['directions']).sum()) for f, c in zip(features, context['models']))
                       / len(models))
    panel_g = -sum(g_terms) / len(views)
    panel_o = sum(o_terms) / len(views)
    return dict(panel_G=panel_g, panel_O=panel_o, panel_total=panel_g + panel_o)


def local_mix(base, pixel_local):
    """g = gG + gO + RHO_LOCAL * ||gG + gO|| / ||gL|| * gL, so the local part has norm RHO_LOCAL * ||gG + gO||.
    A zero local gradient switches the local term off (the update is then gG + gO)."""
    norm_local = float(pixel_local.norm())
    if norm_local <= 0:
        return base
    return base + (T.RHO_LOCAL * float(base.norm()) / norm_local) * pixel_local


def per_view_pullbacks(views, delta, grad_views):
    """Pixel gradient of each view separately: [V, P]. Autograd only; no RNG."""
    pulled = []
    for v in range(grad_views.shape[0]):
        masked = torch.zeros_like(grad_views)
        masked[v] = grad_views[v]
        pulled.append(torch.autograd.grad(views, delta, grad_outputs=masked, retain_graph=True)[0].flatten())
    return torch.stack(pulled)


def view_diagnostics(pulled, rects):
    units = F.normalize(pulled, dim=1, eps=1e-12)
    gram = units @ units.T
    first, second = torch.triu_indices(pulled.shape[0], pulled.shape[0], offset=1)
    pairwise = gram[first, second]
    absolute = pulled.abs().sum()
    cancellation = 1.0 - float(pulled.sum(0).abs().sum() / absolute.clamp_min(1e-30))
    return dict(pairwise_cos_mean=float(pairwise.mean()), pairwise_cos_negative_fraction=float((pairwise < 0).float().mean()),
                coordinate_cancellation=cancellation, coverage_fraction=coverage_fraction(rects))


def save_grounding(path, target_uint8, entries, names, model_names):
    """Heatmap overlays: target image, then one column per entity; one row per surrogate."""
    from PIL import Image, ImageDraw
    rows, columns = len(entries), len(names) + 1
    canvas = Image.new('RGB', (224 * columns, 224 * rows + 18), (255, 255, 255))
    base = Image.fromarray(target_uint8)
    draw = ImageDraw.Draw(canvas)
    for index, name in enumerate(names):
        draw.text((224 * (index + 1) + 4, 4), name[:40], fill=(0, 0, 0))
    for row, (entry, model_name) in enumerate(zip(entries, model_names)):
        top = 18 + row * 224
        canvas.paste(base, (0, top))
        draw.text((4, top + 4), model_name[-24:], fill=(0, 0, 0))
        for e in range(len(names)):
            heat = entry['weights'][:, e].reshape(entry['side'], entry['side']).float().cpu()
            heat = (heat / heat.max().clamp_min(1e-12)).numpy()
            channel = Image.fromarray((heat * 255).astype('uint8')).resize((224, 224), Image.BILINEAR)
            zero = Image.new('L', (224, 224), 0)
            overlay = Image.merge('RGB', (channel, zero, zero))
            canvas.paste(Image.blend(base, overlay, 0.5), (224 * (e + 1), top))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return sha(path.read_bytes())


# ----------------------------------------------------------------------------------------- one arm on one pair

def transport_for_arm(kind, models, context, a_detached, pair, step, h_g, h_o):
    """Plans T per surrogate, plus transport logs. kind: 'ot' | 'ert' | 'cert'. h_g, h_o: detached [V, N, d]."""
    rects = adv_rects(pair, step)
    plans, nodes, logs = [], [], dict(entropy=[], conflict_mass_G=[], conflict_mass_O=[], h_norm_G=[], h_norm_O=[])
    for index, model in enumerate(models):
        item = context['models'][index]
        structure = item['kmeans'] if kind == 'ot' else item['entity']
        base_positions = T.patch_positions(item['side'], device=a_detached[index].device)
        positions = T.view_positions(base_positions, rects)
        a = a_detached[index]
        kappa_g = T.kappa_matrix(a, structure.z, h_g[index])   # logging, and the conflict penalty in arm D
        kappa_o = T.kappa_matrix(a, structure.z, h_o[index])
        conflict = T.conflict_penalty(kappa_g, kappa_o) if kind == 'cert' else None
        if kind == 'ot':
            plan = T.solve_plan(a, positions, structure, patch_exponent=T.PATCH_EXPONENT_BALANCED, relation=False)
        else:
            plan = T.solve_plan(a, positions, structure, patch_exponent=T.PATCH_EXPONENT_CERT, relation=True,
                                conflict=conflict)
        plans.append(plan)
        nodes.append(structure)
        logs['entropy'].append(float(T.plan_entropy(plan).mean()))
        logs['conflict_mass_G'].append(float(T.conflict_mass(plan, kappa_g).mean()))
        logs['conflict_mass_O'].append(float(T.conflict_mass(plan, kappa_o).mean()))
        logs['h_norm_G'].append(float(h_g[index].norm(dim=-1).mean()))
        logs['h_norm_O'].append(float(h_o[index].norm(dim=-1).mean()))
    summary = {key: sum(values) / len(values) for key, values in logs.items()}
    summary['per_model'] = {key: values for key, values in logs.items()}
    return plans, nodes, summary


def attack_pair(models, context, args, pair, directory, arm):
    """Run one arm on one pair. Returns the result dict; writes trajectory.jsonl, adv images via the caller."""
    if arm not in ARM_SPECS:
        raise ValueError(f'Unknown arm {arm}')
    kind = ARM_SPECS[arm]['local']
    diagnostics = bool(getattr(args, 'diagnostics', True))
    source, target = context['source'], context['target']
    edges = context['edges']
    delta = torch.zeros_like(source, requires_grad=True)
    trace = directory / 'trajectory.jsonl'
    deltas = deque([torch.zeros_like(source)], maxlen=EFF_WINDOW + 1)
    abs_steps = deque(maxlen=EFF_WINDOW)
    previous_direction = previous_total = None
    began = time.perf_counter()
    saved = {}
    count = len(models)
    for step in range(args.steps):
        number = step + 1
        tbar, obar = target_directions(models, context, target, pair, step)
        views = build_views(source, delta, pair, step)
        x = views.detach().requires_grad_(True)
        encoded = [m.encode(x) for m in models]
        features = [e.global_ for e in encoded]
        loss_g = -sum((f * t).sum(-1).mean() for f, t in zip(features, tbar))
        loss_o = sum((f * o).sum(-1).mean() for f, o in zip(features, obar)) / count
        inputs = [x] + ([e.full for e in encoded] if kind is not None else [])
        grads_g = torch.autograd.grad(loss_g, inputs, retain_graph=True)
        grads_o = torch.autograd.grad(loss_o, inputs, retain_graph=True)
        grad_x_g, grad_x_o = grads_g[0], grads_o[0]
        if not (torch.isfinite(grad_x_g).all() and torch.isfinite(grad_x_o).all()):
            raise FloatingPointError('Nonfinite gradient in the base loss')
        h_g = [g[:, 1:].detach() for g in grads_g[1:]] if kind is not None else None
        h_o = [g[:, 1:].detach() for g in grads_o[1:]] if kind is not None else None
        pixel_g = torch.autograd.grad(views, delta, grad_outputs=grad_x_g, retain_graph=True)[0]
        pixel_o = torch.autograd.grad(views, delta, grad_outputs=grad_x_o, retain_graph=True)[0]
        base = pixel_g + pixel_o
        transport_log = None
        local_e = local_r = local_total = None
        pixel_l = None
        local_scale = 0.0
        if kind is not None:
            a_detached = [T.unit(e.patches.detach() - context['models'][i]['entity'].centre)
                          for i, e in enumerate(encoded)]
            plans, nodes, transport_log = transport_for_arm(kind, models, context, a_detached, pair, step, h_g, h_o)
            a_grad = [T.unit(e.patches - node_item.centre) for e, node_item in
                      zip(encoded, [context['models'][i]['kmeans' if kind == 'ot' else 'entity']
                                    for i in range(count)])]
            e_terms = [T.local_energy(a_grad[i], nodes[i].z, plans[i].detach()).mean() for i in range(count)]
            local_e = sum(e_terms) / count
            if kind == 'ot':
                local_total = local_e
            else:
                r_terms = [T.relation_loss(a_grad[i], nodes[i].z, plans[i].detach(), nodes[i].edges).mean()
                           for i in range(count)]
                local_r = sum(r_terms) / count
                local_total = local_e + T.LAMBDA_REL * local_r
            grad_x_l = torch.autograd.grad(local_total, x, retain_graph=True)[0]
            pixel_l = torch.autograd.grad(views, delta, grad_outputs=grad_x_l, retain_graph=True)[0]
            total = local_mix(base, pixel_l)
            local_scale = T.RHO_LOCAL * float(base.norm()) / float(pixel_l.norm()) if float(pixel_l.norm()) > 0 else 0.0
        else:
            total = base
        if not torch.isfinite(total).all():
            raise FloatingPointError('Nonfinite update direction')
        diag_views = None
        if diagnostics and (number == 1 or number % DIAG_EVERY == 0):
            total_view_gradient = grad_x_g + grad_x_o
            if kind is not None:
                total_view_gradient = total_view_gradient + local_scale * grad_x_l
            per_view = per_view_pullbacks(views, delta, total_view_gradient)
            diag_views = view_diagnostics(per_view, adv_rects(pair, step))
        with torch.no_grad():
            value_g = float(loss_g.detach())
            value_o = float(loss_o.detach())
            direction = torch.sign(total)
            before = delta.detach().clone()
            after = project_update(source, before, direction)
            delta.copy_(after)
            actual = after - before
            distance = distance_to_fixed(models, source + delta, [c['fixed'] for c in context['models']])
            deltas.append(after.clone())
            abs_steps.append(actual.abs())
            if previous_direction is None:
                sign_flip = cos_prev = None
            else:
                both = (direction != 0) & (previous_direction != 0)
                denominator = float(both.sum())
                sign_flip = (float(((direction != previous_direction) & both).sum()) / denominator
                             if denominator > 0 else None)
                cos_prev = gradient_cosine(total, previous_total)
            path_efficiency = None
            if number % EFF_WINDOW == 0 and len(deltas) == EFF_WINDOW + 1:
                numerator = float((after - deltas[0]).abs().mean())
                denominator = float(sum(abs_steps).mean())
                path_efficiency = numerator / denominator if denominator > 0 else None
            er = panel = None
            if diagnostics and (number == 1 or number % PANEL_EVERY == 0 or number == args.steps):
                er = er_values(models, source + delta, context)
                panel = fixed_panel(models, source + delta, pair, context)
            if number in SAVE_STEPS:
                saved[f'adv_s{number}'] = save_image(source + delta, directory / f'adv_s{number}.png')
            crop_cos = [float((f.detach() * t).sum(-1).mean()) for f, t in zip(features, tbar)]
            row = dict(
                pair_id=pair, arm=arm, step=number, fingerprint=args.fingerprint,
                elapsed_seconds=time.perf_counter() - began,
                G=value_g, O=value_o,
                L_E=None if local_e is None else float(local_e.detach()),
                L_R=None if local_r is None else float(local_r.detach()),
                L=None if local_total is None else float(local_total.detach()),
                D=distance,
                grad_l2=dict(G=float(pixel_g.norm()), O=float(pixel_o.norm()),
                             L=None if pixel_l is None else float(pixel_l.norm()), total=float(total.norm())),
                cos_GO=gradient_cosine(pixel_g, pixel_o),
                cos_GL=None if pixel_l is None else gradient_cosine(pixel_g, pixel_l),
                cos_OL=None if pixel_l is None else gradient_cosine(pixel_o, pixel_l),
                cos_baseL=None if pixel_l is None else gradient_cosine(base, pixel_l),
                cos_prev=cos_prev, sign_flip_fraction=sign_flip,
                updated_fraction=float((actual != 0).float().mean()),
                zero_grad_fraction=float((total == 0).float().mean()),
                path_efficiency_25=path_efficiency,
                rms=rms_on(after), frac_ge15=float((after.abs() >= 15).float().mean()),
                linf=float(after.abs().max()),
                transport=transport_log,
                er_panel=er, fixed_panel=panel, views_diagnostic=diag_views,
                crop_cosine_per_model=crop_cos)
            row = {key: row.get(key) for key in ROW_FIELDS}
            previous_direction = direction
            previous_total = total.detach().clone()
        with trace.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
        if step == 0 or number % 10 == 0 or number == args.steps:
            print(json.dumps(dict(event='step', pair=pair, arm=arm, step=number, D=distance,
                                  G=value_g, O=value_o, seconds=row['elapsed_seconds'])), flush=True)
    final = delta.detach()
    if not bool(((source + final) >= 0).all() and ((source + final) <= 255).all()):
        raise FloatingPointError('Valid image domain violated')
    linf = float(final.abs().max())
    if linf > EPSILON + 1e-6:
        raise FloatingPointError('Epsilon violated')
    quant = quantized_linf(source, final)
    if quant > EPSILON:
        raise FloatingPointError(f'Quantized linf {quant} exceeds epsilon')
    final_sha = save_image(source + final, directory / 'adv.png')
    return dict(steps=args.steps, elapsed_seconds=time.perf_counter() - began, adv_sha256=final_sha,
                linf_pixel=linf, quantized_linf=quant, final_distance=distance, saved=saved, arm=arm,
                local=kind, views=N_VIEWS, weights='uniform')


# ----------------------------------------------------------------------------------------- inputs and main

def load_inputs(input_dir, pairs):
    """Read inputs.json and images written by build_bundle.py; re-check every hash. Returns rows and document."""
    import numpy as np
    from PIL import Image
    document = json.loads((input_dir / 'inputs.json').read_bytes())
    if document.get('schema') != 'exp26-inputs-v1':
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
        reference = entry.get('exp16_adv_png')
        if reference is not None:
            data = (input_dir / reference['png']).read_bytes()
            if sha(data) != reference['png_sha256']:
                raise ValueError(f'Exp16 reference sha mismatch {pid}')
        rows.append(dict(pair_id=pid, images=images, inputs=inputs, captions=captions, reference=reference))
    return rows, document


def check_graphs(graphs, document, pairs):
    for pid in pairs:
        entry = graphs['pairs'][str(pid)]
        if entry['target_caption'] != document['pairs'][str(pid)]['target']['caption']:
            raise ValueError(f'graphs.json caption differs from inputs.json for pair {pid}')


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
        research_objective=('On the twenty FOA pairs, test whether 10 spatial views, entity-relation transport and a '
                            'first-order conflict cost optimise loss and gradient better than Exp16. The loss, the '
                            'photo and crop views of Exp16 and epsilon 16 are the reference; no caption or judge runs here.'),
        input_sha256=input_sha, steps=args.steps,
        arm_definitions={k: dict(local=v['local']) for k, v in ARM_SPECS.items()},
        n_views=N_VIEWS, scales=list(SCALES), epsilon_pixel=EPSILON, alpha=1.0, momentum=0.0,
        local=dict(rho_local=T.RHO_LOCAL, lambda_rel=T.LAMBDA_REL, entity_mass=T.ENTITY_MASS,
                   scene_mass=T.SCENE_MASS, heat_tau=T.HEAT_TAU, sinkhorn_eps=T.SINKHORN_EPS,
                   sinkhorn_iters=T.SINKHORN_ITERS, adv_relax=T.ADV_RELAX, rel_cost=T.REL_COST,
                   conflict_cost=T.CONFLICT_COST, conflict_clamp=T.CONFLICT_CLAMP, rel_rounds=T.REL_ROUNDS,
                   kmeans_k=T.KMEANS_K, kmeans_seed=T.KMEANS_SEED, kmeans_iters=T.KMEANS_ITERS,
                   background_prompts=list(BACKGROUND_PROMPTS)),
        panel=dict(every=PANEL_EVERY, plus_steps=[1, 'final'], crops=PANEL_CROPS, seed_base=PANEL_SEED_BASE),
        diagnostics=dict(every=DIAG_EVERY, plus_step=1),
        saves=list(SAVE_STEPS), path_efficiency_window=EFF_WINDOW, seed=2023,
        weights='uniform (Exp16 dynamic weights 1.00 +- 0.03 were replaced by 1; full-photo history forward dropped)',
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
        raise ValueError('Pairs must be unique FOA IDs in 0..19')
    args.arms = [arm for arm in ARMS if arm in args.arms]
    args.diagnostics = True
    if sys.platform != 'linux' or not Path('/marimo').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Pretrained execution is restricted to MoLab (linux + /marimo + cuda)')
    graphs = load_graphs()
    rows, document = load_inputs(args.input_dir, args.pairs)
    check_graphs(graphs, document, args.pairs)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    protocol = build_protocol(args, document['input_zip_sha256'])
    protocol['inputs_manifest_sha256'] = sha((args.input_dir / 'inputs.json').read_bytes())
    protocol['caption_bank_sha256'] = document['caption_bank_sha256']
    protocol['graphs_sha256'] = sha((_HERE / GRAPHS_NAME).read_bytes())
    args.fingerprint = protocol['fingerprint'] = sha(json.dumps(protocol, sort_keys=True).encode())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output_dir / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError('Output protocol differs')
    atomic_json(protocol_path, protocol)
    index_path = args.output_dir / f'attack_index_{args.lane}.json'
    index = dict(protocol_fingerprint=args.fingerprint, lane=args.lane, runs=[])
    models = wrap(load_surrogates(args.device, args.allow_downloads))
    for row in rows:
        pair = row['pair_id']
        source, target = (row['images'][r].to(args.device) for r in ('source', 'target'))
        clean = {}
        for role in ('source', 'target'):
            path = args.output_dir / 'clean' / role / f'{pair:04d}.png'
            clean[role] = dict(path=str(path.resolve()), sha256=save_image(row['images'][role], path))
        with torch.no_grad():
            text = dict(
                target=[m.single_text(row['captions']['target']) for m in models],
                source=[m.single_text(row['captions']['source']) for m in models],
                entities=[m.text([f'a photo of {e}' for e in graphs['pairs'][str(pair)]['entities']])
                          for m in models],
                background=[unit(m.text(list(BACKGROUND_PROMPTS)).mean(0)) for m in models])
        context = prepare_context(models, source, target, text, pair, graphs['pairs'][str(pair)])
        write_er_references(models, context, row, args.input_dir, args.output_dir, args.fingerprint)
        grounding_dir = args.output_dir / 'grounding'
        target_uint8 = row['images']['target'][0].permute(1, 2, 0).byte().numpy()
        entries = [dict(weights=c['entity'].weights, side=c['side']) for c in context['models']]
        save_grounding(grounding_dir / f'pair_{pair:04d}.png', target_uint8, entries,
                       graphs['pairs'][str(pair)]['entities'], [m.base.repo for m in models])
        for arm in args.arms:
            directory = args.output_dir / arm / f'{pair:04d}'
            directory.mkdir(parents=True, exist_ok=True)
            receipt_path = directory / 'receipt.json'
            if resume_complete(directory, args.fingerprint):
                print(json.dumps(dict(event='skip', pair=pair, arm=arm)), flush=True)
            else:
                receipt = dict(status='running', fingerprint=args.fingerprint, arm=arm, pair_id=pair,
                               local=ARM_SPECS[arm]['local'], steps=args.steps, inputs=row['inputs'],
                               captions=row['captions'], source_sha256=clean['source']['sha256'],
                               target_sha256=clean['target']['sha256'])
                atomic_json(receipt_path, receipt)
                trace = directory / 'trajectory.jsonl'
                if trace.exists():
                    trace.rename(directory / f'interrupted_{time.time_ns()}.jsonl')
                result = attack_pair(models, context, args, pair, directory, arm)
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
