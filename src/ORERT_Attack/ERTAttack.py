"""ERT attack on one image pair: ten spatial views and entity-relation transport (L_E + lambda_rel * L_R) on top of
the global target / orthogonal-source losses.

Per step: G = -mean cos(f_adv, t_bar), O = mean cos(f_adv, o_bar) over the surrogates, the local energy L_E and the
relation loss L_R from a transport plan solved on detached patch tokens, a pixel update direction
sign(g_G + g_O + rho * |g_G + g_O| / |g_L| * g_L), and a projection onto the epsilon ball and the valid image domain.
Surrogates optimise; held-out encoders measure (see blackbox_text_generation.py / gpt_evaluate.py).
"""
import math
import random

import torch
from tqdm import tqdm
import ert_transport as T
from utils import (crop, crop_rectangle, orthogonal_source, photo, quantized_linf, step_seed, unit)

BACKGROUND_PROMPTS = ('a photo of something', 'a photo of the background', 'a blurry photo',
                      'a photo of a texture')


# ----------------------------------------------------------------------------------------- views and rectangles

def photo_gains(pair, step, n_views, gain_range, seed):
    """n_views x three uniform gains from a private stream of (seed, pair, step)."""
    rng = random.Random(step_seed(pair, step, 'photo', seed))
    return [[rng.uniform(gain_range[0], gain_range[1]) for _ in range(3)] for _ in range(n_views)]


def adv_rects(pair, step, args):
    """View 0 is the 'adv' crop, view v the 'adv_v{v}' crop. Independent of the images."""
    return [crop_rectangle(pair, step, 'adv' if v == 0 else f'adv_v{v}', args.input_res, args.input_res,
                           tuple(args.crop_scale), seed=args.seed) for v in range(args.n_views)]


def target_rects(pair, step, args):
    return [crop_rectangle(pair, step, 'target' if v == 0 else f'target_v{v}', args.input_res, args.input_res,
                           tuple(args.crop_scale), seed=args.seed) for v in range(args.n_views)]


def build_views(source, delta, pair, step, args):
    """[n_views, 3, R, R]; photo of source + delta first, then the crop. Depends on pair and step."""
    gains = photo_gains(pair, step, args.n_views, args.gain_range, args.seed)
    rects = adv_rects(pair, step, args)
    return torch.cat([crop(photo(source + delta, args.scales[v], gains[v]), rects[v], args.input_res)
                      for v in range(args.n_views)], 0)


def target_views(target, pair, step, args):
    return torch.cat([crop(target, rect, args.input_res) for rect in target_rects(pair, step, args)], 0)


def project_update(source, delta, direction, epsilon=16.0, alpha=1.0):
    """Feasible-pixel projection: |delta| <= epsilon and the valid image domain 0..255."""
    lower = torch.maximum(torch.full_like(delta, -epsilon), -source)
    upper = torch.minimum(torch.full_like(delta, epsilon), 255 - source)
    return torch.maximum(lower, torch.minimum(upper, delta - alpha * direction))


def local_mix(base, pixel_local, rho=0.3):
    """g = gG + gO + rho * ||gG + gO|| / ||gL|| * gL, so the local part has norm rho * ||gG + gO||.
    A zero local gradient switches the local term off (the update is then gG + gO)."""
    norm_local = float(pixel_local.norm())
    if norm_local <= 0:
        return base
    return base + (rho * float(base.norm()) / norm_local) * pixel_local


# ----------------------------------------------------------------------------------------- per-pair context

def patch_side(model_tokens):
    side = math.isqrt(model_tokens)
    if side * side != model_tokens:
        raise ValueError(f'Patch count {model_tokens} is not a square grid')
    return side


@torch.no_grad()
def build_text(models, captions, graph):
    """Text anchors per surrogate from the independent caption bank and the graph (never an evaluated VLM caption).
    captions: dict(source=str, target=str). Returns dict of lists with one entry per model."""
    return dict(
        target=[m.single_text(captions['target']) for m in models],
        source=[m.single_text(captions['source']) for m in models],
        entities=[m.text([f'a photo of {e}' for e in graph['entities']]) for m in models],
        background=[unit(m.text(list(BACKGROUND_PROMPTS)).mean(0)) for m in models])


@torch.no_grad()
def prepare_context(models, source, target, text, pair, graph, args):
    """Everything constant over the steps of one pair.
    text: dict(target=[[D]], source=[[D]], entities=[[E, D]], background=[[D]]), one entry per model."""
    edges = [tuple(e[:2]) for e in graph['edges']]
    context = dict(pair=pair, source=source, target=target, models=[], text_target=text['target'])
    for index, model in enumerate(models):
        enc_target = model.encode(target)
        enc_source = model.encode(source)
        fixed = models.fuse(enc_target.global_[0], text['target'][index])
        source_fused = models.fuse(enc_source.global_[0], text['source'][index])
        dense = model.dense(enc_target.full)[0]
        tokens_target = enc_target.patches[0]
        tokens_source = enc_source.patches[0]
        side = patch_side(tokens_target.shape[0])
        entity = T.build_structure(tokens_target, tokens_source, dense, text['entities'][index],
                                   text['background'][index], side, edges, args.heat_tau, args.entity_mass)
        context['models'].append(dict(fixed=fixed, source_fused=source_fused, entity=entity, side=side))
    return context


@torch.no_grad()
def target_directions(models, context, target, pair, step, args):
    """Per-step target and orthogonal-source directions, shared by all views (no gradient)."""
    views = target_views(target, pair, step, args)
    tbar, obar = [], []
    for index, model in enumerate(models):
        features = model.encode(views).global_
        fused = models.fuse(features, context['text_target'][index])
        target_vector = unit(fused.mean(0))
        tbar.append(target_vector)
        obar.append(orthogonal_source(context['models'][index]['source_fused'], target_vector, epsilon=1e-4))
    return tbar, obar


@torch.no_grad()
def distance_to_fixed(models, image, fixed):
    """Mean over the surrogates of 1 - cos(f(image), fixed target feature). Logging only."""
    return sum(1 - float((m.encode(image).global_[0] * f).sum()) for m, f in zip(models, fixed)) / len(models)


# ----------------------------------------------------------------------------------------- one pair

def attack_pair(models, context, args, pair):
    """Run the ERT attack on one pair. Returns dict(adv, delta, steps, linf_pixel, quantized_linf, final_distance).

    D (distance to the fixed target feature) and the loss values are computed only on logged steps (every
    args.log_every steps, step 1 and the last step); they never enter the update."""
    
    source, target = context['source'], context['target']
    count = len(models)
    delta = torch.zeros_like(source, requires_grad=True)
    distance = None

    # Attack loop
    for step in tqdm(range(args.steps), desc=f'Attack pair {pair}'):
        number = step + 1
        tbar, obar = target_directions(models, context, target, pair, step, args)
        views = build_views(source, delta, pair, step, args)
        
        x = views.detach().requires_grad_(True)
        encoded = [m.encode(x) for m in models]
        features = [e.global_ for e in encoded]

        loss_g = -sum((f * t).sum(-1).mean() for f, t in zip(features, tbar))
        loss_o = sum((f * o).sum(-1).mean() for f, o in zip(features, obar)) / count

        grad_x_g = torch.autograd.grad(loss_g, x, retain_graph=True)[0]
        grad_x_o = torch.autograd.grad(loss_o, x, retain_graph=True)[0]

        if not (torch.isfinite(grad_x_g).all() and torch.isfinite(grad_x_o).all()):
            raise FloatingPointError('Nonfinite gradient in the base loss')
        
        pixel_g = torch.autograd.grad(views, delta, grad_outputs=grad_x_g, retain_graph=True)[0]
        pixel_o = torch.autograd.grad(views, delta, grad_outputs=grad_x_o, retain_graph=True)[0]
        base = pixel_g + pixel_o
        
        # Transport plans are solved on detached tokens; the local loss differentiates the tokens at a fixed plan.
        rects = adv_rects(pair, step, args)
        plans = []
        for index in range(count):
            item = context['models'][index]
            structure = item['entity']
            a_detached = T.unit(encoded[index].patches.detach() - structure.centre)
            base_positions = T.patch_positions(item['side'], device=a_detached.device)
            positions = T.view_positions(base_positions, rects, args.input_res)
            plans.append(T.solve_plan(a_detached, positions, structure, adv_relax=args.adv_relax,
                                      sinkhorn_eps=args.sinkhorn_eps, sinkhorn_iters=args.sinkhorn_iters,
                                      rel_cost=args.rel_cost, rel_rounds=args.rel_rounds))
        a_grad = [T.unit(e.patches - context['models'][i]['entity'].centre) for i, e in enumerate(encoded)]
        nodes = [context['models'][i]['entity'] for i in range(count)]
        e_terms = [T.local_energy(a_grad[i], nodes[i].z, plans[i].detach()).mean() for i in range(count)]
        local_e = sum(e_terms) / count
        r_terms = [T.relation_loss(a_grad[i], nodes[i].z, plans[i].detach(), nodes[i].edges).mean()
                   for i in range(count)]
        local_r = sum(r_terms) / count
        local_total = local_e + args.lambda_rel * local_r
        grad_x_l = torch.autograd.grad(local_total, x, retain_graph=True)[0]
        pixel_l = torch.autograd.grad(views, delta, grad_outputs=grad_x_l, retain_graph=True)[0]
        total = local_mix(base, pixel_l, args.rho)
        
        if not torch.isfinite(total).all():
            raise FloatingPointError('Nonfinite update direction')
        with torch.no_grad():
            direction = torch.sign(total)
            before = delta.detach().clone()
            after = project_update(source, before, direction, args.epsilon, args.alpha)
            delta.copy_(after)
            if number == args.steps or number == 1 or (args.log_every > 0 and number % args.log_every == 0):
                distance = distance_to_fixed(models, source + delta, [c['fixed'] for c in context['models']])
                # one string, one print call: tqdm or another writer cannot split the line that compare_parity parses
                line = ' '.join((f'pair:{pair}', f'step:{number}', f'G:{float(loss_g.detach()):.6f}',
                                 f'O:{float(loss_o.detach()):.6f}', f'L_E:{float(local_e.detach()):.6f}',
                                 f'L_R:{float(local_r.detach()):.6f}', f'D:{distance:.6f}'))
                print(line, flush=True)
    final = delta.detach()
    adv = source + final
    if not bool(((adv) >= 0).all() and ((adv) <= 255).all()):
        raise FloatingPointError('Valid image domain violated')
    linf = float(final.abs().max())
    if linf > args.epsilon + 1e-6:
        raise FloatingPointError('Epsilon violated')
    quant = quantized_linf(source, final)
    if quant > args.epsilon:
        raise FloatingPointError(f'Quantized linf {quant} exceeds epsilon')
    return dict(adv=adv, delta=final, steps=args.steps, linf_pixel=linf, quantized_linf=quant,
                final_distance=distance)
