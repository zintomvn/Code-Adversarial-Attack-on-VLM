"""Exp26 CERT transport: solver and losses in pure torch (no model code, no RNG except seeded k-means).

Formulas: reports/exp26_cert_20261212/IMPLEMENTATION_SPEC.md sections 5, 6 and 7.
Research objective: test whether entity-relation transport with a first-order conflict cost optimises
the loss and the gradient better than the Exp16 control. The clean target caption is a scoring reference
used downstream only; nothing here calls a judge or a caption model.

Conventions: a = n(H) = unit(H - c) for patch tokens H; nodes z_k are unit vectors in the same centred space.
Plans are [V, N, K] (views, patches, nodes). The patch marginal is 1/N (relaxed on the adversarial side);
the node marginal b is exact. Everything accepts float64 for finite-difference checks.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

ENTITY_MASS = 0.6
SCENE_MASS = 0.4
HEAT_TAU = 0.5
SINKHORN_EPS = 0.1
SINKHORN_ITERS = 30
ADV_RELAX = 0.5
REL_COST = 0.5
CONFLICT_COST = 1.0
REL_ROUNDS = 2
KMEANS_K = 10
KMEANS_SEED = 2023
KMEANS_ITERS = 50
LAMBDA_REL = 0.5
RHO_LOCAL = 0.3
CONFLICT_CLAMP = 3.0
PATCH_EXPONENT_CERT = ADV_RELAX / (ADV_RELAX + SINKHORN_EPS)   # 0.8333, relaxed patch side (arms C, D)
PATCH_EXPONENT_BALANCED = 1.0                                   # arm B (balanced)
SCENE_NAMES = ('top-left', 'top-right', 'bottom-left', 'bottom-right')


def unit(value, dim=-1):
    return F.normalize(value, dim=dim, eps=1e-12)


def patch_positions(side, dtype=torch.float32, device=None):
    """Patch centres as (y, x) in [0, 1]^2, row-major (the CLIP patch order)."""
    centres = (torch.arange(side, dtype=dtype, device=device) + 0.5) / side
    yy, xx = torch.meshgrid(centres, centres, indexing='ij')
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)


def view_positions(base, rects, size=224):
    """Map crop-local patch centres to full-image coordinates. rects: list of (top, left, h, w)."""
    out = []
    for top, left, h, w in rects:
        y = (top + base[:, 0] * h) / size
        x = (left + base[:, 1] * w) / size
        out.append(torch.stack([y, x], dim=-1))
    return torch.stack(out, dim=0)


def neighbour_lists(entity_count, edges):
    neighbours = [[] for _ in range(entity_count)]
    for first, second in edges:
        neighbours[first].append(second)
        neighbours[second].append(first)
    return neighbours


@dataclass
class Structure:
    """Target structure for one model and one pair (no gradient). Node order: entities, then scenes."""
    centre: torch.Tensor          # [d]
    z: torch.Tensor               # [K, d] unit node vectors
    mass: torch.Tensor            # [K] node marginal (sums to 1)
    q: torch.Tensor               # [E, 2] entity positions (y, x); empty for k-means structures
    neighbours: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    entity_count: int = 0
    heat: torch.Tensor = None     # [N, E] grounding heat (for overlays only)
    weights: torch.Tensor = None  # [N, E] entity weights over patches


def build_structure(tokens_target, tokens_source, dense_target, entity_text, background_text, side, edges):
    """Entity-scene structure from the clean target. tokens_*: [N, d] patch tokens of the full clean images.
    dense_target: [N, D] unit MaskCLIP features. entity_text: [E, D] unit. background_text: [D] unit."""
    pos = patch_positions(side, dtype=tokens_target.dtype, device=tokens_target.device)
    centre = 0.5 * (tokens_target.mean(0) + tokens_source.mean(0))
    heat = dense_target @ entity_text.T - (dense_target @ background_text)[:, None]      # [N, E]
    mean = heat.mean(0, keepdim=True)
    spread = heat.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    scores = (heat - mean) / spread                                                      # z-score over patches
    weights = torch.softmax(scores / HEAT_TAU, dim=0)                                    # [N, E]
    entity_count = entity_text.shape[0]
    entity_vectors = unit(weights.T @ tokens_target - centre)                            # [E, d]
    q = weights.T @ pos                                                                  # [E, 2]
    top = pos[:, 0] < 0.5
    left = pos[:, 1] < 0.5
    quadrants = [top & left, top & ~left, ~top & left, ~top & ~left]
    scene_vectors = torch.stack([unit(tokens_target[m].mean(0) - centre) for m in quadrants])
    z = torch.cat([entity_vectors, scene_vectors], dim=0)
    mass = torch.cat([torch.full((entity_count,), ENTITY_MASS / entity_count, dtype=z.dtype, device=z.device),
                      torch.full((4,), SCENE_MASS / 4, dtype=z.dtype, device=z.device)])
    return Structure(centre=centre, z=z, mass=mass, q=q, neighbours=neighbour_lists(entity_count, edges),
                     edges=[tuple(e) for e in edges], entity_count=entity_count, heat=heat, weights=weights)


def spherical_kmeans(points, k=KMEANS_K, seed=KMEANS_SEED, iters=KMEANS_ITERS):
    """Spherical k-means on unit rows: seeded generator, k-means++ init on cosine distance,
    fixed iteration count, an empty cluster takes the point farthest from its nearest centre."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    x = F.normalize(points.detach().to('cpu', torch.float64), dim=-1)
    n = x.shape[0]
    if n < k:
        raise ValueError('Fewer points than clusters')
    chosen = [int(torch.randint(n, (1,), generator=generator))]
    for _ in range(1, k):
        nearest = (x @ x[chosen].T).max(dim=1).values
        distance = (1 - nearest).clamp_min(0)
        if float(distance.sum()) <= 1e-12:
            index = int(torch.randint(n, (1,), generator=generator))
        else:
            index = int(torch.multinomial(distance / distance.sum(), 1, generator=generator))
        chosen.append(index)
    centres = x[chosen].clone()
    for _ in range(iters):
        similarity = x @ centres.T
        assign = similarity.argmax(dim=1)
        distance = 1 - similarity.max(dim=1).values
        updated = []
        for j in range(k):
            members = x[assign == j]
            if members.shape[0] == 0:
                far = int(distance.argmax())
                distance[far] = -1.0
                updated.append(x[far])
            else:
                updated.append(F.normalize(members.sum(0), dim=0, eps=1e-12))
        new = torch.stack(updated)
        converged = bool(torch.allclose(new, centres))
        centres = new
        if converged:
            break
    return centres


def build_kmeans_structure(tokens_target, tokens_source, k=KMEANS_K):
    """Arm B nodes: k-means centres of n(H_target), uniform node marginal, no entities or relations."""
    centre = 0.5 * (tokens_target.mean(0) + tokens_source.mean(0))
    z = spherical_kmeans(unit(tokens_target - centre), k=k).to(tokens_target)
    mass = torch.full((k,), 1.0 / k, dtype=z.dtype, device=z.device)
    return Structure(centre=centre, z=z, mass=mass, q=torch.zeros(0, 2, dtype=z.dtype, device=z.device))


def feature_cost(a, z):
    """C0 = (1 - a z^T) divided by its mean over (patches, nodes) per view. a: [V, N, d], z: [K, d]."""
    raw = 1 - torch.einsum('vnd,kd->vnk', a, z)
    scale = raw.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    return raw / scale


def sinkhorn(cost, node_mass, patch_exponent, eps=SINKHORN_EPS, iters=SINKHORN_ITERS):
    """Log-domain Sinkhorn on [V, N, K]. Patch marginal 1/N relaxed by patch_exponent (1 = balanced),
    node marginal node_mass [K] exact. The last update is the node side, so column sums equal node_mass."""
    views, patches, nodes = cost.shape
    log_a = -math.log(patches)
    log_b = torch.log(node_mass.clamp_min(1e-300)).to(cost)
    f = torch.zeros(views, patches, dtype=cost.dtype, device=cost.device)
    g = torch.zeros(views, nodes, dtype=cost.dtype, device=cost.device)
    for _ in range(iters):
        f = patch_exponent * eps * (log_a - torch.logsumexp((g[:, None, :] - cost) / eps, dim=2))
        g = eps * (log_b[None, :] - torch.logsumexp((f[:, :, None] - cost) / eps, dim=1))
    return torch.exp((f[:, :, None] + g[:, None, :] - cost) / eps)


def relation_cost(plan, pos, q, neighbours, entity_count):
    """C_rel(i, e) = mean over neighbours f of |pos_i - (p_f + q_e - q_f)|^2, where p_f is the barycentre of
    node f's transported mass. Zero for scene nodes and for entities without neighbours. Normalised per view by
    the mean over entity columns (+1e-6)."""
    views, patches, nodes = plan.shape
    mass = plan.sum(dim=1).clamp_min(1e-12)
    barycentre = torch.einsum('vnk,vnc->vkc', plan, pos) / mass[..., None]
    rel = plan.new_zeros(views, patches, nodes)
    for e in range(entity_count):
        if not neighbours[e]:
            continue
        total = 0.0
        for f in neighbours[e]:
            predicted = barycentre[:, f, :] + (q[e] - q[f])[None, :]
            total = total + ((pos - predicted[:, None, :]) ** 2).sum(-1)
        rel[:, :, e] = total / len(neighbours[e])
    scale = rel[:, :, :entity_count].mean(dim=(1, 2), keepdim=True) + 1e-6
    return rel / scale


def solve_plan(a, pos, structure, *, patch_exponent, relation, conflict=None):
    """Plan T for one model over V views. relation=False: balanced or relaxed Sinkhorn on C0 (+ conflict).
    relation=True: REL_ROUNDS rounds of relation cost on top of C0 (+ conflict), re-solving each time."""
    base = feature_cost(a, structure.z)
    if conflict is not None:
        base = base + CONFLICT_COST * conflict
    plan = sinkhorn(base, structure.mass, patch_exponent)
    if relation:
        for _ in range(REL_ROUNDS):
            rel = relation_cost(plan, pos, structure.q, structure.neighbours, structure.entity_count)
            plan = sinkhorn(base + REL_COST * rel, structure.mass, patch_exponent)
    return plan


def kappa_matrix(a, z, h):
    """kappa_ik = cos(d_ik, -h_i), d_ik = z_k - (a_i . z_k) a_i the tangent of the sphere at a_i towards z_k.
    Uses d.h = z.h - (a.z)(a.h) and |d|^2 = 1 - (a.z)^2, so no [V, N, K, d] tensor is built.
    a: [V, N, d] unit, z: [K, d] unit, h: [V, N, d] raw gradient w.r.t. the tokens. Zero where undefined."""
    az = torch.einsum('vnd,kd->vnk', a, z)
    zh = torch.einsum('vnd,kd->vnk', h, z)
    ah = (a * h).sum(-1)
    dh = zh - az * ah[..., None]
    tangent = (1 - az ** 2).clamp_min(0).sqrt()
    hnorm = h.norm(dim=-1)
    denominator = tangent * hnorm[..., None]
    cos = torch.where(denominator > 1e-12, -dh / denominator.clamp_min(1e-12), torch.zeros_like(dh))
    return cos.clamp(-1.0, 1.0)


def conflict_penalty(kappa_g, kappa_o):
    """P per view: relu(-kappa / std) for G and O (std over (i, k) per view, population std, floor 1e-6),
    max over G and O, clamped to CONFLICT_CLAMP, divided by its mean per view."""
    def negative_part(kappa):
        spread = kappa.flatten(1).std(dim=1, unbiased=False).clamp_min(1e-6)
        return F.relu(-kappa / spread[:, None, None])
    raw = torch.maximum(negative_part(kappa_g), negative_part(kappa_o)).clamp_max(CONFLICT_CLAMP)
    return raw / (raw.flatten(1).mean(1)[:, None, None] + 1e-6)


def conflict_mass(plan, kappa):
    """Fraction of plan mass on pairs whose tangent opposes -h (kappa < 0), per view."""
    total = plan.sum(dim=(1, 2)).clamp_min(1e-30)
    return (plan * (kappa < 0).to(plan.dtype)).sum(dim=(1, 2)) / total


def plan_entropy(plan):
    safe = plan.clamp_min(1e-30)
    return -(plan * safe.log()).sum(dim=(1, 2))


def local_energy(a, z, plan):
    """L_E per view = sum_ik T_ik (1 - a_i . z_k). The plan is treated as a constant."""
    return (plan * (1 - torch.einsum('vnd,kd->vnk', a, z))).sum(dim=(1, 2))


def relation_loss(a, z, plan, edges):
    """L_R per view = mean over edges of 1 - cos(zhat_e - zhat_f, z_e - z_f), zhat_k = unit(sum_i T_ik a_i)."""
    if not edges:
        return a.new_zeros(a.shape[0])
    zhat = F.normalize(torch.einsum('vnk,vnd->vkd', plan, a), dim=-1, eps=1e-12)
    terms = []
    for first, second in edges:
        difference = zhat[:, first] - zhat[:, second]
        reference = (z[first] - z[second]).expand_as(difference)
        terms.append(1 - F.cosine_similarity(difference, reference, dim=-1, eps=1e-8))
    return torch.stack(terms, dim=-1).mean(-1)


def entity_recovery_vectors(a, z, plan, edges, entity_count):
    """Per-node cosine of zhat with z (entities only) and per-edge cosine of the differences."""
    zhat = F.normalize(torch.einsum('vnk,vnd->vkd', plan, a), dim=-1, eps=1e-12)
    node_cos = [F.cosine_similarity(zhat[:, e], z[e].expand_as(zhat[:, e]), dim=-1, eps=1e-8)
                for e in range(entity_count)]
    edge_cos = [F.cosine_similarity(zhat[:, first] - zhat[:, second],
                                    (z[first] - z[second]).expand_as(zhat[:, first]), dim=-1, eps=1e-8)
                for first, second in edges]
    return torch.stack(node_cos, -1), (torch.stack(edge_cos, -1) if edge_cos else a.new_zeros(a.shape[0], 0))
