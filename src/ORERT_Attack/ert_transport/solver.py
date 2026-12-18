"""ERT transport solver: feature cost, log-domain Sinkhorn with a relaxed patch side, and the relation-aware plan."""
import math

import torch


def patch_exponent(adv_relax=0.5, sinkhorn_eps=0.1):
    """Exponent that relaxes the patch marginal: adv_relax / (adv_relax + sinkhorn_eps) (0.8333 by default)."""
    return adv_relax / (adv_relax + sinkhorn_eps)


def feature_cost(a, z):
    """C0 = (1 - a z^T) divided by its mean over (patches, nodes) per view. a: [V, N, d], z: [K, d]."""
    raw = 1 - torch.einsum('vnd,kd->vnk', a, z)
    scale = raw.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    return raw / scale


def sinkhorn(cost, node_mass, exponent, eps=0.1, iters=30):
    """Log-domain Sinkhorn on [V, N, K]. Patch marginal 1/N relaxed by exponent (1 = balanced), node marginal
    node_mass [K] exact. The last update is the node side, so column sums equal node_mass."""
    views, patches, nodes = cost.shape
    log_a = -math.log(patches)
    log_b = torch.log(node_mass.clamp_min(1e-300)).to(cost)
    f = torch.zeros(views, patches, dtype=cost.dtype, device=cost.device)
    g = torch.zeros(views, nodes, dtype=cost.dtype, device=cost.device)
    for _ in range(iters):
        f = exponent * eps * (log_a - torch.logsumexp((g[:, None, :] - cost) / eps, dim=2))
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


def solve_plan(a, pos, structure, *, adv_relax=0.5, sinkhorn_eps=0.1, sinkhorn_iters=30, rel_cost=0.5,
               rel_rounds=2):
    """Plan T for one model over V views: Sinkhorn on C0, then rel_rounds rounds of relation cost on top of C0,
    re-solving each time. The patch side is relaxed with patch_exponent(adv_relax, sinkhorn_eps)."""
    exponent = patch_exponent(adv_relax, sinkhorn_eps)
    base = feature_cost(a, structure.z)
    plan = sinkhorn(base, structure.mass, exponent, sinkhorn_eps, sinkhorn_iters)
    for _ in range(rel_rounds):
        rel = relation_cost(plan, pos, structure.q, structure.neighbours, structure.entity_count)
        plan = sinkhorn(base + rel_cost * rel, structure.mass, exponent, sinkhorn_eps, sinkhorn_iters)
    return plan
