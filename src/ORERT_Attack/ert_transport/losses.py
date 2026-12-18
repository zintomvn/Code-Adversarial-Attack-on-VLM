"""ERT local losses on a fixed transport plan (the plan is treated as a constant)."""
import torch
import torch.nn.functional as F


def local_energy(a, z, plan):
    """L_E per view = sum_ik T_ik (1 - a_i . z_k)."""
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
