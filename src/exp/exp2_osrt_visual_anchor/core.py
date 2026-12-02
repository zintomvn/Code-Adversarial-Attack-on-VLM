"""Frozen-surrogate target visual anchors and gradient control for FGV2."""
import math

import torch
import torch.nn.functional as F


def unit(value):
    return F.normalize(value.float(), dim=-1, eps=1e-8)


def caption_centroid(embeddings):
    if embeddings.shape[0] != 5:
        raise ValueError("Exactly five caption embeddings are required")
    return unit(unit(embeddings).mean(0, keepdim=True))


def orthogonal_source(source, target, epsilon=1e-4):
    source, target = unit(source), unit(target)
    residual = source - (source * target).sum(-1, keepdim=True) * target
    norm = residual.norm(dim=-1, keepdim=True)
    return torch.where(norm > epsilon, residual / norm.clamp_min(epsilon), torch.zeros_like(residual))


def gradient_cosine(first, second):
    denominator = float(first.norm() * second.norm())
    return float((first * second).sum()) / denominator if denominator > 1e-20 else 0.


def dynamic_weights(rewards, previous):
    if previous is None:
        previous = rewards
    ratios = [r/(p+1e-8) for r,p in zip(rewards,previous)]
    largest = max(ratios)
    exponential = [math.exp(value-largest) for value in ratios]
    return [len(rewards)*value/sum(exponential) for value in exponential]


def project_delta(source, delta, gradient, alpha=1., epsilon=16.):
    changed = torch.clamp(delta-alpha*gradient.sign(),-epsilon,epsilon)
    return torch.clamp(source+changed,0.,255.)-source


def calibrated_attention(scores, fallback_flat=False, temperature=.5, fraction=.25, std_floor=.02):
    """Top-quarter attention with detached per-query standard deviation."""
    count = scores.shape[-1]
    if count < 1:
        raise ValueError("At least one patch is required")
    std = scores.detach().std(dim=-1,unbiased=False)
    standardized = (scores-scores.mean(-1,keepdim=True))/std.clamp_min(std_floor)[:,None]
    top_count = min(count,max(4,math.ceil(fraction*count)))
    indices = standardized.topk(top_count,dim=-1).indices
    mask = torch.zeros_like(scores,dtype=torch.bool).scatter(-1,indices,True)
    logits = (standardized/temperature).masked_fill(~mask,float("-inf"))
    attention = torch.softmax(logits,dim=-1)
    flat = std < std_floor
    if fallback_flat:
        attention = torch.where(flat[:,None],torch.full_like(attention,1/count),attention)
    entropy = -(attention*attention.clamp_min(1e-12).log()).sum(-1)
    normalized = entropy/math.log(count) if count > 1 else torch.zeros_like(entropy)
    return attention, {"std":std,"flat":flat,"entropy":entropy,
                       "normalized_entropy":normalized,"selected_patch_count":top_count}


def fact_weights(query_loss,base_weights):
    detached = query_loss.detach()
    factor = (1+detached/(detached.mean()+1e-12)).clamp(.5,2.)
    weights = base_weights.detach()*factor
    weights = weights/weights.sum().clamp_min(1e-12)
    return weights,{"factor":factor,"factor_cap_fraction":float((factor>=2-1e-8).float().mean())}


def project_fg_gradient(fine_gradient,global_gradient):
    norm_squared = float(global_gradient.square().sum())
    dot = float((fine_gradient*global_gradient).sum())
    coefficient = dot/(norm_squared+1e-20) if dot<0 and norm_squared>1e-24 else 0.
    projected = fine_gradient-coefficient*global_gradient
    return projected,{"conflict":dot<0,"projection_coefficient":coefficient,
                      "raw_dot_global":dot,
                      "projected_dot_global":float((projected*global_gradient).sum()),
                      "raw_cosine_global":gradient_cosine(fine_gradient,global_gradient),
                      "projected_cosine_global":gradient_cosine(projected,global_gradient),
                      "removed_norm":float((fine_gradient-projected).norm())}


class GradientBalance:
    def __init__(self):
        self.ema_global=None
        self.ema_fg=None

    def weight(self,global_gradient,projected_fg):
        reference,norm=float(global_gradient.norm()),float(projected_fg.norm())
        if not math.isfinite(reference) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient norm")
        self.ema_global=reference if self.ema_global is None else .9*self.ema_global+.1*reference
        self.ema_fg=norm if self.ema_fg is None else .9*self.ema_fg+.1*norm
        raw=.35*self.ema_global/(self.ema_fg+1e-12)
        cap=.5*reference/(norm+1e-12)
        inactive=reference<=1e-12 or norm<=max(1e-12,1e-3*reference)
        applied=0. if inactive else min(10.,raw,cap)
        return applied,{"raw":raw,"applied":applied,"instant_cap":cap,
                        "cap_active":not inactive and applied<raw,"inactive_near_zero":inactive,
                        "ema_global":self.ema_global,"ema_projected_fg":self.ema_fg,
                        "global_norm":reference,"projected_fg_norm":norm}


@torch.no_grad()
def counterfactual_update(source,delta,without,with_fg):
    before=project_delta(source,delta,without)
    after=project_delta(source,delta,with_fg)
    difference=after-before
    return {"sign_changed_fraction":float((without.sign()!=with_fg.sign()).float().mean()),
            "projected_changed_fraction":float((difference!=0).float().mean()),
            "projected_difference_l1":float(difference.abs().sum()),
            "projected_difference_l2":float(difference.norm()),
            "projected_difference_linf":float(difference.abs().max())},before,after
