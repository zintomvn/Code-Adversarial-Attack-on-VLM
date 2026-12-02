"""Tensor-only OSRT-V2 objectives. No model downloads or model construction."""
import math

import torch
import torch.nn.functional as F


def unit(value):
    return F.normalize(value.float(), dim=-1, eps=1e-8)


def caption_centroid(embeddings):
    if embeddings.shape[0] != 5:
        raise ValueError('Exactly five caption embeddings are required')
    return unit(unit(embeddings).mean(0, keepdim=True))


def token_readout(patches, caption_tokens, temperature=.1):
    """A text-valued representation with an explicit image gradient path.

    Per caption: text queries attend image patches, whose pooled evidence then
    attends the same text tokens. Average five readouts BEFORE final L2 norm.
    This is not a fixed caption embedding or differentiable VLM generation.
    """
    if len(caption_tokens) != 5:
        raise ValueError('Exactly five token groups are required')
    patches = unit(patches)
    readouts = []
    for tokens in caption_tokens:
        tokens = unit(tokens)
        alignment = tokens @ patches.T / temperature
        evidence = torch.softmax(alignment, dim=-1) @ patches
        scores = (tokens * evidence).sum(-1) / temperature
        readouts.append(torch.softmax(scores, dim=0) @ tokens)
    return unit(torch.stack(readouts).mean(0, keepdim=True)), readouts


def representation(image, patches, tokens, kind, temperature=.1):
    text, caption_readouts = token_readout(patches, tokens, temperature)
    if kind == 'text':
        return text, caption_readouts
    if kind != 'concat':
        raise ValueError(kind)
    return unit(torch.cat((text, unit(image)), dim=-1)), caption_readouts


def orthogonal_source(source, target, epsilon=1e-4):
    """Original h57_osr_worker_v4.osr_direction_and_dot, batched form."""
    source, target = unit(source), unit(target)
    residual = source - (source * target).sum(-1, keepdim=True) * target
    norm = residual.norm(dim=-1, keepdim=True)
    return torch.where(norm > epsilon, residual / norm.clamp_min(epsilon), torch.zeros_like(residual))


def beta_weight(kind, step, steps, beta0, distance, initial_distance, attraction_grad, osr_grad):
    if kind == 'temporal':
        return beta0 * (1 - step / max(steps - 1, 1)) ** 2
    if kind == 'distance':
        return (beta0 * min(1., max(0., distance / initial_distance))
                if initial_distance > 1e-8 else 0.)
    if kind != 'gradient':
        raise ValueError(kind)
    if float(attraction_grad.norm()) <= 1e-12:
        return 0.
    dot = float((attraction_grad * osr_grad).sum())
    if dot >= 0:
        return beta0
    return min(beta0, .5 * float(attraction_grad.square().sum()) / max(-dot, 1e-20))


def gradient_cosine(first, second):
    denominator = float(first.norm() * second.norm())
    return float((first * second).sum()) / denominator if denominator > 1e-20 else 0.


def dynamic_weights(rewards, previous):
    """Original FOA history ratio and softmax with numerical stabilization.

    Baseline rewards are global cosine + .2 local similarity. V2 replaces
    local similarity by cosine(z_adv,z_target), equivalent to minimizing 1-cos.
    """
    if previous is None:
        previous = rewards
    ratios = [r / (p + 1e-8) for r, p in zip(rewards, previous)]
    largest = max(ratios)
    exponential = [math.exp(value - largest) for value in ratios]
    return [len(rewards) * value / sum(exponential) for value in exponential]


def project_delta(source, delta, gradient, alpha=1., epsilon=16.):
    """Minimizing sign-PGD on the full image; pixel units are [0,255]."""
    changed = torch.clamp(delta - alpha * gradient.sign(), -epsilon, epsilon)
    return torch.clamp(source + changed, 0., 255.) - source


def visual_scores(patches, queries, temperature=.1):
    patches, queries = unit(patches), unit(queries)
    attention = torch.softmax(queries @ patches.T / temperature, dim=-1)
    visual = unit(attention @ patches)
    return (visual * queries).sum(-1), attention


def late_scores(patches, token_groups):
    scores, winners = [], []
    for tokens in token_groups:
        similarity = unit(tokens) @ unit(patches).T
        forward, indices = similarity.max(-1)
        reverse = similarity.max(0).values
        scores.append((forward.mean() + reverse.mean()) / 2)
        winners.append(indices.detach().tolist())
    return torch.stack(scores), winners


def ranking_loss(scores, positive_count, weights, margin=.05, temperature=.07):
    positive, negative = scores[:positive_count], scores[positive_count:]
    if not positive.numel() or not negative.numel():
        raise ValueError('Positive and candidate-negative phrases are required')
    losses = F.softplus((margin + negative[None] - positive[:, None]) / temperature).mean(-1)
    return (losses * weights).sum()


class GradientBalance:
    def __init__(self):
        self.ema = {}

    def weights(self, gradients):
        norms = {name: float(value.norm()) for name, value in gradients.items()}
        for name, value in norms.items():
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite component gradient: ' + name)
            self.ema[name] = .9 * self.ema.get(name, value) + .1 * value
        result, logs = {}, {}
        for name in ('TG', 'TL'):
            norm, reference = norms[name], norms['G']
            raw = .25 * self.ema['G'] / (self.ema[name] + 1e-12)
            cap = .5 * reference / (norm + 1e-12)
            inactive = reference <= 1e-12 or norm <= max(1e-12, 1e-3*reference)
            result[name] = 0. if inactive else min(10., raw, cap)
            logs[name] = {'raw': raw, 'applied': result[name], 'instant_cap': cap,
                          'inactive_near_zero': inactive, 'cap_active': not inactive and result[name] < raw}
        return result, {'norms': norms, 'ema': dict(self.ema), 'weights': logs}


@torch.no_grad()
def counterfactual_update(source, delta, without, with_local):
    before = project_delta(source, delta, without)
    after = project_delta(source, delta, with_local)
    difference = after - before
    return {'sign_changed_fraction': float((without.sign() != with_local.sign()).float().mean()),
            'projected_changed_fraction': float((difference != 0).float().mean()),
            'projected_difference_l1': float(difference.abs().sum()),
            'projected_difference_l2': float(difference.norm()),
            'projected_difference_linf': float(difference.abs().max())}, before, after
