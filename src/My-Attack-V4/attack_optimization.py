"""Optional pixel projection and gradient fusion for the V4 attack loop.

All image tensors use the repository's native [0, 255] pixel convention.
The original update remains available through ``legacy`` projection and
``raw`` gradient fusion so experimental comparisons share a baseline.
"""

from __future__ import annotations

import argparse
import math

import torch


DEFAULT_CROP_VIEWS = 1


def add_optimization_arguments(parser):
    """Configure crop averaging, perturbation initialization and projection."""
    group = parser.add_argument_group("V4 optimization ablations")
    group.add_argument(
        "--crop_views", type=int, default=DEFAULT_CROP_VIEWS,
        help="Random crops per InfoNCE update (default: 1, as in MPC).",
    )
    group.add_argument("--pixel_projection", choices=("legacy", "valid"), default="legacy")
    group.add_argument("--random_start", choices=("legacy_gaussian", "uniform"), default="legacy_gaussian")
    group.add_argument("--log_gradients", action=argparse.BooleanOptionalAction, default=False)


def validate_optimization_arguments(args):
    """Validate optimization arguments before loading any pretrained models."""
    for name, allowed, default in (
        ("pixel_projection", ("legacy", "valid"), "legacy"),
        ("random_start", ("legacy_gaussian", "uniform"), "legacy_gaussian"),
    ):
        if getattr(args, name, default) not in allowed:
            raise ValueError(f"Invalid {name}: {getattr(args, name)}")
    if not math.isfinite(args.epsilon) or args.epsilon < 0 or args.epsilon > 255:
        raise ValueError("epsilon must be finite and in [0, 255] pixel units")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if args.steps < 1:
        raise ValueError("steps must be a positive integer")
    views = getattr(args, "crop_views", DEFAULT_CROP_VIEWS)
    if type(views) is not int or views < 1:
        raise ValueError("crop_views must be a positive integer")


def mean_crop_gradient(delta, objective_for_view, crop_views):
    """Return the mean objective and its gradient for one perturbation update.

    The caller samples one crop per call and evaluates the same objective on
    each crop. Backpropagate each view immediately to release its forward graph
    before the next view. The perturbation is held fixed throughout the step.
    """
    objective_sum = delta.new_zeros(())
    gradient_sum = torch.zeros_like(delta)
    for view_index in range(crop_views):
        objective = objective_for_view(view_index)
        gradient = torch.autograd.grad(objective, delta)[0]
        objective_sum = objective_sum + objective.detach()
        gradient_sum.add_(gradient)
    return objective_sum / crop_views, gradient_sum / crop_views


@torch.no_grad()
def project_delta(source, delta, epsilon, pixel_projection="valid"):
    """Project perturbations onto the L-infinity ball and optionally valid pixels.

    Args:
        source: Original image tensor [B, C, H, W] in [0, 255].
        delta: Proposed additive image perturbation, same shape as source.
        epsilon: Maximum absolute deviation per pixel, in [0, 255] units.
        pixel_projection: ``legacy`` clips only L-infinity; ``valid`` also
            enforces ``0 <= source + delta <= 255`` at every update.

    Returns:
        A detached tensor satisfying the requested constraints. The source
        image is never modified. An invalid source or nonfinite proposal raises
        ValueError to prevent silently saving a corrupt attack result.
    """
    if source.shape != delta.shape or source.ndim != 4:
        raise ValueError("source and delta must be matching [B,C,H,W] tensors")
    if pixel_projection not in ("legacy", "valid"):
        raise ValueError("pixel_projection must be legacy or valid")
    if not math.isfinite(epsilon) or epsilon < 0 or epsilon > 255:
        raise ValueError("epsilon must be in [0, 255]")
    if not torch.isfinite(source).all() or not torch.isfinite(delta).all():
        raise ValueError("source and delta must be finite")
    if pixel_projection == "valid" and ((source < 0).any() or (source > 255).any()):
        raise ValueError("valid pixel projection requires source pixels in [0, 255]")
    projected = delta.clamp(min=-epsilon, max=epsilon)
    if pixel_projection == "valid":
        projected = torch.minimum(torch.maximum(projected, -source), 255.0 - source)
    return projected.detach()


def initialize_delta(source, epsilon, random_start="legacy_gaussian", pixel_projection="legacy"):
    """Initialize a gradient leaf using the baseline Gaussian or full-budget noise.

    The legacy distribution has standard deviation 16/255 independently of
    epsilon. Its random numbers are drawn on CPU, as in the original attack
    which initialized noise against the CPU image batch before moving to GPU.
    Legacy projection also leaves the initial draw unmodified. Uniform starts
    sample the full L-infinity budget and are projected to the selected domain.

    Args:
        source: [B, C, H, W] source pixels in the repository's [0, 255] scale.
        epsilon: Maximum L-infinity perturbation in pixel units.
        random_start: ``legacy_gaussian`` for CPU-seeded baseline noise or
            ``uniform`` for a full-budget random perturbation.
        pixel_projection: ``legacy`` for original clipping semantics or
            ``valid`` to additionally enforce valid source-plus-noise pixels.

    Returns:
        A fresh differentiable perturbation leaf on the source device.
    """
    if random_start == "legacy_gaussian":
        cpu_noise = torch.randn(source.shape, dtype=source.dtype, device="cpu")
        proposed = (16.0 / 255.0 * cpu_noise).to(source.device)
        if pixel_projection == "legacy":
            if not math.isfinite(epsilon) or epsilon < 0 or epsilon > 255:
                raise ValueError("epsilon must be in [0, 255]")
            return proposed.detach().requires_grad_(True)
    elif random_start == "uniform":
        proposed = torch.empty_like(source).uniform_(-epsilon, epsilon)
    else:
        raise ValueError("Unknown random start")
    return project_delta(source, proposed, epsilon, pixel_projection).requires_grad_(True)


def _per_sample_normalize(gradient):
    """Normalize a direction to unit mean absolute magnitude per image."""
    magnitude = gradient.detach().abs().flatten(1).mean(dim=1)
    safe = magnitude.clamp_min(1e-12).view(-1, 1, 1, 1)
    return gradient / safe


def combine_gradients(image_gradient, text_gradient, weight, mode="raw"):
    """Combine ascent directions for InfoNCE and the minimized text loss.

    ``text_gradient`` is d(text_loss)/d(delta); its ascent direction is thus
    ``-text_gradient``. When no text loss is active, pass None. Gradients are
    combined independently per batch item, without gradients through the
    scale normalization or the conflict projection.

    ``conflict_aware`` projects a conflicting text direction orthogonally to
    the normalized image direction. This preserves a nonnegative first-order
    inner product with the image gradient, but does not guarantee black-box
    success or improvement under a finite pixel update.
    """
    if mode not in ("raw", "balanced", "conflict_aware"):
        raise ValueError("Unknown gradient fusion mode")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("text loss weight must be finite and nonnegative")
    if not torch.isfinite(image_gradient).all():
        raise ValueError("Nonfinite image objective gradient")
    if text_gradient is None or weight == 0:
        return image_gradient
    if image_gradient.shape != text_gradient.shape or not torch.isfinite(text_gradient).all():
        raise ValueError("Invalid text objective gradient")
    if mode == "raw":
        return image_gradient - weight * text_gradient

    image_direction = _per_sample_normalize(image_gradient)
    text_direction = _per_sample_normalize(-text_gradient)
    if mode == "conflict_aware":
        flat_image = image_direction.flatten(1)
        flat_text = text_direction.flatten(1)
        dot = (flat_image * flat_text).sum(dim=1, keepdim=True)
        norm_sq = flat_image.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
        correction = dot.clamp(max=0) / norm_sq
        text_direction = (flat_text - correction * flat_image).view_as(text_direction)
    return image_direction + weight * text_direction


@torch.no_grad()
def gradient_diagnostics(image_gradient, text_gradient):
    """Return batch-mean gradient magnitudes and their cosine agreement.

    A positive cosine indicates that the image and negative-text ascent
    directions agree locally; a negative one indicates a gradient conflict.
    """
    image_flat = image_gradient.flatten(1).float()
    result = {"image_mean_abs": float(image_flat.abs().mean())}
    if text_gradient is None:
        return result
    text_flat = (-text_gradient).flatten(1).float()
    cosine = torch.nn.functional.cosine_similarity(image_flat, text_flat, dim=1, eps=1e-12)
    result.update(text_mean_abs=float(text_flat.abs().mean()), ascent_cosine=float(cosine.mean()),
                  conflict_fraction=float((cosine < 0).float().mean()))
    return result


@torch.no_grad()
def momentum_step(source, delta, momentum, gradient, alpha, epsilon, pixel_projection="legacy"):
    """Perform one momentum sign-ascent step and return a fresh gradient leaf.

    The 0.9 momentum coefficient matches the original MI-FGSM loop. The next
    delta has no backpropagation history, so one iteration's graph cannot
    accumulate into the next. Projection is applied after every update.
    """
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if delta.shape != momentum.shape or delta.shape != gradient.shape:
        raise ValueError("delta, momentum and gradient must have matching shapes")
    if not torch.isfinite(momentum).all() or not torch.isfinite(gradient).all():
        raise ValueError("Nonfinite optimization state")
    next_momentum = 0.9 * momentum + gradient
    proposed = delta + alpha * next_momentum.sign()
    next_delta = project_delta(source, proposed, epsilon, pixel_projection).requires_grad_(True)
    return next_delta, next_momentum.detach()
