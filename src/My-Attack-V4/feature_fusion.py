"""Ablations for balancing CLIP, InternVL and DINO in image InfoNCE.

Raw concatenation reproduces the existing V4 objective. Normalized modes
equalize the relative norms of frozen surrogate representations while
preserving image-to-feature gradients through all three model families.
"""

import math

import torch
import torch.nn.functional as F


FUSION_MODES = ("raw", "model_balanced", "family_balanced")


def fuse_image_surrogates(clip_features, internvl_features, dino_features, mode="raw"):
    """Fuse source, target or adversarial image features consistently.

    Args:
        clip_features: Ordered, nonempty sequence of [B, D_i] CLIP vectors.
            All three image roles must provide the same backbone order.
        internvl_features: Mean-pooled InternVL vectors [B, D_iv].
        dino_features: DINO vectors [B, D_dino].
        mode: ``raw`` preserves the original concatenation;
            ``model_balanced`` assigns unit norm to each individual model;
            ``family_balanced`` assigns unit total norm to the CLIP ensemble,
            InternVL and DINO by scaling each normalized CLIP model by
            1 / sqrt(number_of_clip_models).

    Returns:
        Fused [B, sum(D_i) + D_iv + D_dino] vectors. The normalized modes
        operate in float32 and retain autograd for adversarial features.

    Raises:
        ValueError: For unrecognized modes or incompatible feature shapes.
    """
    if mode not in FUSION_MODES:
        raise ValueError(f"Feature fusion mode must be one of {FUSION_MODES}.")
    if not isinstance(clip_features, (list, tuple)) or not clip_features:
        raise ValueError("CLIP features must be a nonempty ordered sequence.")
    branches = [*clip_features, internvl_features, dino_features]
    if any(not isinstance(branch, torch.Tensor) or branch.ndim != 2 for branch in branches):
        raise ValueError("Every surrogate feature must be a [B, D] tensor.")
    batch, device = branches[0].shape[0], branches[0].device
    if batch == 0 or any(branch.shape[0] != batch or branch.shape[1] == 0 or branch.device != device
                         for branch in branches):
        raise ValueError("Surrogate features require a shared, nonempty batch and device.")
    if mode == "raw":
        return torch.cat(branches, dim=1)
    normalized = [F.normalize(branch.float(), dim=1, eps=1e-12) for branch in branches]
    if mode == "family_balanced":
        clip_scale = 1.0 / math.sqrt(len(clip_features))
        normalized[:len(clip_features)] = [branch * clip_scale for branch in normalized[:len(clip_features)]]
    return torch.cat(normalized, dim=1)


@torch.no_grad()
def surrogate_alignment_diagnostics(source, target, adversarial, image_index):
    """Measure individual surrogate branches without modifying optimization.

    Args:
        source: Ordered nonempty sequence of source CLIP, InternVL, DINO
            feature tensors, each [B, D_i] before feature fusion.
        target: Corresponding target feature tensors in the same order.
        adversarial: Corresponding crop features in the same order.
        image_index: Zero-based row within the current paired image batch.

    Returns:
        Mapping ``clip_0``, ..., ``internvl``, ``dino`` to source and target
        cosine similarity and original feature norms for this image. These
        measurements distinguish surrogate disagreement and scale imbalance.

    Raises:
        ValueError: If branches or image index cannot be aligned.
    """
    if not (len(source) >= 3 and len(source) == len(target) == len(adversarial)):
        raise ValueError("Source, target and adversarial surrogate branches must align.")
    if not isinstance(image_index, int) or image_index < 0:
        raise ValueError("image_index must be a nonnegative integer.")
    names = [f"clip_{index}" for index in range(len(source) - 2)] + ["internvl", "dino"]
    report = {}
    for name, src, tgt, adv in zip(names, source, target, adversarial):
        if (src.ndim != 2 or tgt.shape != src.shape or adv.shape != src.shape
                or image_index >= src.shape[0]):
            raise ValueError("Surrogate diagnostics require aligned [B, D] feature tensors.")
        src_row, tgt_row, adv_row = (features[image_index:image_index + 1].float()
                                     for features in (src, tgt, adv))
        report[name] = {
            "source_cosine": float(F.cosine_similarity(adv_row, src_row).item()),
            "target_cosine": float(F.cosine_similarity(adv_row, tgt_row).item()),
            "source_norm": float(src_row.norm().item()),
            "target_norm": float(tgt_row.norm().item()),
            "adversarial_norm": float(adv_row.norm().item()),
        }
    return report


def add_feature_fusion_arguments(parser):
    """Expose a single optional Stage 6 image-feature fusion flag on the CLI."""
    group = parser.add_argument_group("Stage 6 image-surrogate feature fusion")
    group.add_argument("--feature_fusion_mode", choices=FUSION_MODES, default="raw",
                       help="Raw concatenation or per-model/per-family normalized fusion.")


def validate_feature_fusion_arguments(args):
    """Reject unknown fusion modes before any image models are initialized."""
    if getattr(args, "feature_fusion_mode", "raw") not in FUSION_MODES:
        raise ValueError(f"Unknown feature_fusion_mode; choose one of {FUSION_MODES}.")
