"""Optional image-grounded caption anchors for the existing CLIP objective.

Each CLIP backbone ranks only its own K captions against its source or target
image. The default mean mode exactly reproduces the original text fusion;
softmax and top1 are isolated ablations that require no extra model weights.
"""

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def select_caption_anchor(image_features, caption_vectors, mode="mean", temperature=0.1):
    """Pool a caption bank using its corresponding image as a frozen reference.

    Args:
        image_features: One backbone's image embeddings [B, D].
        caption_vectors: Its image-specific caption bank [B, K, D].
        mode: ``mean`` for the legacy arithmetic mean, ``softmax`` for a
            differentiable-looking but frozen cosine-softmax average, or
            ``top1`` for the best grounded single caption per image.
        temperature: Positive softmax temperature, ignored by other modes.

    Returns:
        A detached [B, D] text anchor in the backbone's original feature space.
        Pooling never mixes features across backbones or image pairs.
    """
    if mode not in ("mean", "softmax", "top1"):
        raise ValueError("caption anchor mode must be mean, softmax or top1.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("caption anchor temperature must be finite and positive.")
    if image_features.ndim != 2 or caption_vectors.ndim != 3:
        raise ValueError("Expected image [B,D] and caption bank [B,K,D].")
    batch, dimension = image_features.shape
    if (batch == 0 or dimension == 0 or caption_vectors.shape[0] != batch
            or caption_vectors.shape[1] == 0 or caption_vectors.shape[2] != dimension):
        raise ValueError("Caption bank shape must match nonempty image features.")
    if not torch.isfinite(image_features).all() or not torch.isfinite(caption_vectors).all():
        raise ValueError("Image and caption anchors require finite vectors.")
    captions = caption_vectors.detach().to(device=image_features.device, dtype=torch.float32)
    if mode == "mean":
        return captions.mean(dim=1)
    if (image_features.norm(dim=-1) == 0).any() or (captions.norm(dim=-1) == 0).any():
        raise ValueError("Cosine caption anchoring requires nonzero image and text vectors.")
    image = F.normalize(image_features.detach().float(), dim=-1)
    scores = torch.bmm(F.normalize(captions, dim=-1), image.unsqueeze(-1)).squeeze(-1)
    if mode == "top1":
        return captions[torch.arange(batch, device=captions.device), scores.argmax(dim=1)]
    weights = torch.softmax(scores / temperature, dim=1)
    return torch.bmm(weights.unsqueeze(1), captions).squeeze(1)


def add_caption_anchor_arguments(parser):
    """Register independent Stage 4 caption-anchor ablations on the CLI."""
    group = parser.add_argument_group("Stage 4 image-grounded caption anchors")
    group.add_argument("--caption_anchor_mode", choices=("mean", "softmax", "top1"), default="mean")
    group.add_argument("--caption_anchor_temperature", type=float, default=0.1)


def validate_caption_anchor_arguments(args):
    """Validate optional caption anchor settings before loading GPU models."""
    if getattr(args, "caption_anchor_mode", "mean") not in ("mean", "softmax", "top1"):
        raise ValueError("Unknown caption anchor mode.")
    temperature = getattr(args, "caption_anchor_temperature", 0.1)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("caption_anchor_temperature must be finite and positive.")
