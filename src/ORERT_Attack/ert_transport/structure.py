"""ERT target structure: entity-scene nodes built once per pair from the clean target (no gradient).

Conventions: a = unit(H - c) for patch tokens H; nodes z_k are unit vectors in the same centred space. Plans are
[V, N, K] (views, patches, nodes). Everything accepts float64.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def unit(value, dim=-1):
    """Row normalisation of the transport code (eps 1e-12, no dtype cast)."""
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
    q: torch.Tensor               # [E, 2] entity positions (y, x)
    neighbours: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    entity_count: int = 0


def build_structure(tokens_target, tokens_source, dense_target, entity_text, background_text, side, edges,
                    heat_tau=0.5, entity_mass=0.6):
    """Entity-scene structure from the clean target. tokens_*: [N, d] patch tokens of the full clean images.
    dense_target: [N, D] unit MaskCLIP features. entity_text: [E, D] unit. background_text: [D] unit.
    Entity nodes share entity_mass equally; the four quadrant scene nodes share 1 - entity_mass."""
    scene_mass = 1.0 - entity_mass
    pos = patch_positions(side, dtype=tokens_target.dtype, device=tokens_target.device)
    centre = 0.5 * (tokens_target.mean(0) + tokens_source.mean(0))
    heat = dense_target @ entity_text.T - (dense_target @ background_text)[:, None]      # [N, E]
    mean = heat.mean(0, keepdim=True)
    spread = heat.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    scores = (heat - mean) / spread                                                      # z-score over patches
    weights = torch.softmax(scores / heat_tau, dim=0)                                    # [N, E]
    entity_count = entity_text.shape[0]
    entity_vectors = unit(weights.T @ tokens_target - centre)                            # [E, d]
    q = weights.T @ pos                                                                  # [E, 2]
    top = pos[:, 0] < 0.5
    left = pos[:, 1] < 0.5
    quadrants = [top & left, top & ~left, ~top & left, ~top & ~left]
    scene_vectors = torch.stack([unit(tokens_target[m].mean(0) - centre) for m in quadrants])
    z = torch.cat([entity_vectors, scene_vectors], dim=0)
    mass = torch.cat([torch.full((entity_count,), entity_mass / entity_count, dtype=z.dtype, device=z.device),
                      torch.full((4,), scene_mass / 4, dtype=z.dtype, device=z.device)])
    return Structure(centre=centre, z=z, mass=mass, q=q, neighbours=neighbour_lists(entity_count, edges),
                     edges=[tuple(e) for e in edges], entity_count=entity_count)
