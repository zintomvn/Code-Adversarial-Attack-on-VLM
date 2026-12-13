"""Exp26 surrogate wrapper around models.Surrogate (the frozen CLIP surrogates; optimisation only).

encode(x) returns the unit global feature, the full token tensor H_full [V, 1+N, d] captured by a forward hook
on the INPUT of the last vision block (output of encoder.layers[-2]), and the patch tokens H_full[:, 1:].
The attack differentiates with respect to H_full itself: final-layer patch tokens do not reach the pooled CLS
output, so their gradient is zero.

dense(H_full) is the MaskCLIP dense feature used only for grounding. text() embeds arbitrary strings.
No weight is loaded or downloaded here; the wrapped base object is created by models.load_surrogates (MoLab).
"""
from collections import namedtuple

import torch

from core import unit

Encoded = namedtuple('Encoded', 'global_ full patches')
HOOK_LAYER = -2


class Surrogate26:
    def __init__(self, base):
        self.base = base
        self.model = base.model
        self.device = base.device
        self.normalizer = base.normalizer

    def encode(self, pixels):
        """pixels: [V, 3, H, W] in 0..255 (differentiable). Returns Encoded(global [V, D], full [V, 1+N, d], patches)."""
        layer = self.model.vision_model.encoder.layers[HOOK_LAYER]
        captured = []

        def hook(module, inputs, output):
            captured.append(output[0] if isinstance(output, tuple) else output)

        handle = layer.register_forward_hook(hook)
        try:
            output = self.model.vision_model(pixel_values=self.normalizer(pixels))
        finally:
            handle.remove()  # removed even when the forward raises
        if len(captured) != 1:
            raise RuntimeError(f'Hook captured {len(captured)} tensors; expected exactly one')
        full = captured[0]
        global_feature = unit(self.model.visual_projection(output.pooler_output))
        return Encoded(global_feature, full, full[:, 1:])

    @torch.no_grad()
    def dense(self, full):
        """MaskCLIP-style dense features from the last block's value path. full: [V, 1+N, d] -> [V, N, D] unit."""
        last = self.model.vision_model.encoder.layers[-1]
        x = last.layer_norm1(full)
        x = last.self_attn.out_proj(last.self_attn.v_proj(x))
        x = self.model.visual_projection(self.model.vision_model.post_layernorm(x))
        return unit(x)[:, 1:]

    @torch.no_grad()
    def text(self, captions):
        """Unit sentence embeddings [n, D] for a list of strings (no truncation; the CLIP limit is enforced)."""
        return self.base.phrases(list(captions))[0]

    @torch.no_grad()
    def single_text(self, caption):
        """Same computation as Exp16's single_text: get_text_features on one caption, then unit."""
        inputs = self.base.tokenizer([caption], padding=True, return_tensors='pt').to(self.device)
        output = self.model.get_text_features(**inputs)
        if hasattr(output, 'pooler_output'):
            output = output.pooler_output
        return unit(output)[0]


def wrap(bases):
    return [Surrogate26(base) for base in bases]
