"""Frozen CLIP surrogate shared by ClipB16 / ClipB32 / ClipLaion (optimisation only, never used for measurement).

encode(x) returns the unit global feature, the full token tensor H_full [V, 1+N, d] captured by a forward hook on the
output of vision encoder layers[-2] (the INPUT of the last block), and the patch tokens H_full[:, 1:]. The attack
differentiates with respect to the images; the hook only exposes tokens for the local transport term.
dense(H_full) is the MaskCLIP-style dense feature used only to ground entities on the clean target.
Weights are fetched from a pinned (repo, revision, files) snapshot, inside MoLab only; the sha256 of every pinned file is
checked at load time (utils.verify_snapshot).
"""
from collections import namedtuple

import torch
from torch import nn
from torchvision import transforms

from utils import require_molab, unit, verify_snapshot

Encoded = namedtuple('Encoded', 'global_ full patches')
HOOK_LAYER = -2


class BaseFeatureExtractor(nn.Module):
    """Subclasses set REPO, REVISION, FILES (file name -> sha256 of the pinned snapshot) and optionally ALIASES."""
    REPO = None
    REVISION = None
    FILES = {}
    ALIASES = {}

    def __init__(self, device='cpu', allow_downloads=False):
        super(BaseFeatureExtractor, self).__init__()
        require_molab()
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, CLIPModel
        repo = self.ALIASES.get(self.REPO, self.REPO)
        allowed = list(self.FILES)
        try:
            # a local snapshot that is incomplete (interrupted download) or not as pinned is not trusted
            snapshot = snapshot_download(repo, revision=self.REVISION, local_files_only=True,
                                         allow_patterns=allowed)
            verify_snapshot(snapshot, self.FILES)
        except Exception:
            if not allow_downloads:
                raise
            snapshot = snapshot_download(repo, revision=self.REVISION, allow_patterns=allowed)
            # sha256 of every pinned file; a mismatch after a fresh download is final and raises SnapshotMismatch
            verify_snapshot(snapshot, self.FILES)
        self.repo, self.revision, self.snapshot = repo, self.REVISION, snapshot
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = CLIPModel.from_pretrained(snapshot, local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.normalizer = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.Lambda(lambda image: image.clamp(0, 255) / 255), transforms.CenterCrop(224),
            transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])

    def forward(self, x):
        """Unit global feature [V, D] of images in 0..255, so that ClipB16FeatureExtractor()(x) works as in MPCAttack."""
        return self.encode(x).global_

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
    def text(self, phrases):
        """Unit sentence embeddings [n, D] for a list of strings (no truncation; the CLIP context limit is enforced)."""
        inputs = self.tokenizer(list(phrases), padding=True, truncation=False, return_tensors='pt').to(self.device)
        if inputs.input_ids.shape[1] > self.model.config.text_config.max_position_embeddings:
            raise ValueError('Phrase exceeds CLIP context')
        output = self.model.text_model(**inputs)
        return unit(self.model.text_projection(output.pooler_output))

    @torch.no_grad()
    def single_text(self, caption):
        """get_text_features on one caption, then unit: [D]."""
        inputs = self.tokenizer([caption], padding=True, return_tensors='pt').to(self.device)
        output = self.model.get_text_features(**inputs)
        if hasattr(output, 'pooler_output'):
            output = output.pooler_output
        return unit(output)[0]
