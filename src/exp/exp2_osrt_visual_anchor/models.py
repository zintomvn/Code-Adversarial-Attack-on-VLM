"""Frozen original surrogate IDs/revisions; all model loading is MoLab only."""
import importlib.util
from pathlib import Path

import torch

from core import caption_centroid, unit


def baseline():
    path = Path(__file__).parent / 'vendor' / 'ladder.py'
    spec = importlib.util.spec_from_file_location('osrt_v2_original_ladder', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Surrogate:
    def __init__(self, repo, revision, device, allow_downloads, allowed_files):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, CLIPModel
        from torchvision import transforms
        try:
            snapshot = snapshot_download(repo, revision=revision, local_files_only=True,
                                         allow_patterns=allowed_files)
        except Exception:
            if not allow_downloads:
                raise
            snapshot = snapshot_download(repo, revision=revision, allow_patterns=allowed_files)
        self.repo, self.revision, self.snapshot = repo, revision, snapshot
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = CLIPModel.from_pretrained(snapshot, local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.normalizer = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.Lambda(lambda image: image.clamp(0, 255) / 255), transforms.CenterCrop(224),
            transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])

    def image(self, pixels, include_legacy=False, include_local=False):
        # The global path is identical to ladder.projected_global_local, without
        # unnecessary k-means. Local patch tokens receive the same frozen final
        # LayerNorm and visual_projection as CLIP's pooled image representation.
        output = self.model.vision_model(pixel_values=self.normalizer(pixels),
                                         output_hidden_states=include_local)
        global_feature = unit(self.model.visual_projection(output.pooler_output))
        patches = self.model.vision_model.post_layernorm(output.last_hidden_state[:, 1:, :])
        patches = unit(self.model.visual_projection(patches))[0]
        if include_local:
            depth = self.model.config.vision_config.num_hidden_layers
            mid = unit(output.hidden_states[depth // 2][:, 1:, :])
            final = unit(output.last_hidden_state[:, 1:, :])
            local = unit(torch.cat((mid, final), dim=-1))[0]
            return global_feature, patches, local
        if include_legacy:
            raw = output.last_hidden_state[:, 1:, :]
            legacy = (raw / raw.norm(dim=1, keepdim=True).clamp_min(1e-8))[0]
            return global_feature, patches, legacy
        return global_feature, patches

    @torch.no_grad()
    def text(self, captions):
        if len(captions) != 5 or len(set(captions)) != 5:
            raise ValueError('Five distinct independent LLaVA captions required')
        full = self.tokenizer(captions, padding=True, return_tensors='pt', truncation=False)
        maximum = self.model.config.text_config.max_position_embeddings
        if full.input_ids.shape[1] > maximum:
            raise ValueError(f'Caption exceeds {maximum}-token CLIP context; do not silently truncate')
        inputs = full.to(self.device)
        output = self.model.text_model(**inputs)
        sentence = unit(self.model.text_projection(output.pooler_output))
        projected_tokens = unit(self.model.text_projection(output.last_hidden_state))
        groups = []
        for row, ids, mask in zip(projected_tokens, inputs.input_ids, inputs.attention_mask):
            keep = mask.bool() & (ids != self.tokenizer.bos_token_id) & (ids != self.tokenizer.eos_token_id)
            if not bool(keep.any()):
                raise ValueError('Empty content-token group')
            groups.append(row[keep].detach())
        return caption_centroid(sentence), groups


    @torch.no_grad()
    def phrases(self, texts):
        inputs = self.tokenizer(texts, padding=True, truncation=False, return_tensors='pt').to(self.device)
        if inputs.input_ids.shape[1] > self.model.config.text_config.max_position_embeddings:
            raise ValueError('Phrase exceeds CLIP context')
        output = self.model.text_model(**inputs)
        sentences = unit(self.model.text_projection(output.pooler_output))
        tokens = unit(self.model.text_projection(output.last_hidden_state))
        groups = []
        for row, ids, mask in zip(tokens, inputs.input_ids, inputs.attention_mask):
            keep = mask.bool() & (ids != self.tokenizer.bos_token_id) & (ids != self.tokenizer.eos_token_id)
            groups.append(row[keep].detach())
        return sentences, groups


def load_surrogates(device, allow_downloads=False):
    inventory = baseline().CLIP_SNAPSHOTS
    return [Surrogate(repo, specification[0], device, allow_downloads, list(specification[1]))
            for repo, specification in inventory.items()]
