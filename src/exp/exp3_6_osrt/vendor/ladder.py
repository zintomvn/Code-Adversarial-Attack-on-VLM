"""FOA->H57 component ladder constructor v1 (admission h57_foa_harness_ladder_admission_v1).

F0 is the official FOA fgsm path (attack_foa_baseline_v1: source+target
RandomResizedCrop .5-.9, global cosine + 0.2 local OT over K=10 k-means token
centres, dynamic model weights, alpha 1, epsilon 16, 300 steps), using FOA's own
surrogate extractors and EnsembleFeatureLoss_OT_foa_attack. Each S-arm switches
exactly one component toward the H57 initializer; everything else, including the
per-pair/per-step crop rectangles and k-means RNG, is identical across arms.

This module only optimizes with the three construction CLIPs. It never loads a
held-out measuring encoder; measurement lives in a separate observer script.
Pure-python helpers (arm table, crop sampler, seeds) import without torch so the
CPU contract tests can check them.
"""
import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import random
import sys
import time
import zipfile

SEED = 2023
PAIRS = (0, 1, 10, 11, 12, 13, 14, 15, 16, 17)
INPUT_RES = 224
EPSILON = 16
ALPHA = 1
STEPS = 300
CROP_SCALE = (0.5, 0.9)
CROP_RATIO = (3.0 / 4.0, 4.0 / 3.0)
CLUSTER_NUMBER = 10
LOCAL_WEIGHT = 0.2          # FOA: loss_list[i] + 0.2 * loss_local_list[i]
BACKBONES = ('B16', 'B32', 'Laion')
# H57 constants (eda_h57_control_regional_core.py)
FUSION_LAMBDA = 0.6
POSITIVE_OMEGA = 2.0
TEMPERATURE = 0.2
MPC_MOMENTUM = 0.9

F0_COMPONENTS = {
    'target_image': 'original',     # original target 224 vs H57 diffusion guide
    'global_target': 'image',       # image feature vs .6 image + .4 caption text
    'target_crop': True,
    'adv_crop': True,
    'global_loss': 'cosine',        # FOA global cosine vs H57 contrastive CE
    'local_ot': True,
    'momentum': 0.0,                # plain FGSM sign step vs MI-FGSM .9
}
SWAPS = {
    'S1_guide_target': ('target_image', 'guide'),
    'S2_fused_text': ('global_target', 'fused_text'),
    'S3_no_target_crop': ('target_crop', False),
    'S4_no_adv_crop': ('adv_crop', False),
    'S5_h57_global_loss': ('global_loss', 'h57_ce'),
    'S6_no_ot': ('local_ot', False),
    'S7_momentum': ('momentum', MPC_MOMENTUM),
}
ARMS = ('F0',) + tuple(SWAPS)
TRACE_STEPS = (1, 2, 4, 50, 100, 200, 300)

INPUTS_ZIP_SHA256 = '3bd007e5c9b12b317e1a395dfe60a0f186bb10d84cc0709145cbd960c2c94637'
FOA_SOURCE_SHA256 = {
    'surrogates/__init__.py': '4d35c2cde4eab1a3989379e6cb9ce04a206f0604009bdd75031f99f9bcd65436',
    'surrogates/FeatureExtractors/__init__.py': 'aa67e02cfc822af7ae778684017c7934b64800b408d702e53df8d194e44a5735',
    'surrogates/FeatureExtractors/Base.py': 'c5984a4a9622799c1e57580f51c2f59bea860ff04bc42b74bca80a3c8b787f84',
    'surrogates/FeatureExtractors/ClipB16.py': '3a0f05ea4f3c90b7a1d32a9abdbd05fb3ca04a757f4196bd0e927d1527242f3d',
    'surrogates/FeatureExtractors/ClipB32.py': 'a262ddaaa7483c16ad589599d8da68edd5a16a54a0662060d08994d3e732c6bd',
    'surrogates/FeatureExtractors/ClipL336.py': '1293f0578d390bd271ad6ad44fbf28c04bd1bb638ddcd0c10bad1aebca21a5eb',
    'surrogates/FeatureExtractors/ClipLaion.py': 'eee6aeaf7a9adcbfc51e17c3619a6b4872116b3ffd95e883247f7a13a71b4314',
    'generate_adversarial_samples_foa_attack.py': '9b96b3b5af3c48e6d6ca4c3e72381efb604efac230029adacc8f43cdd2b3bbfd',
    'config/attack_foa_baseline_v1.yaml': '5cfb16fc7575620445b557ff95ebfcb35abcd417c6c23fce22d506bdd8343418',
}
# Same frozen snapshots as the H57 control/Pair 11 workers (clip_setup.json).
# FOA asks for "laion/CLIP-ViT-G-14-..."; H57 resolves that id to the g-14 snapshot.
CLIP_SNAPSHOTS = {
    'openai/clip-vit-base-patch16': ('57c216476eefef5ab752ec549e440a49ae4ae5f3', {
        'pytorch_model.bin': 'ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0',
        'config.json': 'eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad',
        'preprocessor_config.json': '910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd',
        'merges.txt': '9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a',
        'special_tokens_map.json': 'f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf',
        'tokenizer.json': 'a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4',
        'tokenizer_config.json': '3f74b6a4d97fee70b3b96921a687fc5e3f2fb583f5f81e7c178c0c22281beade',
        'vocab.json': '3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69'}),
    'openai/clip-vit-base-patch32': ('3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', {
        'pytorch_model.bin': 'a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f',
        'config.json': 'b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770',
        'preprocessor_config.json': '910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd',
        'merges.txt': 'f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85',
        'special_tokens_map.json': 'f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf',
        'tokenizer_config.json': '34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad',
        'tokenizer.json': 'b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842',
        'vocab.json': '5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363'}),
    'laion/CLIP-ViT-g-14-laion2B-s12B-b42K': ('4b0305adc6802b2632e11cbe6606a9bdd43d35c9', {
        'model.safetensors': '384d67c1233d709ed1901bfca2ca1ed014f7cb5740e84a7bc4b964b42c131b08',
        'config.json': '6c4264ba545a6e70ef78dfda24d975e7035dc2481387da603b3f2e53c36bad47',
        'merges.txt': '9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a',
        'preprocessor_config.json': '910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd',
        'special_tokens_map.json': 'f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf',
        'tokenizer_config.json': 'e19f34ef773563fb695f96cfcae1e4c7b112ab6ad532f6962061df5242d924f0',
        'tokenizer.json': 'b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842',
        'vocab.json': '5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363'}),
}
REPO_ALIASES = {'laion/CLIP-ViT-G-14-laion2B-s12B-b42K': 'laion/CLIP-ViT-g-14-laion2B-s12B-b42K'}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- pure helpers

def arm_components(arm):
    if arm == 'F0':
        return dict(F0_COMPONENTS)
    key, value = SWAPS[arm]
    components = dict(F0_COMPONENTS)
    components[key] = value
    return components


def step_seed(pair_id, step, purpose):
    """Seed for one pair/step/purpose. Deliberately independent of the arm."""
    digest = hashlib.sha256(f'{SEED}:{pair_id:04d}:{step}:{purpose}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % (2 ** 63 - 1)


def crop_rectangle(pair_id, step, role, height=INPUT_RES, width=INPUT_RES,
                   scale=CROP_SCALE, ratio=CROP_RATIO):
    """torchvision RandomResizedCrop.get_params, drawn from a seeded private stream.

    Same sampling rule (area fraction, log-uniform aspect, 10 tries, centre
    fallback); the stream depends only on (pair, step, role), so every arm that
    crops a role sees the same rectangle at the same step.
    """
    rng = random.Random(step_seed(pair_id, step, 'crop:' + role))
    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * rng.uniform(scale[0], scale[1])
        aspect = math.exp(rng.uniform(*log_ratio))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            return rng.randint(0, height - h), rng.randint(0, width - w), h, w
    in_ratio = width / height
    if in_ratio < min(ratio):
        w, h = width, int(round(width / min(ratio)))
    elif in_ratio > max(ratio):
        h, w = height, int(round(height * max(ratio)))
    else:
        w, h = width, height
    return (height - h) // 2, (width - w) // 2, h, w


def uses_official_loss(components):
    """F0, S1, S3, S4 and S7 keep FOA's loss object untouched."""
    return (components['global_loss'] == 'cosine' and components['global_target'] == 'image'
            and components['local_ot'])


def rng_seeds(pair_id, step):
    """Global numpy/torch seeds reset at the start of every step (k-means init
    uses np.random.choice; kmeans_pytorch's empty-cluster refill uses torch)."""
    return step_seed(pair_id, step, 'numpy') % (2 ** 32), step_seed(pair_id, step, 'torch')


# --------------------------------------------------------------- torch section

class SeededCrop:
    """Stand-in for FOA's RandomResizedCrop/Identity with per-step seeded params."""

    def __init__(self, pair_id, role, enabled):
        self.pair_id, self.role, self.enabled = pair_id, role, enabled
        self.step = None
        self.log = []

    def __call__(self, image):
        if not self.enabled:
            return image  # FOA uses torch.nn.Identity() when the crop flag is off
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF
        top, left, h, w = crop_rectangle(self.pair_id, self.step, self.role, *image.shape[-2:])
        self.log.append([self.step, top, left, h, w])
        # RandomResizedCrop defaults: size (224,224), BILINEAR, antialias=True.
        return TF.resized_crop(image, top, left, h, w, [INPUT_RES, INPUT_RES],
                               InterpolationMode.BILINEAR, antialias=True)


def projected_global_local(model, x):
    """One vision forward: CLIP joint-space image embedding (for text fusion) and
    the same normalized patch tokens FOA's global_local_features returns."""
    pixel_values = model.normalizer(x)
    kwargs = {'output_attentions': True} if type(model).__name__ == 'ClipLaionFeatureExtractor' else {}
    out = model.model.vision_model(pixel_values=pixel_values, **kwargs)
    tokens = out.last_hidden_state
    local = tokens[:, 1:, :]
    local = local / local.norm(dim=1, keepdim=True)  # FOA normalizes over dim=1 verbatim
    projected = model.model.visual_projection(out.pooler_output)
    projected = projected / projected.norm(dim=1, keepdim=True)
    return projected, local


def make_ladder_classes(base_module):
    """Subclass FOA's official extractor/loss, changing only the switched term."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    ExtractorBase = base_module.EnsembleFeatureExtractor_ot
    LossBase = base_module.EnsembleFeatureLoss_OT_foa_attack

    class ProjectedExtractor(ExtractorBase):
        """S2 only: global feature in CLIP joint space so it can meet caption text."""

        def forward(self, x):
            features, features_local = {}, {}
            for i, model in enumerate(self.extractors):
                projected, local = projected_global_local(model, x.to(x.device))
                features[i] = projected.squeeze()
                features_local[i] = self.get_cluster_center(local[0], x.device).unsqueeze(0)
            return features, features_local

    class LadderLoss(LossBase):
        def __init__(self, extractors, components, source_global=None, text_features=None):
            super().__init__(extractors, cluster_number=CLUSTER_NUMBER)
            self.components = dict(components)
            self.source_global = source_global
            self.text_features = text_features
            if components['global_loss'] == 'h57_ce':
                assert source_global is not None and len(source_global) == len(extractors)
            if components['global_target'] == 'fused_text':
                assert text_features is not None and len(text_features) == len(extractors)

        @torch.no_grad()
        def set_ground_truth(self, x):
            if self.components['global_target'] != 'fused_text':
                return super().set_ground_truth(x)
            self.ground_truth.clear()
            self.ground_truth_local.clear()
            for model, text in zip(self.extractors, self.text_features):
                projected, local = projected_global_local(model, x.to(x.device))
                cluster_center = self.get_cluster_center(local.squeeze(0), x.device).unsqueeze(0)
                # H57 fusion of unit image and unit text features (FUSION_LAMBDA .6).
                self.ground_truth.append(FUSION_LAMBDA * projected + (1 - FUSION_LAMBDA) * text)
                self.ground_truth_local.append(cluster_center)

        def global_term(self, index, gt, feature):
            if self.components['global_loss'] == 'cosine':
                return self.OT(gt, feature)  # FOA: single-vector OT == cosine
            positive = F.cosine_similarity(feature, gt, dim=-1)
            negative = F.cosine_similarity(feature, self.source_global[index], dim=-1)
            logits = torch.stack([positive * POSITIVE_OMEGA / TEMPERATURE, negative / TEMPERATURE], dim=1)
            # H57 maximizes -CE with the target as the correct class.
            return -F.cross_entropy(logits, torch.zeros(1, device=feature.device, dtype=torch.long),
                                    reduction='sum')

        def __call__(self, feature_dict, feature_local_dict, y=None):
            # Line-for-line FOA __call__; only global_term and the local switch differ.
            loss_list, loss_local_list = [], []
            for index, model in enumerate(self.extractors):
                gt_local = self.ground_truth_local[index].squeeze(0)
                gt = self.ground_truth[index]
                feature = feature_dict[index].unsqueeze(0)
                feature_local = feature_local_dict[index].squeeze(0)
                local_loss = self.OT(gt_local, feature_local) if self.components['local_ot'] else None
                feat_loss = self.global_term(index, gt, feature)
                loss_list.append(feat_loss)
                loss_local_list.append(local_loss)
            if self.components['local_ot']:
                total_losses = [loss_list[i] + LOCAL_WEIGHT * loss_local_list[i] for i in range(len(self.extractors))]
            else:
                total_losses = list(loss_list)
            if len(self.previous_loss_list) == 0:
                self.previous_loss_list = [l.detach() for l in total_losses]
            weights = []
            for i in range(len(self.extractors)):
                weights.append(total_losses[i].item() / (self.previous_loss_list[i].item() + 1e-8))
            T, K = 1.0, len(weights)
            weights_softmax = np.exp(np.array(weights) / T)
            weights_softmax /= np.sum(weights_softmax)
            weights_softmax *= K
            for i in range(len(self.extractors)):
                self.previous_loss_list[i] = total_losses[i].detach()
            return sum(weights_softmax[i] * total_losses[i] for i in range(len(self.extractors)))

    return ProjectedExtractor, LadderLoss


def ladder_attack(extractor, loss, image_org, image_tgt, source_crop, target_crop, pair_id,
                  components, steps=STEPS, alpha=ALPHA, epsilon=EPSILON, on_step=None):
    """FOA fgsm_attack body (generate_adversarial_samples_foa_attack.py) with two
    additions: seeded per-step crops/RNG and the optional S7 momentum buffer."""
    import numpy as np
    import torch
    delta = torch.zeros_like(image_org, requires_grad=True)
    momentum = torch.zeros_like(image_org)
    decay = components['momentum']
    for epoch in range(steps):
        np_seed, torch_seed = rng_seeds(pair_id, epoch)
        np.random.seed(np_seed)
        torch.manual_seed(torch_seed)
        source_crop.step = target_crop.step = epoch
        with torch.no_grad():
            loss.set_ground_truth(target_crop(image_tgt))
        adv_image = image_org + delta
        adv_features, adv_features_local = extractor(adv_image)
        global_sim = loss(adv_features, adv_features_local)
        local_sim = None
        if components['adv_crop']:
            local_cropped = source_crop(adv_image)
            local_features, local_features_local = extractor(local_cropped)
            local_sim = loss(local_features, local_features_local)
            objective = local_sim
        else:
            objective = global_sim
        grad = torch.autograd.grad(objective, delta, create_graph=False)[0]
        if decay:
            momentum = momentum * decay + grad
            direction = momentum
        else:
            direction = grad
        delta.data = torch.clamp(delta + alpha * torch.sign(direction), min=-epsilon, max=epsilon)
        if on_step is not None:
            on_step(epoch + 1, objective, global_sim, local_sim, grad, delta)
    adv_image = image_org + delta
    return torch.clamp(adv_image / 255.0, 0.0, 1.0)


def quantized_linf(adv_unit, source_rgb):
    """Pixel L-inf of the saved 8-bit image (torchvision.save_image rounding)."""
    import numpy as np
    pixels = adv_unit.detach().mul(255).add_(0.5).clamp_(0, 255).to('cpu').byte()[0].permute(1, 2, 0).numpy()
    return int(np.abs(pixels.astype(np.int16) - source_rgb.astype(np.int16)).max()), pixels


# ------------------------------------------------------------------- runtime

def verify_foa_source(foa_root):
    root = pathlib.Path(foa_root)
    for rel, expected in FOA_SOURCE_SHA256.items():
        got = sha256((root / rel).read_bytes())
        assert got == expected, (rel, got)


def prepare_snapshots(cache_dir):
    from huggingface_hub import snapshot_download
    paths = {}
    for repo, (revision, files) in CLIP_SNAPSHOTS.items():
        path = pathlib.Path(snapshot_download(repo, revision=revision, cache_dir=str(cache_dir),
                                              allow_patterns=sorted(files)))
        for name, expected in files.items():
            got = sha256((path / name).read_bytes())
            assert got == expected, (repo, name, got)
        paths[repo] = str(path)
    for alias, repo in REPO_ALIASES.items():
        paths[alias] = paths[repo]
    return paths


def load_foa(foa_root, snapshots):
    """Import FOA's surrogates unchanged; resolve its hub ids to frozen snapshots."""
    verify_foa_source(foa_root)
    sys.path.insert(0, str(pathlib.Path(foa_root).resolve()))
    import surrogates
    from surrogates.FeatureExtractors import Base, ClipB16, ClipB32, ClipLaion

    class LocalFactory:
        def __init__(self, cls):
            self.cls = cls

        def from_pretrained(self, model_id, **kwargs):
            if model_id not in snapshots:
                raise ValueError(f'{model_id} is not in the frozen snapshot inventory')
            return self.cls.from_pretrained(snapshots[model_id], local_files_only=True, **kwargs)

    for module in (ClipB16, ClipB32, ClipLaion):
        module.CLIPModel = LocalFactory(module.CLIPModel)
        module.CLIPProcessor = LocalFactory(module.CLIPProcessor)
    backbone_map = {'B16': surrogates.ClipB16FeatureExtractor, 'B32': surrogates.ClipB32FeatureExtractor,
                    'Laion': surrogates.ClipLaionFeatureExtractor}
    return Base, backbone_map


def load_inputs(inputs_zip):
    import numpy as np
    from PIL import Image
    data = pathlib.Path(inputs_zip).read_bytes()
    assert sha256(data) == INPUTS_ZIP_SHA256, 'inputs bundle hash mismatch'
    pairs = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        manifest = json.loads(z.read('manifest.json'))
        for row in manifest['rows']:
            images = {}
            for role, ref in row['images'].items():
                raw = z.read(ref['member'])
                assert sha256(raw) == ref['png_sha256']
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                assert sha256(rgb.tobytes()) == ref['rgb_sha256'] and rgb.shape == (INPUT_RES, INPUT_RES, 3)
                images[role] = rgb
            assert sha256(row['target_caption'].encode()) == row['target_caption_sha256']
            pairs[row['pair_id']] = {'images': images, 'target_caption': row['target_caption'], 'row': row}
    assert sorted(pairs) == sorted(PAIRS)
    return pairs


def foa_tensor(rgb, device):
    """FOA transform_fn: Resize(224, bicubic) + CenterCrop(224) + to_tensor (0-255).
    The bundle already holds FOA-preprocessed 224 images; assert that is identity."""
    import numpy as np
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    transform = transforms.Compose([
        transforms.Resize(INPUT_RES, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(INPUT_RES)])
    again = np.asarray(transform(Image.fromarray(rgb)).convert('RGB'))
    assert np.array_equal(again, rgb), 'FOA preprocessing is not identity on the frozen 224 input'
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None].to(device)


def text_features(models, snapshots, text, device):
    import torch
    from transformers import AutoTokenizer
    repos = ['openai/clip-vit-base-patch16', 'openai/clip-vit-base-patch32', 'laion/CLIP-ViT-g-14-laion2B-s12B-b42K']
    out = []
    with torch.no_grad():
        for model, repo in zip(models, repos):
            tok = AutoTokenizer.from_pretrained(snapshots[repo], local_files_only=True)
            inputs = tok([text], padding=True, return_tensors='pt').to(device)
            value = model.model.get_text_features(**inputs)
            value = value.pooler_output if hasattr(value, 'pooler_output') else value
            out.append((value / value.norm(dim=1, keepdim=True)).float().detach())
    return out


def run(args):
    import numpy as np
    import torch
    import torchvision
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'schema': 'h57_foa_harness_ladder_constructor_v1', 'status': 'running', 'runs': {},
        'counts': {'attack_runs_complete': 0, 'attack_runs_failed': 0, 'surrogate_image_forward_rows': 0,
                   'surrogate_text_forward_rows': 0, 'backwards': 0, 'heldout_rows': 0,
                   'victim_calls': 0, 'judge_calls': 0},
        'attempts': []}
    receipt['attempts'].append({'started': time.time(), 'pid': os.getpid(),
                                'boot_id': _boot_id(), 'steps': args.steps, 'smoke': args.steps != STEPS})

    def save():
        tmp = receipt_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(receipt_path)

    save()
    try:
        receipt['worker_sha256'] = sha256(pathlib.Path(__file__).read_bytes())
        receipt['inputs_sha256'] = INPUTS_ZIP_SHA256
        receipt['versions'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                               'transformers': __import__('transformers').__version__,
                               'numpy': np.__version__}
        snapshots = prepare_snapshots(args.cache)
        Base, backbone_map = load_foa(args.foa_root, snapshots)
        import inspect
        from kmeans_pytorch import kmeans
        if 'iter_limit' not in inspect.signature(kmeans).parameters:
            raise RuntimeError('kmeans_pytorch without iter_limit; FOA baseline requires the pinned commit')
        receipt['versions']['kmeans_pytorch_file_sha256'] = sha256(pathlib.Path(inspect.getfile(kmeans)).read_bytes())
        device = 'cuda:0'
        torch.backends.cudnn.deterministic = True  # FOA set_environment
        torch.backends.cudnn.benchmark = False
        models = [backbone_map[name]().eval().to(device).requires_grad_(False) for name in BACKBONES]
        ProjectedExtractor, LadderLoss = make_ladder_classes(Base)
        official_extractor = Base.EnsembleFeatureExtractor_ot(models, cluster_number=CLUSTER_NUMBER)
        projected_extractor = ProjectedExtractor(models, cluster_number=CLUSTER_NUMBER)
        pairs = load_inputs(args.inputs)
        save()
        for pid in args.pairs:
            data = pairs[pid]
            sid = f'{pid:04d}'
            source = foa_tensor(data['images']['source'], device)
            target = foa_tensor(data['images']['target'], device)
            guide = foa_tensor(data['images']['guide'], device)
            source_global = text = None
            for arm in args.arms:
                key = f'{sid}/{arm}'
                if receipt['runs'].get(key, {}).get('status') == 'complete':
                    continue
                components = arm_components(arm)
                run_dir = out / 'runs' / sid / arm
                run_dir.mkdir(parents=True, exist_ok=True)
                entry = {'status': 'running', 'components': components, 'started': time.time()}
                receipt['runs'][key] = entry
                save()
                try:
                    # FOA set_environment(seed) before each independent pair/arm run.
                    random.seed(SEED)
                    np.random.seed(SEED)
                    torch.manual_seed(SEED)
                    torch.cuda.manual_seed(SEED)
                    os.environ['PYTHONHASHSEED'] = str(SEED)
                    if components['global_loss'] == 'h57_ce' and source_global is None:
                        with torch.no_grad():
                            source_global = [m.global_local_features(source)[0].detach() for m in models]
                        receipt['counts']['surrogate_image_forward_rows'] += len(models)
                    if components['global_target'] == 'fused_text' and text is None:
                        text = text_features(models, snapshots, data['target_caption'], device)
                        receipt['counts']['surrogate_text_forward_rows'] += len(models)
                    if uses_official_loss(components):
                        loss = Base.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=CLUSTER_NUMBER)
                        entry['loss_class'] = 'official EnsembleFeatureLoss_OT_foa_attack'
                    else:
                        loss = LadderLoss(models, components, source_global=source_global, text_features=text)
                        entry['loss_class'] = 'LadderLoss(official subclass)'
                    extractor = projected_extractor if components['global_target'] == 'fused_text' else official_extractor
                    target_image = guide if components['target_image'] == 'guide' else target
                    source_crop = SeededCrop(pid, 'adv', components['adv_crop'])
                    target_crop = SeededCrop(pid, 'target', components['target_crop'])
                    trace = []

                    def on_step(step, objective, global_sim, local_sim, grad, delta):
                        rows = 3 * len(models) if components['adv_crop'] else 2 * len(models)
                        receipt['counts']['surrogate_image_forward_rows'] += rows
                        receipt['counts']['backwards'] += 1
                        if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
                            raise FloatingPointError(f'non-finite objective/gradient at step {step}')
                        if step in TRACE_STEPS or step == args.steps:
                            trace.append({'step': step, 'objective': float(objective.detach()),
                                          'global': float(global_sim.detach()),
                                          'local': None if local_sim is None else float(local_sim.detach()),
                                          'grad_abs_max': float(grad.abs().max()),
                                          'linf_internal': float(delta.detach().abs().max())})
                        if step % 25 == 0:
                            entry['step'] = step
                            save()

                    adv = ladder_attack(extractor, loss, source, target_image, source_crop, target_crop, pid,
                                        components, steps=args.steps, on_step=on_step)
                    assert torch.isfinite(adv).all()
                    linf, pixels = quantized_linf(adv, data['images']['source'])
                    assert linf <= EPSILON, f'L-inf {linf} > {EPSILON}'
                    png = run_dir / 'adversarial.png'
                    torchvision.utils.save_image(adv[0], png)  # FOA's own save path
                    from PIL import Image
                    saved = np.asarray(Image.open(png).convert('RGB'))
                    assert np.array_equal(saved, pixels), 'saved PNG differs from rounded tensor'
                    (run_dir / 'trace.json').write_text(json.dumps(trace, indent=2) + '\n')
                    crop_logs = {'adv': source_crop.log, 'target': target_crop.log}
                    (run_dir / 'crops.json').write_text(json.dumps(crop_logs) + '\n')
                    entry.update(status='complete', finished=time.time(), steps=args.steps, linf_saved=linf,
                                 png_sha256=sha256(png.read_bytes()), rgb_sha256=sha256(saved.tobytes()),
                                 crop_log_sha256={k: sha256(json.dumps(v).encode()) if v else None
                                                  for k, v in crop_logs.items()},
                                 final_objective=trace[-1]['objective'] if trace else None)
                    receipt['counts']['attack_runs_complete'] += 1
                except BaseException as error:
                    entry.update(status='failed', error=repr(error), finished=time.time())
                    receipt['counts']['attack_runs_failed'] += 1
                    save()
                    raise
                save()
        receipt['status'] = 'complete' if all(
            receipt['runs'].get(f'{p:04d}/{a}', {}).get('status') == 'complete'
            for p in PAIRS for a in ARMS) and args.steps == STEPS else 'partial'
        save()
        if args.zip:
            package(out, pathlib.Path(args.zip))
    except BaseException as error:
        receipt['status'] = 'failed'
        receipt['error'] = repr(error)
        save()
        raise


def package(out, destination):
    assert not destination.exists(), 'refusing to overwrite a sealed constructor archive'
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix != '.tmp':
                z.write(path, path.relative_to(out).as_posix())
        z.write(__file__, 'provenance/' + pathlib.Path(__file__).name)


def _boot_id():
    try:
        return pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        return None


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--foa-root', required=True, help='directory holding FOA surrogates/ (pinned hashes)')
    p.add_argument('--inputs', required=True, help='h57_foa_harness_ladder_inputs_v1.zip')
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True, help='Hugging Face cache for the pinned CLIP snapshots')
    p.add_argument('--pairs', type=int, nargs='+', default=list(PAIRS))
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    p.add_argument('--steps', type=int, default=STEPS, help='only for a labelled smoke run')
    p.add_argument('--zip', help='write the sealed constructor archive here after completion')
    args = p.parse_args(argv)
    assert set(args.pairs) <= set(PAIRS)
    if args.steps != STEPS:
        assert 'smoke' in pathlib.Path(args.out).name, 'non-contract step counts must write to a *smoke* directory'
    return args


if __name__ == '__main__':
    run(parse())
