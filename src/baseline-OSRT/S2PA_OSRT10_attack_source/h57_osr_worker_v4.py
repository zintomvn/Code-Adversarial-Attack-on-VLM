"""OSR constructor worker v3 (admission h57_osr_gen_admission_v1): arms S2PA (beta 0), S2PA_OSR05, S2PA_OSR10, S2PA_OSRT10
and S2PA_PR10 on dev100 IDs 20-99 (development 20-59, generalisation 60-99; the stage's pair list is the caller's), seed 0
by default. Minimal-diff copy of the verified h57_osr_worker_v2.py (sha ec12c09f); v1 and v2 are not edited.
# v4 (admission h57_osrt200_admission_v1): the same S2PA-family code with the pair gate widened to the fixed200 ids.
# Ids 0-99 read dev100_clean_inputs.zip and eda_h57_llava_dev100_caption_bank.json exactly as v3. The 100 remaining100
# ids read the frozen remaining100 clean inputs (original source and target, 224 crop rebuilt and checked against the
# pinned sha256 values) and eda_h57_llava_remaining100_caption_bank.json. The grounding archives are never read.
S2PA_PR10 (ablation, beta 1.0): plain source repulsion. Its direction is the unit clean-source feature s_k itself, with NO
projection off t_k, so the objective is local_value - beta * mean_k cos(f_adv_k, s_k). Everything else is the S2PA_OSR10 path.

OSR (orthogonal source repulsion, global term only). Per surrogate k, t_k is the fused global target the step's global term
scores (L2-normalised), s_k is the clean source's projected global feature (computed once per pair, no crop, no photometric
copy, same FOA preprocessing and normaliser as the target feature), and u_k = normalise(s_k - (s_k.t_k) t_k). Each photometric
copy maximises local_value - beta * mean_k cos(f_adv_k, u_k), where f_adv_k are the surrogate features of that copy's crop
view, the features the global term scores in the gradient path. The local OT term is unchanged. beta is --osr-beta and must
match the arm (ARM_OSR_BETA). The arm list holds only the S2PA family, so the DTA auxiliary path is unreachable here.
--seed S (default 0) is the stream seed: 0 reproduces the base per-step streams; other values tag each purpose string.
The ladder's own SEED (2023) is unchanged, so one invocation runs one arm at one beta and one seed.

S2PA_OSRT10 (admission amendment_text_aware_osr, beta 1.0): the same OSR term with the source feature made text-aware.
s'_k = normalise(FUSION_LAMBDA s_k + (1 - FUSION_LAMBDA) c_k), where s_k is the clean source's projected global feature (as
above) and c_k is the surrogate's text feature of the clean SOURCE image's LLaVA caption (role 'source' of the caption bank,
pinned as the target captions are). Built with the target's own weights, text path and normalisation. u'_k = normalise(s'_k
- (s'_k.t_k) t_k). Nothing else changes against S2PA_OSR10: the objective, crops, gains, steps and seed are the same, and the
loss class is the frozen LadderLoss.

Composed on the frozen paths; the only additions are:
  S2      h57_foa_harness_ladder_worker_v1 S2 arm, unchanged: ProjectedExtractor + LadderLoss(fused .6 image + .4 LLaVA
          text), ladder.ladder_attack.
  S2PA    attack_photometric below: the PA body of h57_pa_worker_v1.attack_pa (full5 scales, gains from the PA schedule)
          with the component check widened from F0 to the S2 target, and LadderLoss objects in place of the official loss.
  S2PADc  S2PA plus the DTA auxiliary anchor of h57_dta_v2_worker_v1.attack_dta2 (lambda .5, anchor k from the seeded
          schedule, the variant of the pair's CLEAN per-pair strength). The anchor's global and local targets are the
          PROJECTED (joint-space) image features of the variant, the space the S2 adversarial features live in. Its
          objective per copy is local_value + lambda * aux_local, averaged over copies like the PA gradient.

Wave-2 arms (amendments of h57_dta_confirm_semstack_admission_v1; S2PADc stays the reference, all wave-1 arms unchanged):
  S2PADcons   S2PADc with the auxiliary target replaced by the CONSENSUS of the four variants: per surrogate, the mean of the
              L2-normalised joint-space global features of the four variant crops under this step's rectangle, re-normalised.
              The auxiliary local term is off (aux_local_weight 0). lambda .5, 300 steps.
  S2PADc_LW   S2PADc with the local OT weight halved (.1) on the real and the variant local terms. 150 steps.
  S2PADc_T50  S2PADc with the fused real target at .5 image + .5 caption text (fusion .5). 150 steps.
  The wave-2 arms use make_confirm_loss: a LadderLoss subclass with optional local_weight and fusion_lambda. The frozen
  arms (S2, S2PA, S2PADc) keep the unmodified LadderLoss class, so their objects are unchanged.

Step-150 PNG saves are save-only (no RNG draw, no tensor written back), from on_step, so they do not alter the step-300
output by construction. No det_check is run by the ops for this run.
"""
import argparse
import importlib.util
import inspect
import io
import json
import os
import pathlib
import random
import sys
import time
import zipfile

# Cache-only on every lane: nothing in this run may reach the network. Set before any hub import (the ladder's
# prepare_snapshots calls snapshot_download, which would otherwise contact the Hub).
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = 'h57_semantic_stack_constructor_v1'
SEED_BASE = 2023
SEED = 0
PAIRS = tuple(range(20, 100))
ARMS = ('S2PA', 'S2PA_OSR05', 'S2PA_OSR10', 'S2PA_OSRT10', 'S2PA_PR10')
DEV_PAIRS = tuple(range(20, 60))
GEN_PAIRS = tuple(range(60, 100))
# v4 fixed200 set (admission h57_osrt200_admission_v1): dev100 ids 0-99 plus the 100 frozen remaining100 ids, which are
# rows[100:] of the combined manifest (checked again at run time against PAIR_MANIFEST_SHA256).
REMAINING_PAIRS = (100, 102, 104, 113, 114, 117, 118, 123, 130, 157, 163, 165, 168, 174, 175, 180, 222, 232, 234, 243,
    244, 245, 249, 252, 266, 267, 286, 306, 328, 349, 354, 356, 364, 366, 371, 387, 399, 400, 403, 408,
    421, 437, 438, 446, 449, 451, 452, 461, 469, 472, 478, 482, 493, 515, 526, 538, 544, 554, 581, 583,
    585, 594, 601, 610, 624, 632, 644, 648, 651, 662, 665, 696, 701, 723, 730, 737, 756, 769, 778, 779,
    784, 795, 797, 807, 818, 828, 835, 837, 848, 853, 862, 878, 891, 899, 935, 946, 949, 950, 957, 962,
)
FIXED200_PAIRS = tuple(range(100)) + REMAINING_PAIRS
PAIR_MANIFEST_SHA256 = 'afc63a1645244784f9a6b4c96890aee65260e7131b73937c329d7b8459a38268'
REMAINING_INPUTS_SHA256 = 'a04bad965c6ef6bb8e19deccfe273220014a046e0c0db1be4f62911b1b0d10c5'  # eda_b01_expansion150_image_only_inputs.zip
REMAINING_INPUT_MANIFEST_SHA256 = 'ba3ac58ed45ecda498710154d4a94bd362901d29042e6bdde6add6b598e490a6'  # eda_h57_llava_remaining100_caption_manifest.json
FULL1000_MANIFEST_SHA256 = '23d57ef472e0ecb069f059c24228257f86a7d7b5665dbd76fc928d00854a6a5a'
REMAINING_BANK_SHA256 = 'a262bf4050b3ddb1686c8fc10dc3e34afd56e5ed4e10f4c0e27c2b04628e79e9'  # eda_h57_llava_remaining100_caption_bank.json
SCALE_SET = 'full5'
SAVE_STEP = 150
STEPS = 300
DEVICE = 'cuda:0'
# OSR beta per arm (admission h57_osr_admission_v1). One beta per run: --osr-beta must equal the arm's value.
ARM_OSR_BETA = {'S2PA': 0.0, 'S2PA_OSR05': 0.5, 'S2PA_OSR10': 1.0, 'S2PA_OSRT10': 1.0, 'S2PA_PR10': 1.0}
# ||s - (s.t) t|| at or below this means s is parallel to t: u = 0, the OSR term contributes nothing.
OSR_EPS = 1e-4
# Arms whose OSR source feature is the text-aware s'_k (admission amendment_text_aware_osr); all others use image-only s_k.
TEXT_AWARE_OSR_ARMS = ('S2PA_OSRT10',)
# Arms whose OSR direction is the plain clean-source feature s_k (no projection off t_k): the S2PA_PR10 ablation.
PLAIN_OSR_ARMS = ('S2PA_PR10',)
# Role of the caption bank row that holds the clean source image's caption (the target's row is role 'target').
SOURCE_CAPTION_ROLE = 'source'
# Arms that keep the unmodified LadderLoss class (the OSR arms add no loss subclass; the term sits in attack_photometric).
FROZEN_LOSS_ARMS = ('S2', 'S2PA', 'S2PA_OSR05', 'S2PA_OSR10', 'S2PA_OSRT10', 'S2PA_PR10')
# Per-arm method parameters. 'steps' is the run length, not a method parameter (the 150-step arms are compared with
# S2PADc's step-150 snapshot from the same session). 'aux' is 'variant' (one seeded variant per step) or 'consensus'.
ARM_CONFIG = {
    'S2PADc': {'steps': 300, 'lambda': .5, 'aux': 'variant', 'local_weight': .2, 'aux_local_weight': .2,
               'fusion_lambda': .6},
    'S2PADcons': {'steps': 300, 'lambda': .5, 'aux': 'consensus', 'local_weight': .2, 'aux_local_weight': 0.0,
                  'fusion_lambda': .6},
    'S2PADc_LW': {'steps': 150, 'lambda': .5, 'aux': 'variant', 'local_weight': .1, 'aux_local_weight': .1,
                  'fusion_lambda': .6},
    'S2PADc_T50': {'steps': 150, 'lambda': .5, 'aux': 'variant', 'local_weight': .2, 'aux_local_weight': .2,
                   'fusion_lambda': .5},
}
DTA_ARMS = tuple(ARM_CONFIG)


def arm_steps(arm):
    return ARM_CONFIG[arm]['steps'] if arm in ARM_CONFIG else STEPS


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V5 = _load(HERE / 'h57_dta_v5_worker_v2.py', 'h57_dta_v5_for_semantic_stack')
V2 = V5.V2
PA = _load(HERE / 'h57_pa_worker_v1.py', 'h57_pa_for_semantic_stack')
PSS = _load(HERE / 'h57_dta_confirm_pair_strength_v1.py', 'h57_dta_confirm_strength_for_worker')
sha256 = V2.sha256


def refuse(message):
    raise SystemExit(f'refused: {message}')


# ------------------------------------------------------------------ helpers shared with the frozen paths

def projected_image_target(loss, x, ladder):
    """Aux anchor target: the variant's projected joint-space global feature and cluster centre, i.e. LadderLoss's fused
    target with the text weight at zero. Matches the local/global shapes LadderLoss.set_ground_truth produces."""
    loss.ground_truth.clear()
    loss.ground_truth_local.clear()
    for model in loss.extractors:
        projected, local = ladder.projected_global_local(model, x.to(x.device))
        cluster_center = loss.get_cluster_center(local.squeeze(0), x.device).unsqueeze(0)
        loss.ground_truth.append(projected)
        loss.ground_truth_local.append(cluster_center)


def consensus_image_target(loss, crops, ladder):
    """S2PADcons auxiliary target. Per surrogate: the mean of the L2-normalised joint-space global features of all the
    variant crops under this step's rectangle, re-normalised. The local cluster centre comes from the first variant; the
    consensus arm weights the auxiliary local term at zero, so it does not enter the objective."""
    import torch
    loss.ground_truth.clear()
    loss.ground_truth_local.clear()
    for model in loss.extractors:
        projected_all, first_local = [], None
        for x in crops:
            projected, local = ladder.projected_global_local(model, x.to(x.device))
            projected_all.append(projected)
            if first_local is None:
                first_local = local
        mean = torch.stack(projected_all).mean(dim=0)
        loss.ground_truth.append(mean / mean.norm(dim=1, keepdim=True))
        loss.ground_truth_local.append(loss.get_cluster_center(first_local.squeeze(0), crops[0].device).unsqueeze(0))


def make_confirm_loss(LadderLoss, ladder):
    """LadderLoss with the local OT weight and the fusion weight as constructor arguments (wave-2 arms only).

    With no overrides the object computes what LadderLoss computes: __call__ and set_ground_truth below are the frozen
    bodies with LOCAL_WEIGHT and FUSION_LAMBDA replaced by the object's own values. The frozen arms never use this class.
    """
    import numpy as np
    import torch

    class ConfirmLadderLoss(LadderLoss):
        def __init__(self, extractors, components, text_features=None, local_weight=None, fusion_lambda=None):
            super().__init__(extractors, components, text_features=text_features)
            self.local_weight = ladder.LOCAL_WEIGHT if local_weight is None else float(local_weight)
            self.fusion_lambda = ladder.FUSION_LAMBDA if fusion_lambda is None else float(fusion_lambda)

        @torch.no_grad()
        def set_ground_truth(self, x):
            if self.components['global_target'] != 'fused_text':
                return super().set_ground_truth(x)
            self.ground_truth.clear()
            self.ground_truth_local.clear()
            for model, text in zip(self.extractors, self.text_features):
                projected, local = ladder.projected_global_local(model, x.to(x.device))
                cluster_center = self.get_cluster_center(local.squeeze(0), x.device).unsqueeze(0)
                self.ground_truth.append(self.fusion_lambda * projected + (1 - self.fusion_lambda) * text)
                self.ground_truth_local.append(cluster_center)

        def __call__(self, feature_dict, feature_local_dict, y=None):
            # The frozen LadderLoss.__call__ body, with the local weight read from the object.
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
                total_losses = [loss_list[i] + self.local_weight * loss_local_list[i]
                                for i in range(len(self.extractors))]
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

    return ConfirmLadderLoss


def make_loss(LadderLoss, ConfirmLoss, models, components, text, arm, role):
    """Loss object for one role ('real' or 'aux') of an arm. Frozen arms get the unchanged LadderLoss."""
    if arm in FROZEN_LOSS_ARMS:
        return LadderLoss(models, components, text_features=text)
    cfg = ARM_CONFIG[arm]
    if role == 'real':
        return ConfirmLoss(models, components, text_features=text, local_weight=cfg['local_weight'],
                           fusion_lambda=cfg['fusion_lambda'])
    return ConfirmLoss(models, components, text_features=text, local_weight=cfg['aux_local_weight'],
                       fusion_lambda=cfg['fusion_lambda'])


# ------------------------------------------------------------------ OSR helpers (global term only)

def osr_direction_and_dot(source, target, eps=OSR_EPS):
    """(u, s.t) with u = normalise(s - (s.t) t) for the clean-source feature s and the step's fused target t, both
    L2-normalised here. s.t is the dot product the direction is built from; the worker logs it as s_k.t_k.
    Zero direction where s is parallel to t, so the term contributes nothing and no NaN is produced."""
    import torch
    s = source.reshape(-1)
    s = s / s.norm()
    t = target.reshape(-1)
    t = t / t.norm()
    dot = s @ t
    v = s - dot * t
    norm = v.norm()
    return torch.where(norm > eps, v / norm.clamp_min(eps), torch.zeros_like(v)), dot


def osr_direction(source, target, eps=OSR_EPS):
    """u = normalise(s - (s.t) t); see osr_direction_and_dot."""
    return osr_direction_and_dot(source, target, eps)[0]


def plain_direction_and_dot(source, target):
    """(s, s.t) for the S2PA_PR10 ablation: s is the clean-source feature normalised, with no projection off t. The dot
    is computed exactly as in osr_direction_and_dot so the logged s_k.t_k means the same thing in every arm."""
    s = source.reshape(-1)
    s = s / s.norm()
    t = target.reshape(-1)
    t = t / t.norm()
    return s, s @ t


def osr_source_features(ladder, models, source):
    """s_k per surrogate: the clean source through the target's global-feature path (FOA 224 tensor, the model's
    normaliser, the joint projection, L2 norm), with no crop and no photometric copy. Computed once per pair."""
    import torch
    with torch.no_grad():
        return [ladder.projected_global_local(model, source)[0].reshape(-1).detach() for model in models]


def text_aware_source_features(image_features, text_features, fusion_lambda):
    """s'_k = normalise(fusion_lambda s_k + (1 - fusion_lambda) c_k) per surrogate: the fused target's construction
    (LadderLoss.set_ground_truth) applied to the clean source. image_features are osr_source_features (unit, joint space);
    text_features are the surrogate's text feature of the clean source caption (unit, from ladder.text_features). The
    weights are the target's (ladder.FUSION_LAMBDA at the call site). Normalisation order: the target normalises the fused
    vector later, in osr_direction_and_dot; here the fused source is normalised first, so with c_k = 0 the weight cancels
    and s'_k = s_k exactly, and the direction equals the image-only one up to float rounding."""
    assert len(image_features) == len(text_features)
    fused = []
    for s_k, c_k in zip(image_features, text_features):
        value = fusion_lambda * s_k.reshape(-1) + (1 - fusion_lambda) * c_k.reshape(-1)
        if float(value.norm()) <= OSR_EPS:
            refuse('text-aware source feature is degenerate (fused vector near zero)')
        fused.append(value / value.norm())
    return fused


def load_source_captions(path, pair_ids, pinned_sha=None):
    """Clean SOURCE captions (role 'source') for the pairs from the caption bank. V5.load_screen_images reads the bank with
    the role fixed to 'target'; this reads the same bank with the same pins (bank hash, row status 'complete', caption
    sha256) and the role as 'source'. A missing, incomplete or mismatched row refuses before any model loads.
    Returns ({pair_id: {'caption', 'caption_sha256'}}, bank_sha256)."""
    pinned = V2.CAPTION_BANK_SHA256 if pinned_sha is None else pinned_sha
    bank_bytes = pathlib.Path(path).read_bytes()
    bank_sha = sha256(bank_bytes)
    if bank_sha != pinned:
        refuse('caption bank hash mismatch')
    rows = {(r['pair_id'], r['role']): r for r in json.loads(bank_bytes)['rows']}
    captions = {}
    for pid in pair_ids:
        row = rows.get((pid, SOURCE_CAPTION_ROLE))
        if row is None:
            refuse(f'no {SOURCE_CAPTION_ROLE} caption for pair {pid} in the caption bank')
        if row['status'] != 'complete' or sha256(row['caption'].encode()) != row['caption_sha256']:
            refuse(f'{SOURCE_CAPTION_ROLE} caption for pair {pid} is not complete or fails its sha256')
        captions[pid] = {'caption': row['caption'], 'caption_sha256': row['caption_sha256']}
    return captions, bank_sha


def remaining_clean_crop(raw):
    """224 RGB crop of a remaining100 input, the recipe of prepare_h57_remaining100_inputs.py: RGB convert, bicubic resize
    of the short edge to 224, round-centred crop. The caller checks the result against the pinned sha256 values."""
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    w, h = im.size
    nw, nh = ((224, int(224 * h / w)) if w < h else (int(224 * w / h), 224))
    crop = im.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = round((nw - 224) / 2), round((nh - 224) / 2)
    return crop.crop((left, top, left + 224, top + 224))


def load_remaining_screen_images(inputs, captions, input_manifest, full1000, pair_manifest, pair_ids):
    """Remaining100 analogue of V5.load_screen_images: source and original-target images (224 RGB) and the target caption.
    Every input is pinned (raw archive, caption manifest, full1000 rgb sha256, caption bank, combined pair manifest).
    The grounding archives' diffusion effective target is not read: the attack target is the original clean target."""
    import numpy as np
    raw_zip = pathlib.Path(inputs).read_bytes()
    manifest_bytes = pathlib.Path(input_manifest).read_bytes()
    full_bytes = pathlib.Path(full1000).read_bytes()
    bank_bytes = pathlib.Path(captions).read_bytes()
    pair_bytes = pathlib.Path(pair_manifest).read_bytes()
    for name, data, pinned in (
            ('remaining100 inputs', raw_zip, REMAINING_INPUTS_SHA256),
            ('remaining100 input manifest', manifest_bytes, REMAINING_INPUT_MANIFEST_SHA256),
            ('full1000 manifest', full_bytes, FULL1000_MANIFEST_SHA256),
            ('remaining100 caption bank', bank_bytes, REMAINING_BANK_SHA256),
            ('combined pair manifest', pair_bytes, PAIR_MANIFEST_SHA256)):
        if sha256(data) != pinned:
            refuse(f'{name} hash mismatch')
    if tuple(r['pair_id'] for r in json.loads(pair_bytes)['rows'][100:]) != REMAINING_PAIRS:
        refuse('combined manifest rows[100:] differ from REMAINING_PAIRS')
    rows = {r['pair_id']: r for r in json.loads(manifest_bytes)['rows']}
    truth = {(r['pair_id'], r['role']): r for r in json.loads(full_bytes)['rows']}
    bank = {(r['pair_id'], r['role']): r for r in json.loads(bank_bytes)['rows']}
    pairs = {}
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        for pid in pair_ids:
            if pid not in rows:
                refuse(f'remaining100 pair {pid} has no input row')
            images = {}
            for role in ('source', 'target'):
                side = rows[pid][role]
                data = z.read(side['member'])
                if sha256(data) != side['raw_sha256']:
                    refuse(f'{role} raw input for pair {pid} fails its sha256')
                rgb = np.asarray(remaining_clean_crop(data)).copy()
                if rgb.shape != (224, 224, 3) or not (sha256(rgb.tobytes()) == side['crop_rgb_sha256']
                                                      == truth[pid, role]['rgb_sha256']):
                    refuse(f'{role} 224 crop for pair {pid} does not match its pinned rgb sha256')
                images[role] = rgb
            caption = bank[pid, 'target']
            if caption['status'] != 'complete' or sha256(caption['caption'].encode()) != caption['caption_sha256']:
                refuse(f'target caption for pair {pid} is not complete or fails its sha256')
            pairs[pid] = {'images': images, 'target_caption': caption['caption'], 'variants': [], 'fallbacks': []}
    return pairs


def osr_mean_cosine(features, directions):
    """mean_k cos(f_k, u_k). f_k are the adversarial-view global features the global term scores, so the value is
    differentiable in them. A zero direction contributes zero."""
    import torch
    cos = [torch.dot(features[k].reshape(-1) / features[k].norm(), directions[k]) for k in range(len(directions))]
    return torch.stack(cos).mean()


def osr_penalised_objective(objective, features, directions, beta):
    """The copy's objective with the OSR term, objective - beta * mean_k cos(f_k, u_k), maximised by the attack.
    Returns (objective, cosine)."""
    cos = osr_mean_cosine(features, directions)
    return objective - beta * cos, cos


def new_dot_stats(n_surrogates):
    """Running summary of s_k.t_k over the steps of one pair/arm run."""
    return {'steps': 0, 'sum': [0.0] * n_surrogates, 'min': [None] * n_surrogates, 'max': [None] * n_surrogates,
            'negative_steps': [0] * n_surrogates}


def update_dot_stats(stats, dots):
    """Fold one step's s_k.t_k values (floats, one per surrogate) into the summary. Returns (k, value) for each surrogate
    whose dot is negative for the first time, so the caller can warn once per surrogate."""
    stats['steps'] += 1
    first_negative = []
    for k, value in enumerate(dots):
        stats['sum'][k] += value
        stats['min'][k] = value if stats['min'][k] is None else min(stats['min'][k], value)
        stats['max'][k] = value if stats['max'][k] is None else max(stats['max'][k], value)
        if value < 0.0:
            stats['negative_steps'][k] += 1
            if stats['negative_steps'][k] == 1:
                first_negative.append((k, value))
    return first_negative


def dot_summary(stats):
    """The receipt form of the summary: mean over the steps seen so far, and the count of negative steps per surrogate."""
    steps = max(stats['steps'], 1)
    return {'steps': stats['steps'], 'min': stats['min'], 'mean': [v / steps for v in stats['sum']],
            'max': stats['max'], 'negative_steps': stats['negative_steps']}


# ------------------------------------------------------------------ run seed (per-step RNG streams)

def stream_purpose(purpose, seed):
    """The purpose string ladder.step_seed hashes. Seed 0 keeps the base worker's purposes, so its streams are the base
    streams bit for bit; any other seed tags the purpose, which changes every per-step stream."""
    return purpose if seed == 0 else f'{purpose}|seed{seed}'


def rng_seeds_for(ladder, seed, pair_id, step):
    """ladder.rng_seeds (numpy and torch seeds reset at each step) under the run seed."""
    if seed == 0:
        return ladder.rng_seeds(pair_id, step)
    return (ladder.step_seed(pair_id, step, stream_purpose('numpy', seed)) % (2 ** 32),
            ladder.step_seed(pair_id, step, stream_purpose('torch', seed)))


def gain_schedule_for(ladder, seed, pair_id, steps, n_copies):
    """PA.gain_schedule under the run seed (the same list as PA.gain_schedule for seed 0)."""
    if seed == 0:
        return PA.gain_schedule(ladder, pair_id, steps, n_copies)
    purpose = stream_purpose(PA.PHOTO_PURPOSE, seed)
    schedule = []
    for step in range(steps):
        rng = random.Random(ladder.step_seed(pair_id, step, purpose))
        schedule.append([tuple(rng.uniform(PA.GAIN_LO, PA.GAIN_HI) for _ in range(3)) for _ in range(n_copies)])
    return schedule


def seeded_crops(ladder, pair_id, components, seed):
    """SeededCrop pair for one run. The role is part of the purpose crop_rectangle hashes ('crop:' + role), so seed 0 keeps
    the base roles 'adv' and 'target'."""
    return (ladder.SeededCrop(pair_id, stream_purpose('adv', seed), components['adv_crop']),
            ladder.SeededCrop(pair_id, stream_purpose('target', seed), components['target_crop']))


def attack_photometric(ladder, extractor, losses, aux, variants, source, target, source_crop, target_crop, pair_id,
                       components, scales, gains_by_step, steps, lam, on_step=None, aux_mode='variant',
                       osr_beta=0.0, osr_source=None, seed=0, osr_plain=False):
    """PA attack body for the S2 target, with an optional DTA auxiliary anchor (aux is None for S2PA).

    aux_mode 'variant' draws one seeded variant per step (S2PADc and its wave-2 variants); 'consensus' uses the mean of
    all variants under the step's rectangle (S2PADcons). Returns (adv, aux_choices, aux_trace); aux_choices is None for
    'consensus'. adv is the saved-form tensor, clamp(source + delta, 0, 255) / 255.

    osr_beta > 0 adds the OSR term to each copy's objective: objective_s = local_value - osr_beta * mean_k cos(f_k, u_k),
    with u_k rebuilt each step from that step's fused target and osr_source (the surrogates' clean-source features). It
    needs aux None. on_step receives osr = the mean over copies of mean_k cos (None when osr_beta is 0), and
    source_target_dot = the per-surrogate s_k.t_k of the step, the dots the directions are built from (None when osr_beta is 0).
    """
    assert aux_mode in ('variant', 'consensus'), aux_mode
    import numpy as np
    import torch
    assert components == ladder.arm_components('S2_fused_text'), 'photometric S2 family only'
    assert components['adv_crop'] and components['momentum'] == 0.0
    n = len(scales)
    assert len(losses) == n and len(gains_by_step) >= steps
    assert aux is None or (len(aux) == n and len(variants) == V2.K_VARIANTS)
    assert osr_beta == 0.0 or (aux is None and osr_source is not None and len(osr_source) == len(extractor.extractors))
    delta = torch.zeros_like(source, requires_grad=True)
    choices, aux_trace = [], []
    for epoch in range(steps):
        np_seed, torch_seed = rng_seeds_for(ladder, seed, pair_id, epoch)
        np.random.seed(np_seed)
        torch.manual_seed(torch_seed)
        source_crop.step = target_crop.step = epoch
        k = None
        with torch.no_grad():
            losses[0].set_ground_truth(target_crop(target))            # S2 fused target; logs the target rectangle
            if aux is not None and aux_mode == 'variant':
                k = V2.aux_index(ladder, pair_id, epoch)
                choices.append(k)
                rect = target_crop.log[-1]
                aux_target = V2.apply_logged_crop(variants[k - 1], rect)
                with V2.isolated_rng(*V2.aux_seeds(ladder, pair_id, epoch)):
                    projected_image_target(aux[0], aux_target, ladder)
            elif aux is not None:
                rect = target_crop.log[-1]
                crops = [V2.apply_logged_crop(v, rect) for v in variants]
                with V2.isolated_rng(*V2.aux_seeds(ladder, pair_id, epoch)):
                    consensus_image_target(aux[0], crops, ladder)
        PA.share_ground_truth(losses[0], losses[1:])
        if aux is not None:
            PA.share_ground_truth(aux[0], aux[1:])
        osr_dots = None
        if osr_beta > 0.0:
            direction_and_dot = plain_direction_and_dot if osr_plain else osr_direction_and_dot
            built = [direction_and_dot(s_k, t_k) for s_k, t_k in zip(osr_source, losses[0].ground_truth)]
            osr_dirs = [u for u, _ in built]
            osr_dots = [float(dot) for _, dot in built]
        grad_sum = torch.zeros_like(source)
        local_values, global_values, aux_values, osr_values = [], [], [], []
        rect = None
        for s in range(n):
            view = PA.photometric_copy(source + delta, scales[s], gains_by_step[epoch][s])
            features, features_local = extractor(view)
            global_values.append(losses[s](features, features_local).detach())
            if aux is not None:
                # attack_dta2 also evaluates the anchor on the global features each step. The value is discarded, but the
                # LadderLoss dynamic weights carry history, so the call must happen to match the frozen objective.
                with V2.isolated_rng(*V2.aux_seeds(ladder, pair_id, epoch)):
                    aux[s](features, features_local)
            del features, features_local
            if s == 0:
                local_view = source_crop(view)                        # draws and logs this step's rectangle
                rect = source_crop.log[-1]
            else:
                local_view = PA.apply_logged_crop(view, rect)
            local_features, local_features_local = extractor(local_view)
            local_value = losses[s](local_features, local_features_local)
            if aux is None:
                objective_s = local_value
            else:
                with V2.isolated_rng(*V2.aux_seeds(ladder, pair_id, epoch)):
                    aux_value = aux[s](local_features, local_features_local)
                aux_values.append(aux_value.detach())
                objective_s = local_value + lam * aux_value
            if osr_beta > 0.0:
                objective_s, osr_cos = osr_penalised_objective(objective_s, local_features, osr_dirs, osr_beta)
                osr_values.append(osr_cos.detach())
            grad_sum = grad_sum + torch.autograd.grad(objective_s, delta, create_graph=False)[0]
            local_values.append(local_value.detach())
            del local_features, local_features_local, local_value, view, local_view, objective_s
        grad = grad_sum / n
        objective = torch.stack(local_values).mean()
        global_mean = torch.stack(global_values).mean()
        delta.data = torch.clamp(delta + ladder.ALPHA * torch.sign(grad), min=-ladder.EPSILON, max=ladder.EPSILON)
        if aux is not None and ((epoch + 1) in ladder.TRACE_STEPS or epoch + 1 == steps):
            aux_trace.append({'step': epoch + 1, 'aux_objective': float(torch.stack(aux_values).mean()), 'k': k})
        if on_step is not None:
            on_step(epoch + 1, objective, global_mean, objective, grad, delta,
                    osr=torch.stack(osr_values).mean() if osr_values else None, source_target_dot=osr_dots)
    adv_image = source + delta
    return torch.clamp(adv_image / 255.0, 0.0, 1.0), (choices if aux_mode == 'variant' else None), aux_trace


# ------------------------------------------------------------------ preflight

def load_strengths(path, stage0_path, surrogate_path):
    """Accept the strength file only if the frozen rule rebuilds exactly its contents from the pinned inputs."""
    stage0_bytes = pathlib.Path(stage0_path).read_bytes()
    surrogate_bytes = pathlib.Path(surrogate_path).read_bytes()
    data = json.loads(pathlib.Path(path).read_text())
    assert data['source_stage0_sha256'] == sha256(stage0_bytes), 'strength file was built from another stage-0 file'
    assert data['source_surrogate_stats_sha256'] == sha256(surrogate_bytes), 'strength file used other surrogate stats'
    rebuilt = PSS.build(json.loads(stage0_bytes), sha256(stage0_bytes), json.loads(surrogate_bytes),
                        sha256(surrogate_bytes))
    assert data == rebuilt, 'strength file differs from the frozen rule'
    return data


def save_receipt_factory(receipt, receipt_path):
    def save():
        tmp = receipt_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(receipt_path)
    return save


# ------------------------------------------------------------------ run

def run(args):
    import numpy as np
    import torch
    import torchvision
    from PIL import Image
    source_captions, source_bank_sha, remaining_bank_sha = None, None, None
    dev_pairs = [p for p in args.pairs if p < 100]
    rem_pairs = [p for p in args.pairs if p >= 100]
    if any(a in TEXT_AWARE_OSR_ARMS for a in args.arms):
        source_captions = {}
        if dev_pairs:
            captions, source_bank_sha = load_source_captions(args.captions, dev_pairs)
            source_captions.update(captions)
        if rem_pairs:
            captions, remaining_bank_sha = load_source_captions(args.captions_remaining, rem_pairs,
                                                                pinned_sha=REMAINING_BANK_SHA256)
            source_captions.update(captions)
    ladder = V2.load_ladder(args.ladder_worker)
    assert ladder.SEED == SEED_BASE, 'ladder SEED must be 2023'
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'receipt.json'
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        if (prior.get('seed'), prior.get('osr_beta')) != (args.seed, args.osr_beta):
            refuse(f"{out} was started with seed {prior.get('seed')} and osr_beta {prior.get('osr_beta')}; "
                   f"refusing seed {args.seed} and osr_beta {args.osr_beta}")
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {
        'schema': SCHEMA, 'status': 'running', 'seed': args.seed, 'ladder_seed': ladder.SEED, 'scale_set': SCALE_SET,
        'scales': list(PA.SCALE_SETS[SCALE_SET]), 'lambda': args.lam, 'save_step150': args.save_step150,
        'osr_beta': args.osr_beta,
        'runs': {}, 'counts': {'attack_runs_complete': 0, 'attack_runs_failed': 0,
                               'surrogate_image_forward_rows': 0, 'backwards': 0, 'victim_calls': 0,
                               'judge_calls': 0, 'heldout_rows': 0, 'osr_source_forward_rows': 0}, 'attempts': []}
    receipt['attempts'].append({'started': time.time(), 'pid': os.getpid(), 'boot_id': ladder._boot_id(),
                                'arms': list(args.arms), 'pairs': list(args.pairs)})
    save = save_receipt_factory(receipt, receipt_path)
    save()
    try:
        receipt['worker_sha256'] = sha256(pathlib.Path(__file__).read_bytes())
        receipt['ladder_worker_sha256'] = V2.LADDER_WORKER_SHA256
        if dev_pairs:
            receipt['inputs_sha256'] = V2.DEV100_ZIP_SHA256
        if rem_pairs:
            receipt['remaining_inputs_sha256'] = REMAINING_INPUTS_SHA256
        if source_bank_sha is not None:
            receipt['source_caption_bank_sha256'] = source_bank_sha
        if remaining_bank_sha is not None:
            receipt['source_caption_bank_remaining_sha256'] = remaining_bank_sha
        receipt['versions'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                               'transformers': __import__('transformers').__version__, 'numpy': np.__version__}
        scales = list(PA.SCALE_SETS[SCALE_SET])
        strengths = None
        stage0 = None
        if any(a in DTA_ARMS for a in args.arms):
            stage0_bytes = pathlib.Path(args.stage0).read_bytes()
            stage0 = json.loads(stage0_bytes)
            plan = load_strengths(args.pair_strengths, args.stage0, args.surrogate_stats)
            strengths = {int(p): v['strength_key'] for p, v in plan['per_pair'].items()}
            receipt['pair_strengths_sha256'] = sha256(pathlib.Path(args.pair_strengths).read_bytes())
            receipt['stage0_sha256'] = sha256(stage0_bytes)
            bundles = V5.match_bundles(args.variants, stage0, PSS.KEYS)
        snapshots = ladder.prepare_snapshots(args.cache)
        Base, backbone_map = ladder.load_foa(args.foa_root, snapshots)
        from kmeans_pytorch import kmeans
        if 'iter_limit' not in inspect.signature(kmeans).parameters:
            raise RuntimeError('kmeans_pytorch without iter_limit; FOA baseline requires the pinned commit')
        receipt['versions']['kmeans_pytorch_file_sha256'] = sha256(pathlib.Path(inspect.getfile(kmeans)).read_bytes())
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Recorded, not changed: PyTorch's TF32 default is identical for every arm in this run.
        receipt['versions']['tf32'] = {'cuda_matmul': torch.backends.cuda.matmul.allow_tf32,
                                       'cudnn': torch.backends.cudnn.allow_tf32}
        models = [backbone_map[name]().eval().to(DEVICE).requires_grad_(False) for name in ladder.BACKBONES]
        ProjectedExtractor, LadderLoss = ladder.make_ladder_classes(Base)
        projected_extractor = ProjectedExtractor(models, cluster_number=ladder.CLUSTER_NUMBER)
        if any(a in DTA_ARMS for a in args.arms):
            pairs, variants_sha = V5.load_screen_dta4a(args.inputs, args.captions, bundles, strengths, args.pairs)
            V5.check_pins(variants_sha, stage0, PSS.KEYS)
            receipt['variants_bundles_sha256'] = variants_sha
            receipt['pair_strength_keys'] = {str(p): strengths[p] for p in args.pairs}
        else:
            pairs = {}
            if dev_pairs:
                pairs.update(V5.load_screen_images(args.inputs, args.captions, dev_pairs))
            if rem_pairs:
                pairs.update(load_remaining_screen_images(args.inputs_remaining, args.captions_remaining,
                                                          args.remaining_input_manifest, args.full1000_manifest,
                                                          args.pair_manifest, rem_pairs))
        save()
        components = ladder.arm_components('S2_fused_text')
        for arm in args.arms:
            for pid in args.pairs:
                data = pairs[pid]
                sid = f'{pid:04d}'
                key = f'{sid}/{arm}'
                if receipt['runs'].get(key, {}).get('status') == 'complete':
                    continue
                run_dir = out / 'runs' / sid / arm
                run_dir.mkdir(parents=True, exist_ok=True)
                nsteps = arm_steps(arm)
                entry = {'status': 'running', 'arm': arm, 'components': components, 'seed': args.seed,
                         'started': time.time(), 'lambda': args.lam if arm in DTA_ARMS else None,
                         'strength': strengths[pid] if strengths else None, 'steps': nsteps,
                         'arm_config': ARM_CONFIG.get(arm), 'osr_beta': args.osr_beta}
                receipt['runs'][key] = entry
                save()
                try:
                    source = ladder.foa_tensor(data['images']['source'], DEVICE)
                    target = ladder.foa_tensor(data['images']['target'], DEVICE)
                    text = ladder.text_features(models, snapshots, data['target_caption'], DEVICE)
                    osr_source, dot_stats = None, None
                    if args.osr_beta > 0.0:
                        osr_source = osr_source_features(ladder, models, source)
                        receipt['counts']['osr_source_forward_rows'] += len(models)
                        if arm in TEXT_AWARE_OSR_ARMS:
                            caption = source_captions[pid]
                            source_text = ladder.text_features(models, snapshots, caption['caption'], DEVICE)
                            osr_source = text_aware_source_features(osr_source, source_text, ladder.FUSION_LAMBDA)
                            entry.update(osr_source_construction='text_aware_fused',
                                         source_caption_sha256=caption['caption_sha256'],
                                         source_text_forward_rows=len(models))
                        entry['osr_source_feature_sha256'] = sha256(
                            b''.join(f.cpu().numpy().tobytes() for f in osr_source))
                        if arm in PLAIN_OSR_ARMS:
                            entry['osr_direction'] = 'plain_source_no_projection'
                        dot_stats = new_dot_stats(len(models))
                    # Verbatim seeding before each independent pair run, as in the DTA-v5 worker.
                    random.seed(ladder.SEED)
                    np.random.seed(ladder.SEED)
                    torch.manual_seed(ladder.SEED)
                    torch.cuda.manual_seed(ladder.SEED)
                    os.environ['PYTHONHASHSEED'] = str(ladder.SEED)
                    trace = []
                    source_crop, target_crop = seeded_crops(ladder, pid, components, args.seed)

                    def on_step(step, objective, global_sim, local_sim, grad, delta, osr=None, source_target_dot=None):
                        receipt['counts']['surrogate_image_forward_rows'] += 4 * len(models)
                        receipt['counts']['backwards'] += 1
                        if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
                            raise FloatingPointError(f'non-finite objective/gradient at step {step}')
                        if source_target_dot is not None:
                            for k, value in update_dot_stats(dot_stats, source_target_dot):
                                print(f'WARNING pair {pid} arm {arm} step {step}: s_k.t_k = {value:.4f} < 0 '
                                      f'for surrogate {k}', file=sys.stderr, flush=True)
                            entry['osr_source_target_dot'] = dot_summary(dot_stats)
                        if step in ladder.TRACE_STEPS or step == nsteps:
                            trace.append({'step': step, 'objective': float(objective.detach()),
                                          'global': float(global_sim.detach()),
                                          'local': None if local_sim is None else float(local_sim.detach()),
                                          'grad_abs_max': float(grad.abs().max()),
                                          'linf_internal': float(delta.detach().abs().max()),
                                          'osr_beta': args.osr_beta, 'osr': None if osr is None else float(osr),
                                          'source_target_dot': source_target_dot, 'seed': args.seed})
                        if step % 25 == 0:
                            entry['step'] = step
                            save()
                        if step == SAVE_STEP and args.save_step150:
                            # Save-only: reads delta under no_grad, draws no RNG, writes nothing back.
                            with torch.no_grad():
                                adv150 = torch.clamp((source + delta.detach()) / 255.0, 0.0, 1.0)
                                torchvision.utils.save_image(adv150[0], run_dir / f'step{SAVE_STEP}.png')

                    aux_choices, aux_trace = None, None
                    if arm == 'S2':
                        loss = LadderLoss(models, components, text_features=text)
                        entry['loss_class'] = 'LadderLoss(fused S2 target)'
                        adv = ladder.ladder_attack(projected_extractor, loss, source, target, source_crop,
                                                   target_crop, pid, components, steps=nsteps, on_step=on_step)
                    else:
                        ConfirmLoss = None if arm in FROZEN_LOSS_ARMS else make_confirm_loss(LadderLoss, ladder)
                        losses = [make_loss(LadderLoss, ConfirmLoss, models, components, text, arm, 'real')
                                  for _ in range(len(scales))]
                        gains_by_step = gain_schedule_for(ladder, args.seed, pid, nsteps, len(scales))
                        entry['gain_schedule_sha256'] = sha256(json.dumps(gains_by_step).encode())
                        entry['loss_class'] = 'LadderLoss(fused S2 target), one object per photometric copy' \
                            if arm in FROZEN_LOSS_ARMS else 'ConfirmLadderLoss, one object per photometric copy'
                        aux = None
                        variants = []
                        if arm in DTA_ARMS:
                            aux = [make_loss(LadderLoss, ConfirmLoss, models, components, text, arm, 'aux')
                                   for _ in range(len(scales))]
                            variants = [ladder.foa_tensor(v, DEVICE) for v in data['variants']]
                            entry['aux_fallback_variants'] = data['fallbacks']
                        adv, aux_choices, aux_trace = attack_photometric(
                            ladder, projected_extractor, losses, aux, variants, source, target, source_crop,
                            target_crop, pid, components, scales, gains_by_step, nsteps, args.lam, on_step=on_step,
                            aux_mode=ARM_CONFIG[arm]['aux'] if arm in DTA_ARMS else 'variant',
                            osr_beta=args.osr_beta, osr_source=osr_source, seed=args.seed,
                            osr_plain=arm in PLAIN_OSR_ARMS)
                    assert torch.isfinite(adv).all()
                    linf, pixels = ladder.quantized_linf(adv, data['images']['source'])
                    assert linf <= ladder.EPSILON, f'L-inf {linf} > {ladder.EPSILON}'
                    png = run_dir / 'adversarial.png'
                    torchvision.utils.save_image(adv[0], png)
                    saved = np.asarray(Image.open(png).convert('RGB'))
                    assert np.array_equal(saved, pixels), 'saved PNG differs from rounded tensor'
                    (run_dir / 'trace.json').write_text(json.dumps(trace, indent=2) + '\n')
                    crop_logs = {'adv': source_crop.log, 'target': target_crop.log}
                    (run_dir / 'crops.json').write_text(json.dumps(crop_logs) + '\n')
                    extra = {}
                    if arm in DTA_ARMS:
                        (run_dir / 'aux_trace.json').write_text(json.dumps(aux_trace, indent=2) + '\n')
                        extra = {'aux_mode': ARM_CONFIG[arm]['aux'],
                                 'aux_local_weight': ARM_CONFIG[arm]['aux_local_weight']}
                    if arm in DTA_ARMS and aux_choices is not None:
                        (run_dir / 'aux_choices.json').write_text(json.dumps(aux_choices) + '\n')
                        extra.update({'aux_choices_sha256': V2.choices_sha256(aux_choices),
                                      'aux_counts_k1_k4': [aux_choices.count(i) for i in range(1, V2.K_VARIANTS + 1)],
                                      'aux_schedule_matches_seed': aux_choices == V2.aux_schedule(ladder, pid, nsteps)})
                    step_png = run_dir / f'step{SAVE_STEP}.png'
                    entry.update(status='complete', finished=time.time(), steps=nsteps, linf_saved=linf,
                                 png_sha256=sha256(png.read_bytes()), rgb_sha256=sha256(saved.tobytes()),
                                 step150_png_sha256=sha256(step_png.read_bytes()) if step_png.exists() else None,
                                 crop_log_sha256={k: sha256(json.dumps(v).encode()) if v else None
                                                  for k, v in crop_logs.items()},
                                 final_objective=trace[-1]['objective'] if trace else None,
                                 osr_final=trace[-1]['osr'] if trace else None, **extra)
                    receipt['counts']['attack_runs_complete'] += 1
                except BaseException as error:
                    entry.update(status='failed', error=repr(error), finished=time.time())
                    receipt['counts']['attack_runs_failed'] += 1
                    save()
                    raise
                save()
        receipt['status'] = 'complete' if all(
            receipt['runs'].get(f'{p:04d}/{a}', {}).get('status') == 'complete'
            for a in args.arms for p in args.pairs) else 'partial'
        save()
        if args.zip:
            ladder.package(out, pathlib.Path(args.zip))
    except BaseException as error:
        receipt['status'] = 'failed'
        receipt['error'] = repr(error)
        save()
        raise


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--arms', nargs='+', required=True, choices=ARMS)
    p.add_argument('--seed', type=int, default=SEED,
                   help='stream seed: 0 reproduces the base streams; other values tag every per-step RNG purpose')
    p.add_argument('--ladder-worker', required=True)
    p.add_argument('--foa-root', required=True)
    p.add_argument('--inputs', required=True, help='dev100_clean_inputs.zip')
    p.add_argument('--captions', required=True, help='eda_h57_llava_dev100_caption_bank.json')
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--pairs', type=int, nargs='+', default=list(PAIRS))
    p.add_argument('--lam', type=float, default=V2.LAMBDA)
    p.add_argument('--osr-beta', type=float, default=0.0,
                   help='OSR beta (h57_osr_admission_v1): 0 for S2PA, 0.5 for S2PA_OSR05, 1.0 for S2PA_OSR10 and S2PA_OSRT10')
    p.add_argument('--stage0', help='DTA arms: h57_dta_v3_stage0_v1.json')
    p.add_argument('--surrogate-stats', help='DTA arms: h57_semantic_stack_surrogate_stats_v1.json')
    p.add_argument('--pair-strengths', help='DTA arms: h57_dta_confirm_pair_strengths_v1.json')
    p.add_argument('--variants', nargs='+', help='DTA arms: the four stage-0 bundles')
    p.add_argument('--no-save-step150', dest='save_step150', action='store_false')
    p.add_argument('--zip', help='write the sealed lane archive here after completion')
    p.add_argument('--inputs-remaining', help='remaining100 pairs: eda_b01_expansion150_image_only_inputs.zip')
    p.add_argument('--captions-remaining', help='remaining100 pairs: eda_h57_llava_remaining100_caption_bank.json')
    p.add_argument('--remaining-input-manifest', help='eda_h57_llava_remaining100_caption_manifest.json')
    p.add_argument('--full1000-manifest', help='full1000_clean_manifest.json')
    p.add_argument('--pair-manifest', help='evaluation200_dev100_plus_remaining100_manifest.json')
    args = p.parse_args(argv)
    if args.seed < 0:
        refuse('seed must be >= 0')
    mismatched = [a for a in args.arms if ARM_OSR_BETA[a] != args.osr_beta]
    if mismatched:
        refuse('; '.join(f'{a} needs --osr-beta {ARM_OSR_BETA[a]}' for a in mismatched))
    if args.lam != V2.LAMBDA:
        refuse('lambda must be .5')
    if not set(args.pairs) <= set(FIXED200_PAIRS):
        refuse('pairs must be fixed200 IDs: dev100 0-99 or a remaining100 ID of the combined manifest')
    if any(p >= 100 for p in args.pairs) and not all((args.inputs_remaining, args.captions_remaining,
                                                      args.remaining_input_manifest, args.full1000_manifest,
                                                      args.pair_manifest)):
        refuse('remaining100 pairs need --inputs-remaining, --captions-remaining, --remaining-input-manifest, '
               '--full1000-manifest and --pair-manifest')
    if any(a in DTA_ARMS for a in args.arms) and not (args.stage0 and args.surrogate_stats and args.pair_strengths
                                                       and args.variants):
        refuse('DTA arms need --stage0, --surrogate-stats, --pair-strengths and --variants')
    return args


def main(argv=None):
    run(parse(argv))


if __name__ == '__main__':
    main()
