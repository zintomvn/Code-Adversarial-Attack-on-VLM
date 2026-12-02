import argparse
import json
import os
import random
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from caption import DEFAULT_CAPTION_BANK, SavedCaptionBank
from attack_optimization import (
    DEFAULT_CROP_VIEWS,
    add_optimization_arguments,
    gradient_diagnostics,
    initialize_delta,
    mean_crop_gradient,
    momentum_step,
    validate_optimization_arguments,
)
from semantic_caption_pipeline import (
    add_semantic_pipeline_arguments,
    upgrade_stage12_pipeline,
    validate_semantic_pipeline_arguments,
)
from caption_anchors import (
    add_caption_anchor_arguments,
    select_caption_anchor,
    validate_caption_anchor_arguments,
)
from caption_pipeline import (
    SurrogateTextEncoder,
    add_stage12_arguments,
    build_stage12_pipeline,
    prepare_stage12_batch,
)
from caption_replay import CaptionReplay, prepare_replayed_stage12_batch
from feature_fusion import (
    add_feature_fusion_arguments,
    fuse_image_surrogates,
    surrogate_alignment_diagnostics,
    validate_feature_fusion_arguments,
)
from torchvision import transforms
from tqdm import tqdm

CLIP_BACKBONE_MAP: dict[str, str] = {
    "L336": "ClipL336FeatureExtractor",
    "B16": "ClipB16FeatureExtractor",
    "B32": "ClipB32FeatureExtractor",
    "Laion": "ClipLaionFeatureExtractor",
}


def set_seed(seed=2023):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_tensor(pic):
    img = torch.from_numpy(np.array(pic, np.uint8, copy=True))
    img = img.view(pic.size[1], pic.size[0], len(pic.getbands()))
    img = img.permute((2, 0, 1)).contiguous()
    return img.float()


class ImageFolderWithPaths(torchvision.datasets.ImageFolder):
    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        path, _ = self.samples[index]
        return img, label, path


def build_clip_models(args):
    """Load frozen CLIP backbones behind a consistent ensemble dictionary API.

    Import model dependencies on demand so CLI help and lightweight Stage 1–2
    tests do not import every optional surrogate package.
    """
    import surrogates

    if not args.ensemble and len(args.clip_backbone) > 1:
        raise ValueError("When ensemble=False, only one backbone allowed")

    models = []
    for name in args.clip_backbone:
        if name not in CLIP_BACKBONE_MAP:
            raise ValueError(f"Unknown clip_backbone: {name}")
        # eval -> to devive + requires_grad_(False)
        model_class = getattr(surrogates, CLIP_BACKBONE_MAP[name])
        model = model_class().eval().to(args.device)
        model.requires_grad_(False)
        models.append(model)

    extractor = surrogates.EnsembleFeatureExtractor_our(models)

    return extractor, models



def extract_feature(img, clip_models, internvl_model, dino_model):
    clip_feats = clip_models(img)
    clip_feats = torch.cat(list(clip_feats.values()), dim=1)

    intern_feat = internvl_model(img).mean(dim=1)
    dino_feat = dino_model(img)

    z = torch.cat([clip_feats, intern_feat, dino_feat], dim=1)
    return z


# def run_old_attack(args):
#     from surrogates import DINOv2FeatureExtractor, InternVL3_1B_FeatureExtractor
#     from utils import ensure_dir, info_nce_loss

#     device = args.device

#     transform_fn = transforms.Compose([
#         transforms.Resize(args.input_res,
#                           interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
#         transforms.CenterCrop(args.input_res),
#         transforms.Lambda(lambda img: img.convert("RGB")),
#         transforms.Lambda(lambda img: to_tensor(img)),
#     ])

#     # input transformation
#     source_crop = (transforms.RandomResizedCrop(args.input_res, scale=args.crop_scale))

#     source_dataset = ImageFolderWithPaths(args.cle_data_path, transform=transform_fn)
#     target_dataset = ImageFolderWithPaths(args.tgt_data_path, transform=transform_fn)

#     source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=args.batch_size, shuffle=False)
#     target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=args.batch_size, shuffle=False)

#     # Loading models: build --> eval() --> to(device) --> requires_grad_(False)
#     clip_models, _ = build_clip_models(args)
#     internvl_model = InternVL3_1B_FeatureExtractor().eval().to(device)
#     internvl_model.requires_grad_(False)
#     dino_model = DINOv2FeatureExtractor().eval().to(device)
#     dino_model.requires_grad_(False)

#     for i, ((image_org, _, path_org), (image_tgt, _, path_tgt)) in enumerate(zip(source_loader, target_loader)):
#         print(i, path_org, path_tgt)

#         src_text = internvl_model.generate_description(image_org)
#         tar_text = internvl_model.generate_description(image_tgt)
#         print(src_text)
#         print(tar_text)

#         # Initialize perturbation
#         delta = 16 / 255 * torch.randn_like(image_org).to(device)
#         delta.requires_grad_(True)

#         img_src = image_org.to(device)
#         img_tgt = image_tgt.to(device)

#         with torch.no_grad():
#             text_feature_src = clip_models.get_text_features(src_text)  # list
#             text_feature_tar = clip_models.get_text_features(tar_text)

#             src_teats = clip_models(img_src)  # list [1, 512]
#             tgt_teats = clip_models(img_tgt)

#             src_feat_internvl = internvl_model(img_src)  # torch.Size([1, 256, 896])
#             tgt_feat_internvl = internvl_model(img_tgt)

#             src_feat_dino = dino_model(img_src)  # torch.Size([1, 768])
#             tgt_feat_dino = dino_model(img_tgt)

#             clip_src = []
#             clip_tgt = []

#             for index in range(len(src_teats)):
#                 src_feat_clip = args.lam * src_teats[index] + (1 - args.lam) * text_feature_src[index]
#                 tgt_feat_clip = args.lam * tgt_teats[index] + (1 - args.lam) * text_feature_tar[index]
#                 clip_src.append(src_feat_clip)
#                 clip_tgt.append(tgt_feat_clip)
#             clip_src = torch.cat(clip_src, dim=1)
#             clip_tgt = torch.cat(clip_tgt, dim=1)

#             internvl_src = src_feat_internvl.mean(dim=1).float()
#             dino_src = src_feat_dino
#             z_src = torch.cat([clip_src, internvl_src, dino_src], dim=1)

#             internvl_tgt = tgt_feat_internvl.mean(dim=1).float()
#             dino_tgt = tgt_feat_dino
#             z_tgt = torch.cat([clip_tgt, internvl_tgt, dino_tgt], dim=1)


#         momentum = torch.zeros_like(delta, requires_grad=False)

#         pbar = tqdm(range(300), desc="Attack Progress")
#         for epoch in pbar:

#             adv_img = img_src + delta # update full image
#             local_cropped = source_crop(adv_img)

#             adv_feats = clip_models(local_cropped)
#             adv_feat_internvl = internvl_model(local_cropped)
#             adv_feat_dino = dino_model(local_cropped)

#             # embedding
#             clip_adv = torch.cat(list(adv_feats.values()), dim=1)
#             internvl_adv = adv_feat_internvl.mean(dim=1).float()
#             dino_adv = adv_feat_dino
#             z_adv = torch.cat([clip_adv, internvl_adv, dino_adv], dim=1)
#             z_sim_src = torch.mean(F.cosine_similarity(z_adv, z_src.detach(), dim=-1))
#             z_sim_tgt = torch.mean(F.cosine_similarity(z_adv, z_tgt.detach(), dim=-1))

#             # loss
#             loss = info_nce_loss(z_adv, z_tgt.detach(), z_src.detach(), temperature=args.tau, omega=args.omega)  # infonce loss


#             if epoch % 10 == 0:
#                 print(f'epoch:{epoch}', f'loss:{loss.item()}', f'z_sim_src:{z_sim_src.item()}', f'z_sim_tgt:{z_sim_tgt.item()}')


#             grad = torch.autograd.grad(loss, delta, create_graph=False)[0]

#             # MI-FGSM update
#             momentum = momentum * 0.9 + grad
#             delta.data = torch.clamp(
#                 delta + args.alpha * torch.sign(momentum),
#                 min=-args.epsilon,
#                 max=args.epsilon,
#             )
#             # torchvision.utils.save_image(delta.detach().cpu(), f"delta1/delta_{epoch}.png")

#         # Create final adversarial image
#         adv_image = image_org + delta.detach().cpu()
#         adv_image = torch.clamp(adv_image / 255.0, 0.0, 1.0)

#         adv_text = internvl_model.generate_description(adv_image * 255)
#         print(tar_text)
#         print(adv_text)
#         # sys.exit()


#         # Save images
#         for path_idx in range(len(path_org)):
#             folder, name = (
#                 os.path.basename(os.path.dirname(path_org[path_idx])),
#                 os.path.basename(path_org[path_idx]),
#             )
#             folder_to_save = os.path.join(args.output, "img", folder)
#             ensure_dir(folder_to_save)

#             if "JPEG" in name:
#                 torchvision.utils.save_image(
#                     adv_image[path_idx], os.path.join(folder_to_save, name[:-4]) + "png"
#                 )
#             elif "png" in name:
#                 torchvision.utils.save_image(
#                     adv_image[path_idx], os.path.join(folder_to_save, name)
#                 )


def run_attack(args):
    """Prepare caption banks and optimize the MPCAttack image InfoNCE objective.

    Source and target captions provide the CLIP anchors. Each generated
    negative caption forms one caption-conditioned target anchor in the same
    InfoNCE denominator as the source. Estimate the crop expectation by
    averaging gradients through the same InfoNCE across independent crops.
    Diagnostic modes save the requested banks and skip image optimization.
    """
    validate_semantic_pipeline_arguments(args)
    validate_optimization_arguments(args)
    validate_caption_anchor_arguments(args)
    validate_feature_fusion_arguments(args)
    crop_views = getattr(args, "crop_views", DEFAULT_CROP_VIEWS)
    use_caption_negatives = getattr(args, "infonce_caption_negatives", True)
    fusion_mode = getattr(args, "feature_fusion_mode", "raw")
    pixel_projection = getattr(args, "pixel_projection", "legacy")
    log_gradients = getattr(args, "log_gradients", False)

    device = args.device

    transform_fn = transforms.Compose([
        transforms.Resize(args.input_res,
                          interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.input_res),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Lambda(lambda img: to_tensor(img)),
    ])

    # input transformation
    source_crop = (transforms.RandomResizedCrop(args.input_res, scale=args.crop_scale))

    source_dataset = ImageFolderWithPaths(args.cle_data_path, transform=transform_fn)
    target_dataset = ImageFolderWithPaths(args.tgt_data_path, transform=transform_fn)

    if len(source_dataset) != len(target_dataset):
        raise ValueError("Source and target datasets must have equal sizes for paired caption banks.")

    source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=args.batch_size, shuffle=False)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=args.batch_size, shuffle=False)

    replay_dir = getattr(args, "caption_replay_dir", None)
    bank_dir = getattr(args, "caption_bank_dir", None)
    prepare_banks = prepare_replayed_stage12_batch if replay_dir else prepare_stage12_batch
    if bank_dir:
        saved_captions = SavedCaptionBank(bank_dir, args.cle_data_path, args.tgt_data_path)
        prepare_banks = partial(prepare_stage12_batch, saved_captions=saved_captions)

    # Loading models: build --> eval() --> to(device) --> requires_grad_(False)
    clip_models, clip_backbones = build_clip_models(args)
    if replay_dir:
        from semantic_caption_pipeline import MiddleLastTextEncoder

        encoder = (MiddleLastTextEncoder(clip_backbones, getattr(args, "text_layer_mode", "middle_last_mean"))
                   if getattr(args, "semantic_pipeline", False) else SurrogateTextEncoder(clip_backbones))
        stage12_pipeline = CaptionReplay(replay_dir, encoder, args.caption_k,
                                        getattr(args, "semantic_pipeline", False),
                                        concept_extractor=getattr(args, "concept_extractor", "legacy_semantic"))
    else:
        stage12_pipeline = build_stage12_pipeline(args, clip_backbones)
        stage12_pipeline = upgrade_stage12_pipeline(stage12_pipeline, clip_backbones, args)
    stage12_only = any(getattr(args, name, False) for name in (
        "stage12_only", "concepts_only", "negative_bank_only",
    ))

    if not stage12_only:
        from surrogates import DINOv2FeatureExtractor, InternVL3_1B_FeatureExtractor
        from utils import ensure_dir, info_nce_loss

        internvl_model = InternVL3_1B_FeatureExtractor().eval().to(device)
        internvl_model.requires_grad_(False)
        dino_model = DINOv2FeatureExtractor().eval().to(device)
        dino_model.requires_grad_(False)

    for i, ((image_org, _, path_org), (image_tgt, _, path_tgt)) in enumerate(zip(source_loader, target_loader)):
        print(i, path_org, path_tgt)

        # Stage 1: grounded caption banks. Stage 2: concepts and hard negatives.
        stage12_results, _, _ = prepare_banks(
            stage12_pipeline, image_org, image_tgt, path_org, path_tgt, args.output,
        )
        src_text = [result.source_captions for result in stage12_results]
        tar_text = [result.target_captions for result in stage12_results]
        neg_text_captions = [result.neg_text_captions for result in stage12_results]
        print("Source caption banks:", src_text)
        print("Target caption banks:", tar_text)
        print("Negative caption banks:", neg_text_captions)
        if stage12_only:
            continue

        img_src = image_org.to(device)
        img_tgt = image_tgt.to(device)
        caption_negative_count = len(neg_text_captions[0]) if use_caption_negatives else 0
        # A separate helper preserves the baseline start and exposes full-budget
        # random starts with optional valid-pixel projection.
        delta = initialize_delta(
            img_src, args.epsilon, getattr(args, "random_start", "legacy_gaussian"), pixel_projection,
        )

        with torch.no_grad():
            src_teats = clip_models(img_src)  # list [1, 512]
            tgt_teats = clip_models(img_tgt)

            src_feat_internvl = internvl_model(img_src)  # torch.Size([1, 256, 896])
            tgt_feat_internvl = internvl_model(img_tgt)

            src_feat_dino = dino_model(img_src)  # torch.Size([1, 768])
            tgt_feat_dino = dino_model(img_tgt)

            clip_src = []
            clip_tgt = []
            clip_caption_negatives = []

            for index in range(len(src_teats)):
                src_caption_bank = torch.stack([r.source_text_vectors[index] for r in stage12_results])
                tgt_caption_bank = torch.stack([r.target_text_vectors[index] for r in stage12_results])
                anchor_mode = getattr(args, "caption_anchor_mode", "mean")
                anchor_temp = getattr(args, "caption_anchor_temperature", 0.1)
                source_anchor = select_caption_anchor(src_teats[index], src_caption_bank, anchor_mode, anchor_temp)
                target_anchor = select_caption_anchor(tgt_teats[index], tgt_caption_bank, anchor_mode, anchor_temp)
                src_feat_clip = args.lam * src_teats[index] + (1 - args.lam) * source_anchor
                tgt_feat_clip = args.lam * tgt_teats[index] + (1 - args.lam) * target_anchor
                clip_src.append(src_feat_clip)
                clip_tgt.append(tgt_feat_clip)
                if caption_negative_count:
                    negative_text = torch.stack(
                        [result.neg_text_vectors[index] for result in stage12_results]
                    )
                    visual_target = tgt_teats[index].unsqueeze(1)
                    negative_anchors = args.lam * visual_target + (1 - args.lam) * negative_text
                    clip_caption_negatives.append(negative_anchors.flatten(0, 1))
            internvl_src = src_feat_internvl.mean(dim=1).float()
            dino_src = src_feat_dino
            z_src = fuse_image_surrogates(clip_src, internvl_src, dino_src, fusion_mode)

            internvl_tgt = tgt_feat_internvl.mean(dim=1).float()
            dino_tgt = tgt_feat_dino
            z_tgt = fuse_image_surrogates(clip_tgt, internvl_tgt, dino_tgt, fusion_mode)
            caption_negatives = None
            if caption_negative_count:
                caption_negatives = fuse_image_surrogates(
                    clip_caption_negatives,
                    internvl_tgt.repeat_interleave(caption_negative_count, dim=0),
                    dino_tgt.repeat_interleave(caption_negative_count, dim=0),
                    fusion_mode,
                ).reshape(z_tgt.shape[0], caption_negative_count, z_tgt.shape[1])


        momentum = torch.zeros_like(delta, requires_grad=False)
        gradient_trace = [[] for _ in path_org]

        for epoch in tqdm(range(args.steps), desc="Attack Progress"):
            report_step = epoch % 10 == 0
            alignments = []
            similarities = []

            def score_crop(view_index):
                """Evaluate MPC InfoNCE with the frozen anchors on one crop."""
                view = source_crop(img_src + delta)
                clip_adv = list(clip_models(view).values())
                internvl_adv = internvl_model(view).mean(dim=1).float()
                dino_adv = dino_model(view)
                z_adv = fuse_image_surrogates(clip_adv, internvl_adv, dino_adv, fusion_mode)
                if report_step:
                    with torch.no_grad():
                        similarities.append(torch.stack((
                            F.cosine_similarity(z_adv, z_src, dim=-1).mean(),
                            F.cosine_similarity(z_adv, z_tgt, dim=-1).mean(),
                        )))
                    if log_gradients and view_index == 0:
                        alignments.extend(
                            surrogate_alignment_diagnostics(
                                [*clip_src, internvl_src, dino_src],
                                [*clip_tgt, internvl_tgt, dino_tgt],
                                [*clip_adv, internvl_adv, dino_adv],
                                index,
                            )
                            for index in range(len(path_org))
                        )
                return info_nce_loss(
                    z_adv, z_tgt, z_src, temperature=args.tau, omega=args.omega,
                    extra_negatives=caption_negatives,
                )

            objective, gradient = mean_crop_gradient(delta, score_crop, crop_views)
            if report_step:
                sim_src, sim_tgt = torch.stack(similarities).mean(dim=0).tolist()
                print(
                    f"epoch:{epoch} objective:{objective.item()} loss_img:{-objective.item()} "
                    f"crop_views:{crop_views} caption_negatives:{caption_negative_count} "
                    f"z_sim_src:{sim_src} z_sim_tgt:{sim_tgt}"
                )
                if log_gradients:
                    for index, alignment in enumerate(alignments):
                        metrics = gradient_diagnostics(gradient[index : index + 1], None)
                        metrics.update(
                            step=epoch,
                            crop_views=crop_views,
                            caption_negative_count=caption_negative_count,
                            image_objective=objective.item(),
                            objective=objective.item(),
                            surrogate_alignments=alignment,
                        )
                        gradient_trace[index].append(metrics)

            delta, momentum = momentum_step(
                img_src, delta, momentum, gradient, args.alpha, args.epsilon, pixel_projection,
            )

        # Create final adversarial image
        adv_image = image_org + delta.detach().cpu()
        adv_image = torch.clamp(adv_image / 255.0, 0.0, 1.0)

        adv_text = internvl_model.generate_description(adv_image * 255)
        print(tar_text)
        print(adv_text)
        # sys.exit()


        # Save images
        for path_idx in range(len(path_org)):
            folder, name = (
                os.path.basename(os.path.dirname(path_org[path_idx])),
                os.path.basename(path_org[path_idx]),
            )
            folder_to_save = os.path.join(args.output, "img", folder)
            ensure_dir(folder_to_save)

            if "JPEG" in name:
                torchvision.utils.save_image(
                    adv_image[path_idx], os.path.join(folder_to_save, name[:-4]) + "png"
                )
            elif "png" in name:
                torchvision.utils.save_image(
                    adv_image[path_idx], os.path.join(folder_to_save, name)
                )

            if log_gradients:
                trace_folder = os.path.join(args.output, "optimization_traces", folder)
                ensure_dir(trace_folder)
                trace_path = os.path.join(trace_folder, os.path.splitext(name)[0] + ".json")
                with open(trace_path, "w", encoding="utf-8") as stream:
                    json.dump(gradient_trace[path_idx], stream, indent=2)




def get_args():
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument("--cle_data_path", type=str, default="resources/images/bigscale")
    parser.add_argument("--tgt_data_path", type=str, default="resources/images/target_images")
    parser.add_argument("--output", type=str, default="./MPCAttack")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--pair_limit", type=int, choices=(6, 20, 200), default=200,
                        help="Resumable MoLab runner cohort size; standalone run_attack uses its input directories.")

    # Model
    parser.add_argument("--input_res", type=int, default=224)
    parser.add_argument("--crop_scale", nargs=2, type=float, default=[0.5, 0.9])
    parser.add_argument("--ensemble", default=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--clip_backbone", nargs="+", default=["B16", "B32", "Laion"])

    # Optim
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=16)
    parser.add_argument("--steps", type=int, default=300)

    # MPCAttack Parameter
    parser.add_argument("--lam", type=float, default=0.6)
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--omega", type=float, default=2.0)
    parser.add_argument(
        "--infonce_caption_negatives",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add the caption bank as separate negatives in the MPC InfoNCE softmax.",
    )

    add_stage12_arguments(parser)
    add_semantic_pipeline_arguments(parser)
    add_caption_anchor_arguments(parser)
    add_feature_fusion_arguments(parser)
    add_optimization_arguments(parser)
    caption_input = parser.add_mutually_exclusive_group()
    caption_input.add_argument("--caption_bank_dir", help=f"Precomputed caption bank. Default: {DEFAULT_CAPTION_BANK}")
    caption_input.add_argument("--caption_online", action="store_true", help="Generate captions in Stage 1 for legacy runs.")
    args = parser.parse_args()
    if args.caption_replay_dir and (args.caption_bank_dir or args.caption_online):
        parser.error("--caption_replay_dir cannot be combined with --caption_bank_dir or --caption_online")
    return args


def main():
    args = get_args()
    if not (args.caption_bank_dir or args.caption_replay_dir or args.caption_online):
        args.caption_bank_dir = DEFAULT_CAPTION_BANK
    set_seed(2023)
    run_attack(args)


if __name__ == "__main__":
    main()
