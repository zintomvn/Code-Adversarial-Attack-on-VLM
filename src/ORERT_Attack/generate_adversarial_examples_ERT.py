import os
import argparse
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

from surrogates import (
    ClipB16FeatureExtractor,
    ClipB32FeatureExtractor,
    ClipLaionFeatureExtractor,
    EnsembleFeatureExtractorORERT,
)

from ERTAttack import attack_pair, build_text, prepare_context
from utils import (check_graph, ensure_dir, load_caption_bank, load_graphs, rgb_sha256, save_image)

CLIP_BACKBONE_MAP: Dict[str, type] = {
    "B16": ClipB16FeatureExtractor,
    "B32": ClipB32FeatureExtractor,
    "Laion": ClipLaionFeatureExtractor,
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


def exp27_layout(batch):
    """[1, 3, H, W] batch with the Exp27 loader layout (attack.py load_inputs: from_numpy(rgb).permute(2, 0, 1).float()[None]).
    The values stay in H, W, C order, strides (3, 1, 3W, 3); the DataLoader collate gives contiguous NCHW. Values, dtype and the
    pixel hash are unchanged. On CUDA the layout picks the cuDNN kernel of the CLIP patch convolution (NHWC for the source/target
    and adversarial views, NCHW for the target crops, as in Exp27); with TF32 the kernels round differently (MoLab S6)."""
    if batch.dim() != 4 or batch.shape[0] != 1:
        raise ValueError(f'expected a [1, 3, H, W] batch, got {tuple(batch.shape)}')
    return batch[0].permute(1, 2, 0).contiguous().permute(2, 0, 1)[None]


class ImageFolderWithPaths(torchvision.datasets.ImageFolder):
    """ImageFolder that returns the path too and, when pair_ids is given, keeps exactly those images.

    Pairs are matched by the numeric file stem (0.png <-> 0.jpg), in the order of pair_ids, not by file name order.
    """

    def __init__(self, root, transform=None, pair_ids=None):
        super().__init__(root, transform=transform)
        if pair_ids is not None:
            found = {}
            for sample in self.samples:
                stem = Path(sample[0]).stem
                if stem.isdecimal():
                    found.setdefault(int(stem), []).append(sample)
            duplicates = [i for i in pair_ids if len(found.get(i, [])) > 1]
            if duplicates:
                raise ValueError(f"Ambiguous numeric image ids under {root}: {duplicates[:5]}")
            missing = [i for i in pair_ids if i not in found]
            if missing:
                raise FileNotFoundError(f"No image for pair ids {missing[:5]} under {root}")
            self.samples = [found[i][0] for i in pair_ids]
            self.imgs = self.samples
            self.targets = [label for _, label in self.samples]

    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        path, _ = self.samples[index]
        return img, label, path


def build_clip_models(args):
    if not args.ensemble and len(args.clip_backbone) != 1:
        raise ValueError("--no-ensemble needs exactly one --clip_backbone")

    models = []
    for name in args.clip_backbone:
        if name not in CLIP_BACKBONE_MAP:
            raise ValueError(f"Unknown clip_backbone: {name}")

        model = CLIP_BACKBONE_MAP[name](device=args.device, allow_downloads=args.allow_downloads).eval()
        model.requires_grad_(False)
        models.append(model)

    extractor = EnsembleFeatureExtractorORERT(models, lam=args.lam)
    return extractor, models


def run_attack(args):
    device = args.device
    pair_ids = list(range(args.pair_start, args.pair_end))

    transform_fn = transforms.Compose([
        transforms.Resize(args.input_res,
                          interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(args.input_res),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Lambda(lambda img: to_tensor(img)),
    ])

    # The banks cover pairs 0..999; the FOA images may be present for fewer pairs. A missing image is an error.
    try:
        source_dataset = ImageFolderWithPaths(args.cle_data_path, transform=transform_fn, pair_ids=pair_ids)
        target_dataset = ImageFolderWithPaths(args.tgt_data_path, transform=transform_fn, pair_ids=pair_ids)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{error}. Images for pairs {args.pair_start}..{args.pair_end - 1} are required; "
                                f"lower --pair_end to the pairs whose images exist.") from None

    source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=args.batch_size, shuffle=False)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=args.batch_size, shuffle=False)

    graphs = load_graphs(args.graph_path)["pairs"]
    bank = load_caption_bank(args.caption_path)["pairs"]
    absent = [i for i in pair_ids if str(i) not in graphs or str(i) not in bank]
    if absent:
        raise KeyError(f"Pairs {absent[:5]} are not in {args.graph_path} / {args.caption_path}")

    # Loading models
    clip_models, _ = build_clip_models(args)

    for i, ((image_org, _, path_org), (image_tgt, _, path_tgt)) in enumerate(zip(source_loader, target_loader)):
        pair = pair_ids[i]
        print(pair, path_org, path_tgt)

        # Save path: <output>/img/<folder>/<stem>.png (resume: an existing file is skipped)
        folder, name = (
            os.path.basename(os.path.dirname(path_org[0])),
            os.path.basename(path_org[0]),
        )
        folder_to_save = os.path.join(args.output, "img", folder)
        ensure_dir(folder_to_save)
        save_path = os.path.join(folder_to_save, os.path.splitext(name)[0] + ".png")
        if os.path.exists(save_path):
            print(f"Skip pair {pair}: {save_path} exists")
            continue

        graph, entry = graphs[str(pair)], bank[str(pair)]
        check_graph(graph, entry, pair)
        for role, image in (("source", image_org), ("target", image_tgt)):
            expected = entry[role]["rgb_sha256"]
            if expected is None:
                print(f"WARNING pair {pair}: the caption bank has no pixel hash for the {role} image; check skipped")
            elif rgb_sha256(image[0]) != expected:
                raise ValueError(f"Pair {pair}: the {role} pixels differ from the caption-bank image")

        # the DataLoader gives contiguous NCHW; Exp27 hands the models the HWC-strided tensor (see exp27_layout)
        img_src = exp27_layout(image_org).to(device)
        img_tgt = exp27_layout(image_tgt).to(device)

        text = build_text(clip_models, dict(source=entry["source"]["caption"], target=entry["target"]["caption"]), graph)
        context = prepare_context(clip_models, img_src, img_tgt, text, pair, graph, args)
        result = attack_pair(clip_models, context, args, pair)
        print(f"pair:{pair} linf:{result['linf_pixel']:.1f} quantized_linf:{result['quantized_linf']:.1f} "
              f"D:{result['final_distance']:.6f}")

        save_image(result["adv"].cpu(), save_path)


def get_args(argv=None):
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument("--cle_data_path", type=str, default="resources/images/bigscale")
    parser.add_argument("--tgt_data_path", type=str, default="resources/images/target_images")
    parser.add_argument("--graph_path", type=str, default="resources/graphs/graph_bank.json")
    parser.add_argument("--caption_path", type=str, default="resources/captions/caption_bank.json")
    parser.add_argument("--output", type=str, default="./ERT")
    parser.add_argument("--pair_start", type=int, default=0)
    parser.add_argument("--pair_end", type=int, default=200, help="exclusive")
    parser.add_argument("--batch_size", type=int, default=1, choices=[1],
                        help="the attack runs one pair at a time; only 1 is supported")

    # Model
    parser.add_argument("--input_res", type=int, default=224, choices=[224],
                        help="image side; the bank pixel hashes and the CLIP normaliser are fixed at 224")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--clip_backbone", nargs="+", default=["B16", "B32", "Laion"])
    parser.add_argument("--ensemble", action=argparse.BooleanOptionalAction, default=True,
                        help="--ensemble (default) accepts one or more --clip_backbone (e.g. --clip_backbone B16 alone); "
                             "--no-ensemble needs exactly one. A single model is still wrapped by "
                             "EnsembleFeatureExtractorORERT (one-element ensemble), so the attack path is unchanged")
    parser.add_argument("--allow_downloads", action="store_true",
                        help="fetch a missing pinned checkpoint (MoLab only)")

    # Optim
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2023)

    # Views
    parser.add_argument("--n_views", type=int, default=10)
    parser.add_argument("--scales", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0] * 2)
    parser.add_argument("--gain_range", nargs=2, type=float, default=[0.5, 1.5])
    parser.add_argument("--crop_scale", nargs=2, type=float, default=[0.5, 0.9])

    # Fusion
    parser.add_argument("--lam", type=float, default=0.6)

    # ERT local transport
    parser.add_argument("--rho", type=float, default=0.3)
    parser.add_argument("--lambda_rel", type=float, default=0.5)
    parser.add_argument("--rel_cost", type=float, default=0.5)
    parser.add_argument("--rel_rounds", type=int, default=2)
    parser.add_argument("--heat_tau", type=float, default=0.5)
    parser.add_argument("--entity_mass", type=float, default=0.6, help="scene mass = 1 - entity_mass")

    # Solver
    parser.add_argument("--sinkhorn_eps", type=float, default=0.1)
    parser.add_argument("--sinkhorn_iters", type=int, default=30)
    parser.add_argument("--adv_relax", type=float, default=0.5)

    # Misc
    parser.add_argument("--log_every", type=int, default=10)

    args = parser.parse_args(argv)
    if not args.ensemble and len(args.clip_backbone) != 1:
        parser.error("--no-ensemble needs exactly one --clip_backbone")
    if len(args.scales) != args.n_views:
        parser.error("--scales must list exactly --n_views values")
    if args.pair_end <= args.pair_start:
        parser.error("--pair_end must be larger than --pair_start")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if not 0.0 < args.entity_mass < 1.0:
        parser.error("--entity_mass must be in (0, 1)")
    return args


def main():
    args = get_args()
    set_seed(args.seed)
    run_attack(args)


if __name__ == "__main__":
    main()
