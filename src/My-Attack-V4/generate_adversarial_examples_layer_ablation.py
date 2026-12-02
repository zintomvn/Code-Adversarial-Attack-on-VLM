"""Independent V4 run_attack copy; native optimizer/loss retained."""
from generate_adversarial_examples_MPCAttack import *

def run_attack_layer_ablation(args, resources, prepare_batch):
    """Prepare Stage 1–2 banks, then execute the existing image attack.

    Each pair receives K source captions, K target positives and K verified hard
    negatives. ``stage12_results`` retains all per-backbone [K, D] text vectors
    for later loss work. Existing fusion uses their mean over K; the current
    image InfoNCE loss is preserved. --stage12_only saves the banks and skips
    InternVL/DINO loading and image optimization.
    """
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

    # Loading models: build --> eval() --> to(device) --> requires_grad_(False)
    clip_models, clip_backbones = resources['clips'], resources['backbones']
    stage12_pipeline = None
    stage12_only = getattr(args, "stage12_only", False)

    if not stage12_only:
        from surrogates import DINOv2FeatureExtractor, InternVL3_1B_FeatureExtractor
        from utils import ensure_dir, info_nce_loss

        internvl_model = resources['internvl']
        internvl_model.requires_grad_(False)
        dino_model = resources['dino']
        dino_model.requires_grad_(False)

    for i, ((image_org, _, path_org), (image_tgt, _, path_tgt)) in enumerate(zip(source_loader, target_loader)):
        print(i, path_org, path_tgt)

        # Stage 1: grounded caption banks. Stage 2: concepts and hard negatives.
        stage12_results, text_feature_src, text_feature_tar = prepare_batch(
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

        # Initialize perturbation
        delta = 16 / 255 * torch.randn_like(image_org).to(device)
        delta.requires_grad_(True)

        img_src = image_org.to(device)
        img_tgt = image_tgt.to(device)

        with torch.no_grad():
            src_teats = clip_models(img_src)  # list [1, 512]
            tgt_teats = clip_models(img_tgt)

            src_feat_internvl = internvl_model(img_src)  # torch.Size([1, 256, 896])
            tgt_feat_internvl = internvl_model(img_tgt)

            src_feat_dino = dino_model(img_src)  # torch.Size([1, 768])
            tgt_feat_dino = dino_model(img_tgt)

            clip_src = []
            clip_tgt = []

            for index in range(len(src_teats)):
                src_feat_clip = args.lam * src_teats[index] + (1 - args.lam) * text_feature_src[index]
                tgt_feat_clip = args.lam * tgt_teats[index] + (1 - args.lam) * text_feature_tar[index]
                clip_src.append(src_feat_clip)
                clip_tgt.append(tgt_feat_clip)
            clip_src = torch.cat(clip_src, dim=1)
            clip_tgt = torch.cat(clip_tgt, dim=1)

            internvl_src = src_feat_internvl.mean(dim=1).float()
            dino_src = src_feat_dino
            z_src = torch.cat([clip_src, internvl_src, dino_src], dim=1)

            internvl_tgt = tgt_feat_internvl.mean(dim=1).float()
            dino_tgt = tgt_feat_dino
            z_tgt = torch.cat([clip_tgt, internvl_tgt, dino_tgt], dim=1)


        momentum = torch.zeros_like(delta, requires_grad=False)

        pbar = tqdm(range(args.steps), desc="Attack Progress")
        for epoch in pbar:

            adv_img = img_src + delta # update full image
            local_cropped = source_crop(adv_img)

            adv_feats = clip_models(local_cropped)
            adv_feat_internvl = internvl_model(local_cropped)
            adv_feat_dino = dino_model(local_cropped)

            # embedding
            clip_adv = torch.cat(list(adv_feats.values()), dim=1)
            internvl_adv = adv_feat_internvl.mean(dim=1).float()
            dino_adv = adv_feat_dino
            z_adv = torch.cat([clip_adv, internvl_adv, dino_adv], dim=1)
            z_sim_src = torch.mean(F.cosine_similarity(z_adv, z_src.detach(), dim=-1))
            z_sim_tgt = torch.mean(F.cosine_similarity(z_adv, z_tgt.detach(), dim=-1))

            # loss
            loss = info_nce_loss(z_adv, z_tgt.detach(), z_src.detach(), temperature=args.tau, omega=args.omega)  # infonce loss


            if epoch % 10 == 0:
                print(f'epoch:{epoch}', f'loss:{loss.item()}', f'z_sim_src:{z_sim_src.item()}', f'z_sim_tgt:{z_sim_tgt.item()}')


            grad = torch.autograd.grad(loss, delta, create_graph=False)[0]
            if epoch % 10 == 0 and not torch.isfinite(grad).all():
                raise ValueError('Non-finite image gradient in layer ablation')

            # MI-FGSM update
            momentum = momentum * 0.9 + grad
            delta.data = torch.clamp(
                delta + args.alpha * torch.sign(momentum),
                min=-args.epsilon,
                max=args.epsilon,
            )
            # torchvision.utils.save_image(delta.detach().cpu(), f"delta1/delta_{epoch}.png")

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
