"""Structure invariant transforms adapted from xiaosen-wang/SIT/attack.py.

The upstream SIA class selects one of ten transforms independently per random
block. This implementation retains those operations, uses out-of-place block
assembly for autograd, and accepts an explicit RNG for paired experiments.
"""
import random

import torch
import torch.nn.functional as F


def sit(image, rng, blocks=3):
    value = image / 255.
    height, width = value.shape[-2:]
    ys = [0] + sorted(rng.sample(range(1, height), blocks - 1)) + [height]
    xs = [0] + sorted(rng.sample(range(1, width), blocks - 1)) + [width]
    rows, log = [], []
    for top, bottom in zip(ys, ys[1:]):
        pieces = []
        for left, right in zip(xs, xs[1:]):
            block = value[..., top:bottom, left:right]
            choice = rng.randrange(10)
            if choice == 0:
                size = (int(block.shape[-2] * .8) + 1, int(block.shape[-1] * .8) + 1)
                block = F.interpolate(F.interpolate(block, size, mode='bilinear', align_corners=False),
                                      block.shape[-2:], mode='bilinear', align_corners=False).clamp(0, 1)
            elif choice == 1:
                block = block.roll(rng.randrange(block.shape[-2]), -2)
            elif choice == 2:
                block = block.roll(rng.randrange(block.shape[-1]), -1)
            elif choice == 3:
                block = block.flip((-2,))
            elif choice == 4:
                block = block.flip((-1,))
            elif choice == 5:
                block = block.rot90(2, (-2, -1))
            elif choice == 6:
                block = block * torch.rand((), device=value.device)
            elif choice == 7:
                block = (block + torch.empty_like(block).uniform_(-16 / 255, 16 / 255)).clamp(0, 1)
            elif choice == 8:
                import torch_dct
                coefficients = torch_dct.dct_2d(block)
                mask = torch.ones_like(coefficients)
                low_h, low_w = int(block.shape[-2] * .4), int(block.shape[-1] * .4)
                # Upstream [-0:] means the entire axis for very narrow blocks.
                mask[..., -low_h:, :] = 0
                mask[..., :, -low_w:] = 0
                block = torch_dct.idct_2d(coefficients * mask)
            else:
                block = F.dropout2d(block, p=.1, training=True)
            pieces.append(block)
            log.append({'box': [top, left, bottom - top, right - left], 'operation': choice})
        rows.append(torch.cat(pieces, dim=-1))
    return torch.cat(rows, dim=-2) * 255., log


def crop(image, rng, area_band):
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import resized_crop
    height, width = image.shape[-2:]
    for _ in range(10):
        area = rng.uniform(*area_band) * height * width
        aspect = rng.uniform(.75, 4 / 3)
        crop_h, crop_w = round((area / aspect) ** .5), round((area * aspect) ** .5)
        if 0 < crop_h <= height and 0 < crop_w <= width:
            break
    else:
        crop_h, crop_w = height, width
    top, left = rng.randrange(height - crop_h + 1), rng.randrange(width - crop_w + 1)
    box = [top, left, crop_h, crop_w]
    view = resized_crop(image, *box, [224, 224], InterpolationMode.BILINEAR, antialias=True)
    return view, box


def spatial_views(image, seed):
    rng = random.Random(seed)
    result = [(image, [0, 0, image.shape[-2], image.shape[-1]])]
    result.extend(crop(image, rng, band) for band in ((.5, .9),))
    return result


def photometric(image, scale, gains):
    factors = image.new_tensor(gains).reshape(1, 3, 1, 1) * scale
    return (image * factors).clamp(0, 255)


def full_transform(image, operation, rng):
    from torchvision.transforms.functional import gaussian_blur
    if operation == 'resize':
        factor = rng.uniform(.9, 1.)
        shape = image.shape[-2:]
        small = [max(1, round(side*factor)) for side in shape]
        result = F.interpolate(F.interpolate(image, small, mode='bilinear', align_corners=False,
                                             antialias=True), shape, mode='bilinear',
                               align_corners=False, antialias=True)
        log = {'operation': operation, 'factor': factor}
    elif operation == 'blur':
        sigma = rng.uniform(.2, .6)
        result = gaussian_blur(image, [5, 5], [sigma, sigma])
        log = {'operation': operation, 'sigma': sigma}
    elif operation == 'gamma':
        gamma = rng.uniform(.95, 1.05)
        result = (image.div(255).clamp_min(1e-6)**gamma)*255
        log = {'operation': operation, 'gamma': gamma}
    elif operation == 'noise':
        generator = torch.Generator(device=image.device).manual_seed(rng.randrange(2**32))
        result = image + (torch.rand(image.shape, generator=generator, device=image.device,
                                    dtype=image.dtype)*2-1)
        log = {'operation': operation, 'amplitude_pixel': 1}
    else:
        raise ValueError(operation)
    return result.clamp(0, 255), log
