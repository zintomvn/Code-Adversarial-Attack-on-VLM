"""Explicit image operators for the independently configured Exp4--6 arms.

Resolution views change spatial sampling before fixed-resolution CLIP encoding.
They do not change positional embeddings or create an internal token pyramid.
"""
import torch
import torch.nn.functional as F

ARMS=('E3_OSRT_text_centroid','E4R_OSRT_multi_resolution_random_adv_crop','E5_OSRT_identity','E6_OSRT_uniform_coverage')
RESOLUTIONS=(112,140,168,196,224)


def definitions(arm,height=224,width=224):
    full=[0,0,height,width]
    if arm=='E4R_OSRT_multi_resolution_random_adv_crop':
        return [dict(kind='resolution',resolution=size,box=full,identity=size==224) for size in RESOLUTIONS]
    if arm=='E5_OSRT_identity':
        return [dict(kind='identity',box=full,identity=True)]
    if arm=='E6_OSRT_uniform_coverage':
        if height%2 or width%2:
            raise ValueError('Uniform partition requires even image dimensions')
        h,w=height//2,width//2
        return [dict(kind='identity',box=full,identity=True)]+[
            dict(kind='quadrant',box=[y,x,h,w],identity=False)
            for y,x in ((0,0),(0,w),(h,0),(h,w))]
    raise ValueError('No geometric view definition for arm '+arm)


def apply(image,definition):
    kind=definition['kind']
    if kind=='identity':
        return image
    if kind=='resolution':
        size=definition['resolution']
        if size==224:
            return image
        small=F.interpolate(image,size=(size,size),mode='bilinear',align_corners=False,antialias=True)
        return F.interpolate(small,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
    if kind=='quadrant':
        top,left,height,width=definition['box']
        return F.interpolate(image[...,top:top+height,left:left+width],size=(224,224),
                             mode='bilinear',align_corners=False,antialias=True)
    raise ValueError(kind)


def coverage(definitions,height=224,width=224):
    """Potential geometric support count, not a measured gradient mask."""
    count=torch.zeros((height,width),dtype=torch.int32)
    for definition in definitions:
        y,x,h,w=definition['box']
        count[y:y+h,x:x+w]+=1
    return count
