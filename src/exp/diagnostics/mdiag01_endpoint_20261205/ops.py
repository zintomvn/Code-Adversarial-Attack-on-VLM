"""Pure tensor arithmetic; no model loading or image writes."""
import torch


def projected(source,delta,direction,alpha):
    lower=torch.maximum(torch.full_like(source,-16),-source)
    upper=torch.minimum(torch.full_like(source,16),255-source)
    return torch.maximum(lower,torch.minimum(upper,delta-alpha*direction.sign()))


def fusion(image,text):
    v=.6*image.detach()+.4*text.detach()
    z=v.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    return (v/z).detach(),z.detach()


def split_global(features,images,texts,weights):
    total=features[0].new_zeros(())
    gi=total.clone();gt=total.clone()
    for a,i,t,w in zip(features,images,texts,weights):
        q,z=fusion(i,t)
        total=total-w*(a*q).sum()
        gi=gi-w*(.6/z.detach()*(a*i.detach())).sum()
        gt=gt-w*(.4/z.detach()*(a*t.detach())).sum()
    return total,gi,gt


def cosine(a,b):
    denom=a.double().norm()*b.double().norm()
    return float((a.double()*b.double()).sum()/denom) if float(denom)>0 else None


def target_ceiling(rho):
    return (.6+.4*rho)/(.52+.48*rho).sqrt()
