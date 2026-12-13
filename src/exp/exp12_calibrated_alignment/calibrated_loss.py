"""Detached target-calibrated attraction; no pretrained model loading."""
import torch

ARMS=('E12_OSRT_target_calibrated_text','E12C_OSRT_image_attraction_control',
      'E13_OSRT_half_step_600','E14_OSRT_unit_step_600','E12D_OSRT_calibration_audit')
PROBE_STEPS=(1,10,50,150,299)


def losses(features,target_images,texts,weights):
    image=features[0].sum()*0
    text=image
    margins=[];rhos=[];image_scores=[];text_scores=[];normalizers=[]
    for a,v,t,w in zip(features,target_images,texts,weights):
        v=v.detach();t=t.detach()
        c=(.6*v+.4*t).norm(dim=-1).detach()
        if bool((c<=1e-12).any()):raise FloatingPointError('Degenerate fusion normalizer')
        rho=(v*t).sum(dim=-1).detach();av=(a*v).sum(dim=-1);at=(a*t).sum(dim=-1)
        image=image+float(w)*.6/c*(1-av)
        text=text+float(w)*.4/c*torch.relu(rho-at)
        margins.append(float((at-rho).detach()));rhos.append(float(rho));image_scores.append(float(av.detach()));text_scores.append(float(at.detach()));normalizers.append(float(c))
    return image.sum(),text.sum(),dict(margins=margins,rho=rhos,image_cosines=image_scores,text_cosines=text_scores,fusion_normalizers=normalizers,cutoff_count=sum(x>1e-4 for x in margins),observations=len(margins))


@torch.no_grad()
def step_dots(gradients,step):
    out={};d=step.double();dn=d.norm()
    for name,g in gradients.items():
        g=g.double();dot=(g*d).sum();den=g.norm()*dn
        out[name]=dict(dot=float(dot),cosine=float(dot/den) if float(den)>0 else None)
    return out
