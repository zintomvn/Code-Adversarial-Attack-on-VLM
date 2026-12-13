"""Independent spatial/photo/feasible-domain ablations; CPU/GPU tensor helpers."""
import itertools
import torch

ARMS=('E15_OSRT_five_large_crops','E16_OSRT_feasible_pixels','E18_OSRT_mild_photos','E1_OSRT_parity_control')
BASE_SCALES=(.25,.5,1.,2.,4.)
MILD_SCALES=(.5,.75,1.,1.25,1.5)


def boxes_for(historical_box,step,arm):
    y,x,h,w=historical_box
    if arm!=ARMS[0]:return [[y,x,h,w] for _ in range(5)]
    positions=[(0,0),(0,224-w),(224-h,0),(224-h,224-w),((224-h)//2,(224-w)//2)]
    return [[*positions[(i+step)%5],h,w] for i in range(5)]


def scales_for(arm):return MILD_SCALES if arm==ARMS[2] else BASE_SCALES


def projected_delta(source,delta,gradient,arm):
    value=delta-gradient.sign()
    if arm==ARMS[1]:
        lower=torch.maximum(torch.full_like(delta,-16),-source)
        upper=torch.minimum(torch.full_like(delta,16),255-source)
        return torch.maximum(lower,torch.minimum(upper,value))
    return value.clamp(-16,16)


@torch.no_grad()
def measure(source,delta,after,components,view_gradients,boxes,photo_masks,arm):
    actual=after-delta;total=components['G']+components['O'];visible=(source+after).clamp(0,255)-(source+delta).clamp(0,255)
    coverage=torch.zeros(source.shape[-2:],device=source.device,dtype=torch.int32)
    for y,x,h,w in boxes:coverage[y:y+h,x:x+w]+=1
    pairs={}
    for i,j in itertools.combinations(range(5),2):
        a,b=view_gradients[i],view_gradients[j];den=a.norm()*b.norm()
        pairs[f'{i}_{j}']=float((a*b).sum()/den) if float(den)>0 else None
    norms=[float(g.norm()) for g in view_gradients];leave=[]
    # Projection-specific leave-one-view-out actual update, not raw sign only.
    for g in view_gradients:
        without=projected_delta(source,delta,total-g,arm)
        leave.append(float((after!=without).float().mean()))
    dots={}
    for name,g in components.items():
        g=g.double();d=actual.double();den=g.norm()*d.norm()
        dots[name]=dict(dot=float((g*d).sum()),cosine=float((g*d).sum()/den) if float(den)>0 else None)
    region={}
    masks={'center112':torch.zeros_like(coverage,dtype=torch.bool),'border16':torch.ones_like(coverage,dtype=torch.bool)}
    masks['center112'][56:168,56:168]=True;masks['border16'][16:-16,16:-16]=False
    masks['corners16']=torch.zeros_like(coverage,dtype=torch.bool)
    for y,x in ((0,0),(0,208),(208,0),(208,208)):masks['corners16'][y:y+16,x:x+16]=True
    for name,mask in masks.items():
        region[name]=dict(delta_changed_fraction=float((actual[...,mask]!=0).float().mean()),visible_changed_fraction=float((visible[...,mask]!=0).float().mean()),visible_update_l1=float(visible[...,mask].abs().mean()),geometric_exposure=float((coverage[mask]>0).float().mean()))
    quantized_after=(source+after+.5).clamp(0,255).to(torch.uint8)
    quantized_before=(source+delta+.5).clamp(0,255).to(torch.uint8)
    return dict(gradient_nonzero_fraction=float((total!=0).float().mean()),gradient_nonzero_outside_union_fraction=float(((total!=0)&(coverage==0)[None,None]).float().mean()),per_view_gradient_nonzero_fractions=[float((g!=0).float().mean()) for g in view_gradients],quantized_visible_update_changed_fraction=float((quantized_after!=quantized_before).float().mean()),per_view_gradient_norms=norms,per_view_gradient_cosines=pairs,view_leave_one_out_update_changed_fraction=leave,
        actual_component_dots=dots,geometric_coverage=dict(min=int(coverage.min()),max=int(coverage.max()),mean=float(coverage.float().mean()),union_fraction=float((coverage>0).float().mean())),
        regions=region,visible_update_changed_fraction=float((visible!=0).float().mean()),visible_update_l1=float(visible.abs().mean()),
        valid_input_out_of_range_fraction_before=float(((source+delta<0)|(source+delta>255)).float().mean()),valid_input_out_of_range_fraction_after=float(((source+after<0)|(source+after>255)).float().mean()),
        photo_clipping=photo_masks)
