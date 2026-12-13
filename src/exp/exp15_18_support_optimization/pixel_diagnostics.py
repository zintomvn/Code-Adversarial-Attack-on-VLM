"""Actual coordinate and projected-update diagnostics, with no model loading."""
import itertools
import torch
from core import gradient_cosine


@torch.no_grad()
def diagnostics(source, delta, components, alpha=1., epsilon=16., projector=None):
    """Statistics count pixel-channel tensor elements, not spatial pixels."""
    gradients={name:value.detach() for name,value in components.items()}
    total=sum(gradients.values(),torch.zeros_like(delta))
    proposed=delta-alpha*total.sign()
    after=proposed.clamp(-epsilon,epsilon) if projector is None else projector(source,delta,total)
    actual=after-delta
    bound=delta.abs()>=epsilon-1e-6
    outward=((delta>=epsilon-1e-6)&(total<0))|((delta<=-epsilon+1e-6)&(total>0))
    if projector is not None:
        lower=torch.maximum(torch.full_like(delta,-epsilon),-source)
        upper=torch.minimum(torch.full_like(delta,epsilon),255-source)
        bound=(delta<=lower+1e-6)|(delta>=upper-1e-6)
        outward=((delta>=upper-1e-6)&(total<0))|((delta<=lower+1e-6)&(total>0))
    result={"unit":"B*C*H*W pixel-channel tensor elements", "norm_total":float(total.norm()),
            "bound_fraction_before":float(bound.float().mean()),
            "outward_blocked_fraction":float(outward.float().mean()),
            "nonzero_requested_fraction":float((total!=0).float().mean()),
            "actual_changed_fraction":float((actual!=0).float().mean()),
            "actual_update_l1_mean":float(actual.abs().mean()),
            "actual_update_linf":float(actual.abs().max()),
            "image_out_of_range_fraction_before":float(((source+delta<0)|(source+delta>255)).float().mean()),
            "norms":{name:float(value.norm()) for name,value in gradients.items()},
            "pairs":{}, "leave_one_out":{}}
    for first,second in itertools.combinations(gradients,2):
        a,b=gradients[first],gradients[second]
        active=(a!=0)&(b!=0)
        opposing=(a*b)<0
        magnitude=a.abs()+b.abs()
        cancellation=(magnitude-(a+b).abs()).sum()/magnitude.sum().clamp_min(1e-30)
        result['pairs'][first+'_'+second]={
            "dot":float((a*b).sum()),"cosine":gradient_cosine(a,b),
            "both_nonzero_fraction":float(active.float().mean()),
            "opposite_sign_fraction_all":float(opposing.float().mean()),
            "opposite_sign_fraction_both_nonzero":float(opposing.sum()/active.sum()) if bool(active.any()) else None,
            "l1_cancellation_fraction":float(cancellation)}
    for name,component in gradients.items():
        without=(delta-alpha*(total-component).sign()).clamp(-epsilon,epsilon) if projector is None else projector(source,delta,total-component)
        difference=after-without
        result['leave_one_out'][name]={
            "sign_changed_fraction":float((total.sign()!=(total-component).sign()).float().mean()),
            "actual_update_changed_fraction":float((difference!=0).float().mean()),
            "actual_update_difference_l1_mean":float(difference.abs().mean()),
            "total_gradient_dot_component":float((total*component).sum()),
            "total_gradient_cosine_component":gradient_cosine(total,component)}
    return result
