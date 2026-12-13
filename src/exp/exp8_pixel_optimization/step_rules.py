"""Actual-step diagnostics and GPU-native projection; no pretrained loading."""
import torch

ARMS=('E8_OSRT_actual_step_audit','E9_OSRT_feasible_step_projection','E10_OSRT_PCGrad_sign','E11_OSRT_half_step')


def step_dots(gradients,step):
    d=step.double();dn=d.norm();out={}
    for name,g in gradients.items():
        g=g.double();dot=(g*d).sum();den=g.norm()*dn
        out[name]=dict(dot=float(dot),cosine=float(dot/den) if float(den)>0 else None,
                       unit_normal_dot=float(dot/g.norm()) if float(g.norm())>0 else 0.)
    return out


@torch.no_grad()
def choose_step(delta,gradients,arm,epsilon=16.,tol=1e-7,max_iters=2000):
    if arm not in ARMS:raise ValueError('Unknown arm')
    total=gradients['G']+gradients['O']
    baseline=(delta-total.sign()).clamp(-epsilon,epsilon)-delta
    candidate=baseline;iterations=0;fallback=False;converged=True;fast=False
    if arm==ARMS[2]:
        g,o=gradients['G'].double(),gradients['O'].double();dot=(g*o).sum()
        if float(dot)<0:
            gg=(g*g).sum();oo=(o*o).sum()
            gp=g-dot/oo.clamp_min(1e-300)*o
            op=o-dot/gg.clamp_min(1e-300)*g
            direction=gp+op
        else:direction=g+o
        candidate=(delta-direction.sign().to(delta.dtype)).clamp(-epsilon,epsilon)-delta
    elif arm==ARMS[3]:candidate=(delta-.5*total.sign()).clamp(-epsilon,epsilon)-delta
    elif arm==ARMS[1]:
        d0=baseline.double();lower=torch.maximum(delta.new_full(delta.shape,-1.),-epsilon-delta).double();upper=torch.minimum(delta.new_full(delta.shape,1.),epsilon-delta).double()
        normals=[]
        for g in gradients.values():
            normal=g.double();norm=normal.norm()
            if float(norm)>0:normals.append(normal/norm)
        def residual(x):
            return max([0.,float((lower-x).max()),float((x-upper).max())]+[float((n*x).sum()) for n in normals])
        if residual(d0)<=0:fast=True
        else:
            x=d0.clone();corrections=[torch.zeros_like(x) for _ in range(len(normals)+1)];converged=False
            for iterations in range(1,max_iters+1):
                previous=x.clone()
                for i,n in enumerate(normals):
                    value=x+corrections[i];new=value-(n*value).sum().clamp_min(0)*n;corrections[i]=value-new;x=new
                value=x+corrections[-1];new=value.clamp(min=lower,max=upper);corrections[-1]=value-new;x=new
                if residual(x)<=tol and float((x-previous).abs().max())<=tol:
                    converged=True;break
            candidate=x.to(delta.dtype) if converged else torch.zeros_like(delta)
            # Check applied dtype after casting, rather than silently return violation.
            if converged and residual(candidate.double())>tol:
                converged=False;candidate=torch.zeros_like(delta)
            fallback=not converged
    candidate=(delta+candidate).clamp(-epsilon,epsilon)-delta
    if arm==ARMS[1] and any(v['unit_normal_dot']>tol for v in step_dots(gradients,candidate).values()):
        converged=False;fallback=True;candidate=torch.zeros_like(delta)
    if not torch.isfinite(candidate).all():raise FloatingPointError('Nonfinite step')
    before=step_dots(gradients,baseline);after=step_dots(gradients,candidate)
    return candidate,dict(arm=arm,iterations=iterations,converged=converged,exact_baseline_fast_path=fast,
        fallback_zero=fallback,normalized_halfspace_tolerance=tol,baseline=before,applied=after,
        actual_step_l1=float(candidate.abs().mean()),baseline_difference_l1=float((candidate-baseline).abs().mean()),
        baseline_difference_fraction=float((candidate!=baseline).float().mean()),
        applied_max_positive_unit_normal_dot=max([0.]+[v['unit_normal_dot'] for v in after.values()]))
