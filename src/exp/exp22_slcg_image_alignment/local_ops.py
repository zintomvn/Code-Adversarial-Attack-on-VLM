"""Projected image-patch metric ablation. No captions or trainable teacher."""
import torch

ARMS = ('E22A2_OSRT_projected_euclidean', 'E22C_OSRT_projected_profile',
        'E22D_OSRT_slcg_audit', 'E22Z_OSRT_lambda_zero')


@torch.no_grad()
def target_prototypes(patches, k=10, seed=2023, iterations=30):
    """Deterministic seeded cosine k-means; empty centers retain prior center."""
    x=torch.nn.functional.normalize(patches.detach(),dim=-1)
    if x.ndim!=2 or len(x)<k or not torch.isfinite(x).all():
        raise ValueError('Invalid target patch matrix')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    indices=torch.randperm(len(x),generator=generator)[:k].to(x.device)
    centers=x[indices].clone()
    for _ in range(iterations):
        assignment=(x@centers.T).argmax(-1)
        updated=[]
        for j in range(k):
            selected=x[assignment==j]
            v=selected.mean(0) if len(selected) else centers[j]
            updated.append(torch.nn.functional.normalize(v,dim=-1))
        new=torch.stack(updated)
        if torch.equal(new,centers):break
        centers=new
    assignment=(x@centers.T).argmax(-1)
    E=centers-centers.mean(0,keepdim=True)
    eig=torch.linalg.eigvalsh(E.double()@E.double().T).clamp_min(0)
    return centers.detach(), {'k':k,'seed':seed,'iterations_limit':iterations,
        'centered_energy':float(E.square().sum()),'profile_metric_trace':float(E.square().sum()/k),
        'profile_metric_max_eigenvalue':float(eig.max()/k),'centered_rank':int((eig>1e-8).sum()),
        'cluster_counts':[(assignment==j).sum().item() for j in range(k)],
        'off_diagonal_cosine_mean':float(((centers@centers.T).sum()-k)/(k*(k-1)))}


@torch.no_grad()
def correspondence(clean_patches, prototypes, tau=.1, mode='soft'):
    """Top50%-margin mask recomputed CLEAN-only at current crop/photo; no ADV gate."""
    source=clean_patches.detach();T=prototypes.detach()
    similarity=source@T.T
    top=similarity.topk(2,dim=-1)
    margin=top.values[:,0]-top.values[:,1]
    threshold=torch.quantile(margin.float(),.5).to(margin)
    mask=(margin>=threshold).to(source)
    W=torch.softmax(similarity/tau,dim=-1)
    if mode=='uniform':W=torch.full_like(W,1/W.shape[1])
    elif mode=='shuffled':W=W.roll(1,dims=0)
    elif mode!='soft':raise ValueError(mode)
    q=W@T
    entropy=-(W*W.clamp_min(1e-12).log()).sum(-1)
    return q.detach(),mask.detach(),{'margin_mean':float(margin.mean()),
        'margin_median_threshold':float(threshold),'reliable_fraction':float(mask.mean()),
        'entropy_mean':float(entropy.mean()),'assigned_prototype_count':int(top.indices[:,0].unique().numel()),
        'teacher_query_variance':float(q.var(0,unbiased=False).sum()),
        'teacher_norm_mean':float(q.norm(dim=-1).mean()),'W_mode':mode}


def local_loss(patches,q,mask,prototypes,metric):
    """Euclidean .5 SUM_d; centered profile .5 MEAN_K, same per-patch mask.

    These raw metrics are deliberately not norm-matched; lambda is fixed1.
    """
    q=q.detach();mask=mask.detach();T=prototypes.detach()
    residual=patches-q
    if metric=='profile':
        E=T-T.mean(0,keepdim=True)
        values=.5*(residual@E.T).square().mean(-1)
    elif metric=='euclidean':values=.5*residual.square().sum(-1)
    else:raise ValueError(metric)
    return (values*mask).sum()/mask.sum().clamp_min(1)


def norm_cos(a,b):
    denominator=a.norm()*b.norm()
    return float((a*b).sum()/denominator) if float(denominator)>0 else None


@torch.no_grad()
def step_diagnostics(source,delta,g_base,g_local,weight):
    baseline=(delta-g_base.sign()).clamp(-16,16)
    candidate=(delta-(g_base+weight*g_local).sign()).clamp(-16,16)
    only=(delta-g_local.sign()).clamp(-16,16)
    movement=candidate-delta
    return {'local_lambda':weight,'local_over_base_norm':float(g_local.norm()/g_base.norm().clamp_min(1e-20)),
        'base_local_cosine':norm_cos(g_base,g_local),
        'actual_update_changed_fraction':float((candidate!=baseline).float().mean()),
        'actual_update_difference_l1':float((candidate-baseline).abs().mean()),
        'local_only_changed_fraction':float((only!=delta).float().mean()),
        'candidate_local_dot':float((g_local.double()*movement.double()).sum()),
        'candidate_base_dot':float((g_base.double()*movement.double()).sum()),
        'visible_candidate_changed_fraction':float(((source+candidate).clamp(0,255)!=(source+delta).clamp(0,255)).float().mean())}
