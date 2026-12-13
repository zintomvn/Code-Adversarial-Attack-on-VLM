"""Independent arithmetic checks of E7/E41; never loads pretrained models."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import importlib.util
import json
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

REPORT_ROOT = Path(__file__).resolve().parent
REPO = REPORT_ROOT.parents[1]
CODE = REPO / 'src/exp/exp7_exp41_osrt'
FROZEN_E1 = Path('C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201/code_exp1')
sys.path.insert(0, str(CODE))
import attack


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = load_module('independent_frozen_e1', FROZEN_E1 / 'attack.py')
SAMPLER = load_module('independent_old_sampler', FROZEN_E1 / 'vendor/historical_ladder.py')
RESOLUTIONS = (56,112,168,196,224)


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-8)


def resized_crop(x, box):
    y,left,h,w = box
    return F.interpolate(x[...,y:y+h,left:left+w], (224,224), mode='bilinear',
                         align_corners=False, antialias=True)


def resolution(x, size):
    if size == 224:
        return x
    x = F.interpolate(x, (size,size), mode='bilinear', align_corners=False, antialias=True)
    return F.interpolate(x, (224,224), mode='bilinear', align_corners=False, antialias=True)


def weights(now, previous):
    previous = now if previous is None else previous
    a = np.asarray(now)/(np.asarray(previous)+1e-8)
    a = np.exp(a)
    return a/a.sum()*3


class ArithmeticEncoder:
    """Nonlinear differentiated arithmetic, with no model or learned weights."""
    def __init__(self, model_index):
        self.model_index = model_index
        self.grad_inputs = []

    def image(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            self.grad_inputs.append(x.detach().clone())
        # Pixel clipping intentionally exercises the real surrogate's saturation path.
        x = x.clamp(0,255)
        i = self.model_index
        z = torch.stack([
            x[:,0].mean()/255,
            x[:,1,:112].mean()/255,
            x[:,2,:,112:].mean()/255,
            (x[:,0].square().mean()+(i+1)*x[:,1].mean())/255**2,
            ((x[:,2]-x[:,1]).mean()+60+5*i)/255,
            (x[...,:112,:112].mean()-x[...,112:,112:].mean()+70)/255,
        ])[None]
        return unit(z+x.new_tensor([.02*i,.01,.03,.05,.07*i,.02])),None


def fixture():
    torch.manual_seed(284)
    source = (45+155*torch.rand(1,3,224,224)).round()
    target = (35+170*torch.rand(1,3,224,224)).round()
    models = [ArithmeticEncoder(i) for i in range(3)]
    tt = [unit(torch.tensor([[.2,.4,.6,.1,.3,.5]])+.03*i) for i in range(3)]
    ts = [unit(torch.tensor([[.5,.1,.2,.6,.3,.4]])+.01*i) for i in range(3)]
    with torch.no_grad():
        sf = [unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,ts)]
    return source,target,models,tt,sf


def actual(module, arm, count=2):
    source,target,models,tt,sf = fixture()
    original = source.clone(),target.clone()
    module.ARM = arm
    captured = []
    original_update = module.update
    def observe_update(s,d,g):
        captured.append(g.detach().clone())
        return original_update(s,d,g)
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        with patch.object(module,'update',observe_update):
            result = module.attack_pair(models,source,target,tt,sf,
                                       SimpleNamespace(steps=count,fingerprint='independent-cpu'),0,directory)
        rows = [json.loads(s) for s in (directory/'trajectory.jsonl').read_text().splitlines()]
        png = (directory/'adv.png').read_bytes()
    assert torch.equal(source,original[0]) and torch.equal(target,original[1])
    return dict(gradients=captured,rows=rows,png=png,result=result,
                inputs=[m.grad_inputs[:] for m in models])


def reference(arm, delta, step, previous):
    source,target,models,tt,sf = fixture()
    d = delta.detach().clone().requires_grad_(True)
    adv_box = SAMPLER.crop_rectangle(0,step,'adv',224,224)
    target_box = SAMPLER.crop_rectangle(0,step,'target',224,224)
    rng = random.Random(SAMPLER.step_seed(0,step,'photo'))
    gains = [[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
    with torch.no_grad():
        tv = resized_crop(target,target_box)
        tf = [unit(.6*m.image(tv)[0]+.4*t) for m,t in zip(models,tt)]
        ortho = []
        for s,t in zip(sf,tf):
            s,t = unit(s),unit(t)
            r = s-(s*t).sum(-1,keepdim=True)*t
            n = r.norm(dim=-1,keepdim=True)
            ortho.append(torch.where(n>1e-4,r/n.clamp_min(1e-4),torch.zeros_like(r)))
    total = d.sum()*0
    totals = dict(G=0.,O=0.)
    inputs,records = [],[]
    for i,scale in enumerate((.25,.5,1.,2.,4.)):
        photo = ((source+d)*source.new_tensor(gains[i]).reshape(1,3,1,1)*scale).clamp(0,255)
        with torch.no_grad():
            full_rewards = [float((m.image(photo)[0]*t).sum()) for m,t in zip(models,tf)]
            full_weights = weights(full_rewards,previous[i])
        view = photo if 'E7_' in arm else resolution(resized_crop(photo,adv_box),RESOLUTIONS[i])
        inputs.append(view.detach().clone())
        features = [m.image(view)[0] for m in models]
        rewards = [(f*t).sum() for f,t in zip(features,tf)]
        grad_weights = weights([float(r.detach()) for r in rewards],full_rewards)
        previous[i] = [float(r.detach()) for r in rewards]
        g = -sum(float(w)*r for w,r in zip(grad_weights,rewards))
        o = sum((f*q).sum() for f,q in zip(features,ortho))/3
        total = total+(g+o)/5
        totals['G'] += float(g.detach())/5
        totals['O'] += float(o.detach())/5
        records.append(dict(gains=gains[i],scale=scale,full_weights=full_weights.tolist(),
                            crop_weights=grad_weights.tolist(),full_cosines=full_rewards))
    grad = torch.autograd.grad(total,d)[0].detach()
    return grad,inputs,records,totals,adv_box,target_box


def main():
    torch.set_num_threads(2)
    arms = ('E7_OSRT_no_adv_crop','E41_OSRT_multi_resolution')
    # Exact identifiers may be supplied by the implementation without changing the reference math.
    if hasattr(attack,'ARMS'):
        values = attack.ARMS
        if isinstance(values,dict): values = values.keys()
        actual_arms = list(values)
        arms = (next(x for x in actual_arms if x.startswith('E7_')),
                next(x for x in actual_arms if x.startswith('E41_')))
    reports = []
    for arm in arms:
        run = actual(attack,arm)
        assert len(run['gradients'])==2
        d = torch.zeros(1,3,224,224)
        previous = [None]*5
        errors=[];supports=[]
        for step,actual_grad in enumerate(run['gradients']):
            expected,inputs,records,totals,box,target_box = reference(arm,d,step,previous)
            error = float((actual_grad-expected).abs().max())
            assert torch.allclose(actual_grad,expected,atol=3e-9,rtol=5e-5),(arm,step,error)
            errors.append(error)
            for model in range(3):
                for view in range(5):
                    assert torch.allclose(run['inputs'][model][step*5+view],inputs[view],atol=5e-5,rtol=1e-6),(arm,'view input mismatch')
            row = run['rows'][step]
            for name,value in totals.items():
                assert abs(row['raw_losses'][name]-value)<2e-6,(arm,name,row['raw_losses'][name],value)
            assert row['beta']==1 and row['local_ot'] is False
            for i,v in enumerate(row['views']):
                for name in ('full_weights','crop_weights','full_cosines'):
                    assert np.allclose(v[name],records[i][name],atol=1e-7,rtol=1e-6),(arm,name)
                assert np.allclose(v['gains'],records[i]['gains'],atol=0,rtol=0)
                assert v['scale']==records[i]['scale']
                assert v['target_box']==[step,*target_box]
            if arm.startswith('E41_'):
                y,x,h,w=box
                outside=torch.ones_like(actual_grad,dtype=torch.bool);outside[...,y:y+h,x:x+w]=False
                assert torch.count_nonzero(actual_grad[outside])==0
                assert actual_grad[...,y:y+h,x:x+w].norm()>0
                supports.append(dict(box=list(box),outside_nonzero=0))
            else:
                nz=float((actual_grad!=0).float().mean())
                assert nz==1.,('E7 full support expected',nz)
                supports.append(dict(full_nonzero_fraction=nz))
            d=(d-actual_grad.sign()).clamp(-16,16)
        reports.append(dict(arm=arm,steps=2,max_gradient_errors=errors,support=supports,
                            direct_objective_and_controller_match=True,input_tensors_immutable=True))
    # Replacing only E41's extra resize operators by identity must recover the actual frozen E1.
    with patch.object(attack,'RESOLUTIONS',(224,224,224,224,224)):
        identity_run = actual(attack,arms[1])
    frozen_run = actual(OLD,'E1_OSRT_no_OT')
    assert identity_run['png']==frozen_run['png'], 'E41 identity-resize PNG differs from frozen E1'
    for new_grad,old_grad,new_row,old_row in zip(identity_run['gradients'],frozen_run['gradients'],identity_run['rows'],frozen_run['rows']):
        assert torch.equal(new_grad,old_grad), 'E41 identity-resize gradient differs from frozen E1'
        for name in ('raw_losses','gradient_raw_l2','gradient_G_O_cosine','gradient_total_l2','linf_pixel','delta_bound_fraction','fixed_distance_after'):
            assert new_row[name]==old_row[name],('E1 equivalence',name)
        for new_view,old_view in zip(new_row['views'],old_row['views']):
            for key,value in old_view.items():
                assert new_view[key]==value,('E1 view equivalence',key)
    protected=json.loads((REPORT_ROOT/'review_preservation_before.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    report=dict(status='passed',pretrained_models_used=False,arms=reports,historical_files_unchanged=len(protected),
                e41_all224_matches_frozen_e1=dict(pixel_gradients_exact=True,losses_weights_and_cosines_exact=True,png_bytes_exact=True,steps=2))
    (REPORT_ROOT/'independent_review_cpu.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__': main()
