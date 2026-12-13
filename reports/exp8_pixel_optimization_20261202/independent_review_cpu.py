"""Independent saved-baseline parity and actual-step arithmetic, no pretrained models."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import importlib.util
import itertools
import json
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]
CODE=REPO/'src/exp/exp8_pixel_optimization'
sys.path.insert(0,str(CODE))
import attack
import step_rules


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


OLD=module('independent_frozen_E1',Path('C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201/code_exp1/attack.py'))
SAMPLER=OLD.historical()


def unit(x):return F.normalize(x.float(),dim=-1,eps=1e-8)
class ArithmeticEncoder:
    def __init__(self,i):self.i=i
    def image(self,x):
        x=x.clamp(0,255);i=self.i
        z=torch.stack([x[:,0].mean()/255,x[:,1,:112].mean()/255,x[:,2,:,112:].mean()/255,
            (x[:,0].square().mean()+(i+1)*x[:,1].mean())/255**2,
            ((x[:,2]-x[:,1]).mean()+60+5*i)/255,
            (x[...,:112,:112].mean()-x[...,112:,112:].mean()+70)/255])[None]
        return unit(z+x.new_tensor([.02*i,.01,.03,.05,.07*i,.02])),None


def fixture():
    torch.manual_seed(284)
    s=(45+155*torch.rand(1,3,224,224)).round();t=(35+170*torch.rand(1,3,224,224)).round()
    ms=[ArithmeticEncoder(i) for i in range(3)]
    tt=[unit(torch.tensor([[.2,.4,.6,.1,.3,.5]])+.03*i) for i in range(3)]
    ts=[unit(torch.tensor([[.5,.1,.2,.6,.3,.4]])+.01*i) for i in range(3)]
    with torch.no_grad():sf=[unit(.6*m.image(s)[0]+.4*z) for m,z in zip(ms,ts)]
    return s,t,ms,tt,sf


def run(mod,probes=(1,2),n=3):
    s,t,ms,tt,sf=fixture();before=s.clone(),t.clone();records=[]
    if mod is attack:
        mod.ARM=mod.ARMS[0];original=mod.choose_step
        def hook(d,gs,a,**kw):
            value,info=original(d,gs,a,**kw)
            if a==mod.ARM:
                records.append(dict(delta=d.detach().clone(),gradients={k:v.clone() for k,v in gs.items()},step=value.clone()))
            return value,info
        patches=[patch.object(mod,'choose_step',hook),patch.object(mod,'PROBE_STEPS',probes)]
    else:
        mod.ARM='E1_OSRT_no_OT';original=mod.update
        def hook(s,d,g):
            value=original(s,d,g)
            records.append(dict(delta=d.detach().clone(),total_gradient=g.clone(),step=(value-d).detach().clone()))
            return value
        patches=[patch.object(mod,'update',hook)]
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)
        for p in patches:p.start()
        try:mod.attack_pair(ms,s,t,tt,sf,SimpleNamespace(steps=n,fingerprint='cpu-review'),0,out)
        finally:
            for p in reversed(patches):p.stop()
        rows=[json.loads(v) for v in (out/'trajectory.jsonl').read_text().splitlines()]
        png=(out/'adv.png').read_bytes()
    assert torch.equal(s,before[0]) and torch.equal(t,before[1])
    return rows,records,png


def independently_probe(row,record):
    s,t,ms,tt,sf=fixture();step=row['step']-1
    box=SAMPLER.crop_rectangle(0,step,'target',224,224);y,x,h,w=box
    tv=F.interpolate(t[...,y:y+h,x:x+w],(224,224),mode='bilinear',align_corners=False,antialias=True)
    with torch.no_grad():
        tf=[unit(.6*m.image(tv)[0]+.4*z) for m,z in zip(ms,tt)]
        ortho=[]
        for a,b in zip(sf,tf):
            a,b=unit(a),unit(b);r=a-(a*b).sum(-1,keepdim=True)*b;n=r.norm(dim=-1,keepdim=True)
            ortho.append(torch.where(n>1e-4,r/n.clamp_min(1e-4),torch.zeros_like(r)))
        after=dict(G=0.,O=0.)
        for view in row['views']:
            image=((s+record['delta']+record['step'])*s.new_tensor(view['gains']).reshape(1,3,1,1)*view['scale']).clamp(0,255)
            _,y,x,h,w=view['source_box']
            image=F.interpolate(image[...,y:y+h,x:x+w],(224,224),mode='bilinear',align_corners=False,antialias=True)
            fs=[m.image(image)[0] for m in ms]
            after['G']+=float(-sum(float(w)*(f*z).sum() for w,f,z in zip(view['crop_weights'],fs,tf)))/5
            after['O']+=float(sum((f*z).sum() for f,z in zip(fs,ortho))/3)/5
    return after


def polygon_projection(d0,delta,g,o):
    # Independent exact 2-D QP: enumerate interior, each edge and all vertices.
    lo=np.maximum(-1.,-16.-delta);hi=np.minimum(1.,16.-delta)
    a=np.array([g,o,[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    b=np.array([0.,0.,hi[0],-lo[0],hi[1],-lo[1]])
    candidates=[d0,np.zeros(2)]
    for normal,bound in zip(a,b):
        if np.dot(normal,normal)>0:candidates.append(d0-(np.dot(normal,d0)-bound)/np.dot(normal,normal)*normal)
    for i,j in itertools.combinations(range(6),2):
        matrix=a[[i,j]]
        if abs(np.linalg.det(matrix))>1e-12:candidates.append(np.linalg.solve(matrix,b[[i,j]]))
    feasible=[x for x in candidates if np.max(a@x-b)<=1e-8]
    return min(feasible,key=lambda x:np.sum((x-d0)**2))


def test_rules():
    R=step_rules;zeros=torch.zeros(3)
    gs={'G':torch.tensor([1.,-.6,-.6]),'O':torch.tensor([100.,1.,1.])}
    d,meta=R.choose_step(zeros,gs,R.ARMS[1])
    assert torch.allclose(d,torch.tensor([-1.,-5/6,-5/6]),atol=3e-7,rtol=0)
    assert meta['baseline']['G']['unit_normal_dot']>0 and not meta['fallback_zero']
    assert max(x['unit_normal_dot'] for x in meta['applied'].values())<=1e-7
    analytic_iterations=meta['iterations']
    fast,info=R.choose_step(torch.tensor([15.9,-16.,0.]),{'G':torch.tensor([-1.,1.,1.]),'O':torch.tensor([-1.,1.,2.])},R.ARMS[1])
    assert info['exact_baseline_fast_path'] and torch.equal(fast,torch.tensor([.10000038146972656,0.,-1.]))
    zero,info=R.choose_step(zeros,{'G':torch.zeros(3),'O':torch.zeros(3)},R.ARMS[1]);assert torch.count_nonzero(zero)==0
    fallback,info=R.choose_step(zeros,gs,R.ARMS[1],max_iters=1)
    assert info['fallback_zero'] and torch.count_nonzero(fallback)==0
    # Scale invariance includes tiny nonzero gradients rather than division by zero.
    small,_=R.choose_step(zeros,{k:v*1e-30 for k,v in gs.items()},R.ARMS[1])
    assert torch.allclose(small,d,atol=5e-7,rtol=0)
    pcg=torch.tensor([4.,5.,-5.]);pco=torch.tensor([0.,-3.,2.]);dot=float((pcg.double()*pco.double()).sum())
    gp=pcg.double()-dot/float(pco.double().square().sum())*pco.double()
    op=pco.double()-dot/float(pcg.double().square().sum())*pcg.double()
    actual,_=R.choose_step(zeros,{'G':pcg,'O':pco},R.ARMS[2])
    assert torch.equal(actual,-(gp+op).sign().float()),'PCGrad must use original other objective for both projections'
    sequential=pco.double()-min(float((gp*pco.double()).sum()),0)/float(gp.square().sum())*gp
    assert not torch.equal(-(gp+sequential).sign().float(),actual),'Fixture must distinguish sequential modification from original-vector projection'
    half,_=R.choose_step(zeros,gs,R.ARMS[3]);assert torch.equal(half,-.5*(gs['G']+gs['O']).sign())
    rng=np.random.default_rng(291);errors=[];fallbacks=0
    for _ in range(60):
        delta=rng.uniform(-16,16,2);g=rng.normal(size=2);o=rng.normal(size=2)
        d0=np.clip(delta-np.sign(g+o),-16,16)-delta
        result,info=R.choose_step(torch.tensor(delta),{'G':torch.tensor(g),'O':torch.tensor(o)},R.ARMS[1])
        if info['fallback_zero']:fallbacks+=1;continue
        expected=polygon_projection(d0,delta,g,o);err=float(np.max(np.abs(result.numpy()-expected)))
        assert err<3e-5,('Exact polygon projection differs',err,delta,g,o,result,expected)
        errors.append(err)
        assert np.max(np.abs(delta+result.numpy()))<=16+1e-12
        assert np.max(np.abs(result.numpy()))<=1+1e-12
        assert max(x['unit_normal_dot'] for x in info['applied'].values())<=1e-7
    return dict(analytic_projection_iterations=analytic_iterations,independent_2d_cases=60,
                independent_2d_max_error=max(errors),explicit_fallback_cases=fallbacks,
                pcgrad_original_vectors=True,half_step=True,zero_norm_guard=True,finite_iteration_fallback=True)


def main():
    torch.set_num_threads(2)
    rules=test_rules()
    rows,records,png=run(attack);oldrows,oldrecords,oldpng=run(OLD)
    assert png==oldpng
    for row,record,oldrow,oldrecord in zip(rows,records,oldrows,oldrecords):
        assert torch.equal(record['gradients']['G']+record['gradients']['O'],oldrecord['total_gradient'])
        assert torch.equal(record['step'],oldrecord['step'])
        for k in ('raw_losses','gradient_raw_l2','gradient_G_O_cosine','gradient_total_l2','linf_pixel','delta_bound_fraction','fixed_distance_after','views'):
            assert row[k]==oldrow[k],('E8/E1 parity',k)
        dots=R_step_dots=step_rules.step_dots(record['gradients'],record['step'])
        assert row['actual_step_diagnostics']['applied']==dots
        if row['step'] in (1,2):
            expected=independently_probe(row,record)
            assert row['finite_step_probe']['before']==row['raw_losses']
            for k,v in expected.items():assert abs(v-row['finite_step_probe']['after'][k])<1e-7
        else:assert row['finite_step_probe'] is None
    no_rows,no_records,no_png=run(attack,probes=())
    assert no_png==png and all(torch.equal(a['step'],b['step']) for a,b in zip(records,no_records))
    assert all(a['views']==b['views'] for a,b in zip(rows,no_rows)),'Probes must not update controller history'
    protected=json.loads((OUT/'review_preservation_before.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    report=dict(status='passed_cpu_math_probe_baseline_parity',pretrained_models_used=False,
        step_rules=rules,e8_exact_E1=dict(steps=3,total_gradients=True,steps_exact=True,losses_views_controller_exact=True,png_bytes_exact=True),
        probe=dict(steps_tested=[1,2],same_view_frozen_weight_finite_losses_match=True,
                   disabling_probes_changes_no_updates_png_or_controller=True),historical_files_unchanged=len(protected))
    (OUT/'independent_review_cpu.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
