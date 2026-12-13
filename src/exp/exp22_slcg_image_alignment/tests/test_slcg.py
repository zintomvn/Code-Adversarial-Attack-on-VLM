import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT))
import attack
from local_ops import ARMS, correspondence,local_loss,target_prototypes


class ArithmeticEncoder:
    """Weight-free differentiable arithmetic; no pretrained model or downloads."""
    def image(self,x):
        z=torch.stack([x.mean()/255,(x[:,0].mean()-x[:,1].mean())/255,
                       (x[:,2].mean()-100)/255,x.square().mean()/255**2])[None]
        p=torch.nn.functional.adaptive_avg_pool2d(x,(4,4))[0].permute(1,2,0).reshape(16,3)/255
        p=torch.cat((p,p.square().mean(-1,keepdim=True)),dim=-1)
        return attack.unit(z),attack.unit(p)


class Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_exact_metric_and_gradient(self):
        torch.manual_seed(4)
        p=torch.rand(7,4,dtype=torch.float64,requires_grad=True)
        T=torch.nn.functional.normalize(torch.rand(10,4,dtype=torch.float64),dim=-1).requires_grad_()
        s=torch.nn.functional.normalize(torch.rand(7,4,dtype=torch.float64),dim=-1).requires_grad_()
        q,m,_=correspondence(s,T)
        E=T.detach()-T.detach().mean(0,keepdim=True)
        expected=(((p-q)@E.T).square().mean(-1)*m).sum()/(2*m.sum().clamp_min(1))
        actual=local_loss(p,q,m,T,'profile')
        self.assertEqual(float(actual),float(expected))
        torch.testing.assert_close(torch.autograd.grad(actual,p,retain_graph=True)[0],
                                   torch.autograd.grad(expected,p)[0],rtol=0,atol=0)
        self.assertFalse(q.requires_grad);self.assertFalse(m.requires_grad)
        gradient=torch.autograd.grad(local_loss(p,q,m,T,'euclidean'),(p,T,s),allow_unused=True)
        self.assertIsNone(gradient[1]);self.assertIsNone(gradient[2])

    def test_zero_mask_collapse_and_determinism(self):
        p=torch.randn(6,4,requires_grad=True);T=attack.unit(torch.randn(10,4))
        loss=local_loss(p,torch.zeros_like(p),torch.zeros(6),T,'profile')
        self.assertEqual(float(loss),0.)
        self.assertEqual(float(torch.autograd.grad(loss,p)[0].abs().sum()),0.)
        collapsed=torch.ones(10,4)/2
        loss=local_loss(p,torch.zeros_like(p),torch.ones(6),collapsed,'profile')
        self.assertEqual(float(loss),0.)
        x=attack.unit(torch.randn(20,4))
        a,da=target_prototypes(x);b,db=target_prototypes(x)
        self.assertTrue(torch.equal(a,b));self.assertEqual(da,db)
        self.assertLessEqual(da['centered_rank'],9)

    def test_uniform_shuffle_same_mask(self):
        T=attack.unit(torch.randn(10,4));s=attack.unit(torch.randn(16,4))
        q,m,_=correspondence(s,T);u,mu,_=correspondence(s,T,mode='uniform')
        shuffled,ms,_=correspondence(s,T,mode='shuffled')
        self.assertTrue(torch.equal(m,mu));self.assertTrue(torch.equal(m,ms))
        torch.testing.assert_close(u,T.mean(0).expand_as(u))
        self.assertFalse(torch.equal(q,shuffled))

    def test_actual_e1_runner_parity(self):
        spec=importlib.util.spec_from_file_location('preserved_e1_attack',ROOT.parent/'exp1_osrt_no_ot/attack.py')
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        torch.manual_seed(17)
        source=(50+130*torch.rand(1,3,224,224)).round();target=(50+130*torch.rand_like(source)).round()
        models=[ArithmeticEncoder() for _ in range(3)]
        texts=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,texts)]
        for arm in (ARMS[2],ARMS[3]):
            attack.ARM=arm
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                a=Path(tmp)/'old';b=Path(tmp)/'new';a.mkdir();b.mkdir()
                args=SimpleNamespace(steps=3,fingerprint='fixture')
                old.attack_pair(models,source,target,texts,fused,args,0,a)
                attack.attack_pair(models,source,target,texts,fused,args,0,b)
                xs=[json.loads(x) for x in (a/'trajectory.jsonl').read_text().splitlines()]
                ys=[json.loads(x) for x in (b/'trajectory.jsonl').read_text().splitlines()]
                for x,y in zip(xs,ys):
                    self.assertEqual(x['raw_losses']['G'],y['raw_losses']['G'])
                    self.assertEqual(x['raw_losses']['O'],y['raw_losses']['O'])
                    for k in ('gradient_G_O_cosine','gradient_total_l2','fixed_distance_after','linf_pixel','delta_bound_fraction'):
                        self.assertEqual(x[k],y[k],k)
                    for u,v in zip(x['views'],y['views']):
                        for k in u:self.assertEqual(u[k],v[k],k)
                self.assertEqual((a/'adv.png').read_bytes(),(b/'adv.png').read_bytes())

    def test_two_actual_local_arms_finite_and_roi(self):
        torch.manual_seed(8)
        source=(255*torch.rand(1,3,224,224)).round();target=(255*torch.rand_like(source)).round()
        models=[ArithmeticEncoder() for _ in range(3)];texts=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,texts)]
        for arm in ARMS[:2]:
            attack.ARM=arm
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                attack.attack_pair(models,source,target,texts,fused,SimpleNamespace(steps=3,fingerprint='fixture'),0,Path(tmp))
                rows=[json.loads(x) for x in (Path(tmp)/'trajectory.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),3)
                for r in rows:
                    self.assertEqual(r['local_lambda'],1.)
                    self.assertLessEqual(r['linf_pixel'],16.)
                    self.assertTrue(torch.isfinite(torch.tensor(list(r['gradient_raw_l2'].values()))).all())
                    self.assertTrue(all(len(v['local_assignment'])==3 for v in r['views']))
                    for d in r['local_diagnostics'].values():
                        self.assertGreaterEqual(d['actual_update_changed_fraction'],0.)
                        self.assertEqual(d['gradient_nonzero_outside_crop_union'],0.)

    def test_mid_pair_resume_exact_and_uncommitted_suffix(self):
        torch.manual_seed(9)
        source=(255*torch.rand(1,3,224,224)).round();target=(255*torch.rand_like(source)).round()
        models=[ArithmeticEncoder() for _ in range(3)];texts=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,texts)]
        attack.ARM=ARMS[1];args=SimpleNamespace(steps=12,fingerprint='resume-fixture')
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'uninterrupted';b=Path(tmp)/'resumed';a.mkdir();b.mkdir()
            attack.attack_pair(models,source,target,texts,fused,args,0,a)
            original=attack.update
            def interrupted(*values):
                if (b/'checkpoint.pt').exists():raise RuntimeError('simulated interruption after checkpoint10')
                return original(*values)
            with patch.object(attack,'update',interrupted):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    attack.attack_pair(models,source,target,texts,fused,args,0,b)
            state=torch.load(b/'checkpoint.pt',weights_only=True)
            committed=state['next_step'];self.assertGreater(committed,0)
            with (b/'trajectory.jsonl').open('a') as stream:stream.write('{"step":999,"uncommitted":true}\n')
            attack.attack_pair(models,source,target,texts,fused,args,0,b)
            self.assertEqual((a/'adv.png').read_bytes(),(b/'adv.png').read_bytes())
            xs=[json.loads(x) for x in (a/'trajectory.jsonl').read_text().splitlines()]
            ys=[json.loads(x) for x in (b/'trajectory.jsonl').read_text().splitlines()]
            self.assertEqual([x['step'] for x in ys],list(range(1,13)))
            for x,y in zip(xs,ys):
                x.pop('elapsed_seconds');y.pop('elapsed_seconds');self.assertEqual(x,y)


if __name__=='__main__':unittest.main()
