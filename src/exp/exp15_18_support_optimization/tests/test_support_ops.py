import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch

ROOT=Path(__file__).parents[1]
sys.path.insert(0,str(ROOT))
import attack
from support_ops import ARMS,boxes_for,projected_delta,scales_for


class ArithmeticEncoder:
    def image(self,x):
        z=torch.stack([x.mean()/255,(x[:,0].mean()-x[:,1].mean())/255,(x[:,2].mean()-100)/255,x.square().mean()/255**2])[None]
        return attack.unit(z),None


class SupportTests(unittest.TestCase):
    def test_geometry_rotation_and_scales(self):
        first=boxes_for([12,15,170,180],0,ARMS[0]);second=boxes_for([12,15,170,180],1,ARMS[0])
        self.assertEqual(second,first[1:]+first[:1]);self.assertTrue(all(b[2:]==[170,180] for b in first))
        self.assertEqual(scales_for(ARMS[2]),(.5,.75,1.,1.25,1.5))

    def test_feasible_domain_and_inward_movement(self):
        source=torch.tensor([0.,255.,8.,247.]);delta=torch.tensor([0.,0.,-8.,8.]);g=torch.tensor([1.,-1.,-1.,1.])
        after=projected_delta(source,delta,g,ARMS[1]);self.assertTrue(bool(((source+after>=0)&(source+after<=255)).all()))
        torch.testing.assert_close(after,torch.tensor([0.,0.,-7.,7.]))

    def test_actual_e1_runner_exact_parity(self):
        path=ROOT.parent/'exp1_osrt_no_ot/attack.py'
        spec=importlib.util.spec_from_file_location('preserved_e1_attack',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        torch.manual_seed(17);torch.set_num_threads(2)
        source=(50+130*torch.rand(1,3,224,224)).round();target=(50+130*torch.rand(1,3,224,224)).round()
        models=[ArithmeticEncoder() for _ in range(3)];text=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,text)]
        attack.ARM=ARMS[3]
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'old';b=Path(tmp)/'new';a.mkdir();b.mkdir();args=SimpleNamespace(steps=3,fingerprint='fixture')
            old.attack_pair(models,source,target,text,fused,args,0,a);attack.attack_pair(models,source,target,text,fused,args,0,b)
            xs=[json.loads(x) for x in (a/'trajectory.jsonl').read_text().splitlines()];ys=[json.loads(x) for x in (b/'trajectory.jsonl').read_text().splitlines()]
            for x,y in zip(xs,ys):
                for key in ('raw_losses','gradient_raw_l2','gradient_G_O_cosine','gradient_total_l2','fixed_distance_after','views','linf_pixel','delta_bound_fraction'):self.assertEqual(x[key],y[key],key)
            self.assertEqual((a/'adv.png').read_bytes(),(b/'adv.png').read_bytes())

    def test_three_actual_arms_support_and_domain_contracts(self):
        torch.set_num_threads(2);torch.manual_seed(14)
        source=(255*torch.rand(1,3,224,224)).round();target=(255*torch.rand_like(source)).round()
        models=[ArithmeticEncoder() for _ in range(3)];text=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,text)]
        for arm in ARMS[:3]:
            attack.ARM=arm
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp);attack.attack_pair(models,source,target,text,fused,SimpleNamespace(steps=3,fingerprint='fixture'),0,folder)
                rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines()]
                for row in rows:
                    diagnostic=row['support_diagnostics']
                    self.assertEqual(diagnostic['gradient_nonzero_outside_union_fraction'],0.)
                    self.assertEqual(len(diagnostic['per_view_gradient_norms']),5)
                    self.assertEqual(len(diagnostic['per_view_gradient_cosines']),10)
                    self.assertTrue(all(x>0 for x in diagnostic['per_view_gradient_norms']))
                    self.assertLessEqual(row['linf_pixel'],16.)
                    self.assertEqual([v['scale'] for v in row['views']],list(scales_for(arm)))
                    if arm==ARMS[0]:self.assertEqual(diagnostic['geometric_coverage']['union_fraction'],1.)
                    if arm==ARMS[1]:self.assertEqual(diagnostic['valid_input_out_of_range_fraction_after'],0.)


if __name__=='__main__':unittest.main()
