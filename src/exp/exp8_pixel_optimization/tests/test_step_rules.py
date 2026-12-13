import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).parents[1]))
from step_rules import choose_step,ARMS


class StepTests(unittest.TestCase):
    def test_projection_counterexample(self):
        delta=torch.zeros(3);g=torch.tensor([1.,-.6,-.6]);o=torch.tensor([100.,1.,1.])
        d,info=choose_step(delta,{'G':g,'O':o},ARMS[1])
        self.assertGreater(info['baseline']['G']['dot'],0)
        self.assertLessEqual(info['applied_max_positive_unit_normal_dot'],1e-7)
        torch.testing.assert_close(d,torch.tensor([-1.,-5/6,-5/6]),atol=2e-6,rtol=0)

    def test_pcgrad_original_vectors(self):
        g=torch.tensor([1.,2.,-1.]);o=torch.tensor([-2.,1.,3.]);delta=torch.zeros(3)
        dot=(g.double()*o.double()).sum();expected=g.double()-dot/o.double().square().sum()*o.double()+o.double()-dot/g.double().square().sum()*g.double()
        d,_=choose_step(delta,{'G':g,'O':o},ARMS[2]);torch.testing.assert_close(d,-expected.sign().float())

    def test_exact_baseline_and_half_step(self):
        delta=torch.tensor([16.,-15.8,0.]);g=torch.tensor([-1.,-1.,1.]);o=g.clone()
        for arm,alpha in [(ARMS[0],1.),(ARMS[3],.5)]:
            d,_=choose_step(delta,{'G':g,'O':o},arm);torch.testing.assert_close(delta+d,(delta-alpha*(g+o).sign()).clamp(-16,16),atol=0,rtol=0)

    def test_zero_and_projection_fast_path(self):
        delta=torch.zeros(3);g=torch.zeros(3)
        d,info=choose_step(delta,{'G':g,'O':g},ARMS[1]);self.assertTrue(info['exact_baseline_fast_path']);self.assertEqual(float(d.abs().sum()),0.)

    def test_nonconvergence_zero(self):
        d,info=choose_step(torch.zeros(3),{'G':torch.tensor([1.,-.6,-.6]),'O':torch.tensor([100.,1.,1.])},ARMS[1],max_iters=0)
        self.assertTrue(info['fallback_zero']);self.assertEqual(float(d.abs().sum()),0.)


if __name__=='__main__':unittest.main()
