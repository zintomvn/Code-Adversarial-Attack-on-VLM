import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).parents[1]))
from calibrated_loss import losses


class CalibrationTests(unittest.TestCase):
    def test_below_hinge_matches_original_fusion_gradient(self):
        v=torch.tensor([[1.,0.]],dtype=torch.float64,requires_grad=True)
        t=torch.tensor([[.6,.8]],dtype=torch.float64,requires_grad=True)
        a=torch.tensor([[.1,.1]],dtype=torch.float64,requires_grad=True)
        gi,gt,info=losses([a],[v],[t],[1.3])
        fused=torch.nn.functional.normalize(.6*v.detach()+.4*t.detach(),dim=-1)
        original=-1.3*(a*fused).sum()
        torch.testing.assert_close(torch.autograd.grad(gi+gt,a,retain_graph=True)[0],torch.autograd.grad(original,a)[0],atol=1e-12,rtol=1e-12)
        self.assertFalse(info['cutoff_count']);self.assertIsNone(v.grad);self.assertIsNone(t.grad)

    def test_negative_rho_and_zero_subgradient(self):
        v=torch.tensor([[1.,0.]]);t=torch.tensor([[-.6,.8]])
        for a_value in ([1.,0.],[0.,0.]):
            a=torch.tensor([a_value],requires_grad=True);gi,gt,info=losses([a],[v],[t],[1.])
            self.assertLess(info['rho'][0],0.)
            self.assertEqual(float(torch.autograd.grad(gt,a)[0].abs().sum()),0.)

    def test_image_control_factor(self):
        v=torch.tensor([[1.,0.]]);t=torch.tensor([[0.,1.]])
        a=torch.tensor([[.2,.7]],requires_grad=True);gi,_,_=losses([a],[v],[t],[2.])
        c=(.6*v+.4*t).norm()
        torch.testing.assert_close(torch.autograd.grad(gi,a)[0],-2*.6/c*v)

    def test_midpoint_missing_or_corrupt_is_rejected(self):
        import tempfile
        import attack
        from verify_run import verify_midpoint
        from artifact_utils import rgb_png
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'adv_step0300.png'
            digest=attack.save_image(torch.full((1,3,224,224),100.),path)
            pixels,_=rgb_png(path)
            receipt={'checkpoint_images':[{'step':300,'path':str(path),'sha256':digest}]}
            verify_midpoint(receipt,pixels)
            with self.assertRaisesRegex(ValueError,'Missing'):verify_midpoint({},pixels)
            receipt['checkpoint_images'][0]['sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'checksum'):verify_midpoint(receipt,pixels)


if __name__=='__main__':unittest.main()
