import unittest
import numpy as np
from projected_step import project_step


class StepTests(unittest.TestCase):
    def assert_feasible(self,d,delta,g,o):
        self.assertLessEqual(float(np.sum(g*d)),1e-8)
        self.assertLessEqual(float(np.sum(o*d)),1e-8)
        self.assertLessEqual(float(np.max(np.abs(d))),1.+1e-10)
        self.assertLessEqual(float(np.max(np.abs(delta+d))),16.+1e-10)

    def test_exact_baseline_fast_path(self):
        delta=np.array([15.5,-16.,0.]);g=np.array([-2.,3.,1.]);o=g.copy()
        d,info=project_step(delta,g,o)
        expected=np.clip(delta-np.sign(g+o),-16,16)-delta
        np.testing.assert_array_equal(d,expected)
        self.assertTrue(info['exact_baseline_fast_path'])

    def test_sign_counterexample(self):
        g=np.array([1.,-.6,-.6]);o=np.array([100.,1.,1.]);delta=np.zeros(3)
        self.assertGreater(float(g@(g+o)),0)
        d,info=project_step(delta,g,o)
        self.assertAlmostEqual(info['dot_before']['G'],.2)
        self.assertTrue(info['converged']);self.assertGreater(info['change_l1'],0)
        self.assert_feasible(d,delta,g,o)
        # The first coordinate hits the -1 box face; symmetry fixes the others.
        np.testing.assert_allclose(d,[-1.,-5/6,-5/6],atol=2e-10)

    def test_bounds_and_outward(self):
        delta=np.array([16.,-16.,15.8,-15.9]);g=np.array([-1.,2.,-3.,4.]);o=-.1*g
        d,info=project_step(delta,g,o)
        self.assert_feasible(d,delta,g,o)
        self.assertLessEqual(d[0],0.)
        self.assertGreaterEqual(d[1],0.)

    def test_opposed_losses_can_stall_at_zero(self):
        g=np.array([1.,1.]);o=-2*g;delta=np.zeros(2)
        d,info=project_step(delta,g,o)
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(d,0.,atol=1e-10)
        self.assert_feasible(d,delta,g,o)

    def test_zero_gradients(self):
        d,info=project_step(np.zeros(3),np.zeros(3),np.zeros(3))
        np.testing.assert_array_equal(d,np.zeros(3));self.assertTrue(info['exact_baseline_fast_path'])

    def test_nonconvergence_explicit_zero_fallback(self):
        g=np.array([1.,-.6,-.6]);o=np.array([100.,1.,1.])
        d,info=project_step(np.zeros(3),g,o,max_iters=0)
        self.assertFalse(info['converged']);self.assertTrue(info['fallback_zero'])
        np.testing.assert_array_equal(d,np.zeros(3))

    def test_reject_infeasible_start(self):
        with self.assertRaises(ValueError):project_step(np.array([17.]),np.ones(1),np.ones(1))


if __name__=='__main__':unittest.main()
