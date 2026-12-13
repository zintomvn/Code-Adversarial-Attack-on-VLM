"""CPU tensor fixtures only: no pretrained model construction."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cg1', ROOT/'attack.py')
cg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cg)
torch = cg.torch


class Crop:
    def __init__(self,*args): self.step = 0; self.log = []
    def __call__(self,image):
        self.log.append([self.step,0,0,*image.shape[-2:]])
        return image


class Model:
    def __init__(self,index): self.index = index
    def image(self,image):
        values = image.mean((-1,-2))
        return (cg.base.unit(values.roll(self.index,-1)+values.square()*.001),)


class Contracts(unittest.TestCase):
    def setUp(self):
        cg.OPTIONS = SimpleNamespace(release='fixture',arm='B',eta_pixel=1.,max_runtime_seconds=60)
        self.models = [Model(i) for i in range(3)]
        self.source = torch.arange(48,dtype=torch.float32).reshape(1,3,4,4)+30
        self.target = self.source.flip(1)+10
        self.text = [cg.base.unit(torch.tensor([[.3,.8,.2]])) for _ in range(3)]
        self.fused = [cg.base.unit(torch.tensor([[.8,.2,.3]])) for _ in range(3)]
        self.args = SimpleNamespace(steps=2,fingerprint='same')
        self.ladder = SimpleNamespace(SeededCrop=Crop,step_seed=lambda p,s,r:p*100+s)

    def run_pair(self,fn,directory):
        with patch.object(cg.base,'historical',return_value=self.ladder):
            return fn(self.models,self.source,self.target,self.text,self.fused,self.args,0,directory)

    def test_original_base_and_zero_eta_png_parity(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            dirs = [Path(tmp)/name for name in ('original','B','Z')]
            for d in dirs: d.mkdir()
            self.run_pair(cg.base.attack_pair,dirs[0])
            for arm,d in zip(('B','Z'),dirs[1:]):
                cg.OPTIONS.arm = arm
                self.run_pair(cg.attack_pair,d)
                self.assertEqual((dirs[0]/'adv.png').read_bytes(),(d/'adv.png').read_bytes())
                old = [json.loads(s) for s in (dirs[0]/'trajectory.jsonl').read_text().splitlines()]
                new = [json.loads(s) for s in (d/'trajectory.jsonl').read_text().splitlines()]
                for a,b in zip(old,new):
                    self.assertAlmostEqual(a['raw_losses']['G'],b['raw_losses']['G'],places=5)
                    self.assertAlmostEqual(a['raw_losses']['O'],b['raw_losses']['O'],places=5)

    def test_checkpoint_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            full, split = Path(tmp)/'full',Path(tmp)/'split'
            full.mkdir(); split.mkdir()
            cg.OPTIONS.arm = 'M'
            self.run_pair(cg.attack_pair,full)
            original = cg.save_checkpoint
            def interrupt(path,state):
                original(path,state)
                raise RuntimeError('simulated interruption')
            with patch.object(cg,'save_checkpoint',side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,'simulated'):
                    self.run_pair(cg.attack_pair,split)
            self.run_pair(cg.attack_pair,split)
            a = torch.load(full/'checkpoint.pt',weights_only=False)
            b = torch.load(split/'checkpoint.pt',weights_only=False)
            self.assertTrue(torch.equal(a['delta'],b['delta']))
            self.assertEqual(a['panel'],b['panel'])
            self.assertEqual(a['histories'],b['histories'])
            self.assertEqual(a['counts'],b['counts'])
            self.assertTrue(torch.equal(a['rng']['torch'],b['rng']['torch']))
            self.assertEqual((full/'adv.png').read_bytes(),(split/'adv.png').read_bytes())
            cg.OPTIONS.release = 'changed'
            with self.assertRaisesRegex(ValueError,'mismatch'):
                self.run_pair(cg.attack_pair,split)

    def test_eta_zero_preserves_out_of_bounds_hidden_state(self):
        delta = torch.tensor([20.])
        self.assertEqual(cg.projected(delta,torch.ones_like(delta),0).item(),20.)


if __name__ == '__main__': unittest.main()
