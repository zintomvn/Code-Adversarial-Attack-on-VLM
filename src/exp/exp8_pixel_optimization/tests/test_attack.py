import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).parents[1]))
import attack
attack.ARM=attack.ARMS[0]


class Toy:
    def image(self,x):
        z=torch.stack([x.mean()/255, (x[:,0].mean()-x[:,1].mean())/255,
                       (x[:,2].mean()-100)/255, x.square().mean()/255**2])[None]
        return attack.unit(z),None


class ContractTests(unittest.TestCase):
    def test_original_zero_ot_max_objective_matches_minimizing_gradient(self):
        x=torch.tensor([[.3,.5,.7,.2]],requires_grad=True)
        targets=[attack.unit(torch.tensor([[.2,.1,.6,.8]])) for _ in range(3)]
        source=attack.unit(torch.tensor([[.8,.3,.1,.1]]))
        directions=[attack.orthogonal_source(source,t) for t in targets]
        fs=[attack.unit(x*(i+1)+.1*i) for i in range(3)]
        rewards=[(f*t).sum() for f,t in zip(fs,targets)]
        ws,_=attack.model_weights(rewards,[.3,.4,.5])
        # Frozen original zero-OT objective: weighted cosine minus beta mean source cosine.
        original=sum(w*torch.nn.functional.cosine_similarity(f,t,dim=-1).sum() for w,f,t in zip(ws,fs,targets))
        original-=sum(torch.nn.functional.cosine_similarity(f,o,dim=-1).sum() for f,o in zip(fs,directions))/3
        minimizing=-sum(w*r for w,r in zip(ws,rewards))+sum((f*o).sum() for f,o in zip(fs,directions))/3
        max_grad=torch.autograd.grad(original,x,retain_graph=True)[0]
        min_grad=torch.autograd.grad(minimizing,x)[0]
        self.assertTrue(torch.allclose(max_grad,-min_grad,atol=1e-6,rtol=1e-5))
        self.assertTrue(torch.equal(max_grad.sign(),-min_grad.sign()))

    def test_weights_match_historical_numpy_formula(self):
        values=[torch.tensor(.3),torch.tensor(.4),torch.tensor(.7)]
        previous=[.1,.6,.5]
        weights,now=attack.model_weights(values,previous)
        raw=np.array(now)/(np.array(previous)+1e-8)
        expected=np.exp(raw)/np.exp(raw).sum()*3
        np.testing.assert_allclose(weights,expected,atol=0,rtol=0)

    def test_delta_only_projection_does_not_clip_image(self):
        source=torch.full((1,3,2,2),255.)
        value=attack.update(source,torch.zeros_like(source),-torch.ones_like(source))
        self.assertEqual(float(value.max()),1.)
        self.assertEqual(float((source+value).max()),256.)
        self.assertEqual(float(attack.photo(source+value,1,[1,1,1]).max()),255.)

    def test_actual_two_step_runner_full_history_crop_gradients(self):
        torch.manual_seed(8)
        source=50+torch.rand(1,3,224,224)*130
        target=50+torch.rand(1,3,224,224)*130
        models=[Toy(),Toy(),Toy()]
        text=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,text)]
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            args=SimpleNamespace(steps=2,fingerprint='fixture')
            result=attack.attack_pair(models,source,target,text,fused,args,0,directory)
            rows=[json.loads(line) for line in (directory/'trajectory.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),2)
            self.assertEqual(result['steps'],2)
            for row in rows:
                self.assertEqual(row['gradient_view_count'],5)
                self.assertEqual(row['forward_view_count'],10)
                self.assertFalse(row['local_ot'])
                self.assertEqual(row['beta'],1)
                self.assertEqual(len(row['views']),5)
                self.assertGreater(row['gradient_total_l2'],0)
                self.assertLessEqual(row['linf_pixel'],16)
                for view in row['views']:
                    self.assertAlmostEqual(sum(view['full_weights']),3)
                    self.assertAlmostEqual(sum(view['crop_weights']),3)
                    w,_=attack.model_weights([torch.tensor(v) for v in view['crop_cosines']],view['full_cosines'])
                    np.testing.assert_allclose(w,view['crop_weights'],rtol=1e-6)
                rects=[v['source_box'] for v in row['views']]
                self.assertTrue(all(r==rects[0] for r in rects))

    def test_artifact_and_evaluation_gate_accept_valid_endpoint_reject_corruption(self):
        import evaluation
        import verify_run
        torch.manual_seed(9)
        source=(50+torch.rand(1,3,224,224)*130).round()
        target=(50+torch.rand(1,3,224,224)*130).round()
        models=[Toy()]*3
        text=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,text)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pair=root/attack.ARM/'0000';pair.mkdir(parents=True)
            result=attack.attack_pair(models,source,target,text,fused,SimpleNamespace(steps=1,fingerprint='fixture'),0,pair)
            paths={};hashes={};rgb={}
            for role,img in [('source',source),('target',target)]:
                path=root/'clean'/role/'0000.png';hashes[role]=attack.save_image(img,path)
                paths[role]=str(path);rgb[role]=attack.sha(img.byte()[0].permute(1,2,0).numpy().tobytes())
            paths['adversarial']=str(pair/'adv.png');hashes['adversarial']=result['adv_sha256']
            receipt=dict(status='complete',fingerprint='fixture',steps=1,pair_id=0,config_id=attack.ARM,
                         input_rgb_sha256=rgb,saved_image_sha256=hashes,**{k:v for k,v in result.items() if k!='steps'})
            attack.atomic_json(pair/'receipt.json',receipt)
            run=dict(status='complete',config_id=attack.ARM,pair_id=0,receipt_path=str(pair/'receipt.json'),
                     **{k+'_path':v for k,v in paths.items()})
            protocol=dict(fingerprint='fixture',steps=1,local_ot=False,caption_count=1,gradient_views=5,views=10,configs=[attack.ARM],input_sha256=attack.INPUT_SHA,caption_bank_sha256=attack.BANK_SHA,beta=1,epsilon_pixel=16,alpha_pixel=1,model_revisions={r:s[0] for r,s in attack.baseline().CLIP_SNAPSHOTS.items()})
            attack.atomic_json(root/'attack_index.json',dict(protocol=protocol,runs=[run]))
            self.assertTrue(verify_run.verify(root,[0],1)['passed'])
            self.assertEqual(len(evaluation.load_runs(root/'attack_index.json',1,[attack.ARM],1)),1)
            with self.assertRaisesRegex(ValueError,'step count'):
                evaluation.load_runs(root/'attack_index.json',1,[attack.ARM],300)
            row=json.loads((pair/'trajectory.jsonl').read_text());row['beta']=.5
            (pair/'trajectory.jsonl').write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Loss ablation drift'):
                verify_run.verify(root,[0],1)


if __name__=='__main__':unittest.main()
