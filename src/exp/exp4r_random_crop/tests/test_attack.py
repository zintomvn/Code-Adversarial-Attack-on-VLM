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

    def test_four_actual_arm_runners_and_artifact_gates(self):
        import verify_run
        torch.manual_seed(8)
        source=(50+torch.rand(1,3,224,224)*130).round()
        target=(50+torch.rand(1,3,224,224)*130).round()
        models=[Toy()]*3
        text=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,text)]
        for arm in attack.ARMS:
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                attack.ARM=arm
                root=Path(tmp);pair=root/arm/'0000';pair.mkdir(parents=True)
                centroids=[attack.unit(torch.tensor([[.1,.2,.8,.4]]))]*3 if arm==attack.ARMS[0] else None
                result=attack.attack_pair(models,source,target,text,fused,SimpleNamespace(steps=2,fingerprint='fixture'),0,pair,centroids)
                paths={};hashes={};rgb={}
                for role,img in [('source',source),('target',target)]:
                    path=root/'clean'/role/'0000.png';hashes[role]=attack.save_image(img,path)
                    paths[role]=str(path);rgb[role]=attack.sha(img.byte()[0].permute(1,2,0).numpy().tobytes())
                paths['adversarial']=str(pair/'adv.png');hashes['adversarial']=result['adv_sha256']
                receipt=dict(status='complete',fingerprint='fixture',pair_id=0,config_id=arm,
                    input_rgb_sha256=rgb,saved_image_sha256=hashes,target_five_captions=['a','b','c','d','e'],**result)
                attack.atomic_json(pair/'receipt.json',receipt)
                run=dict(status='complete',config_id=arm,pair_id=0,receipt_path=str(pair/'receipt.json'),
                         **{key+'_path':value for key,value in paths.items()})
                protocol=dict(fingerprint='fixture',steps=2,local_ot=False,caption_count=1,configs=[arm],
                    beta=1,epsilon_pixel=16,alpha_pixel=1,input_sha256=attack.INPUT_SHA,caption_bank_sha256=attack.BANK_SHA,model_revisions={k:v[0] for k,v in attack.baseline().CLIP_SNAPSHOTS.items()},gradient_views=1 if arm==attack.ARMS[2] else 5,
                    text_coefficient=1. if centroids else 0.,five_caption_bank_sha256=attack.text_centroid.FG_BANK_SHA)
                attack.atomic_json(root/'attack_index.json',dict(protocol=protocol,runs=[run]))
                self.assertTrue(verify_run.verify(root,[0],2)['passed'])
                trace=pair/'trajectory.jsonl';rows=[json.loads(line) for line in trace.read_text().splitlines()]
                if arm==attack.ARMS[0]:self.assertGreater(rows[0]['gradient_raw_l2']['T'],0)
                original=json.loads(json.dumps(rows))
                for mutation,pattern in [(lambda rs:rs[0].update(gradient_view_count=99),'View mismatch'),
                                         (lambda rs:rs[0]['raw_losses'].update(G=99),'accounting|reduction'),
                                         (lambda rs:rs[0].update(arm='wrong'),'Arm mismatch')]:
                    altered=json.loads(json.dumps(original));mutation(altered)
                    trace.write_text('\n'.join(json.dumps(row) for row in altered)+'\n')
                    with self.assertRaisesRegex(ValueError,pattern):verify_run.verify(root,[0],2)
                if arm!=attack.ARMS[0]:
                    altered=json.loads(json.dumps(original));altered[0]['views'][0]['paired_target_operator']={'kind':'wrong'}
                    trace.write_text('\n'.join(json.dumps(row) for row in altered)+'\n')
                    with self.assertRaisesRegex(ValueError,'Target geometry'):verify_run.verify(root,[0],2)

    def test_strict_baseline_import_reuses_score_and_rejects_missing(self):
        import evaluation as e
        identity=e.caption_identity('gpt5','protocol')
        run=dict(config_id=e.BASELINE_ID,pair_id=0,hashes=dict(target='target',adversarial='adv',source='src'),
                 target_path='target.png',adversarial_path='adv.png',source_path='source.png')
        jobs,comparisons=e.build_jobs([run],identity,False)
        caps={key:dict(status='ok',caption=key,identity=identity,image_sha256=job['image_sha256'],
              response=dict(model=e.MODEL_SETTINGS['gpt5']['model_id'])) for key,job in jobs.items()}
        si=e.score_identity(comparisons[0],caps,e.JUDGE_MODEL,'protocol');sk=e.digest(si)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'gpt5').mkdir()
            e.write_json(root/'gpt5/captions.json',caps)
            e.write_json(root/'gpt5/scores.json',{sk:dict(identity=si,score=.8)})
            target_caps={};target_scores={}
            out=e.import_fixed_baseline(root,'gpt5',target_caps,target_scores,jobs,comparisons,e.JUDGE_MODEL,'protocol')
            self.assertEqual(out['scores'],1);self.assertEqual(target_scores[sk]['score'],.8)
            e.write_json(root/'gpt5/scores.json',{})
            with self.assertRaisesRegex(ValueError,'cache identity'):e.import_fixed_baseline(root,'gpt5',{}, {},jobs,comparisons,e.JUDGE_MODEL,'protocol')


if __name__=='__main__':unittest.main()
