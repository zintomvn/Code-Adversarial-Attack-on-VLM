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
import anchor_only


class Toy:
    repo='toy'
    revision='fixture'
    def image(self,x,include_local=False):
        # Differentiable per-patch toy representation; no pretrained weights.
        chunks=torch.nn.functional.adaptive_avg_pool2d(x,(4,4))[0].flatten(1).T/255
        projected=attack.unit(torch.cat((chunks,chunks.square()),-1))
        hidden=attack.unit(torch.cat((chunks,chunks.sin(),chunks.square()),-1))
        global_feature=attack.unit(projected.mean(0,keepdim=True))
        return (global_feature,projected,hidden) if include_local else (global_feature,projected)


class AnchorTests(unittest.TestCase):
    def test_anchor_selfmatch_detaches_target_and_has_adv_gradient(self):
        torch.manual_seed(9)
        p=torch.randn(16,6,requires_grad=True);h=torch.randn(16,9,requires_grad=True)
        q=attack.unit(torch.randn(4,6));base=torch.ones(4)/4
        ref=anchor_only.reference(p,h,q)
        scalar,_=anchor_only.loss(h,ref,base)
        self.assertLess(abs(float(scalar)),1e-6)
        adv=torch.randn(16,9,requires_grad=True)
        loss,logs=anchor_only.loss(adv,ref,base);loss.backward()
        self.assertIsNone(h.grad);self.assertIsNone(p.grad)
        self.assertGreater(float(adv.grad.norm()),0)
        self.assertTrue(torch.isfinite(adv.grad).all())
        self.assertNotIn('global_floor',logs);self.assertNotIn('local_floor',logs)

    def test_baseline_disabled_fg_matches_frozen_exp1_actual_runner(self):
        spec=importlib.util.spec_from_file_location('exp1_reference',ROOT.parent/'code_exp1/attack.py')
        exp1=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp1)
        torch.manual_seed(7)
        source=(torch.rand(1,3,224,224)*200).round();target=(torch.rand_like(source)*200).round()
        models=[Toy()]*3;text=[attack.unit(torch.randn(1,6))]*3
        fused=[attack.unit(torch.randn(1,6))]*3
        with tempfile.TemporaryDirectory() as tmp:
            dirs=[Path(tmp)/str(i) for i in range(2)]
            for d in dirs:d.mkdir()
            args=SimpleNamespace(steps=1,fingerprint='fixture')
            exp1.attack_pair(models,source,target,text,fused,args,0,dirs[0])
            attack.attack_pair(models,source,target,text,fused,args,0,dirs[1],None)
            rows=[json.loads((d/'trajectory.jsonl').read_text()) for d in dirs]
            self.assertEqual(rows[0]['views'],rows[1]['views'])
            self.assertEqual(rows[0]['raw_losses'],rows[1]['raw_losses'])
            self.assertEqual(rows[0]['gradient_raw_l2'],rows[1]['gradient_raw_l2'])
            self.assertEqual((dirs[0]/'adv.png').read_bytes(),(dirs[1]/'adv.png').read_bytes())

    def test_actual_anchor_five_paired_views_and_budget(self):
        torch.manual_seed(4)
        source=(torch.rand(1,3,224,224)*200).round();target=(torch.rand_like(source)*50).round()
        target[:,0]+=180
        models=[Toy()]*3;q=attack.unit(torch.randn(4,6));base=torch.ones(4)/4
        cache=[]
        for m in models:
            _,p,h=m.image(target,include_local=True)
            cache.append(dict(queries=q,base=base,identity=anchor_only.reference(p,h,q)))
        text=[attack.unit(torch.randn(1,6))]*3;fused=[attack.unit(torch.randn(1,6))]*3
        with tempfile.TemporaryDirectory() as tmp:
            attack.attack_pair(models,source,target,text,fused,SimpleNamespace(steps=1,fingerprint='fixture'),0,Path(tmp),cache)
            row=json.loads((Path(tmp)/'trajectory.jsonl').read_text())
            self.assertEqual(len(row['fg_views']),15)
            self.assertGreater(row['gradient_fg_l2'],0)
            self.assertGreater(row['fg_coefficient'],0)
            self.assertLessEqual(row['gradient_fg_applied_l2'],.5*row['gradient_raw_l2']['G']+1e-8)
            for view in row['fg_views']:
                self.assertEqual(view['transform'],view['target_transform'])
                self.assertNotIn('global_floor',view['evidence'])
            import verify_run
            paths={};hashes={};rgb={}
            for role,img in [('source',source),('target',target)]:
                path=Path(tmp)/'clean'/role/'0000.png';hashes[role]=attack.save_image(img,path)
                paths[role]=str(path);rgb[role]=attack.sha(img.byte()[0].permute(1,2,0).numpy().tobytes())
            paths['adversarial']=str(Path(tmp)/'adv.png');hashes['adversarial']=attack.sha(Path(paths['adversarial']).read_bytes())
            audit=dict(models=[dict(self_match_loss=0.)]*3)
            attack.atomic_json(Path(tmp)/'fact_audit.json',audit)
            receipt=dict(status='complete',fingerprint='fixture',steps=1,pair_id=0,config_id=attack.ARM,
                input_rgb_sha256=rgb,saved_image_sha256=hashes,query_audit_sha256=attack.sha((Path(tmp)/'fact_audit.json').read_bytes()))
            attack.atomic_json(Path(tmp)/'receipt.json',receipt)
            protocol=dict(fingerprint='fixture',steps=1,local_ot=False,caption_count=1,gradient_views=5,views=10,
                global_floor=False,local_floor=False,fg_views=5,fg_caption_bank_sha256=anchor_only.BANK_SHA,
                fg_parser=dict(model_version='3.8.0',spacy_version='3.8.7'))
            run=dict(status='complete',config_id=attack.ARM,pair_id=0,receipt_path=str(Path(tmp)/'receipt.json'),
                **{k+'_path':v for k,v in paths.items()})
            attack.atomic_json(Path(tmp)/'attack_index.json',dict(protocol=protocol,runs=[run]))
            self.assertTrue(verify_run.verify(Path(tmp),[0],1)['passed'])
            row['fg_views'][0]['target_transform']['scale']=99
            (Path(tmp)/'trajectory.jsonl').write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Paired FG transforms mismatch'):
                verify_run.verify(Path(tmp),[0],1)


if __name__=='__main__':unittest.main()
