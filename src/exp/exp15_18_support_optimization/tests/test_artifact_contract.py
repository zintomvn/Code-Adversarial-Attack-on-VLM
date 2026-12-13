import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT))
import attack
import verify_run
from test_support_ops import ArithmeticEncoder


class ArtifactTests(unittest.TestCase):
    def test_real_endpoint_verifier_rejects_geometry_corruption(self):
        torch.set_num_threads(2);torch.manual_seed(19);attack.ARM=attack.ARMS[0]
        source=(40+torch.rand(1,3,224,224)*160).round();target=(40+torch.rand_like(source)*160).round()
        models=[ArithmeticEncoder()]*3;text=[attack.unit(torch.tensor([[.4,.6,.2,.1]]))]*3
        fused=[attack.unit(.6*m.image(source)[0]+.4*t) for m,t in zip(models,text)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pair=root/attack.ARM/'0000';pair.mkdir(parents=True)
            protocol=dict(schema='osrt-support-photo-domain-v1',steps=3,local_ot=False,caption_count=1,gradient_views=5,views=10,configs=[attack.ARM],photo_scales=list(attack.scales_for(attack.ARM)),seed=2023,actual_sampler_base_seed=2023,input_sha256=attack.INPUT_SHA,caption_bank_sha256=attack.BANK_SHA,beta=1,epsilon_pixel=16,alpha_pixel=1,momentum=0,model_revisions={k:v[0] for k,v in attack.baseline().CLIP_SNAPSHOTS.items()})
            protocol['fingerprint']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
            result=attack.attack_pair(models,source,target,text,fused,SimpleNamespace(steps=3,fingerprint=protocol['fingerprint']),0,pair)
            paths={};hashes={};rgb={}
            for role,img in [('source',source),('target',target)]:
                p=root/'clean'/role/'0000.png';hashes[role]=attack.save_image(img,p);paths[role]=str(p);rgb[role]=attack.sha(img.byte()[0].permute(1,2,0).numpy().tobytes())
            paths['adversarial']=str(pair/'adv.png');hashes['adversarial']=result['adv_sha256']
            receipt=dict(status='complete',fingerprint=protocol['fingerprint'],config_id=attack.ARM,pair_id=0,input_rgb_sha256=rgb,saved_image_sha256=hashes,**result)
            attack.atomic_json(pair/'receipt.json',receipt)
            run=dict(config_id=attack.ARM,pair_id=0,status='complete',steps=3,adv_sha256=result['adv_sha256'],receipt_path=str(pair/'receipt.json'),**{k+'_path':v for k,v in paths.items()})
            attack.atomic_json(root/'protocol.json',protocol);attack.atomic_json(root/'attack_index.json',dict(protocol=protocol,runs=[run]))
            self.assertTrue(verify_run.verify(root,[0],3)['passed'])
            trace=pair/'trajectory.jsonl';rows=[json.loads(x) for x in trace.read_text().splitlines()];rows[0]['views'][0]['source_box'][1]=999
            trace.write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
            with self.assertRaisesRegex(ValueError,'ADV geometry'):verify_run.verify(root,[0],3)

    def test_queue_and_frozen_adapter_contract(self):
        spec=importlib.util.spec_from_file_location('support_pipeline',ROOT/'orchestration/pipeline.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertEqual(module.PRODUCTION,(attack.ARMS[0],attack.ARMS[2],attack.ARMS[1]))
        for arm in module.PRODUCTION:
            command=module.evaluation_command(arm)
            for flag in ('--reference-cache-root','--fixed-baseline-cache-root','--baseline-archive'):self.assertIn(flag,command)
            self.assertEqual(command[command.index('--expected-steps')+1],'300')
        self.assertEqual((ROOT/'vendor/eval_protocol_v32.py').read_bytes(),(ROOT.parent/'exp1_osrt_no_ot/vendor/eval_protocol_v32.py').read_bytes())


if __name__=='__main__':unittest.main()
