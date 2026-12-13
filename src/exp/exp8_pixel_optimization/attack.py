"""Exact historical OSRT photometric/global path with Local OT removed.

All pretrained execution is restricted to MoLab. Exp2 is intentionally absent.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

import torch
from core import unit, orthogonal_source, gradient_cosine
from models import load_surrogates, baseline

from step_rules import ARMS,choose_step,step_dots
from pixel_diagnostics import diagnostics
ARM = None
PROBE_STEPS = (1,10,50,150,299)
SCALES = (.25,.5,1.,2.,4.)
INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def historical():
    import importlib.util
    spec=importlib.util.spec_from_file_location('historical_ladder',Path(__file__).parent/'vendor/historical_ladder.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_weights(rewards,previous=None):
    # Historical positive cosine objective, with the original +1e-8 denominator.
    import numpy as np
    now=[float(value.detach()) for value in rewards]
    old=now if previous is None else previous
    ratios=np.array([value/(prior+1e-8) for value,prior in zip(now,old)])
    exponent=np.exp(ratios)
    weights=exponent/exponent.sum()
    weights*=3
    if not bool(np.isfinite(weights).all()):
        raise FloatingPointError('Historical model weighting is nonfinite')
    return weights.tolist(),now


def photo(image,scale,gains):
    return (image*image.new_tensor(gains).reshape(1,3,1,1)*scale).clamp(0,255)


def update(source,delta,gradient):
    # Historical path clamps delta only; image clamping occurs in photo/save.
    return (delta-gradient.sign()).clamp(-16,16)


@torch.no_grad()
def single_text(model,text):
    inputs=model.tokenizer([text],padding=True,return_tensors='pt').to(model.device)
    output=model.model.get_text_features(**inputs)
    if hasattr(output,'pooler_output'):
        output=output.pooler_output
    return unit(output)


def read_inputs(input_zip,bank_path,pairs):
    import numpy as np
    from PIL import Image
    raw=input_zip.read_bytes();bank_raw=bank_path.read_bytes()
    if sha(raw)!=INPUT_SHA or sha(bank_raw)!=BANK_SHA:
        raise ValueError('Historical input/bank SHA mismatch')
    bank={(r['pair_id'],r['role']):r for r in json.loads(bank_raw)['rows']}
    result=[]
    with ZipFile(io.BytesIO(raw)) as archive:
        manifest=json.loads(archive.read('manifest.json')) if 'manifest.json' in archive.namelist() else {}
        # Historical dev100 archive member metadata is validated by RGB bank pins.
        members=archive.namelist()
        for pid in pairs:
            images,inputs,captions={},{},{}
            for role in ('source','target'):
                row=bank[pid,role]
                if row['status']!='complete' or sha(row['caption'].encode())!=row['caption_sha256']:
                    raise ValueError('Historical caption checksum/status mismatch')
                exact=f'images/{role}/{pid:04d}.png'
                candidates=[exact] if exact in members else []
                for record in manifest.get('rows',manifest.get('pairs',[])):
                    if record.get('pair_id')==pid:
                        record_role=record.get('role')
                        if record_role==role:
                            candidates.append(record.get('member',record.get('path')))
                        image=record.get('images',{}).get(role)
                        if image:
                            candidates.append(image.get('member',image.get('path')))
                if not candidates:
                    candidates=[name for name in members if role in name and
                                (f'{pid:04d}' in name or f'pair_{pid}' in name) and name.endswith('.png')]
                found=[]
                for member in dict.fromkeys(candidates):
                    if not member:
                        continue
                    data=archive.read(member)
                    with Image.open(io.BytesIO(data)) as image:
                        rgb=np.asarray(image.convert('RGB')).copy()
                    if rgb.shape==(224,224,3) and sha(rgb.tobytes())==row['crop_rgb_sha256']:
                        found.append((member,data,rgb))
                if len(found)!=1:
                    raise ValueError(f'Image identity not unique: {pid}/{role}, matches={len(found)}')
                member,data,rgb=found[0]
                images[role]=torch.from_numpy(rgb).permute(2,0,1).float()[None]
                inputs[role]={'member':member,'sha256':sha(data),'rgb_sha256':sha(rgb.tobytes())}
                captions[role]=row['caption']
            result.append(dict(pair_id=pid,images=images,inputs=inputs,captions=captions))
    return result


def save_image(value,path):
    from PIL import Image
    pixels=value.detach().add(.5).clamp(0,255).byte()[0].permute(1,2,0).cpu().numpy()
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pixels).save(path)
    return sha(path.read_bytes())


def attack_pair(models,source,target,text_target,source_fused,args,pair,directory):
    if ARM not in ARMS:raise ValueError('Explicit config required')
    ladder=historical()
    source_crop=ladder.SeededCrop(pair,'adv',True)
    target_crop=ladder.SeededCrop(pair,'target',True)
    delta=torch.zeros_like(source,requires_grad=True)
    histories=[None]*5
    began=time.perf_counter()
    trace=directory/'trajectory.jsonl'
    with torch.no_grad():
        target_image_features=[m.image(target)[0] for m in models]
        source_image_features=[m.image(source)[0] for m in models]
        fixed=[unit(.6*f+.4*t) for f,t in zip(target_image_features,text_target)]
    for step in range(args.steps):
        source_crop.step=target_crop.step=step
        rng=random.Random(ladder.step_seed(pair,step,'photo'))
        gains=[[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
        with torch.no_grad():
            target_view=target_crop(target)
            fused=[unit(.6*m.image(target_view)[0]+.4*t) for m,t in zip(models,text_target)]
            directions=[orthogonal_source(s,t,epsilon=1e-4) for s,t in zip(source_fused,fused)]
        gradients={name:torch.zeros_like(source) for name in ('G','O')}
        totals=dict(G=0.,O=0.)
        views=[]
        probe_specs=[]
        for index,scale in enumerate(SCALES):
            view=photo(source+delta,scale,gains[index])
            # Full forwards update model-weight history, exactly as baseline.
            with torch.no_grad():
                full_rewards=[(m.image(view)[0]*t).sum() for m,t in zip(models,fused)]
                full_weights,histories[index]=model_weights(full_rewards,histories[index])
            cropped=source_crop(view)
            features=[m.image(cropped)[0] for m in models]
            rewards=[(f*t).sum() for f,t in zip(features,fused)]
            weights,histories[index]=model_weights(rewards,histories[index])
            loss_g=-sum(w*r for w,r in zip(weights,rewards))
            loss_o=sum((f*o).sum() for f,o in zip(features,directions))/3
            probe_specs.append((scale,gains[index],tuple(source_crop.log[-1][1:]),list(weights)))
            for name,loss in [('G',loss_g),('O',loss_o)]:
                gradients[name]+=torch.autograd.grad(loss,delta,retain_graph=True)[0].detach()/5
                totals[name]+=float(loss.detach())/5
            views.append(dict(photo_index=index,scale=scale,gains=gains[index],
                source_box=source_crop.log[-1],target_box=target_crop.log[-1],
                full_cosines=[float(r) for r in full_rewards],full_weights=full_weights,
                crop_cosines=[float(r.detach()) for r in rewards],crop_weights=weights,
                crop_osrt_cosines=[float((f*o).sum().detach()) for f,o in zip(features,directions)]))
        gradient=gradients['G']+gradients['O']
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite update')
        coordinate=diagnostics(source,delta,gradients,alpha=.5 if ARM==ARMS[3] else 1.)
        step_value,step_info=choose_step(delta,gradients,ARM)
        shadow=None
        if ARM==ARMS[0] and step+1 in PROBE_STEPS:
            shadow_started=time.perf_counter()
            shadow_step,shadow=choose_step(delta,gradients,ARMS[1])
            shadow['seconds']=time.perf_counter()-shadow_started
            del shadow_step
        before_delta=delta.detach().clone()
        probe=None
        with torch.no_grad():
            if step+1 in PROBE_STEPS:
                # Same images/operators/references/weights; no model_weights calls here.
                probe=dict(before=dict(totals),after=dict(G=0.,O=0.))
                for scale,gain,box,weights in probe_specs:
                    y,x,h,w=box
                    image=photo(source+before_delta+step_value,scale,gain)
                    image=torch.nn.functional.interpolate(image[...,y:y+h,x:x+w],size=(224,224),mode='bilinear',align_corners=False,antialias=True)
                    fs=[m.image(image)[0] for m in models]
                    probe['after']['G']+=float(-sum(w*(f*t).sum() for w,f,t in zip(weights,fs,fused)))/5
                    probe['after']['O']+=float(sum((f*o).sum() for f,o in zip(fs,directions))/3)/5
                probe['change']={k:probe['after'][k]-probe['before'][k] for k in ('G','O')}
                probe['contract']='same sampled views, target references and detached weights; no history/controller update'
            delta.copy_((delta+step_value).clamp(-16,16))
            full_features=[m.image(source+delta)[0] for m in models]
            distance=sum(float(1-(f*t).sum()) for f,t in zip(full_features,fixed))/3
        row=dict(pair_id=pair,config_id=ARM,arm=ARM,step=step+1,fingerprint=args.fingerprint,
            elapsed_seconds=time.perf_counter()-began,beta=1.,local_ot=False,raw_losses=totals,
            gradient_raw_l2={k:float(g.norm()) for k,g in gradients.items()},
            gradient_G_O_cosine=gradient_cosine(gradients['G'],gradients['O']),
            gradient_total_l2=float(gradient.norm()),linf_pixel=float(delta.detach().abs().max()),
            delta_bound_fraction=float((delta.detach().abs()>=16).float().mean()),
            post_full_image_target_cosines=[float((f*t).sum()) for f,t in zip(full_features,target_image_features)],post_full_image_source_cosines=[float((f*t).sum()) for f,t in zip(full_features,source_image_features)],post_full_image_text_cosines=[float((f*t).sum()) for f,t in zip(full_features,text_target)],shadow_E9=shadow,actual_step_diagnostics=step_info,applied_delta_linf=float(step_value.abs().max()),coordinate_diagnostics=coordinate,finite_step_probe=probe,gradient_crop_box=source_crop.log[-1][1:],fixed_distance_after=distance,forward_view_count=10,gradient_view_count=5,views=views)
        with trace.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        if step==0 or (step+1)%10==0 or step+1==args.steps:
            print(json.dumps(dict(event='step',pair=pair,config=ARM,step=step+1,distance=distance,
                                  seconds=row['elapsed_seconds'])),flush=True)
    return dict(steps=args.steps,elapsed_seconds=time.perf_counter()-began,
                adv_sha256=save_image(source+delta,directory/'adv.png'),
                linf_pixel=float(delta.detach().abs().max()),final_distance=distance)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input-zip','caption-bank','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--config-id',choices=ARMS,required=True)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(range(20)))
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--molab',action='store_true')
    parser.add_argument('--allow-downloads',action='store_true')
    args=parser.parse_args()
    global ARM
    ARM=args.config_id
    if not args.molab or sys.platform!='linux' or not Path('/marimo').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Pretrained execution is restricted to MoLab')
    if args.steps<1 or not args.pairs or len(set(args.pairs))!=len(args.pairs) or any(p not in range(20) for p in args.pairs):
        raise ValueError('Invalid fixedFOAn20 subset/steps')
    rows=read_inputs(args.input_zip,args.caption_bank,args.pairs)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    root=Path(__file__).parent
    protocol=dict(schema='osrt-actual-pixel-step-v1',research_objective='Measure actual-step objective interference and test constrained projection or symmetric PCGrad against unchanged cropped E1 and half-step control',
        input_sha256=INPUT_SHA,caption_bank_sha256=BANK_SHA,steps=args.steps,seed=0,pair_ids=list(range(20)),
        configs=[ARM],epsilon_pixel=16,alpha_pixel=.5 if ARM==ARMS[3] else 1,beta=1,momentum=0,views=10,gradient_views=5,
        pilot_gate=dict(harm_cosine_threshold=1e-6,union_harm_fraction_min=.05,finite_probe_loss_increase_min=1e-5,pilot_pairs=[0,1],pilot_steps=300,launch_rule='E9/E10 only if actual harm union fraction >=.05 and corresponding same-view finite probe increase >1e-5; otherwise E11 only'),probe_steps=list(PROBE_STEPS),projection_tolerance=1e-7,projection_max_iters=2000,target_geometry='historical independent crop',adversarial_geometry='historical photo then same seeded ADV crop',local_ot=False,caption_count=1,full_forward_role='weight history only',source_image_clamp='save only',
        code_sha256={str(p.relative_to(root)).replace('\\','/'):sha(p.read_bytes()) for p in root.rglob('*.py') if '__pycache__' not in p.parts},
        model_revisions={r:s[0] for r,s in baseline().CLIP_SNAPSHOTS.items()})
    args.fingerprint=protocol['fingerprint']=sha(json.dumps(protocol,sort_keys=True).encode())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    protocol_path=args.output_dir/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_bytes())!=protocol:
        raise ValueError('Output protocol differs')
    atomic_json(protocol_path,protocol)
    index_path=args.output_dir/'attack_index.json'
    index=json.loads(index_path.read_bytes()) if index_path.exists() else dict(protocol=protocol,runs=[])
    models=load_surrogates(args.device,args.allow_downloads)
    for row in rows:
        pair=row['pair_id'];directory=args.output_dir/ARM/f'{pair:04d}';directory.mkdir(parents=True,exist_ok=True)
        receipt_path=directory/'receipt.json'
        if receipt_path.exists():
            old=json.loads(receipt_path.read_bytes())
            if old['fingerprint']!=args.fingerprint:
                raise ValueError('Pair fingerprint differs')
            if old['status']=='complete' and sha((directory/'adv.png').read_bytes())==old['adv_sha256']:
                if not any((r['pair_id'],r['config_id'])==(pair,ARM) for r in index['runs']):
                    index['runs'].append(dict(config_id=ARM,pair_id=pair,status='complete',
                        source_path=str((args.output_dir/'clean/source'/f'{pair:04d}.png').resolve()),
                        target_path=str((args.output_dir/'clean/target'/f'{pair:04d}.png').resolve()),
                        adversarial_path=str((directory/'adv.png').resolve()),receipt_path=str(receipt_path.resolve()),
                        steps=old['steps'],adv_sha256=old['adv_sha256'],elapsed_seconds=old['elapsed_seconds'],
                        final_distance=old['final_distance'],linf_pixel=old['linf_pixel']))
                    atomic_json(index_path,index)
                continue
        source,target=(row['images'][r].to(args.device) for r in ('source','target'))
        clean={}
        for role in ('source','target'):
            path=args.output_dir/'clean'/role/f'{pair:04d}.png'
            clean[role]=dict(path=str(path.resolve()),sha256=save_image(row['images'][role],path))
        with torch.no_grad():
            text_target=[single_text(m,row['captions']['target']) for m in models]
            source_fused=[unit(.6*m.image(source)[0]+.4*single_text(m,row['captions']['source'])) for m in models]
        receipt=dict(status='running',fingerprint=args.fingerprint,config_id=ARM,pair_id=pair,
            inputs=row['inputs'],captions=row['captions'],source_sha256=clean['source']['sha256'],
            target_sha256=clean['target']['sha256'],input_rgb_sha256={r:row['inputs'][r]['rgb_sha256'] for r in clean})
        atomic_json(receipt_path,receipt)
        trace=directory/'trajectory.jsonl'
        if trace.exists():trace.rename(directory/f'interrupted_{time.time_ns()}.jsonl')
        result=attack_pair(models,source,target,text_target,source_fused,args,pair,directory)
        receipt.update(result,status='complete',saved_image_sha256=dict(source=clean['source']['sha256'],
                       target=clean['target']['sha256'],adversarial=result['adv_sha256']))
        atomic_json(receipt_path,receipt)
        index['runs']=[r for r in index['runs'] if (r['pair_id'],r['config_id'])!=(pair,ARM)]
        index['runs'].append(dict(config_id=ARM,pair_id=pair,status='complete',source_path=clean['source']['path'],
            target_path=clean['target']['path'],adversarial_path=str((directory/'adv.png').resolve()),
            receipt_path=str(receipt_path.resolve()),**result))
        atomic_json(index_path,index)
        print(json.dumps(dict(event='pair_complete',pair=pair,config=ARM,**result)),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
