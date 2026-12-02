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
from view_arms import ARMS,definitions,apply,coverage
from pixel_diagnostics import diagnostics
import text_centroid

ARM = None # explicit --config-id is mandatory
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


def attack_pair(models,source,target,text_target,source_fused,args,pair,directory,centroids=None):
    historical_arm=ARM==ARMS[0]
    ladder=historical()
    source_crop=ladder.SeededCrop(pair,'adv',True)
    target_crop=ladder.SeededCrop(pair,'target',True)
    delta=torch.zeros_like(source,requires_grad=True)
    specs=None if historical_arm else definitions(ARM)
    count=5 if historical_arm else len(specs)
    random_adv_crop=ARM==ARMS[1]
    histories=[None]*count
    began=time.perf_counter();trace=directory/'trajectory.jsonl'
    with torch.no_grad():
        fixed=[unit(.6*m.image(target)[0]+.4*t) for m,t in zip(models,text_target)]
        targets=[]
        if not historical_arm:
            for spec in specs:
                view=apply(target,spec)
                fused=[unit(.6*m.image(view)[0]+.4*t) for m,t in zip(models,text_target)]
                targets.append((fused,[orthogonal_source(s,t) for s,t in zip(source_fused,fused)]))
    prior_distance=None
    for step in range(args.steps):
        source_crop.step=target_crop.step=step
        rng=random.Random(ladder.step_seed(pair,step,'photo'))
        gains=[[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
        if historical_arm:
            with torch.no_grad():
                tv=target_crop(target)
                fused=[unit(.6*m.image(tv)[0]+.4*t) for m,t in zip(models,text_target)]
                directions=[orthogonal_source(s,t,epsilon=1e-4) for s,t in zip(source_fused,fused)]
        gradients={name:torch.zeros_like(source) for name in ('G','O','T')}
        totals=dict(G=0.,O=0.,T=0.)
        views=[];potential=torch.zeros(source.shape[-2:],device=source.device,dtype=torch.int32)
        full_features=None
        adv_crop_image=source_crop(source+delta) if random_adv_crop else None
        adv_crop_box=source_crop.log[-1][1:] if random_adv_crop else None
        if not historical_arm and not specs[0]['identity']:
            with torch.no_grad():full_features=[m.image(source+delta)[0] for m in models]
        for index in range(count):
            if historical_arm:
                view=photo(source+delta,SCALES[index],gains[index])
                with torch.no_grad():
                    full_rewards=[(m.image(view)[0]*t).sum() for m,t in zip(models,fused)]
                    full_weights,histories[index]=model_weights(full_rewards,histories[index])
                cropped=source_crop(view)
                features=[m.image(cropped)[0] for m in models]
                box=source_crop.log[-1][1:]
                operator=dict(kind='historical_photo_crop',scale=SCALES[index],gains=gains[index],box=box)
                target_operator=dict(kind='historical_crop',box=target_crop.log[-1][1:])
            else:
                target_operator=specs[index]
                if random_adv_crop:
                    operator=dict(kind='random_adv_crop_then_resolution',resolution=target_operator['resolution'],box=adv_crop_box,identity=False,order=['random_resized_crop','resolution_down_up'])
                    cropped=apply(adv_crop_image,target_operator)
                else:
                    operator=target_operator
                    cropped=apply(source+delta,operator)
                features=[m.image(cropped)[0] for m in models]
                if full_features is None:full_features=[f.detach() for f in features]
                fused,directions=targets[index]
                full_rewards=[(f*t).sum() for f,t in zip(full_features,fused)]
                full_weights,histories[index]=model_weights(full_rewards,histories[index])
                box=operator['box']
            y,x,h,w=box;potential[y:y+h,x:x+w]+=1
            rewards=[(f*t).sum() for f,t in zip(features,fused)]
            weights,histories[index]=model_weights(rewards,histories[index])
            losses=dict(G=-sum(w*r for w,r in zip(weights,rewards)),
                        O=sum((f*o).sum() for f,o in zip(features,directions))/3)
            for name,loss in losses.items():
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite '+name)
                gradients[name]+=torch.autograd.grad(loss,delta,retain_graph=True)[0].detach()/count
                totals[name]+=float(loss.detach())/count
            views.append(dict(view=index,operator=operator,paired_target_operator=target_operator,
                full_cosines=[float(r) for r in full_rewards],full_weights=full_weights,
                target_cosines=[float(r.detach()) for r in rewards],gradient_weights=weights,
                osrt_cosines=[float((f*o).sum().detach()) for f,o in zip(features,directions)],
                losses={name:float(value.detach()) for name,value in losses.items()}))
            del features,cropped,losses
        text_scores=[]
        if historical_arm:
            for model,centroid in zip(models,centroids):
                image=model.image(source+delta)[0]
                loss=text_centroid.loss(image,centroid)
                gradients['T']+=torch.autograd.grad(loss,delta)[0].detach()/3
                totals['T']+=float(loss.detach())/3
                text_scores.append(float((image*centroid).sum().detach()))
        active={k:v for k,v in gradients.items() if k!='T' or historical_arm}
        gradient=sum(active.values(),torch.zeros_like(source))
        if not torch.isfinite(gradient).all():raise FloatingPointError('Nonfinite update')
        coord=diagnostics(source,delta,active)
        with torch.no_grad():
            delta.copy_(update(source,delta,gradient))
            ds=[float(1-(m.image(source+delta)[0]*t).sum()) for m,t in zip(models,fixed)]
            distance=sum(ds)/3
        row=dict(pair_id=pair,config_id=ARM,arm=ARM,step=step+1,fingerprint=args.fingerprint,
            elapsed_seconds=time.perf_counter()-began,beta=1.,local_ot=False,raw_losses=totals,
            raw_scalar_objective=sum(totals.values()),gradient_raw_l2={k:float(g.norm()) for k,g in active.items()},
            gradient_G_O_cosine=gradient_cosine(gradients['G'],gradients['O']),
            gradient_total_l2=float(gradient.norm()),coordinate_diagnostics=coord,
            linf_pixel=float(delta.detach().abs().max()),delta_bound_fraction=float((delta.detach().abs()>=16).float().mean()),
            fixed_distance_after=distance,fixed_distance_by_model=ds,
            fixed_distance_change=None if prior_distance is None else distance-prior_distance,
            gradient_view_count=count,forward_view_count=10 if historical_arm else count+(0 if specs[0]['identity'] else 1),
            text_full_view_count=1 if historical_arm else 0,text_scores=text_scores,text_coefficient=1. if historical_arm else 0.,
            geometric_coverage=dict(min=int(potential.min()),max=int(potential.max()),mean=float(potential.float().mean()),
                                    zero_fraction=float((potential==0).float().mean())),views=views)
        with trace.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        prior_distance=distance
        if step==0 or (step+1)%10==0 or step+1==args.steps:
            print(json.dumps(dict(event='step',pair=pair,config=ARM,step=step+1,distance=distance,
                losses=totals,seconds=row['elapsed_seconds'],outward_blocked=coord['outward_blocked_fraction'])),flush=True)
    return dict(steps=args.steps,elapsed_seconds=time.perf_counter()-began,
                adv_sha256=save_image(source+delta,directory/'adv.png'),linf_pixel=float(delta.detach().abs().max()),final_distance=distance)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input-zip','caption-bank','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(range(20)))
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--molab',action='store_true')
    parser.add_argument('--allow-downloads',action='store_true')
    parser.add_argument('--config-id',choices=ARMS,required=True)
    parser.add_argument('--five-caption-bank',type=Path)
    args=parser.parse_args()
    global ARM
    ARM=args.config_id
    if not args.molab or sys.platform!='linux' or not Path('/marimo').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Pretrained execution is restricted to MoLab')
    if args.steps<1 or not args.pairs or len(set(args.pairs))!=len(args.pairs) or any(p not in range(20) for p in args.pairs):
        raise ValueError('Invalid fixedFOAn20 subset/steps')
    rows=read_inputs(args.input_zip,args.caption_bank,args.pairs)
    if ARM==ARMS[0]:
        if not args.five_caption_bank:raise ValueError('Exp3 requires five-caption bank')
        text_centroid.read_bank(args.five_caption_bank,rows)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    root=Path(__file__).parent
    protocol=dict(schema='osrt-exp4-random-adv-crop-v1',research_objective='Measure targeted caption Average Similarity and ASR of random-adversarial-crop multi-resolution OSRT versus preserved Exp4, Exp1 and saved OSRT+LocalOT baseline',
        input_sha256=INPUT_SHA,caption_bank_sha256=BANK_SHA,steps=args.steps,seed=0,pair_ids=list(range(20)),
        configs=[ARM],epsilon_pixel=16,alpha_pixel=1,beta=1,momentum=0,views=10 if ARM==ARMS[0] else len(definitions(ARM)),gradient_views=1 if ARM==ARMS[2] else 5,
        text_coefficient=1. if ARM==ARMS[0] else 0.,
        five_caption_bank_sha256=text_centroid.FG_BANK_SHA if ARM==ARMS[0] else None,
        operators=None if ARM==ARMS[0] else definitions(ARM),
        target_geometry='historical target crop' if ARM==ARMS[0] else ('full-frame resolution only; no target random crop' if ARM==ARMS[1] else 'paired with adversarial operator'),
        adversarial_geometry='random resized crop first, then full-frame resolution operator' if ARM==ARMS[1] else 'unchanged independent arm',
        local_ot=False,caption_count=1,full_forward_role='weight history only',forward_views=6 if ARM==ARMS[1] else (10 if ARM==ARMS[0] else len(definitions(ARM))),adversarial_operator_order=['random_resized_crop','resolution_down_up'] if ARM==ARMS[1] else None,source_image_clamp='save only',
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
            target_sha256=clean['target']['sha256'],target_five_captions=row.get('target_five_captions'),input_rgb_sha256={r:row['inputs'][r]['rgb_sha256'] for r in clean})
        atomic_json(receipt_path,receipt)
        trace=directory/'trajectory.jsonl'
        if trace.exists():trace.rename(directory/f'interrupted_{time.time_ns()}.jsonl')
        centroids=[text_centroid.encode(m,row['target_five_captions']) for m in models] if ARM==ARMS[0] else None
        result=attack_pair(models,source,target,text_target,source_fused,args,pair,directory,centroids)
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
