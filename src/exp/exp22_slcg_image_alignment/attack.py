"""Exploratory SLCG projected local metric ablation on frozen E1 G/O.

All pretrained execution is restricted to MoLab. No local text supervision.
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
from local_ops import ARMS, target_prototypes, correspondence, local_loss, step_diagnostics, norm_cos

ARM = None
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


def tensor_hash(value):
    data=value.detach().cpu().contiguous()
    return sha(str((str(data.dtype),tuple(data.shape))).encode()+data.numpy().tobytes())


def tensor_tree(value,device):
    if isinstance(value,torch.Tensor):return value.detach().to(device)
    if isinstance(value,dict):return {k:tensor_tree(v,device) for k,v in value.items()}
    if isinstance(value,list):return [tensor_tree(v,device) for v in value]
    if isinstance(value,tuple):return tuple(tensor_tree(v,device) for v in value)
    return value


def save_checkpoint(path,state):
    temp=path.with_suffix('.tmp')
    torch.save(tensor_tree(state,'cpu'),temp)
    temp.replace(path)


def restore_checkpoint(path,args,pair,delta,trace):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if (state['fingerprint'],state['arm'],state['pair_id'])!=(args.fingerprint,ARM,pair):
        raise ValueError('Checkpoint identity differs')
    step=state['next_step']
    value=state['delta']
    if not isinstance(step,int) or not 0<=step<=args.steps or value.shape!=delta.shape or not torch.isfinite(value).all() or float(value.abs().max())>16:
        raise ValueError('Invalid resumable delta/step')
    lines=trace.read_bytes().splitlines(keepends=True)
    if len(lines)<step:raise ValueError('Trace shorter than committed checkpoint')
    prefix=b''.join(lines[:step])
    if sha(prefix)!=state['trace_sha256']:raise ValueError('Checkpoint trace digest differs')
    if [json.loads(x)['step'] for x in lines[:step]]!=list(range(1,step+1)):
        raise ValueError('Trace/checkpoint sequence differs')
    trace.write_bytes(prefix)
    with torch.no_grad():delta.copy_(value.to(delta.device))
    return tensor_tree(state,delta.device)


def attack_pair(models,source,target,text_target,source_fused,args,pair,directory):
    if ARM not in ARMS:raise ValueError('Explicit config required')
    ladder=historical()
    source_crop=ladder.SeededCrop(pair,'adv',True)
    target_crop=ladder.SeededCrop(pair,'target',True)
    delta=torch.zeros_like(source,requires_grad=True)
    histories=[None]*5
    began=time.perf_counter()
    trace=directory/'trajectory.jsonl'
    checkpoint_path=directory/'checkpoint.pt'
    restored=restore_checkpoint(checkpoint_path,args,pair,delta,trace) if checkpoint_path.exists() else None
    start_step=restored['next_step'] if restored else 0
    histories=restored['histories'] if restored else histories
    previous_elapsed=restored['elapsed_seconds'] if restored else 0.
    with torch.no_grad():
        target_outputs=[m.image(target) for m in models]
        fixed=[unit(.6*o[0]+.4*t) for o,t in zip(target_outputs,text_target)]
        prepared=[target_prototypes(o[1],k=10,seed=2023) for o in target_outputs]
        teachers=[t[0] for t in prepared]
        # Diagnostic only: these five views NEVER filter or replace full-target teacher.
        from torchvision.transforms import functional as TF, InterpolationMode
        stability=[]
        for model,T in zip(models,teachers):
            observations=[]
            for probe_step in range(5):
                box=ladder.crop_rectangle(pair,probe_step,'target',224,224)
                _,y,x,h,w=box if len(box)==5 else [probe_step,*box]
                clean=TF.resized_crop(target,y,x,h,w,[224,224],InterpolationMode.BILINEAR,antialias=True)
                proto,_=target_prototypes(model.image(clean)[1],k=10,seed=2023)
                observations.append(float((proto@T.T).max(-1).values.mean()))
            stability.append(observations)
        atomic_json(directory/'local_teacher.json',dict(config=ARM,k=10,tau=.1,seed=2023,
            metric_reductions='euclidean .5sum_d; profile .5mean_K; no norm matching',
            bank='full clean target only',target_view_matching_diagnostic=stability,
            teacher_tensor_sha256=[tensor_hash(T) for T in teachers],
            clean_source_target_image_cosines=[float((m.image(source)[0]*o[0]).sum()) for m,o in zip(models,target_outputs)],
            models=[x[1] for x in prepared]))
    fixed_panel=restored['fixed_panel'] if restored else None
    distance=restored['distance'] if restored else None
    for step in range(start_step,args.steps):
        source_crop.step=target_crop.step=step
        rng=random.Random(ladder.step_seed(pair,step,'photo'))
        gains=[[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
        with torch.no_grad():
            target_view=target_crop(target)
            fused=[unit(.6*m.image(target_view)[0]+.4*t) for m,t in zip(models,text_target)]
            directions=[orthogonal_source(s,t,epsilon=1e-4) for s,t in zip(source_fused,fused)]
        local_names=('L_A2','L_C') if ARM==ARMS[2] else (('L_C',) if ARM==ARMS[1] else ('L_A2',))
        gradients={name:torch.zeros_like(source) for name in ('G','O',*local_names)}
        totals={name:0. for name in gradients}
        views=[];panel=[];union=torch.zeros_like(source,dtype=torch.bool)
        for index,scale in enumerate(SCALES):
            view=photo(source+delta,scale,gains[index])
            # Full forwards update model-weight history, exactly as baseline.
            with torch.no_grad():
                full_rewards=[(m.image(view)[0]*t).sum() for m,t in zip(models,fused)]
                full_weights,histories[index]=model_weights(full_rewards,histories[index])
            cropped=source_crop(view)
            outputs=[m.image(cropped) for m in models]
            features=[o[0] for o in outputs]
            rewards=[(f*t).sum() for f,t in zip(features,fused)]
            weights,histories[index]=model_weights(rewards,histories[index])
            loss_g=-sum(w*r for w,r in zip(weights,rewards))
            loss_o=sum((f*o).sum() for f,o in zip(features,directions))/3
            for name,loss in [('G',loss_g),('O',loss_o)]:
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite '+name+' loss')
                part=torch.autograd.grad(loss,delta,retain_graph=True)[0].detach()/5
                if not torch.isfinite(part).all():raise FloatingPointError('Nonfinite '+name+' gradient')
                gradients[name]+=part
                totals[name]+=float(loss.detach())/5
            _,y,x,h,w=source_crop.log[-1]
            union[:,:,y:y+h,x:x+w]=True
            with torch.no_grad():
                clean_view=TF.resized_crop(photo(source,scale,gains[index]),y,x,h,w,[224,224],InterpolationMode.BILINEAR,antialias=True)
                clean_patches=[m.image(clean_view)[1] for m in models]
                assignments=[correspondence(s,T) for s,T in zip(clean_patches,teachers)]
                if step+1 in (1,2,3,10,50,150,299):
                    for q,mask,metadata in assignments:
                        metadata['teacher_query_sha256']=tensor_hash(q)
                        metadata['reliability_mask_sha256']=tensor_hash(mask)
            for name in local_names:
                metric='profile' if name=='L_C' else 'euclidean'
                local=sum(local_loss(o[1],q,mask,T,metric) for o,(q,mask,_),T in zip(outputs,assignments,teachers))/3
                if not torch.isfinite(local):raise FloatingPointError('Nonfinite local loss')
                part=torch.autograd.grad(local,delta,retain_graph=True)[0].detach()/5
                if not torch.isfinite(part).all():raise FloatingPointError('Nonfinite local gradient')
                gradients[name]+=part
                totals[name]+=float(local.detach())/5
            panel.append(dict(scale=scale,gains=gains[index],box=(y,x,h,w),
                fused=fused,directions=directions,weights=weights,assignments=assignments))
            views.append(dict(photo_index=index,scale=scale,gains=gains[index],
                source_box=source_crop.log[-1],target_box=target_crop.log[-1],
                full_cosines=[float(r) for r in full_rewards],full_weights=full_weights,
                crop_cosines=[float(r.detach()) for r in rewards],crop_weights=weights,
                crop_osrt_cosines=[float((f*o).sum().detach()) for f,o in zip(features,directions)],
                local_assignment=[a[2] for a in assignments]))
        base_gradient=gradients['G']+gradients['O']
        if fixed_panel is None:fixed_panel=panel
        selected='L_C' if ARM==ARMS[1] else 'L_A2'
        local_weight=1. if ARM in ARMS[:2] else 0.
        gradient=base_gradient if local_weight==0 else base_gradient+gradients[selected]
        local_diagnostics={name:step_diagnostics(source,delta,base_gradient,gradients[name],1.)
                           for name in local_names}
        for name in local_names:
            local_diagnostics[name]['G_local_cosine']=norm_cos(gradients['G'],gradients[name])
            local_diagnostics[name]['O_local_cosine']=norm_cos(gradients['O'],gradients[name])
            local_diagnostics[name]['gradient_nonzero_outside_crop_union']=float(((gradients[name]!=0)&~union).float().sum())
        probe=None
        if step+1 in (1,3,10,50,150,299):
            with torch.no_grad():
                candidates={'before':delta.detach().clone(),'base':update(source,delta,base_gradient),
                            'with_local':update(source,delta,base_gradient+gradients[selected]),
                            'local_only':update(source,delta,gradients[selected])}
                probe={name:evaluate_panel(models,source,value,teachers,fixed_panel) for name,value in candidates.items()}
                current_probe={name:evaluate_panel(models,source,value,teachers,panel) for name,value in candidates.items()} if step else probe.copy()
                probe['panel_definition']='step1 crop/photo/fused/directions/weights/clean-W/mask frozen for all probes; no history mutation'
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite update')
        with torch.no_grad():
            delta.copy_(update(source,delta,gradient))
            distance=sum(float(1-(m.image(source+delta)[0]*t).sum()) for m,t in zip(models,fixed))/3
        row=dict(pair_id=pair,config_id=ARM,arm=ARM,step=step+1,fingerprint=args.fingerprint,
            elapsed_seconds=previous_elapsed+time.perf_counter()-began,beta=1.,local_ot=False,raw_losses=totals,
            gradient_raw_l2={k:float(g.norm()) for k,g in gradients.items()},
            gradient_G_O_cosine=gradient_cosine(gradients['G'],gradients['O']),
            gradient_total_l2=float(gradient.norm()),linf_pixel=float(delta.detach().abs().max()),
            delta_bound_fraction=float((delta.detach().abs()>=16).float().mean()),
            fixed_distance_after=distance,forward_view_count=10,gradient_view_count=5,views=views,
            local_diagnostics=local_diagnostics,local_lambda=local_weight,finite_fixed_panel_probe=probe,
            finite_current_panel_probe=current_probe if probe is not None else None,
            extra_clean_source_forwards=15,teacher_prepare_forwards=21)
        with trace.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        if (step+1)%10==0 or step+1==args.steps:
            save_checkpoint(checkpoint_path,dict(schema='slcg-mid-pair-v1',fingerprint=args.fingerprint,
                arm=ARM,pair_id=pair,next_step=step+1,delta=delta,histories=histories,
                fixed_panel=fixed_panel,distance=distance,elapsed_seconds=row['elapsed_seconds'],
                trace_sha256=sha(trace.read_bytes()),rng_policy='photo/crop indexed by pair,step,seed2023; no stochastic encoder'))
        if step==0 or (step+1)%10==0 or step+1==args.steps:
            print(json.dumps(dict(event='step',pair=pair,config=ARM,step=step+1,distance=distance,
                                  seconds=row['elapsed_seconds'])),flush=True)
    return dict(steps=args.steps,elapsed_seconds=previous_elapsed+time.perf_counter()-began,
                adv_sha256=save_image(source+delta,directory/'adv.png'),
                checkpoint_sha256=sha(checkpoint_path.read_bytes()),checkpoint_step=args.steps,
                linf_pixel=float(delta.detach().abs().max()),final_distance=distance)


@torch.no_grad()
def evaluate_panel(models,source,delta,teachers,panel):
    from torchvision.transforms import functional as TF, InterpolationMode
    totals=dict(G=0.,O=0.,L_A2=0.,L_C=0.)
    for view in panel:
        y,x,h,w=view['box']
        image=TF.resized_crop(photo(source+delta,view['scale'],view['gains']),y,x,h,w,[224,224],InterpolationMode.BILINEAR,antialias=True)
        outputs=[m.image(image) for m in models]
        totals['G']+=float(-sum(w*(o[0]*t).sum() for w,o,t in zip(view['weights'],outputs,view['fused'])))/5
        totals['O']+=float(sum((o[0]*t).sum() for o,t in zip(outputs,view['directions']))/3)/5
        for key,metric in (('L_A2','euclidean'),('L_C','profile')):
            totals[key]+=float(sum(local_loss(o[1],q,mask,T,metric) for o,(q,mask,_),T in zip(outputs,view['assignments'],teachers))/3)/5
    return totals


def main():
    global ARM
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input-zip','caption-bank','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(range(20)))
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--molab',action='store_true')
    parser.add_argument('--allow-downloads',action='store_true')
    parser.add_argument('--config',choices=ARMS,required=True)
    parser.add_argument('--diagnostic-only',action='store_true')
    parser.add_argument('--release-gate',type=Path)
    args=parser.parse_args()
    ARM=args.config
    if args.steps>3:
        if args.release_gate is None:raise ValueError('Production requires reviewed diagnostic release gate')
        gate=json.loads(args.release_gate.read_text())
        if gate.get('production_allowed') is not True or ARM not in gate.get('allowed_configs',[]):
            raise ValueError('Production gate rejects config')
    if args.diagnostic_only and (args.steps>3 or any(p not in (0,1) for p in args.pairs)):
        raise ValueError('Diagnostic restricted to pairs0/1 steps<=3')
    if not args.molab or sys.platform!='linux' or not Path('/marimo').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Pretrained execution is restricted to MoLab')
    if args.steps<1 or not args.pairs or len(set(args.pairs))!=len(args.pairs) or any(p not in range(20) for p in args.pairs):
        raise ValueError('Invalid fixedFOAn20 subset/steps')
    rows=read_inputs(args.input_zip,args.caption_bank,args.pairs)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    root=Path(__file__).parent
    protocol=dict(schema='osrt-slcg-metric-ablation-v1',research_objective='Compare projected image-only local Euclidean versus centered-profile metric with identical full-target teacher, clean assignment and mask; preserve E1 global fusion and OSRT',
        local_protocol=dict(k=10,kmeans_seed=2023,tau=.1,mask='top50% clean-source per-current-view margin >=median; not semantic calibration',
            teacher='full target only; five target views diagnostic not bank',lambda_fixed=1.,profile_reduction='.5mean_K',euclidean_reduction='.5sum_d',no_norm_matching=True),
        input_sha256=INPUT_SHA,caption_bank_sha256=BANK_SHA,steps=args.steps,seed=2023,pair_ids=list(range(20)),
        configs=[ARM],epsilon_pixel=16,alpha_pixel=1,beta=1,momentum=0,views=10,gradient_views=5,
        local_ot=False,caption_count=1,full_forward_role='current full-photo rewards denominator for applied crop weights',source_image_clamp='historical delta-only projection; photo/encoder/save clamp',
        code_sha256={str(p.relative_to(root)).replace('\\','/'):sha(p.read_bytes()) for p in root.rglob('*.py') if '__pycache__' not in p.parts},
        model_revisions={r:s[0] for r,s in baseline().CLIP_SNAPSHOTS.items()})
    args.fingerprint=protocol['fingerprint']=sha(json.dumps(protocol,sort_keys=True).encode())
    if args.steps>3:
        from release_gate import validate_gate
        validate_gate(gate,protocol)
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
        if trace.exists() and not (directory/'checkpoint.pt').exists():trace.rename(directory/f'interrupted_{time.time_ns()}.jsonl')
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
