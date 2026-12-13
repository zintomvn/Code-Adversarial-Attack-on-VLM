"""MDIAG01 read-only model-backed diagnostic; MoLab CUDA only."""
import argparse
import hashlib
import io
import json
import itertools
from pathlib import Path
import sys
import time
import zipfile
import torch
from core import unit,orthogonal_source
from models import load_surrogates
from ops import projected,fusion,split_global,cosine,target_ceiling

PAIRS=(0,6,10)
INPUT_SHA='3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK_SHA='37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'

def sha(data):return hashlib.sha256(data).hexdigest()

def text(model,caption):
    with torch.no_grad():
        inputs=model.tokenizer([caption],padding=True,return_tensors='pt').to(model.device)
        result=model.model.get_text_features(**inputs)
        if hasattr(result,'pooler_output'):result=result.pooler_output
        return unit(result)

def image_tensor(data,device):
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        if im.size!=(224,224) or im.mode!='RGB':raise ValueError('Expected224RGB')
        arr=np.asarray(im).copy()
    return torch.from_numpy(arr).permute(2,0,1)[None].float().to(device)

def photo(x,scale,gains):return (x*x.new_tensor(gains)[None,:,None,None]*scale).clamp(0,255)

def crop(x,box):
    from torchvision.transforms import functional as TF,InterpolationMode
    _,y,left,h,w=box
    return TF.resized_crop(x,y,left,h,w,[224,224],InterpolationMode.BILINEAR,antialias=True)

def full(models,x,targets,texts,source_features,source_texts):
    features=[m.image(x)[0] for m in models]
    fused=[fusion(i,t)[0] for i,t in zip(targets,texts)]
    D=sum(1-(a*q).sum() for a,q in zip(features,fused))/3
    metrics={key:[float((a*b).sum().detach()) for a,b in zip(features,refs)] for key,refs in
             [('target_image',targets),('target_text',texts),('source_image',source_features),('source_text',source_texts)]}
    metrics['D']=float(D.detach())
    return D,metrics

def panel(models,x,entries,texts,source_fused):
    G=x.new_zeros(());I=G.clone();T=G.clone();O=G.clone()
    for view in entries:
        features=[m.image(crop(photo(x,view['scale'],view['gains']),view['source_box']))[0] for m in models]
        g,gi,gt=split_global(features,view['target_features'],texts,view['crop_weights'])
        directions=[orthogonal_source(s,fusion(i,t)[0],epsilon=1e-4) for s,i,t in zip(source_fused,view['target_features'],texts)]
        G=G+g/5;I=I+gi/5;T=T+gt/5
        O=O+sum((a*d).sum() for a,d in zip(features,directions))/15
    return {'G':G,'G_image':I,'G_text':T,'O':O,'GO':G+O}

def run_pair(models,archive,pair,device,deadline=None):
    row=json.loads(archive.read(f'{pair:04d}/last_row.json'))
    receipt=json.loads(archive.read(f'{pair:04d}/receipt.json'))
    source,target,adv=[image_tensor(archive.read(f'{pair:04d}/{role}.png'),device) for role in ('source','target','adv')]
    if (receipt['config_id']!='E16_OSRT_feasible_pixels' or receipt['pair_id']!=pair or receipt['steps']!=300
        or row['step']!=300 or row['pair_id']!=pair or row['config_id']!=receipt['config_id']
        or row['fingerprint']!=receipt['fingerprint']):raise ValueError('Wrong E16endpoint')
    for role,name in (('source','source'),('target','target'),('adversarial','adv')):
        if sha(archive.read(f'{pair:04d}/{name}.png'))!=receipt['saved_image_sha256'][role]:raise ValueError('PNG receipt SHA mismatch')
    initial=adv-source
    if float(initial.abs().max())>16 or not torch.equal(initial,initial.round()):raise ValueError('Invalid saved delta')
    texts=[text(m,receipt['captions']['target']) for m in models]
    source_texts=[text(m,receipt['captions']['source']) for m in models]
    with torch.no_grad():
        target_features=[m.image(target)[0] for m in models]
        source_features=[m.image(source)[0] for m in models]
        source_fused=[fusion(s,t)[0] for s,t in zip(source_features,source_texts)]
        repeats=[full(models,adv,target_features,texts,source_features,source_texts)[1] for _ in range(3)]
        clean_target=full(models,target,target_features,texts,source_features,source_texts)[1]
        clean_source=full(models,source,target_features,texts,source_features,source_texts)[1]
        rho=[float((i*t).sum()) for i,t in zip(target_features,texts)]
        theory=[float(target_ceiling(torch.tensor(r,device=device))) for r in rho]
        measured=[float((i*fusion(i,t)[0]).sum()) for i,t in zip(target_features,texts)]
        entries=[]
        for v in row['views']:
            entries.append({**v,'target_features':[m.image(crop(target,v['target_box']))[0] for m in models]})
    delta=initial.detach().clone().requires_grad_(True)
    D,_=full(models,source+delta,target_features,texts,source_features,source_texts)
    losses=panel(models,source+delta,entries,texts,source_fused)
    gradients={'D':torch.autograd.grad(D,delta)[0].detach()}
    for key,loss in losses.items():gradients[key]=torch.autograd.grad(loss,delta,retain_graph=True)[0].detach()
    for key,value in {**losses,'D':D}.items():
        if not torch.isfinite(value) or not torch.isfinite(gradients[key]).all():raise FloatingPointError('Nonfinite diagnostic')
    scalar_error=float((losses['G']-losses['G_image']-losses['G_text']).abs().detach())
    gradient_error=float((gradients['G']-gradients['G_image']-gradients['G_text']).abs().max())
    if scalar_error>1e-5 or gradient_error>1e-6:raise ValueError('G split parity fails')
    baseline={k:float(v.detach()) for k,v in losses.items()};baseline['D']=float(D.detach())
    candidates=[]
    generator=torch.Generator(device='cpu').manual_seed(20261205)
    directions=[(name,gradients[name],alpha) for name in ('D','GO') for alpha in (.25,.5,1.,2.)]
    directions += [(f'random{i}',torch.randint(0,2,delta.shape,generator=generator).to(device).float()*2-1,.5) for i in range(8)]
    with torch.no_grad():
        for name,direction,alpha in directions:
            if deadline is not None and time.monotonic()>deadline:raise TimeoutError('20GPUminute diagnostic budget reached')
            candidate=projected(source,delta,direction,alpha);movement=candidate-delta
            _,measure=full(models,source+candidate,target_features,texts,source_features,source_texts)
            values=panel(models,source+candidate,entries,texts,source_fused)
            scores={k:float(v) for k,v in values.items()};scores['D']=measure['D']
            candidates.append({'direction':name,'alpha_pixel':alpha,'after':scores,'full_cosines_after':measure,
                'change':{k:scores[k]-baseline[k] for k in baseline},
                'movement_linf':float(movement.abs().max()),'movement_l1':float(movement.abs().mean()),
                'actual_dots':{k:float((g.double()*movement.double()).sum()) for k,g in gradients.items()}})
    return {'pair_id':pair,'state':'saved step300PNG; frozen row300 panel is measured at POST-update endpoint, logged losses were PRE-update',
        'gradient_reference':'visible ADV−source; integer E16 valid-box construction; no raw latent optimizer checkpoint loaded',
        'row300_pre_losses':row['raw_losses'],'endpoint_panel':baseline,'endpoint_D_logged':row['fixed_distance_after'],
        'D_repeat_metrics':repeats,'D_repeat_range':max(v['D'] for v in repeats)-min(v['D'] for v in repeats),
        'D_logged_abs_error':abs(repeats[0]['D']-row['fixed_distance_after']),
        'clean_target':clean_target,'clean_source':clean_source,'target_image_text_rho':rho,
        'clean_target_fused_cosine_formula':theory,'clean_target_fused_cosine_measured':measured,
        'target_formula_max_error':max(abs(a-b) for a,b in zip(theory,measured)),
        'G_split_scalar_error':scalar_error,'G_split_gradient_max_error':gradient_error,
        'gradient_norms':{k:float(v.norm()) for k,v in gradients.items()},
        'gradient_pair_cosines':{a+'__'+b:cosine(gradients[a],gradients[b]) for a,b in itertools.combinations(gradients,2)},
        'candidates':candidates,'caption_or_judge_calls':0,'candidate_images_saved':0}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--input-sha256',required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(PAIRS));parser.add_argument('--molab',action='store_true')
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--allow-downloads',action='store_true')
    parser.add_argument('--deadline-unix',type=float,help='Shared smoke+panel wall deadline, time.time()+1200 at firstlaunch')
    args=parser.parse_args()
    if not args.molab or sys.platform!='linux' or not Path('/marimo').is_dir() or not torch.cuda.is_available():raise RuntimeError('Model-backed execution is MoLab CUDA only')
    if sha(args.inputs.read_bytes())!=args.input_sha256 or any(p not in PAIRS for p in args.pairs):raise ValueError('Diagnostic input identity differs')
    started=time.monotonic();deadline=started+1200
    if args.deadline_unix is not None:deadline=min(deadline,started+max(0,args.deadline_unix-time.time()))
    if time.monotonic()>=deadline:raise TimeoutError('Shared diagnostic deadline reached')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).parent
    source_pins={str(p.relative_to(root)).replace('\\','/'):sha(p.read_bytes()) for p in root.rglob('*.py') if '__pycache__' not in p.parts}
    pending=[]
    for pair in args.pairs:
        output=args.output_dir/f'{pair:04d}.json'
        if output.exists():
            saved=json.loads(output.read_text())
            if saved['pair_id']!=pair or saved['input_zip_sha256']!=args.input_sha256 or saved['source_sha256']!=source_pins:
                raise ValueError('Existing diagnostic identity differs; preserve artifact')
            if saved['D_logged_abs_error']>1e-5 or saved['target_formula_max_error']>1e-5:
                raise ValueError('Existing diagnostic parity invalid')
            print(json.dumps({'pair_id':pair,'status':'reused_committed_measurement'}),flush=True)
        else:pending.append(pair)
    if not pending:return
    models=load_surrogates(args.device,args.allow_downloads)
    with zipfile.ZipFile(args.inputs) as archive:
        manifest=json.loads(archive.read('manifest.json'))
        if manifest['original_input_sha256']!=INPUT_SHA or manifest['caption_bank_sha256']!=BANK_SHA:raise ValueError('Historical pins differ')
        for name,digest in manifest['members_sha256'].items():
            if sha(archive.read(name))!=digest:raise ValueError('Input member SHA differs')
        for pair in pending:
            if time.monotonic()>deadline:raise TimeoutError('20GPUminute diagnostic budget reached')
            result=run_pair(models,archive,pair,args.device,deadline)
            if result['D_logged_abs_error']>1e-5 or result['target_formula_max_error']>1e-5:raise ValueError('Endpoint/formula parity fails')
            result['input_zip_sha256']=args.input_sha256
            result['elapsed_seconds']=time.monotonic()-started
            result['source_sha256']=source_pins
            result['shared_deadline_unix']=args.deadline_unix
            from models import baseline
            result['model_snapshot_inventory']=baseline().CLIP_SNAPSHOTS
            tmp=args.output_dir/f'{pair:04d}.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(args.output_dir/f'{pair:04d}.json')
            print(json.dumps({'pair_id':pair,'status':'complete','D_parity_error':result['D_logged_abs_error'],'seconds':result['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()
