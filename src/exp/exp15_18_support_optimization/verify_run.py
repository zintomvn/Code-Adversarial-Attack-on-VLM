"""Strict model-free gates for support/photo/domain ablations."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from artifact_utils import require, finite_tree, rgb_png
from attack import ARMS, historical, INPUT_SHA, BANK_SHA
from models import baseline


def geometry(boxes):
    ys=sorted({0,224,*[v for y,x,h,w in boxes for v in (y,y+h)]})
    xs=sorted({0,224,*[v for y,x,h,w in boxes for v in (x,x+w)]})
    histogram={}
    for y,yy in zip(ys,ys[1:]):
        for x,xx in zip(xs,xs[1:]):
            n=sum(top<=y<top+h and left<=x<left+w for top,left,h,w in boxes)
            histogram[n]=histogram.get(n,0)+(yy-y)*(xx-x)
    return dict(min=min(histogram),max=max(histogram),mean=sum(k*v for k,v in histogram.items())/224**2,union_fraction=1-histogram.get(0,0)/224**2)


def expected_boxes(base,step,arm):
    y,x,h,w=base
    if arm!=ARMS[0]:return [[y,x,h,w] for _ in range(5)]
    positions=((0,0),(0,224-w),(224-h,0),(224-h,224-w),((224-h)//2,(224-w)//2))
    return [[*positions[(i+step)%5],h,w] for i in range(5)]


def verify(root,pairs,steps):
    require(steps in (3,300),'Unexpected endpoint')
    index=json.loads((root/'attack_index.json').read_bytes())
    protocol=index['protocol'];fingerprint=protocol['fingerprint']
    require(protocol==json.loads((root/'protocol.json').read_bytes()),'Index protocol differs')
    serialized={k:v for k,v in protocol.items() if k!='fingerprint'}
    require(hashlib.sha256(json.dumps(serialized,sort_keys=True).encode()).hexdigest()==fingerprint,'Protocol fingerprint differs')
    require(protocol['schema']=='osrt-support-photo-domain-v1' and protocol['steps']==steps,'Wrong schema/endpoint')
    require(protocol['local_ot'] is False and protocol['caption_count']==1,'Wrong losses/captions')
    require(protocol['gradient_views']==5 and protocol['views']==10,'Wrong view schedule')
    require(len(protocol['configs'])==1 and protocol['configs'][0] in ARMS,'Wrong arm')
    arm=protocol['configs'][0]
    require(arm!=ARMS[3] or steps==3,'Parity control is smoke only')
    scales=(.5,.75,1.,1.25,1.5) if arm==ARMS[2] else (.25,.5,1.,2.,4.)
    require(protocol['photo_scales']==list(scales),'Wrong photometric scales')
    require(protocol['seed']==protocol['actual_sampler_base_seed']==historical().SEED==2023,'Sampler seed differs')
    require(protocol['input_sha256']==INPUT_SHA and protocol['caption_bank_sha256']==BANK_SHA,'Input pins changed')
    require(protocol['beta']==1 and protocol['epsilon_pixel']==16 and protocol['alpha_pixel']==1 and protocol['momentum']==0,'Optimization changed')
    require(protocol['model_revisions']=={r:s[0] for r,s in baseline().CLIP_SNAPSHOTS.items()},'Model pins changed')
    runs={r['pair_id']:r for r in index['runs']}
    require(len(runs)==len(index['runs']) and set(runs)==set(pairs),'Missing or duplicate runs')
    completed=[];sampler=historical()
    for pair,run in sorted(runs.items()):
        require(run['config_id']==arm and run['steps']==steps and run['status']=='complete','Run identity differs')
        receipt=json.loads(Path(run['receipt_path']).read_bytes())
        require(receipt['config_id']==arm and receipt['pair_id']==pair,'Receipt arm/pair mismatch')
        require(receipt['status']=='complete' and receipt['fingerprint']==fingerprint and receipt['steps']==steps,'Receipt mismatch')
        pixels={}
        for role in ('source','target','adversarial'):
            pixels[role],digest=rgb_png(run[role+'_path'])
            require(digest==receipt['saved_image_sha256'][role],'PNG checksum mismatch')
            if role!='adversarial':require(hashlib.sha256(pixels[role]).hexdigest()==receipt['input_rgb_sha256'][role],'Input RGB mismatch')
        require(receipt['adv_sha256']==run['adv_sha256']==receipt['saved_image_sha256']['adversarial'],'Adversarial checksum differs')
        bound=max(abs(a-b) for a,b in zip(pixels['source'],pixels['adversarial']))
        require(bound<=16,'PNG exceeds perturbation bound')
        rows=[json.loads(line) for line in (Path(run['receipt_path']).parent/'trajectory.jsonl').read_text().splitlines()]
        require(len(rows)==steps,'Trace length mismatch')
        for step,row in enumerate(rows,1):
            finite_tree(row)
            require(row['step']==step and row['pair_id']==pair and row['fingerprint']==fingerprint,'Trace identity mismatch')
            require(row['arm']==row['config_id']==arm and row['beta']==1 and row['local_ot'] is False,'Arm/loss drift')
            require(set(row['raw_losses'])==set(row['gradient_raw_l2'])=={'G','O'},'Unexpected loss component')
            require(row['gradient_total_l2']>0 and row['linf_pixel']<=16,'Inactive gradient or invalid delta')
            require(len(row['views'])==5 and row['gradient_view_count']==5 and row['forward_view_count']==10,'View mismatch')
            require(row['alpha_pixel']==1,'Step alpha mismatch')
            boxes=expected_boxes(sampler.crop_rectangle(pair,step-1,'adv'),step-1,arm)
            target=list(sampler.crop_rectangle(pair,step-1,'target'))
            rng=random.Random(sampler.step_seed(pair,step-1,'photo'))
            gains=[[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
            for i,view in enumerate(row['views']):
                require(view['photo_index']==i and view['source_box']==[step-1]+boxes[i],'ADV geometry changed')
                require(view['target_box']==[step-1]+target,'Target crop changed')
                require(view['scale']==scales[i] and view['gains']==gains[i],'Photo seed changed')
                require(len(view['crop_weights'])==len(view['crop_cosines'])==len(view['full_cosines'])==len(view['crop_osrt_cosines'])==3,'Model count differs')
                ratios=[a/(b+1e-8) for a,b in zip(view['crop_cosines'],view['full_cosines'])]
                ex=[math.exp(v-max(ratios)) for v in ratios]
                require(all(abs(w-3*v/sum(ex))<1e-6 for w,v in zip(view['crop_weights'],ex)),'Applied controller differs')
            require(abs(row['raw_losses']['G']+sum(sum(w*c for w,c in zip(v['crop_weights'],v['crop_cosines'])) for v in row['views'])/5)<1e-6,'Global reduction mismatch')
            require(abs(row['raw_losses']['O']-sum(sum(v['crop_osrt_cosines'])/3 for v in row['views'])/5)<1e-6,'OSRT reduction mismatch')
            diag=row['support_diagnostics']
            require(len(diag['per_view_gradient_norms'])==len(diag['view_leave_one_out_update_changed_fraction'])==5,'Missing view diagnostics')
            require(len(diag['per_view_gradient_cosines'])==10 and set(diag['actual_component_dots'])=={'G','O'},'Missing gradient diagnostics')
            require(diag['gradient_nonzero_outside_union_fraction']==0,'Gradient escaped spatial support')
            require(all(abs(diag['geometric_coverage'][k]-v)<1e-6 for k,v in geometry(boxes).items()),'Coverage accounting differs')
            if arm==ARMS[1]:require(diag['valid_input_out_of_range_fraction_before']==diag['valid_input_out_of_range_fraction_after']==0,'E16 escaped valid image domain')
        completed.append(dict(pair_id=pair,steps=steps,png_linf_pixel=bound))
    return dict(status='passed',passed=True,completed=completed,fingerprint=fingerprint,arm=arm)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--pairs',nargs='+',type=int,default=list(range(20)))
    p.add_argument('--steps',type=int,default=300);p.add_argument('--summary',type=Path,required=True)
    args=p.parse_args()
    try:result=verify(args.output_dir,args.pairs,args.steps)
    except Exception as error:result=dict(status='failed',passed=False,error=type(error).__name__+': '+str(error))
    args.summary.parent.mkdir(parents=True,exist_ok=True);args.summary.write_text(json.dumps(result,indent=2))
    print(json.dumps(result));return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
