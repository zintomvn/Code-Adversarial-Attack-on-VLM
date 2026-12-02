"""Model-free artifact gate for exact historical OSRT-minus-OT arm."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from artifact_utils import require,finite_tree,rgb_png
from attack import ARMS,RESOLUTIONS,SCALES,historical,INPUT_SHA,BANK_SHA
from models import baseline


def verify(root,pairs,steps):
    index=json.loads((root/'attack_index.json').read_bytes())
    protocol=index['protocol'];fingerprint=protocol['fingerprint']
    require(protocol['steps']==steps,'Wrong endpoint')
    require(protocol['local_ot'] is False and protocol['caption_count']==1,'Wrong ablation')
    require(protocol['gradient_views']==5 and protocol['views']==10,'Wrong view schedule')
    require(len(protocol['configs'])==1 and protocol['configs'][0] in ARMS,'Wrong arm')
    arm=protocol['configs'][0]
    require(protocol['input_sha256']==INPUT_SHA and protocol['caption_bank_sha256']==BANK_SHA,'Input pins changed')
    require(protocol['beta']==1 and protocol['epsilon_pixel']==16 and protocol['alpha_pixel']==1,'Optimization changed')
    require(protocol['model_revisions']=={r:s[0] for r,s in baseline().CLIP_SNAPSHOTS.items()},'Model pins changed')
    runs={r['pair_id']:r for r in index['runs']}
    require(len(runs)==len(index['runs']) and set(runs)==set(pairs),'Missing or duplicate runs')
    completed=[]
    for pair,run in sorted(runs.items()):
        require(run['config_id']==arm,'Run arm mismatch')
        receipt=json.loads(Path(run['receipt_path']).read_bytes())
        require(receipt['config_id']==arm and receipt['pair_id']==pair,'Receipt arm/pair mismatch')
        require(receipt['status']=='complete' and receipt['fingerprint']==fingerprint and receipt['steps']==steps,'Receipt mismatch')
        pixels={}
        for role in ('source','target','adversarial'):
            pixels[role],digest=rgb_png(run[role+'_path'])
            require(digest==receipt['saved_image_sha256'][role],'PNG checksum mismatch')
            if role!='adversarial':
                require(hashlib.sha256(pixels[role]).hexdigest()==receipt['input_rgb_sha256'][role],'InputRGB mismatch')
        bound=max(abs(a-b) for a,b in zip(pixels['source'],pixels['adversarial']))
        require(bound<=16,'PNG exceeds perturbation bound')
        trace=Path(run['receipt_path']).parent/'trajectory.jsonl'
        rows=[json.loads(line) for line in trace.read_text().splitlines()]
        require(len(rows)==steps,'Trace length mismatch')
        for step,row in enumerate(rows,1):
            finite_tree(row)
            require(row['step']==step and row['pair_id']==pair and row['fingerprint']==fingerprint,'Trace identity mismatch')
            require(row['beta']==1 and row['local_ot'] is False,'Loss ablation drift')
            require(set(row['raw_losses'])=={'G','O'} and set(row['gradient_raw_l2'])=={'G','O'},'Unexpected loss component')
            require(row['gradient_total_l2']>0,'Inactive gradient')
            require(row['linf_pixel']<=16,'Delta exceeds perturbation bound')
            require(len(row['views'])==5 and row['gradient_view_count']==5 and row['forward_view_count']==10,'View mismatch')
            require(row['arm']==arm and row['config_id']==arm,'Arm mismatch')
            expected_target=list(historical().crop_rectangle(pair,step-1,'target',224,224))
            expected_adv=[0,0,224,224] if arm==ARMS[0] else list(historical().crop_rectangle(pair,step-1,'adv',224,224))
            rng=random.Random(historical().step_seed(pair,step-1,'photo'))
            expected_gains=[[rng.uniform(.5,1.5) for _ in range(3)] for _ in range(5)]
            for index,view in enumerate(row['views']):
                require(view['gains']==expected_gains[index],'Photometric seed changed')
                require(view['source_box']==[step-1]+expected_adv,'ADV geometry changed')
                require(view['target_box']==[step-1]+expected_target,'Target crop changed')
                require(view['resolution']==(224 if arm==ARMS[0] else RESOLUTIONS[index]),'Resolution mismatch')
                require(view['operator_order']==(['brightness_rgb','full_frame'] if arm==ARMS[0] else ['brightness_rgb','random_resized_crop','resolution_down_up']),'Operator order changed')
                require(view['target_operator']=='historical_target_crop_only','Target transformed')
                require(view['scale']==SCALES[index] and all(.5<=x<=1.5 for x in view['gains']),'Photometric changed')
                require(abs(sum(view['full_weights'])-3)<1e-6,'Full weights changed')
                require(abs(sum(view['crop_weights'])-3)<1e-6,'Weight normalization drift')
            require(abs(row['raw_losses']['G']+sum(sum(w*c for w,c in zip(v['crop_weights'],v['crop_cosines'])) for v in row['views'])/5)<1e-6,'Global reduction mismatch')
            require(abs(row['raw_losses']['O']-sum(sum(v['crop_osrt_cosines'])/3 for v in row['views'])/5)<1e-6,'OSRT reduction mismatch')
        completed.append(dict(pair_id=pair,steps=steps,png_linf_pixel=bound))
    return dict(status='passed',passed=True,completed=completed,fingerprint=fingerprint)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--pairs',nargs='+',type=int,default=list(range(20)))
    p.add_argument('--steps',type=int,default=300);p.add_argument('--summary',type=Path,required=True)
    args=p.parse_args()
    try:result=verify(args.output_dir,args.pairs,args.steps)
    except Exception as error:result=dict(status='failed',passed=False,error=type(error).__name__+': '+str(error))
    args.summary.parent.mkdir(parents=True,exist_ok=True)
    args.summary.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
