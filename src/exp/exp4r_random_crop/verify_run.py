"""Model-free artifact gate for exact historical OSRT-minus-OT arm."""
import argparse
import hashlib
import json
from pathlib import Path
from artifact_utils import require,finite_tree,rgb_png
from view_arms import ARMS,definitions
import text_centroid
from historical_base import INPUT_SHA,BANK_SHA,SCALES
from models import baseline


def verify(root,pairs,steps):
    index=json.loads((root/'attack_index.json').read_bytes())
    protocol=index['protocol'];fingerprint=protocol['fingerprint']
    require(protocol['steps']==steps,'Wrong endpoint')
    require(protocol['local_ot'] is False and protocol['caption_count']==1,'Wrong ablation')
    arm=protocol['configs'][0]
    require(arm in ARMS and protocol['configs']==[arm],'Unknown/mixed experiment')
    expected_count=1 if arm==ARMS[2] else 5
    require(protocol['gradient_views']==expected_count,'Wrong view schedule')
    require(protocol['input_sha256']==INPUT_SHA and protocol['caption_bank_sha256']==BANK_SHA,'Input/bank pins mismatch')
    require(protocol['model_revisions']=={k:v[0] for k,v in baseline().CLIP_SNAPSHOTS.items()},'Model revisions mismatch')
    require(protocol['beta']==1 and protocol['epsilon_pixel']==16 and protocol['alpha_pixel']==1,'Optimization policy drift')
    require(protocol['text_coefficient']==(1. if arm==ARMS[0] else 0.),'Text coefficient drift')
    if arm==ARMS[0]:require(protocol['five_caption_bank_sha256']==text_centroid.FG_BANK_SHA,'Centroid bank mismatch')
    runs={r['pair_id']:r for r in index['runs']}
    require(len(runs)==len(index['runs']) and set(runs)==set(pairs),'Missing or duplicate runs')
    completed=[]
    for pair,run in sorted(runs.items()):
        receipt=json.loads(Path(run['receipt_path']).read_bytes())
        require(run['config_id']==arm and receipt['config_id']==arm and receipt['pair_id']==pair,'Run/receipt arm/pair mismatch')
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
            require(row['gradient_total_l2']>0,'Inactive gradient')
            require(row['linf_pixel']<=16,'Delta exceeds perturbation bound')
            require(row['arm']==arm and row['config_id']==arm,'Arm mismatch')
            require(len(row['views'])==expected_count and row['gradient_view_count']==expected_count,'View mismatch')
            require(set(row['gradient_raw_l2'])==({'G','O','T'} if arm==ARMS[0] else {'G','O'}),'Wrong loss components')
            require(row['text_full_view_count']==(1 if arm==ARMS[0] else 0),'Full text view mismatch')
            require(row['text_coefficient']==(1. if arm==ARMS[0] else 0.),'Text weight mismatch')
            coord=row['coordinate_diagnostics']
            require(0<=coord['outward_blocked_fraction']<=coord['bound_fraction_before']+1e-6,'Invalid blocked fraction')
            require(abs(coord['norm_total']-row['gradient_total_l2'])<1e-7,'Gradient total accounting mismatch')
            require(all(abs(coord['norms'][k]-v)<1e-7 for k,v in row['gradient_raw_l2'].items()),'Gradient component accounting mismatch')
            require(set(coord['leave_one_out'])==set(row['gradient_raw_l2']),'Missing component update diagnostics')
            require(abs(row['raw_scalar_objective']-sum(row['raw_losses'].values()))<1e-6,'Scalar accounting mismatch')
            if arm==ARMS[0]:
                require(len(row['text_scores'])==3,'Missing text scores')
                require(abs(row['raw_losses']['T']-sum(1-v for v in row['text_scores'])/3)<1e-6,'Text loss formula mismatch')
                require(len(receipt['target_five_captions'])==5 and len(set(receipt['target_five_captions']))==5,'Missing actual five-caption provenance')
            else:
                require(row['raw_losses']['T']==0 and row['text_scores']==[],'Unexpected text loss')
                expected=definitions(arm)
                if arm==ARMS[1]:
                    require([v['paired_target_operator'] for v in row['views']]==expected,'Target geometry resolution changed')
                    from historical_base import historical
                    box=list(historical().crop_rectangle(pair,step-1,'adv',224,224))
                    for i,v in enumerate(row['views']):
                        op=v['operator']
                        require(op['kind']=='random_adv_crop_then_resolution' and op['box']==box and op['resolution']==expected[i]['resolution'] and op['identity'] is False,'Adversarial random crop mismatch')
                        require(op['order']==['random_resized_crop','resolution_down_up'],'Wrong crop/resolution order')
                else:
                    require([v['operator'] for v in row['views']]==expected,'Geometric operators mismatch')
                    require(all(v['paired_target_operator']==v['operator'] for v in row['views']),'Target geometry differs')
                cov=row['geometric_coverage']
                if arm!=ARMS[1]:require(cov['zero_fraction']==0,'Full-frame support missing')
                else:
                    area=box[2]*box[3]/(224*224)
                    require(cov['min']==0 and cov['max']==5 and abs(cov['mean']-5*area)<1e-6 and abs(cov['zero_fraction']-(1-area))<1e-6,'Random crop coverage mismatch')
                if arm==ARMS[3]:require(cov['min']==2 and cov['max']==2,'Nonuniform quadrant coverage')
            for name in ('G','O'):
                require(abs(row['raw_losses'][name]-sum(v['losses'][name] for v in row['views'])/expected_count)<1e-6,'Loss reduction mismatch')
            for i,view in enumerate(row['views']):
                require(abs(view['losses']['G']+sum(w*c for w,c in zip(view['gradient_weights'],view['target_cosines'])))<1e-6,'Global cosine accounting mismatch')
                require(abs(view['losses']['O']-sum(view['osrt_cosines'])/3)<1e-6,'OSRT cosine accounting mismatch')
                if arm==ARMS[0]:
                    op=view['operator'];tp=view['paired_target_operator']
                    require(op['kind']=='historical_photo_crop' and op['scale']==SCALES[i] and all(.5<=x<=1.5 for x in op['gains']),'Historical photo policy mismatch')
                    require(tp['kind']=='historical_crop','Historical target crop missing')
                    require(op['box']==row['views'][0]['operator']['box'] and tp['box']==row['views'][0]['paired_target_operator']['box'],'Historical crop consistency mismatch')
                    for box in (op['box'],tp['box']):
                        y,x,h,w=box;require(0<=y<=224-h and 0<=x<=224-w and h>0 and w>0,'Invalid crop box')
                require(abs(sum(view['gradient_weights'])-3)<1e-6,'Weight normalization drift')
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
