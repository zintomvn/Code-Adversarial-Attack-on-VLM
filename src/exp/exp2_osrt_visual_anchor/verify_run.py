"""Model-free artifact gate for exact historical OSRT-minus-OT arm."""
import argparse
import hashlib
import json
from pathlib import Path
from artifact_utils import require,finite_tree,rgb_png


def verify(root,pairs,steps):
    index=json.loads((root/'attack_index.json').read_bytes())
    protocol=index['protocol'];fingerprint=protocol['fingerprint']
    require(protocol['steps']==steps,'Wrong endpoint')
    require(protocol['local_ot'] is False and protocol['caption_count']==1,'Wrong ablation')
    require(protocol['global_floor'] is False and protocol['local_floor'] is False,'Unexpected floors')
    require(protocol['fg_views']==5,'FG view mismatch')
    require(protocol['fg_caption_bank_sha256']=='77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa','FG bank pin mismatch')
    require(protocol['fg_parser']['model_version']=='3.8.0' and protocol['fg_parser']['spacy_version']=='3.8.7','Parser version drift')
    require(protocol['gradient_views']==5 and protocol['views']==10,'Wrong view schedule')
    runs={r['pair_id']:r for r in index['runs']}
    require(len(runs)==len(index['runs']) and set(runs)==set(pairs),'Missing or duplicate runs')
    completed=[]
    for pair,run in sorted(runs.items()):
        receipt=json.loads(Path(run['receipt_path']).read_bytes())
        require(receipt['status']=='complete' and receipt['fingerprint']==fingerprint and receipt['steps']==steps,'Receipt mismatch')
        audit_path=Path(run['receipt_path']).parent/'fact_audit.json'
        require(hashlib.sha256(audit_path.read_bytes()).hexdigest()==receipt['query_audit_sha256'],'Audit checksum mismatch')
        audit=json.loads(audit_path.read_bytes())
        require(len(audit['models'])==3,'Expected three calibration models')
        require(all(abs(m['self_match_loss'])<=1e-6 for m in audit['models']),'Target selfmatch failed')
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
        active_fg=0
        for step,row in enumerate(rows,1):
            finite_tree(row)
            require(row['step']==step and row['pair_id']==pair and row['fingerprint']==fingerprint,'Trace identity mismatch')
            require(row['beta']==1 and row['local_ot'] is False,'Loss ablation drift')
            require(row['gradient_total_l2']>0,'Inactive gradient')
            require(row['linf_pixel']<=16,'Delta exceeds perturbation bound')
            require(len(row['views'])==5 and row['gradient_view_count']==5 and row['forward_view_count']==10,'View mismatch')
            require(row['global_floor_present'] is False and row['local_floor_present'] is False,'Floor drift')
            require(row['fg_forward_views']==5 and len(row['fg_views'])==15,'FG branch mismatch')
            active_fg+=int(row['gradient_fg_l2']>0 and row['fg_coefficient']>0)
            require(row['gradient_fg_applied_l2']<=.5*row['gradient_raw_l2']['G']+1e-9,'FG budget exceeded')
            require(row['projection']['projected_dot_global']>=-1e-10,'Projected FG conflicts G')
            require(row['gradient_accounting_residual_l2']<=1e-8,'Gradient accounting mismatch')
            fg_sum=0.
            for fg_view in row['fg_views']:
                require(fg_view['transform']==fg_view['target_transform'],'Paired FG transforms mismatch')
                evidence=fg_view['evidence']
                require('global_floor' not in evidence and 'local_floor' not in evidence,'Unexpected floor evidence')
                reconstructed=sum(a*w for a,w in zip(evidence['anchor_distance'],evidence['fact_weights']))
                require(abs(reconstructed-fg_view['loss'])<1e-6,'Anchor scalar accounting mismatch')
                fg_sum+=fg_view['loss']/15
            require(abs(fg_sum-row['fg_loss'])<1e-6,'FG reduction mismatch')
            for view in row['views']:
                require(abs(sum(view['crop_weights'])-3)<1e-6,'Weight normalization drift')
        require(active_fg>0,'FG inactive throughout run')
        completed.append(dict(pair_id=pair,steps=steps,png_linf_pixel=bound,active_fg_steps=active_fg))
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
