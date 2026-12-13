"""Model-free checks of Exp22 endpoint identity, logged arithmetic and image budget."""
import argparse
import hashlib
import json
from pathlib import Path
from artifact_utils import require, finite_tree, rgb_png
from local_ops import ARMS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root, pairs, steps):
    root=Path(root)
    protocol=json.loads((root/'protocol.json').read_bytes())
    index=json.loads((root/'attack_index.json').read_bytes())
    require(index['protocol']==protocol,'Index/protocol mismatch')
    payload={k:v for k,v in protocol.items() if k!='fingerprint'}
    require(hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()==protocol['fingerprint'],'Fingerprint mismatch')
    require(protocol['schema']=='osrt-slcg-metric-ablation-v1','Wrong experiment')
    require(protocol['steps']==steps and protocol['seed']==2023,'Endpoint/seed mismatch')
    require(protocol['configs'][0] in ARMS and len(protocol['configs'])==1,'Wrong arm')
    arm=protocol['configs'][0]
    require(steps==3 or (steps==300 and arm in ARMS[:2]),'Unauthorized endpoint')
    require(protocol['beta']==1 and protocol['alpha_pixel']==1 and protocol['epsilon_pixel']==16,'Optimizer changed')
    require(protocol['gradient_views']==5 and protocol['views']==10 and protocol['caption_count']==1 and protocol['local_ot'] is False,'Feature/view contract changed')
    code=Path(__file__).parent
    for name,digest in protocol['code_sha256'].items():
        require((code/name).resolve().is_relative_to(code.resolve()) and sha(code/name)==digest,'Frozen source mismatch: '+name)
    entries=index['runs']
    require(len(entries)==len(pairs) and {r['pair_id'] for r in entries}==set(pairs),'Pair coverage differs')
    checks=[]
    for entry in entries:
        pair=entry['pair_id'];folder=root/arm/f'{pair:04d}'
        receipt=json.loads((folder/'receipt.json').read_bytes())
        require(receipt['status']==entry['status']=='complete' and receipt['steps']==entry['steps']==steps,'Incomplete endpoint')
        require(receipt['fingerprint']==protocol['fingerprint'] and receipt['config_id']==entry['config_id']==arm and receipt['pair_id']==pair,'Pair identity mismatch')
        for role in ('source','target','adversarial'):
            path=Path(entry[role+'_path'])
            expected=folder/'adv.png' if role=='adversarial' else root/'clean'/role/f'{pair:04d}.png'
            require(path.resolve()==expected.resolve(),'Image path differs')
            pixels,digest=rgb_png(path)
            key='adv_sha256' if role=='adversarial' else role+'_sha256'
            require(digest==receipt[key] and receipt['saved_image_sha256'][role]==digest,'Image digest differs')
            if role=='source':source=pixels
            if role=='adversarial':require(max(abs(a-b) for a,b in zip(source,pixels))<=16,'PNG exceeds perturbation budget')
        rows=[json.loads(line) for line in (folder/'trajectory.jsonl').read_text().splitlines()]
        require(len(rows)==steps and [r['step'] for r in rows]==list(range(1,steps+1)),'Trace sequence differs')
        local='L_C' if arm==ARMS[1] else 'L_A2'
        keys={'G','O','L_A2','L_C'} if arm==ARMS[2] else {'G','O',local}
        for row in rows:
            finite_tree(row)
            require(row['fingerprint']==protocol['fingerprint'] and row['pair_id']==pair and row['config_id']==arm,'Trace identity differs')
            require(set(row['raw_losses'])==keys and set(row['gradient_raw_l2'])==keys,'Loss components differ')
            require(0<=row['linf_pixel']<=16 and row['beta']==1 and row['gradient_view_count']==5 and len(row['views'])==5,'Invalid optimizer/view accounting')
            require(row['local_lambda']==(1. if arm in ARMS[:2] else 0.),'Unexpected local coefficient')
            for diag in row['local_diagnostics'].values():
                require(diag['gradient_nonzero_outside_crop_union']==0,'Local gradient escaped crop')
                require(0<=diag['actual_update_changed_fraction']<=1,'Invalid actual update accounting')
        teacher=json.loads((folder/'local_teacher.json').read_bytes())
        require(teacher['k']==10 and teacher['seed']==2023 and len(teacher['teacher_tensor_sha256'])==3,'Wrong teacher')
        require((folder/'checkpoint.pt').is_file() and sha(folder/'checkpoint.pt')==receipt['checkpoint_sha256'] and receipt['checkpoint_step']==steps,'Checkpoint differs')
        require(entry['adv_sha256']==receipt['adv_sha256'] and abs(entry['final_distance']-rows[-1]['fixed_distance_after'])<1e-7,'Final index differs')
        checks.append(dict(pair=pair,arm=arm,steps=steps,trace_sha256=sha(folder/'trajectory.jsonl'),checkpoint_sha256=sha(folder/'checkpoint.pt'),adv_sha256=receipt['adv_sha256']))
    return dict(passed=True,status='passed',checks=checks,pairs=len(checks),steps=steps)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--pairs',type=int,nargs='+',required=True)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--summary',type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.output_dir,args.pairs,args.steps)
    args.summary.parent.mkdir(parents=True,exist_ok=True)
    args.summary.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
