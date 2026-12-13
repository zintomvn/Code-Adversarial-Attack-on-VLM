"""Immutable diagnostic-artifact gate; it never measures caption efficacy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from local_ops import ARMS


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    root=Path(__file__).parent
    return {str(p.relative_to(root)).replace('\\','/'):sha(p)
            for p in root.rglob('*.py') if '__pycache__' not in p.parts}


def finite(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite diagnostic')
    if isinstance(value,dict):
        for v in value.values():finite(v)
    if isinstance(value,list):
        for v in value:finite(v)


def build_gate(roots):
    if len(roots)!=4:raise ValueError('Four diagnostic arm roots required')
    from attack import INPUT_SHA,BANK_SHA
    codes=code_hashes();files={};runs={};protocols={}
    for root_value in roots:
        root=Path(root_value).resolve();protocol_path=root/'protocol.json'
        protocol=json.loads(protocol_path.read_text());arm=protocol['configs'][0]
        if arm not in ARMS or arm in runs:raise ValueError('Diagnostic arm identity missing/duplicated')
        if protocol['steps']!=3 or protocol['code_sha256']!=codes or protocol['input_sha256']!=INPUT_SHA or protocol['caption_bank_sha256']!=BANK_SHA:
            raise ValueError('Diagnostic source/input/step pins differ')
        fingerprint=protocol['fingerprint'];tohash=dict(protocol);tohash.pop('fingerprint')
        if hashlib.sha256(json.dumps(tohash,sort_keys=True).encode()).hexdigest()!=fingerprint:
            raise ValueError('Diagnostic fingerprint corrupted')
        files[str(protocol_path)]=sha(protocol_path);runs[arm]={};protocols[arm]=str(root)
        for pair in (0,1):
            folder=root/arm/f'{pair:04d}'
            receipt=json.loads((folder/'receipt.json').read_text())
            trace=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines()]
            teacher=json.loads((folder/'local_teacher.json').read_text())
            finite(trace);finite(teacher)
            if receipt['status']!='complete' or receipt['fingerprint']!=fingerprint or receipt['config_id']!=arm or receipt['pair_id']!=pair or receipt['steps']!=3:
                raise ValueError('Diagnostic completion identity differs')
            if len(trace)!=3 or [r['step'] for r in trace]!=[1,2,3] or any(r['fingerprint']!=fingerprint or r['arm']!=arm or r['pair_id']!=pair for r in trace):
                raise ValueError('Diagnostic trace identity differs')
            if sha(folder/'adv.png')!=receipt['adv_sha256'] or sha(folder/'checkpoint.pt')!=receipt['checkpoint_sha256']:
                raise ValueError('Diagnostic final checkpoint/image corrupted')
            if any(m['centered_rank']<=0 or m['centered_energy']<=1e-8 for m in teacher['models']):
                raise ValueError('Collapsed prototype geometry')
            for row in trace:
                if row['linf_pixel']>16 or row['gradient_view_count']!=5:
                    raise ValueError('Diagnostic pixel/view violation')
                for d in row['local_diagnostics'].values():
                    if d['gradient_nonzero_outside_crop_union']!=0:raise ValueError('Local gradient outside crop union')
                for view in row['views']:
                    if any(a['teacher_query_variance']<=1e-12 or a['reliable_fraction']<=0 for a in view['local_assignment']):
                        raise ValueError('Collapsed/empty clean correspondence')
            for name in ('receipt.json','trajectory.jsonl','local_teacher.json','adv.png','checkpoint.pt'):
                path=folder/name;files[str(path)]=sha(path)
            runs[arm][pair]={'rows':trace,'teacher':teacher,'png':receipt['adv_sha256']}
    influences={}
    for arm,key in ((ARMS[0],'L_A2'),(ARMS[1],'L_C')):
        influences[arm]=statistics.mean(r['local_diagnostics'][key]['actual_update_changed_fraction'] for p in (0,1) for r in runs[arm][p]['rows'])
    for pair in (0,1):
        base=runs[ARMS[2]][pair];zero=runs[ARMS[3]][pair]
        if base['png']!=zero['png']:raise ValueError('D/Z baseline-update parity failed')
        for arm in ARMS[1:]:
            if runs[arm][pair]['teacher']['teacher_tensor_sha256']!=runs[ARMS[0]][pair]['teacher']['teacher_tensor_sha256']:
                raise ValueError('Teacher differs between arms')
        for a,b in zip(runs[ARMS[0]][pair]['rows'],runs[ARMS[1]][pair]['rows']):
            for u,v in zip(a['views'],b['views']):
                for x,y in zip(u['local_assignment'],v['local_assignment']):
                    if x['teacher_query_sha256']!=y['teacher_query_sha256'] or x['reliability_mask_sha256']!=y['reliability_mask_sha256']:
                        raise ValueError('A2/C clean correspondence differs')
    allowed=[arm for arm,value in influences.items() if value>=.01]
    return {'schema':'slcg-reviewed-diagnostic-v1','production_allowed':bool(allowed),
        'allowed_configs':allowed,'code_sha256':codes,
        'input_sha256':INPUT_SHA,'caption_bank_sha256':BANK_SHA,'diagnostic_roots':protocols,
        'files_sha256':files,'mean_local_actual_update_changed':influences,
        'threshold':.01,'interpretation':'Numerical/nonzero influence gate only; not efficacy or semantic reliability',
        'reason':'individual metric arms passing fixed-lambda1 materiality may proceed; inactive arms excluded without lambda tuning'}


def validate_gate(gate,protocol):
    if gate.get('schema')!='slcg-reviewed-diagnostic-v1':raise ValueError('Unreviewed release gate schema')
    rebuilt=build_gate([gate['diagnostic_roots'][arm] for arm in ARMS])
    if gate!=rebuilt:raise ValueError('Release gate changed or diagnostic artifacts no longer match')
    if not gate['production_allowed'] or protocol['configs'][0] not in gate['allowed_configs']:
        raise ValueError('Diagnostic influence gate rejected production')
    if protocol['code_sha256']!=gate['code_sha256']:raise ValueError('Code differs from diagnostic gate')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--diagnostic-roots',nargs=4,type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    gate=build_gate(args.diagnostic_roots);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(gate,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'production_allowed':gate['production_allowed'],'influence':gate['mean_local_actual_update_changed'],'reason':gate['reason']}))
