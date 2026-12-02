"""Independent standard-library validation of FGV2 smoke/production artifacts."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from artifact_utils import close, finite_tree, require, rgb_png

ARMS = ('FGV2_anchor',)
FULL_SCALES = (.85,.95,1.,1.05,1.15)
CROP_SCALES = (.25,.5,1.,2.,4.)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_audit(path, expected_sha, pair):
    require(digest(path)==expected_sha,'Fact audit checksum mismatch')
    audit=json.loads(Path(path).read_text(encoding='utf-8'))
    finite_tree(audit,'fact_audit')
    require(audit['pair_id']==pair,'Fact audit pair mismatch')
    queries=audit['queries']
    require(0<len(queries)<=18,'Expected1..18 actual queries')
    ids=[q['query_id'] for q in queries]
    require(len(set(ids))==len(ids),'Duplicate query IDs')
    close(sum(q['base_weight'] for q in queries),1.,'Query weights not normalized')
    families={q['family'] for q in queries}
    for family in families:
        selected=[q for q in queries if q['family']==family]
        require(len(selected)<=6,'Query family exceeds six-query cap')
        close(sum(q['base_weight'] for q in selected),1/len(families),'Family base weights not balanced')
    for query in queries:
        require(query['family'] in ('full','entity','relation'),'Unknown query family')
        require(query['base_weight']>0,'Nonpositive query weight')
        require(bool(query['mentions']),'Query provenance missing')
        for mention in query['mentions']:
            caption=audit['captions']['target'][mention['caption_index']]
            text=caption[mention['start']:mention['end']]
            require(text==mention['text'], 'Query provenance span/text mismatch')
            require(re.findall(r'[a-z0-9]+',text.lower())==re.findall(r'[a-z0-9]+',query['text'].lower()),
                    'Deduplicated query differs from provenance')
    require(audit['negative_queries']==[],'Unexpected negative ranking queries')
    require(len(audit['target_calibration'])==3,'Expected3 target calibrations')
    self_losses=[]
    for calibration in audit['target_calibration']:
        require(calibration['query_ids']==ids,'Target calibration query mapping differs')
        require('text_selection_attention' in calibration and 'attention' in calibration,
                'Text selection and visual reference attention must be distinct logged fields')
        check=calibration.get('self_match')
        require(isinstance(check,dict),'Clean target self-match diagnostics missing')
        for name in ('loss','anchor_distance_max','global_floor_max','local_floor_max'):
            require(abs(check[name])<=1e-6,'Clean target self-match not zero: '+name)
        self_losses.append(check['loss'])
    return {'query_ids':ids,'query_count':len(queries),
            'families':sorted({q['family'] for q in queries}),
            'max_self_match_loss':max(abs(x) for x in self_losses)}


def check_step(row,pair,step,fingerprint,audit_sha,query_count):
    finite_tree(row)
    require((row['arm'],row['config_id'],row['pair_id'],row['step'])==
            ('FGV2_anchor','FGV2_anchor',pair,step),'Wrong arm/pair/step')
    require(row['fingerprint']==fingerprint,'Trajectory fingerprint mismatch')
    require(row['query_audit_sha256']==audit_sha,'Trajectory query audit mismatch')
    require(row['beta']==1.,'OSRT coefficient must remain1')
    require((row['global_view_count'],row['fg_view_count'])==(10,5),'Incorrect view denominators')
    views=row['views']
    require(len(views)==10 and {(v['photo_index'],v['spatial_index']) for v in views}==
            {(p,s) for p in range(5) for s in range(2)},'Wrong10-view coverage')
    require(sum(v['identity'] for v in views)==1,'Expected exact identity anchor')
    rebuilt=dict(G=0.,O=0.,FG=0.)
    operations=[]
    for view in views:
        photo,spatial=view['photo_index'],view['spatial_index']
        close(sum(view['surrogate_weights']),3.,'Surrogate weights must sum3')
        require(len(view['components_by_surrogate'])==3,'Expected3 surrogate components')
        if spatial==0:
            require(view['source_box']==[0,0,224,224],'Full-frame spatial box mismatch')
            require(view['scale']==FULL_SCALES[photo] and not view['sit'],'Invalid mild full-frame view')
            paired=view['paired_target_transform']
            require(paired is not None,'Paired clean target transform missing')
            require((paired['scale'],paired['gains'],paired['transform'],paired['identity'])==
                    (view['scale'],view['gains'],view['full_transform'],view['identity']),
                    'Adv and target full-frame transformation parameters differ')
            if view['identity']:
                require(photo==2 and view['gains']==[1.,1.,1.] and not view['full_transform'],
                        'Identity transformed')
            else:
                require(all(.95<=gain<=1.05 for gain in view['gains']),'Full-frame gain outside mild band')
                transform=view['full_transform']
                operations.append(transform['operation'])
        else:
            require(view['scale']==CROP_SCALES[photo],'Crop photometric scale mismatch')
            require(view['paired_target_transform'] is None,'Unexpected targetFG crop view')
            require(len(view['sit'])==9,'Expected9 SIT blocks')
            for key in ('source_box','target_box'):
                top,left,height,width=view[key]
                require(0<=top<=224-height and 0<=left<=224-width,'Invalid broad crop coordinates')
                require(.48<=height*width/(224*224)<=.92,'Broad crop area outside configured band')
        for key in ('clipped_low_fraction','clipped_high_fraction'):
            require(0<=view[key]<=1,'Invalid clipping fraction')
        for weight,component in zip(view['surrogate_weights'],view['components_by_surrogate']):
            require(set(component['losses'])==({'G','O','FG'} if spatial==0 else {'G','O'}),
                    'Fine-grained loss included in crop or missing from full view')
            for key,value in component['losses'].items():
                factor=weight/10 if key=='G' else 1/30 if key=='O' else 1/15
                rebuilt[key]+=factor*value
            if spatial==0:
                evidence=component['evidence']
                for key in ('query_losses','fact_weights','anchor_distance','global_floor','local_floor'):
                    require(len(evidence[key])==query_count,'Query evidence mapping/length mismatch')
                close(sum(evidence['fact_weights']),1.,'Fact weights not normalized')
                close(component['losses']['FG'],sum(a*b for a,b in
                      zip(evidence['query_losses'],evidence['fact_weights'])),'Query FG loss mismatch')
                for q,anchor,global_floor,local_floor in zip(evidence['query_losses'],
                        evidence['anchor_distance'],evidence['global_floor'],evidence['local_floor']):
                    close(q,anchor+.5*global_floor+.5*local_floor,'Anchor/floor loss accounting mismatch')
    require(sorted(operations)==['blur','gamma','noise','resize'],'Missing full-frame transform')
    coefficient=row['fg_coefficient']
    require(0<=coefficient<=10,'FG coefficient exceeds bounds')
    for key in rebuilt:
        close(row['raw_losses'][key],rebuilt[key],'Per-view averaging mismatch '+key)
        close(row['weighted_losses'][key],rebuilt[key]*(coefficient if key=='FG' else 1.),
              'Weighted component mismatch '+key)
    close(row['total_loss'],sum(row['weighted_losses'].values()),'Total scalar loss mismatch')
    close(row['raw_weighted_scalar_objective'],row['total_loss'],'Raw scalar objective mismatch')
    norms=row['gradient_raw_l2']
    projected_norm=row['gradient_projected_fg_l2']
    require(all(value>=0 for value in norms.values()) and projected_norm>=0,'Negative gradient norm')
    for key in ('G','O'):
        close(row['gradient_weighted_l2'][key],norms[key],'Global/OSRT gradient rescaled')
    close(row['gradient_weighted_l2']['FG'],coefficient*projected_norm,'Actual FG norm mismatch')
    require(row['gradient_weighted_l2']['FG']<=.5*norms['G']+1e-8,'FG instantaneous norm budget exceeded')
    balance=row['balance']
    expected=0. if balance['inactive_near_zero'] else min(10.,balance['raw'],balance['instant_cap'])
    close(coefficient,expected,'Applied coefficient differs from controller')
    projection=row['projection']
    require(projection['projected_dot_global']>=-1e-6*max(1.,norms['G']*projected_norm),
            'Projected FG still conflicts with global')
    require(row['total_loss_gradient_is_update_gradient']==(not projection['conflict']),
            'Raw-objective/update-gradient distinction incorrect')
    expected_squared=(norms['G']**2+norms['O']**2+(coefficient*projected_norm)**2+
        2*row['gradient_pairs']['G_O']['dot']+2*coefficient*projection['projected_dot_global']+
        2*coefficient*projected_norm*norms['O']*row['gradient_projected_fg_osrt_cosine'])
    require(math.isclose(row['gradient_total_l2']**2,expected_squared,rel_tol=2e-4,abs_tol=1e-8),
            'Actual update gradient norm inconsistent with unchanged OSRT and projectedFG')
    require(row['gradient_accounting_residual_l2']<=1e-6*max(1.,row['gradient_total_l2']),
            'Actual gradient vector accounting mismatch')
    require(row['gradient_total_l2']>0,'Total update gradient inactive')
    require(0<=row['linf_pixel']<=16+1e-6,'Delta exceeds budget')
    for key in ('gradient_nonzero_pixel_fraction','delta_bound_fraction'):
        require(0<=row[key]<=1,'Invalid fraction '+key)
    for key in ('sign_changed_fraction','projected_changed_fraction'):
        require(0<=row['counterfactual_fg'][key]<=1,'Invalid FG counterfactual fraction')
    return {'active_fg':coefficient>0 and projected_norm>1e-12,
            'changed_fraction':row['counterfactual_fg']['projected_changed_fraction']}


def verify(root,pairs,arms,steps):
    require(set(arms)==set(ARMS),'Only flagshipFGV2_anchor can be verified')
    index_path=Path(root)/'attack_index.json'
    if not index_path.exists():
        return {'status':'pending','passed':False,'errors':[],'pending':['attack_index.json missing'],'completed_runs':[]}
    index=json.loads(index_path.read_text(encoding='utf-8'))
    protocol=index['protocol']
    require(protocol.get('fingerprint') and protocol.get('steps')==steps,'Index identity/endpoint mismatch')
    require(protocol.get('views')==10 and protocol.get('fg_views')==5 and protocol.get('beta')==1,
            'Wrong protocol views orOSRTbeta')
    expected={(arm,pair) for arm in arms for pair in pairs}
    runs={}
    for run in index['runs']:
        key=run['config_id'],run['pair_id']
        require(key in expected and key not in runs,'Unexpected or duplicate index run')
        runs[key]=run
    errors,pending,completed=[],[],[]
    for arm,pair in sorted(expected):
        key=f'{arm}/{pair:04d}'
        run=runs.get((arm,pair))
        if not run or run.get('status')!='complete':
            pending.append(key)
            continue
        try:
            receipt_path=Path(run['receipt_path'])
            receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
            require((receipt.get('status'),receipt.get('config_id'),receipt.get('pair_id'),
                     receipt.get('steps'),receipt.get('fingerprint'))==
                    ('complete',arm,pair,steps,protocol['fingerprint']),'Receipt endpoint/identity mismatch')
            audit_sha=receipt['query_audit_sha256']
            audit=check_audit(receipt_path.parent/'fact_audit.json',audit_sha,pair)
            rgb,hashes={},{}
            for role in ('source','target','adversarial'):
                rgb[role],hashes[role]=rgb_png(run[f'{role}_path'])
                require(hashes[role]==receipt['saved_image_sha256'][role],'Saved PNG checksum mismatch')
                if role in ('source','target'):
                    require(hashlib.sha256(rgb[role]).hexdigest()==receipt['input_rgb_sha256'][role],
                            'Clean image RGB provenance mismatch')
            require(hashes['adversarial']==receipt['adv_sha256'],'Adversarial receipt checksum mismatch')
            linf=max(abs(a-b) for a,b in zip(rgb['source'],rgb['adversarial']))
            require(linf<=16,'Saved PNG exceeds16/255')
            rows=[json.loads(line) for line in (receipt_path.parent/'trajectory.jsonl').read_text(encoding='utf-8').splitlines()
                  if line.strip()]
            require(len(rows)==steps,'Missing/extra trajectory steps')
            checked=[check_step(row,pair,i+1,protocol['fingerprint'],audit_sha,audit['query_count'])
                     for i,row in enumerate(rows)]
            active=sum(c['active_fg'] for c in checked)
            require(active>0,'FG is inactive throughout this run')
            completed.append({'arm':arm,'pair_id':pair,'steps':steps,'png_linf_pixel':linf,
                'active_fg_steps':active,'mean_fg_projected_changed_fraction':
                    sum(c['changed_fraction'] for c in checked)/len(checked),**audit})
        except (ValueError,KeyError,OSError,TypeError) as error:
            errors.append({'run':key,'error':f'{type(error).__name__}: {error}'})
    return {'status':'failed' if errors else 'pending' if pending else 'passed','passed':not errors and not pending,
            'expected_runs':len(expected),'verified_run_count':len(completed),'expected_steps_per_run':steps,
            'fingerprint':protocol['fingerprint'],'errors':errors,'pending':pending,'completed_runs':completed}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(range(20)))
    parser.add_argument('--config-ids',nargs='+',choices=ARMS,default=list(ARMS))
    parser.add_argument('--steps',type=int,default=300)
    parser.add_argument('--summary',type=Path)
    args=parser.parse_args()
    try:
        require(args.steps>0 and len(set(args.pairs))==len(args.pairs),'Invalid endpoint/pair IDs')
        result=verify(args.output_dir,args.pairs,args.config_ids,args.steps)
    except (ValueError,KeyError,OSError,TypeError) as error:
        result={'status':'failed','passed':False,'errors':[f'{type(error).__name__}: {error}'],'pending':[]}
    encoded=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.summary:
        args.summary.parent.mkdir(parents=True,exist_ok=True)
        args.summary.write_text(encoded,encoding='utf-8')
    print(encoded)
    return 0 if result['status']=='passed' and result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
