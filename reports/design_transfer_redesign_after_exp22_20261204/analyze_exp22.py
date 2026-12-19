"""Saved-artifact Exp22 audit; standard library only, no models or network."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as st

BASE=Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp22_slcg_20261204/raw_results')
E1=Path('C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201/raw_evaluation_audit/E1')
OUT=Path(__file__).resolve().parent
ARM='E22A2_OSRT_projected_euclidean'
MODELS=('qwen3_vl','internvl','gpt5')


def avg(xs):
    xs=[x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def slope(xs):
    n=len(xs);middle=(n-1)/2
    return sum((i-middle)*x for i,x in enumerate(xs))/sum((i-middle)**2 for i in range(n))


def finite(tree):
    if isinstance(tree,float):assert math.isfinite(tree)
    elif isinstance(tree,dict):
        for v in tree.values():finite(v)
    elif isinstance(tree,list):
        for v in tree:finite(v)


def main():
    OUT.mkdir(parents=True,exist_ok=True);sources={}
    def read(path):
        raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    ev=BASE/'evaluation'/ARM
    data={};comparisons={}
    for model in MODELS:
        rows=read(ev/model/'rows.json');caps=read(ev/model/'captions.json')
        old=read(E1/model/'rows.json');oldcaps=read(E1/model/'captions.json')
        own={r['pair_id']:r for r in rows if r['config_id']==ARM}
        baseline={r['pair_id']:r for r in rows if r['config_id']=='LocalOT_historical'}
        control={r['pair_id']:r for r in old if r['config_id']=='E1_OSRT_no_OT'}
        assert len(own)==len(baseline)==len(control)==20
        data[model]={}
        for p in range(20):
            a,b,c=own[p],baseline[p],control[p]
            assert a['reference']==b['reference']==c['reference']
            assert caps[a['reference']]['caption']==oldcaps[c['reference']]['caption']
            data[model][p]={'score':a['score'],'baseline':b['score'],'E1':c['score'],
                'target_caption':caps[a['reference']]['caption'],'candidate_caption':caps[a['candidate']]['caption'],
                'baseline_caption':caps[b['candidate']]['caption'],'E1_caption':oldcaps[c['candidate']]['caption']}
    pairs=[];allrows=[];probes=[];teachers=[]
    for path in sorted((BASE/'production'/ARM).rglob('trajectory.jsonl')):
        raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest()
        rows=[json.loads(x) for x in raw.splitlines()];finite(rows)
        assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
        p=rows[0]['pair_id'];assert all(r['pair_id']==p and r['arm']==ARM for r in rows)
        teacher=read(path.parent/'local_teacher.json');teachers.append(teacher)
        D=[r['fixed_distance_after'] for r in rows]
        item={'pair_id':p,'D1':D[0],'D300':D[-1],'D_best':min(D),'best_step':D.index(min(D))+1,
              'regret':D[-1]-min(D),'late50_D_std':st.pstdev(D[-50:]),'late50_D_slope':slope(D[-50:]),
              'raw_epsilon_bound_final':rows[-1]['delta_bound_fraction'],
              'local_norm_ratio_mean':avg(r['local_diagnostics']['L_A2']['local_over_base_norm'] for r in rows),
              'local_update_changed_mean':avg(r['local_diagnostics']['L_A2']['actual_update_changed_fraction'] for r in rows),
              'base_local_cos_mean':avg(r['local_diagnostics']['L_A2']['base_local_cosine'] for r in rows),
              'scores':{m:data[m][p] for m in MODELS},'score_mean':avg(data[m][p]['score'] for m in MODELS)}
        for model in MODELS:
            for name in ('score','baseline','E1'):
                item[model+'_'+name]=data[model][p][name]
        for k in ('G','O','L_A2'):
            xs=[r['raw_losses'][k] for r in rows]
            item.update({k+'_first':xs[0],k+'_last':xs[-1],k+'_slope_all':slope(xs),k+'_slope_last50':slope(xs[-50:])})
        pp=[]
        for row in rows:
            probe=row['finite_current_panel_probe']
            if probe:
                pp.append({'pair_id':p,'step':row['step'],
                    'before_vs_training_max_difference':max(abs(probe['before'][k]-row['raw_losses'][k]) for k in ('G','O','L_A2')),
                    'with_minus_base':{k:probe['with_local'][k]-probe['base'][k] for k in ('G','O','L_A2')},
                    'with_minus_before':{k:probe['with_local'][k]-probe['before'][k] for k in ('G','O','L_A2')},
                    'base_minus_before':{k:probe['base'][k]-probe['before'][k] for k in ('G','O','L_A2')}})
        item['finite_probe_count']=len(pp)
        item['probe_local_extra_gain']=avg(x['with_minus_base']['L_A2'] for x in pp)
        item['probe_G_extra_change']=avg(x['with_minus_base']['G'] for x in pp)
        item['probe_O_extra_change']=avg(x['with_minus_base']['O'] for x in pp)
        probes.extend(pp);pairs.append(item);allrows.extend(rows)
    assert len(pairs)==20 and len(allrows)==6000 and len(probes)==120
    for comparator in ('baseline','E1'):
        groups={}
        for m in MODELS:
            rows=[{'pair_id':p,**data[m][p],'difference':data[m][p]['score']-data[m][p][comparator]} for p in range(20)]
            groups[m]={'mean':avg(r['score'] for r in rows),'comparator_mean':avg(r[comparator] for r in rows),
                'ASR_count':sum(r['score']>=.5 for r in rows),'comparator_ASR_count':sum(r[comparator]>=.5 for r in rows),
                'wins':sum(r['difference']>1e-9 for r in rows),'ties':sum(abs(r['difference'])<=1e-9 for r in rows),
                'losses':sum(r['difference']< -1e-9 for r in rows),
                'ASR_gains':[r['pair_id'] for r in rows if r['score']>=.5>r[comparator]],
                'ASR_regressions':[r['pair_id'] for r in rows if r['score']<.5<=r[comparator]],
                'largest_regressions':sorted(rows,key=lambda r:r['difference'])[:3]}
        diffs=[avg(data[m][p]['score']-data[m][p][comparator] for m in MODELS) for p in range(20)]
        rng=random.Random(20261204);samples=sorted(st.mean(rng.choices(diffs,k=20)) for _ in range(10000))
        comparisons[comparator]={'models':groups,'mean_difference':avg(diffs),'paired_cluster_bootstrap_95_ci':[samples[249],samples[9749]]}
    phases={}
    for name,a,b in [('early1_25',1,25),('middle26_150',26,150),('late151_300',151,300),('last50',251,300)]:
        rr=[r for r in allrows if a<=r['step']<=b];assign=[x for r in rr for v in r['views'] for x in v['local_assignment']]
        dd=[r['local_diagnostics']['L_A2'] for r in rr]
        phases[name]={'rows':len(rr),'G':avg(r['raw_losses']['G'] for r in rr),'O':avg(r['raw_losses']['O'] for r in rr),
            'L':avg(r['raw_losses']['L_A2'] for r in rr),'D_after':avg(r['fixed_distance_after'] for r in rr),
            'norms':{k:avg(r['gradient_raw_l2'][k] for r in rr) for k in ('G','O','L_A2')},
            'local_over_base_norm':avg(x['local_over_base_norm'] for x in dd),
            'base_local_cos':avg(x['base_local_cosine'] for x in dd),'G_local_cos':avg(x['G_local_cosine'] for x in dd),
            'O_local_cos':avg(x['O_local_cosine'] for x in dd),'base_local_negative_fraction':avg(x['base_local_cosine']<0 for x in dd),
            'update_changed':avg(x['actual_update_changed_fraction'] for x in dd),
            'update_difference_l1':avg(x['actual_update_difference_l1'] for x in dd),
            'visible_candidate_changed':avg(x['visible_candidate_changed_fraction'] for x in dd),
            'epsilon_bound':avg(r['delta_bound_fraction'] for r in rr),
            'candidate_base_ascent_fraction':avg(x['candidate_base_dot']>1e-9 for x in dd),
            'candidate_local_ascent_fraction':avg(x['candidate_local_dot']>1e-9 for x in dd),
            'teacher':{k:avg(x[k] for x in assign) for k in ('entropy_mean','margin_mean','reliable_fraction','assigned_prototype_count','teacher_query_variance','teacher_norm_mean')}}
    finite_stats={k:{'mean_with_minus_base':avg(x['with_minus_base'][k] for x in probes),
        'with_better_than_base_count':sum(x['with_minus_base'][k]<-1e-7 for x in probes),
        'with_worse_than_base_count':sum(x['with_minus_base'][k]>1e-7 for x in probes),
        'actual_with_worse_than_before_count':sum(x['with_minus_before'][k]>1e-7 for x in probes),
        'base_worse_than_before_count':sum(x['base_minus_before'][k]>1e-7 for x in probes)} for k in ('G','O','L_A2')}
    manifest=read(BASE/'MANIFEST.json')
    covered=0
    for name,digest in sources.items():
        path=Path(name)
        if path.is_relative_to(BASE) and path.name!='MANIFEST.json':
            member=path.relative_to(BASE).as_posix()
            assert manifest[member]==digest
            covered+=1
    out={'rows':6000,'export_manifest_members_verified':covered,'pairs':pairs,'phases':phases,'probes':probes,'finite_stats_n120':finite_stats,'comparisons':comparisons,
         'teacher_metadata':teachers,'sources_sha256':sources,'finite_before_training_max_error':max(x['before_vs_training_max_difference'] for x in probes),
         'gradient_outside_union_max':max(r['local_diagnostics']['L_A2']['gradient_nonzero_outside_crop_union'] for r in allrows)}
    (OUT/'exp22_metrics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    keys=[k for k,v in pairs[0].items() if k!='scores']
    with (OUT/'per_pair_metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows({k:p[k] for k in keys} for p in pairs)
    print(json.dumps({'phases':phases,'finite':finite_stats,'comparisons':{c:{k:v for k,v in x.items() if k!='models'} for c,x in comparisons.items()},'max_error':out['finite_before_training_max_error']},indent=2))


if __name__=='__main__':main()
