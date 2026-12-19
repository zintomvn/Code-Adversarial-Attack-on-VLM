"""Reproducible CPU-only evidence from saved logs; no model loading or attack runs."""
from pathlib import Path
import csv
import hashlib
import json
import math

import numpy as np

ROOT=Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/raw_results')
OLD=Path('C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201')
OUT=Path(__file__).resolve().parent
ARMS=('E7_OSRT_full_frame_gradient','E41_OSRT_crop_multi_resolution')
METRICS=('GO_cosine','GO_negative','G_over_O_norm','l1_cancellation','opposite_sign_all',
         'opposite_sign_both_nonzero','outward_blocked','bound_occupancy','actual_changed',
         'requested_nonzero','image_out_of_range','LOO_G_actual_changed','LOO_O_actual_changed',
         'raw_total_dot_G_negative','raw_total_dot_O_negative','fixed_cosine',
         'view_target_cosine','history_target_cosine','gradient_model_weight_spread','gradient_model_weight_entropy','gradient_model_weight_max',
         'loss_G','loss_O','gradient_norm_G','gradient_norm_O','outward_blocked_of_requested')


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def mean(v):return float(np.mean(v))
def ranks(x):
    x=np.asarray(x);order=np.argsort(x,kind='stable');result=np.empty(len(x),float)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        result[order[i:j]]=(i+j-1)/2;i=j
    return result
def spearman(x,y):
    x,y=ranks(x),ranks(y)
    if np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(x,y)[0,1])
def bootstrap_mean(v,n=10000):
    rng=np.random.default_rng(0);a=np.asarray(v)
    means=np.mean(a[rng.integers(0,len(a),(n,len(a)))],axis=1)
    return [float(q) for q in np.quantile(means,[.025,.975])]


def row_metrics(r):
    c=r['coordinate_diagnostics'];p=c['pairs']['G_O'];l=c['leave_one_out'];n=r['gradient_raw_l2']
    return dict(GO_cosine=r['gradient_G_O_cosine'],GO_negative=float(r['gradient_G_O_cosine']<0),
        G_over_O_norm=n['G']/n['O'] if n['O'] else 0.,l1_cancellation=p['l1_cancellation_fraction'],
        opposite_sign_all=p['opposite_sign_fraction_all'],opposite_sign_both_nonzero=p['opposite_sign_fraction_both_nonzero'],
        outward_blocked=c['outward_blocked_fraction'],bound_occupancy=c['bound_fraction_before'],
        actual_changed=c['actual_changed_fraction'],requested_nonzero=c['nonzero_requested_fraction'],
        image_out_of_range=c['image_out_of_range_fraction_before'],
        LOO_G_actual_changed=l['G']['actual_update_changed_fraction'],LOO_O_actual_changed=l['O']['actual_update_changed_fraction'],
        raw_total_dot_G_negative=float(l['G']['total_gradient_dot_component']<0),
        raw_total_dot_O_negative=float(l['O']['total_gradient_dot_component']<0),
        fixed_cosine=1-r['fixed_distance_after'],
        view_target_cosine=mean([v for view in r['views'] for v in view['crop_cosines']]),
        history_target_cosine=mean([v for view in r['views'] for v in view['full_cosines']]),
        gradient_model_weight_spread=mean([max(v['crop_weights'])-min(v['crop_weights']) for v in r['views']]),
        gradient_model_weight_entropy=mean([-sum((w/3)*math.log(max(w/3,1e-30)) for w in v['crop_weights'])/math.log(3) for v in r['views']]),
        gradient_model_weight_max=mean([max(v['crop_weights']) for v in r['views']]),
        loss_G=r['raw_losses']['G'],loss_O=r['raw_losses']['O'],gradient_norm_G=n['G'],gradient_norm_O=n['O'],
        outward_blocked_of_requested=c['outward_blocked_fraction']/c['nonzero_requested_fraction'] if c['nonzero_requested_fraction'] else 0.)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files={};per_pair=[];arm_summary={};all_scores={};phase_summaries={}
    diag_source=ROOT/'code/pixel_diagnostics.py'
    files[str(diag_source)]=hashlib.sha256(diag_source.read_bytes()).hexdigest()
    for arm in ARMS:
        ep=ROOT/'evaluation'/arm/'rows.json';files[str(ep)]=hashlib.sha256(ep.read_bytes()).hexdigest()
        evaluation=read(ep);score_by_config={}
        for row in evaluation:
            score_by_config.setdefault(row['config_id'],{}).setdefault(row['pair_id'],[]).append(row['score'])
        for config,pairs in score_by_config.items():
            assert set(pairs)==set(range(20)) and all(len(v)==3 for v in pairs.values())
            scores={p:mean(v) for p,v in pairs.items()}
            if config in all_scores:assert all_scores[config]==scores
            all_scores[config]=scores
        pairs=[]
        for pid in range(20):
            p=ROOT/'production'/arm/arm/f'{pid:04d}'/'trajectory.jsonl'
            files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
            rows=[json.loads(s) for s in p.read_text().splitlines()]
            assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
            assert all(r['pair_id']==pid and r['config_id']==arm for r in rows)
            metrics=[row_metrics(r) for r in rows]
            phases={name:{key:mean([m[key] for m in selected]) for key in METRICS}
                    for name,selected in [('all',metrics),('early_1_50',metrics[:50]),('late_201_300',metrics[200:])]}
            distances=[r['fixed_distance_after'] for r in rows]
            record=dict(arm=arm,pair_id=pid,score=all_scores[arm][pid],
                baseline_score=all_scores['LocalOT_historical'][pid],phases=phases,
                first_fixed_cosine=1-distances[0],final_fixed_cosine=1-distances[-1],
                best_fixed_cosine=1-min(distances),best_step=1+int(np.argmin(distances)),
                final_minus_best_distance=distances[-1]-min(distances),
                fixed_distance_worsens_steps_fraction=mean([b>a for a,b in zip(distances,distances[1:])]),
                final_raw_losses=rows[-1]['raw_losses'])
            record['view_metrics']={phase:[dict(index=i,scale=selected[0]['views'][i]['scale'],
                    resolution=selected[0]['views'][i]['resolution'],
                    target_cosine=mean([z for r in selected for z in r['views'][i]['crop_cosines']]),
                    history_cosine=mean([z for r in selected for z in r['views'][i]['full_cosines']]),
                    osrt_cosine=mean([z for r in selected for z in r['views'][i]['crop_osrt_cosines']]))
                    for i in range(5)] for phase,selected in [('all',rows),('late_201_300',rows[200:])]}
            per_pair.append(record);pairs.append(record)
        phase_summaries[arm]={phase:{key:mean([p['phases'][phase][key] for p in pairs]) for key in METRICS}
                              for phase in ('all','early_1_50','late_201_300')}
        scores=[p['score'] for p in pairs]
        associations={}
        for key in METRICS:
            xs=[p['phases']['late_201_300'][key] for p in pairs]
            associations[key]=spearman(xs,scores)
        arm_summary[arm]=dict(n_pairs=20,n_steps=6000,mean_caption_score=mean(scores),
            clustered_pair_bootstrap_mean_score_95CI=bootstrap_mean(scores),
            mean_final_fixed_cosine=mean([p['final_fixed_cosine'] for p in pairs]),
            mean_best_fixed_cosine=mean([p['best_fixed_cosine'] for p in pairs]),
            mean_final_minus_best_distance=mean([p['final_minus_best_distance'] for p in pairs]),
            pairs_final_distance_above_best_by_001=sum(p['final_minus_best_distance']>.01 for p in pairs),
            late_metrics_spearman_vs_pair_caption_score=associations,
            low_score_pairs=sorted([dict(pair_id=p['pair_id'],score=p['score'],final_cos=p['final_fixed_cosine'],
                                        late_GOneg=p['phases']['late_201_300']['GO_negative'],
                                        late_blocked=p['phases']['late_201_300']['outward_blocked']) for p in pairs],key=lambda p:p['score'])[:5])
        arm_summary[arm]['views']={phase:[dict(index=i,scale=pairs[0]['view_metrics'][phase][i]['scale'],
              resolution=pairs[0]['view_metrics'][phase][i]['resolution'],
              **{key:mean([p['view_metrics'][phase][i][key] for p in pairs]) for key in ('target_cosine','history_cosine','osrt_cosine')})
              for i in range(5)] for phase in ('all','late_201_300')}
    # Saved E1 scores and prior derived convergence table are context, not new raw-vector evidence.
    old_score_rows=[]
    for model in ('qwen3_vl','internvl','gpt5'):
        path=OLD/'raw_evaluation_audit/E1'/model/'rows.json';files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        old_score_rows+=read(path)
    e1={}
    for row in old_score_rows:
        if row['config_id']=='E1_OSRT_no_OT':e1.setdefault(row['pair_id'],[]).append(row['score'])
    all_scores['E1_OSRT_no_OT']={p:mean(v) for p,v in e1.items()}
    previous_csv=OLD/'convergence_analysis/convergence_pairs.csv'
    prior=list(csv.DictReader(previous_csv.open(encoding='utf-8-sig')))
    files[str(previous_csv)]=hashlib.sha256(previous_csv.read_bytes()).hexdigest()
    prior_metrics_path=OLD/'convergence_analysis/convergence_metrics.json'
    archived=read(prior_metrics_path)
    files[str(prior_metrics_path)]=hashlib.sha256(prior_metrics_path.read_bytes()).hexdigest()
    e1_archived={}
    for phase,suffix in [('all','all'),('late_201_300','phase/201_300')]:
        summary=archived['summaries']['E1_OSRT_no_OT/'+suffix]
        e1_archived[phase]={key:summary[key]['mean'] for key in ('cos_G_O','conflict_G_O','base_away_G','base_away_O','fixed_cosine','delta_bound_fraction','O_over_G')}
    e1_archived['late_view_weights']={key:archived['summaries']['E1_OSRT_no_OT/view/phase/201_300'][key]['mean'] for key in ('weight_entropy','weight_max')}
    e1_archived['all_view_metrics']={str(scale):{key:archived['summaries'][f'E1_OSRT_no_OT/view/scale{scale}'][key]['mean'] for key in ('crop_target_cosine','full_target_cosine','crop_osrt_cosine')} for scale in (.25,.5,1.,2.,4.)}
    e1_pair_context={p['pair_id']:p for p in archived['pair_results'] if p['arm']=='E1_OSRT_no_OT'}
    for p in per_pair:
        pid=p['pair_id'];p['E1_caption_score']=all_scores['E1_OSRT_no_OT'][pid]
        p['E1_final_fixed_cosine']=1-e1_pair_context[pid]['distance_final']
        p['score_minus_E1']=p['score']-p['E1_caption_score']
        p['final_fixed_cosine_minus_E1']=p['final_fixed_cosine']-p['E1_final_fixed_cosine']
    paired={}
    for arm in ARMS:
        differences=[all_scores[arm][p]-all_scores['E1_OSRT_no_OT'][p] for p in range(20)]
        paired[arm]=dict(mean_score_minus_E1=mean(differences),pair_cluster_bootstrap_95CI=bootstrap_mean(differences),
                         pair_wins=sum(x>1e-9 for x in differences),pair_ties=sum(abs(x)<=1e-9 for x in differences),
                         note='E7 is diagnostic only due known user-geometry validity issue; E41 comparison is preserved-E1 paired protocol contrast' if arm.startswith('E7_') else 'Preserved-E1 paired protocol contrast; one seed, twenty pair clusters')
    evidence=dict(schema='saved-log-evidence-v1',source_root=str(ROOT),total_trajectory_rows=12000,
        unit='20 independent FOA pair clusters per arm; metrics averaged within pair before arm summary',
        phases=phase_summaries,arms=arm_summary,per_pair=per_pair,paired_scores_vs_E1=paired,
        mean_scores={k:mean(list(v.values())) for k,v in all_scores.items()},
        prior_E1_derived_table=dict(path=str(previous_csv),columns=list(prior[0]),rows=len(prior),
            raw_log_available_locally=False),
        archived_E1_context=e1_archived,
        limitations=[
            'Raw vector g_G, g_O and projected/sign step d are not saved: g_G dot d, g_O dot d and actual component loss changes cannot be recovered.',
            'LOO actual update fraction is a same-state counterfactual pixel-update difference, not a measured difference in ASR or caption score.',
            'Actual update and LOO changed fractions are delta coordinates after Linfinity projection, before clamp(source+delta,0,255); they are not necessarily visible PNG changes and count pixel-channels rather than spatial pixels.',
            'Raw total-gradient dot component is Euclidean raw-sum geometry; its sign does not prove harm or descent under sign+box projection.',
            'E7 is a diagnostic arm with a known user-geometry validity issue; do not treat its outcome as a clean crop mechanism experiment.',
            'Baseline Local OT component gradients/LOO interventions are absent; baseline scores alone cannot measure its causal contribution.',
            'No saved per-caption embeddings, token features or held-out semantic trajectories: fusion/anisotropy mechanisms cannot be inferred from these logs.',
            'Spearman correlations use 20 pair means and are exploratory, unadjusted; 12000 steps or 60 VLM scores are not independent sample counts.'
        ],source_sha256=files)
    (OUT/'log_evidence.json').write_text(json.dumps(evidence,indent=2,allow_nan=False))
    print(json.dumps({k:evidence[k] for k in ('mean_scores','phases','paired_scores_vs_E1')},indent=2))


if __name__=='__main__':main()
