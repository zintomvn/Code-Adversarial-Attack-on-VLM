"""Independent CPU analysis of completed E11 logs and saved E1/E8 references."""
from pathlib import Path
import hashlib
import json
import statistics as st

ROOT=Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp8_onward_20261202/raw_results')
OLD=Path('C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201')
OUT=Path(__file__).resolve().parent
MODELS=('qwen3_vl','internvl','gpt5')


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def avg(x):return st.fmean(x)
def harm(row,k):
    c=row['actual_step_diagnostics']['applied'][k]['cosine']
    return c is not None and c>1e-6


def phase_summary(rows):
    coord=[r['coordinate_diagnostics'] for r in rows]
    return dict(n_steps=len(rows),fixed_distance=avg(r['fixed_distance_after'] for r in rows),
        raw_GO_cosine=avg(r['gradient_G_O_cosine'] for r in rows),
        raw_GO_negative_fraction=avg(r['gradient_G_O_cosine']<0 for r in rows),
        actual_step_harm_fraction={k:avg(harm(r,k) for r in rows) for k in ('G','O')},
        actual_step_union_harm_fraction=avg(any(harm(r,k) for k in ('G','O')) for r in rows),
        step_l1_mean=avg(r['actual_step_diagnostics']['actual_step_l1'] for r in rows),
        outward_blocked_fraction=avg(c['outward_blocked_fraction'] for c in coord),
        bound_occupancy=avg(c['bound_fraction_before'] for c in coord),
        delta_changed_fraction=avg(c['actual_changed_fraction'] for c in coord),
        image_out_of_range_fraction=avg(c['image_out_of_range_fraction_before'] for c in coord),
        component_gradient_norm={k:avg(r['gradient_raw_l2'][k] for r in rows) for k in ('G','O')},
        losses={k:avg(r['raw_losses'][k] for r in rows) for k in ('G','O')},
        embedding_cosines={key:[avg(r[key][i] for r in rows) for i in range(3)] for key in (
            'post_full_image_target_cosines','post_full_image_text_cosines','post_full_image_source_cosines')})


def main():
    files={};pairs=[];allrows=[];e8={}
    def pinned(p):
        files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return read(p)
    score1={};score11={}
    for m in MODELS:
        rows=pinned(OLD/'raw_evaluation_audit/E1'/m/'rows.json')
        score1[m]={r['pair_id']:r['score'] for r in rows if r['config_id']=='E1_OSRT_no_OT'}
        rows=pinned(ROOT/'evaluation/E11_OSRT_half_step'/m/'rows.json')
        score11[m]={r['pair_id']:r['score'] for r in rows if r['config_id']=='E11_OSRT_half_step'}
    archived=pinned(OLD/'convergence_analysis/convergence_metrics.json')
    e1pairs={r['pair_id']:r for r in archived['pair_results'] if r['arm']=='E1_OSRT_no_OT'}
    for pid in range(20):
        p=ROOT/'production/E11_OSRT_half_step/E11_OSRT_half_step'/f'{pid:04d}'/'trajectory.jsonl'
        files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        rows=[json.loads(s) for s in p.read_text().splitlines()]
        assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
        assert all(r['pair_id']==pid and r['arm']=='E11_OSRT_half_step' for r in rows)
        assert all(r['actual_step_diagnostics']['converged'] and not r['actual_step_diagnostics']['fallback_zero'] for r in rows)
        assert max(r['applied_delta_linf'] for r in rows)<=.5
        ds=[r['fixed_distance_after'] for r in rows]
        scores={m:dict(E11=score11[m][pid],E1=score1[m][pid],difference=score11[m][pid]-score1[m][pid]) for m in MODELS}
        pairs.append(dict(pair_id=pid,score_by_model=scores,
            pooled_score_E11=avg(v['E11'] for v in scores.values()),
            pooled_score_E1=avg(v['E1'] for v in scores.values()),
            pooled_score_difference=avg(v['difference'] for v in scores.values()),
            E11_final_distance=ds[-1],E1_final_distance=e1pairs[pid]['distance_final'],
            E11_distance_difference_vs_E1=ds[-1]-e1pairs[pid]['distance_final'],
            best_distance=min(ds),best_step=ds.index(min(ds))+1,final_regret=ds[-1]-min(ds),
            distance_reduction_after150=ds[149]-ds[-1],late=phase_summary(rows[200:]),
            final_embedding_cosines={key:rows[-1][key] for key in ('post_full_image_target_cosines','post_full_image_text_cosines','post_full_image_source_cosines')}))
        allrows+=rows
    assert len(allrows)==6000
    phases={name:phase_summary([r for r in allrows if lo<=r['step']<=hi]) for name,lo,hi in (
        ('early_1_50',1,50),('middle_101_200',101,200),('late_201_300',201,300),('all',1,300))}
    probes=[dict(pair_id=r['pair_id'],step=r['step'],actual_harm={k:harm(r,k) for k in ('G','O')},
                 change=r['finite_step_probe']['change']) for r in allrows if r['finite_step_probe']]
    assert len(probes)==100
    probe_summary=dict(n=100,increases_gt_1e_5={k:sum(p['change'][k]>1e-5 for p in probes) for k in ('G','O')},
        mean_changes={k:avg(p['change'][k] for p in probes) for k in ('G','O')},
        increasing_cases=[p for p in probes if any(p['change'][k]>1e-5 for k in ('G','O'))],
        actual_harm_and_same_component_increases=[p for p in probes if any(p['actual_harm'][k] and p['change'][k]>1e-5 for k in ('G','O'))])
    for pid in (0,1):
        p=ROOT/'production/E8_OSRT_actual_step_audit/E8_OSRT_actual_step_audit'/f'{pid:04d}'/'trajectory.jsonl'
        files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();rows=[json.loads(s) for s in p.read_text().splitlines()]
        e8[pid]=dict(rows=300,distances={str(s):rows[s-1]['fixed_distance_after'] for s in (1,50,100,150,200,300)},
                    phases={name:phase_summary([r for r in rows if lo<=r['step']<=hi]) for name,lo,hi in (('all',1,300),('late_201_300',201,300))})
    e1curve={str(s):avg(p[key] for p in e1pairs.values()) for s,key in ((1,'distance_step1'),(50,'distance_step50'),(100,'distance_step100'),(200,'distance_step200'),(300,'distance_final'))}
    result=dict(status='passed_independent_saved_log_audit',source_rows_E11=6000,n_pair_clusters=20,source_rows_E8=600,
        E11_mean_distance_by_step={str(s):avg(r['fixed_distance_after'] for r in allrows if r['step']==s) for s in (1,50,100,150,200,300)},
        archived_E1_mean_distance_by_step=e1curve,
        E1_step150=dict(available_exact=False,bin141_150_mean=archived['summaries']['E1_OSRT_no_OT/bin/14']['fixed_distance']['mean'],note='Bin is not exact step150; E1 raw trajectories absent from this local package'),
        phases=phases,finite_step_probe_summary=probe_summary,E8_same_two_pairs=e8,
        pair_outcomes=dict(proxy_distance_higher_than_E1=sum(p['E11_distance_difference_vs_E1']>0 for p in pairs),
            caption_mean_lower_than_E1=sum(p['pooled_score_difference']<0 for p in pairs),
            mean_final_regret=avg(p['final_regret'] for p in pairs),
            mean_distance_reduction_after150=avg(p['distance_reduction_after150'] for p in pairs)),
        model_score_changes={m:dict(E11=avg(score11[m].values()),E1=avg(score1[m].values()),mean_difference=avg(score11[m][p]-score1[m][p] for p in range(20)),
            wins=sum(score11[m][p]>score1[m][p] for p in range(20)),ties=sum(score11[m][p]==score1[m][p] for p in range(20)),losses=sum(score11[m][p]<score1[m][p] for p in range(20))) for m in MODELS},
        largest_caption_regressions=sorted(pairs,key=lambda p:p['pooled_score_difference'])[:5],per_pair=pairs,
        limitations=['Alpha0.5 and alpha1 share300iterations and Linfinity16 but nominal step-length budgets differ150vs300; comparable movement budget needs an unrun controlled follow-up.',
            'Saved scalar cosine diagnostics describe projections on fixed image/text/source references; they do not identify embedding covariance, anisotropy or full feature geometry.',
            'Lower proxy at300 with continued gains is consistent with slower/insufficient optimization, but no600step alpha0.5 intervention exists to establish this causes caption regression.',
            'Actual gradient directional derivative is first-order local; finite probe is the executed step on frozen sampled views, not a held-out semantic measure.',
            'Coordinate changes count pixel-channels in delta after Linfinity projection before rendered image clamp; out-of-range does not quantify visible pixel update.',
            'E8n2 is a paired diagnostic, not20pair performance estimate. E1 curve is archived analysis rather than newly inspected raw logs.'],source_sha256=files)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'independent_e11_review.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('E11_mean_distance_by_step','archived_E1_mean_distance_by_step','pair_outcomes','finite_step_probe_summary','model_score_changes')},indent=2))


if __name__=='__main__':main()
