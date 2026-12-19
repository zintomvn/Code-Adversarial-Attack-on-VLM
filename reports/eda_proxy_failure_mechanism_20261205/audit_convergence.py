"""CPU-only E16 raw convergence audit and preserved E1 compact comparison."""
from pathlib import Path
import json,hashlib,statistics as st

OUT=Path(__file__).resolve().parent
ROOT=Path('C:/Users/Mario/Documents/ResearchReports')

def avg(xs):return st.mean(list(xs))
def slope(xs):
    c=(len(xs)-1)/2
    return sum((i-c)*x for i,x in enumerate(xs))/sum((i-c)**2 for i in range(len(xs)))

def main():
    sources={}
    def read(p):
        b=p.read_bytes();sources[str(p)]=hashlib.sha256(b).hexdigest();return json.loads(b)
    oldpath=ROOT/'osrt_ablation_20261201/convergence_analysis/convergence_metrics.json'
    old=read(oldpath);e1={p['pair_id']:p for p in old['pair_results'] if p['arm']=='E1_OSRT_no_OT'}
    ev=ROOT/'osrt_exp15_18_20261203/raw_evaluation_complete/evaluation/E16_OSRT_feasible_pixels/rows.json'
    scores=read(ev)
    result=[]
    for p in sorted((ROOT/'osrt_exp15_18_20261203/raw_attack_complete/production/E16_OSRT_feasible_pixels').rglob('trajectory.jsonl')):
        raw=p.read_bytes();sources[str(p)]=hashlib.sha256(raw).hexdigest()
        rows=[json.loads(x) for x in raw.splitlines()];assert len(rows)==300
        assert [r['step'] for r in rows]==list(range(1,301))
        d=[r['fixed_distance_after'] for r in rows];pid=rows[0]['pair_id']
        item={'pair_id':pid,'D1':d[0],'D200':d[199],'D250':d[249],'D300':d[-1],
              'gain_last100':d[199]-d[-1],'gain_last50':d[249]-d[-1],
              'slope_last50':slope(d[-50:]),'slope_last100':slope(d[-100:]),
              'std_last50':st.pstdev(d[-50:]),'std_last100':st.pstdev(d[-100:]),
              'best':min(d),'best_step':d.index(min(d))+1,'regret':d[-1]-min(d),
              'D_up_fraction_last50':avg(b>a for a,b in zip(d[-50:-1],d[-49:])),
              'epsilon_bound_final':rows[-1]['delta_bound_fraction'],
              'blocked_last50':avg(r['coordinate_diagnostics']['outward_blocked_fraction'] for r in rows[-50:]),
              'visible_changed_last50':avg(r['support_diagnostics']['visible_update_changed_fraction'] for r in rows[-50:]),
              'E1_compact':e1[pid],
              'scores':{r['model']:r['score'] for r in scores if r['config_id']=='E16_OSRT_feasible_pixels' and r['pair_id']==pid}}
        item['score_mean']=avg(item['scores'].values())
        item['success_models']=sum(v>=.5 for v in item['scores'].values())
        for k in ('G','O'):
            x=[r['raw_losses'][k] for r in rows]
            item[k]={'last50_slope':slope(x[-50:]),'last50_std':st.pstdev(x[-50:]),
                     'mean201_250':avg(x[200:250]),'mean251_300':avg(x[250:300])}
        item['late_small_gain_flag_posthoc']=abs(item['gain_last50'])<=.002 and abs(item['slope_last50'])<=.00002
        result.append(item)
    artifact=Path('outputs/analysis/clip_eda_hypotheses.md');sources[str(artifact)]=hashlib.sha256(artifact.read_bytes()).hexdigest()
    out={'n_raw_E16':6000,'n_compact_E1':6000,'pairs':result,'sources_sha256':sources,
         'posthoc_flag_definition':'abs D250-D300 <=.002 AND abs OLS slope251:300 <=.00002; descriptive only',
         'means':{k:avg(p[k] for p in result) for k in ('gain_last100','gain_last50','slope_last50','slope_last100','std_last50','regret','D300','visible_changed_last50','blocked_last50')},
         'counts':{'gain_last50_positive':sum(p['gain_last50']>0 for p in result),'gain_last100_positive':sum(p['gain_last100']>0 for p in result),
                   'small_gain_flag':sum(p['late_small_gain_flag_posthoc'] for p in result),'best_after250':sum(p['best_step']>250 for p in result)}}
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'convergence_evidence.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps({'means':out['means'],'counts':out['counts']},indent=2))
    for p in result:
        if p['pair_id'] in (0,7,10,16,6,14,18):
            print(json.dumps({k:p[k] for k in ('pair_id','gain_last100','gain_last50','slope_last50','std_last50','best_step','regret','D300','scores','epsilon_bound_final','visible_changed_last50','late_small_gain_flag_posthoc')}))

if __name__=='__main__':main()
