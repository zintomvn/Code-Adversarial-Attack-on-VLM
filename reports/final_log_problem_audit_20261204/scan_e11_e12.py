"""Fresh CPU audit of every included E11/E12/E12C raw record, no model imports."""
from pathlib import Path
import hashlib
import json
import math
import statistics as st

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent


def finite(value,path='root'):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite '+path)
    if isinstance(value,dict):
        for key,item in value.items():finite(item,path+'.'+key)
    elif isinstance(value,list):
        for index,item in enumerate(value):finite(item,path+f'[{index}]')


def main():
    results={};proof=[]
    for label in('E11','E12','E12C'):
        metric_path=ROOT/'reports/per_experiment_diagnostics_20261204'/f'{label}_metrics.json'
        metric=json.loads(metric_path.read_bytes());arm=metric['arm'];allrows=[];pairs=[];sha_checks=[]
        for source in metric['sources']:
            path=Path(source['path']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==source['sha256'],str(path)
            sha_checks.append(dict(path=str(path),sha256=digest,matched=True))
            if path.name!='trajectory.jsonl':continue
            rows=[json.loads(line)for line in path.read_bytes().splitlines()]
            assert len(rows)==300 and[r['step']for r in rows]==list(range(1,301))
            pair=rows[0]['pair_id'];assert all(r['pair_id']==pair and r['config_id']==arm and r['arm']==arm for r in rows)
            assert len({r['fingerprint']for r in rows})==1
            for row in rows:
                finite(row);assert row['beta']==1 and row['local_ot']is False and row['linf_pixel']<=16
                assert len(row['views'])==5 and row['gradient_view_count']==5 and row['forward_view_count']==10
            allrows.extend(rows);pairs.append(pair)
        assert len(allrows)==6000 and set(pairs)==set(range(20))
        raw_negative=sum(r['gradient_G_O_cosine']<0 for r in allrows)
        dots=[];probes=[];raw_negative_both_descent=0
        for row in allrows:
            actual=row['actual_step_diagnostics']['applied']if label=='E11'else(row['shadow_calibration']['actual_dots']if row.get('shadow_calibration')else None)
            if actual:
                harmful=any(actual[k]['cosine']is not None and actual[k]['cosine']>1e-6 for k in('G','O'))
                dots.append(dict(pair_id=row['pair_id'],step=row['step'],harm_union=harmful,G=actual['G'],O=actual['O']))
                if row['gradient_G_O_cosine']<0 and all(actual[k]['cosine']is not None and actual[k]['cosine']<=0 for k in('G','O')):raw_negative_both_descent+=1
            if row.get('finite_step_probe'):
                probe=row['finite_step_probe'];change=probe.get('actual_change',probe.get('change'))
                probes.append(dict(pair_id=row['pair_id'],step=row['step'],change=change))
        failure=[p for p in metric['pairs']if p.get('outcome_group')=='any_failure']
        success=[p for p in metric['pairs']if p.get('outcome_group')=='all3_success']
        result=dict(arm=arm,raw_rows=len(allrows),complete_pairs=len(pairs),steps_per_pair=300,
            sha_source_checks=len(sha_checks),all_source_sha_match=True,all_records_finite=True,
            contiguous_steps_and_identity=True,source_checks=sha_checks,
            raw_negative_GO_count=raw_negative,raw_negative_GO_fraction=raw_negative/6000,
            actual_dot_observed_steps=len(dots),actual_dot_harm_union=sum(d['harm_union']for d in dots),
            actual_dot_harm_definition='cos(g_component,applied_step)>1e-6, nonzero norms; first-order only',
            raw_negative_but_applied_descent_for_both_observed_count=raw_negative_both_descent,
            actual_dot_scope='all6000steps'if label=='E11'else'five sparse steps per pair,100total; never extrapolate to all6000',
            finite_probe_count=len(probes),finite_probe_increase_gt_1e_minus5={k:sum(p['change'][k]>1e-5 for p in probes)for k in probes[0]['change']},
            finite_probe_cases_with_increase=[p for p in probes if any(v>1e-5 for v in p['change'].values())],
            outcomes=dict(AvgSim=metric['means']['score'],E1_AvgSim=metric['means']['e1_score'],
                per_model=metric['per_model'],pair_wins=metric['paired_score_wins'],pair_ties=metric['paired_score_ties'],pair_losses=metric['paired_score_losses'],
                all3_success_n=len(success),any_failure_n=len(failure),failure_pairs=[p['pair_id']for p in failure]),
            convergence={k:metric['means'][k]for k in('D1','D50','D150','D300','D_best','regret','best_step','t50','t90','late_D_std','late_D_slope','last50_gain')},
            late_gradient_pixel=metric['phases']['last50'],
            final_cosines={k:metric['means'][k]for k in('image_cos_final','text_cos_final','source_cos_final')},
            outcome_group_contrasts=metric['outcome_groups'],caption_failure_regression_cases=metric['cases'],
            missing=['Full embedding vectors/covariance/eigenvalues/hubness are absent: anisotropy/dimensional collapse cannot be measured.',
                'Per-pixel gradient vectors and temporal gradient directions are absent: no claim about pixel direction stability.',
                'Per-view clamp masks and per-view gradient attribution are absent for these arms.',
                'E12/E12C actual component dots are sparse, not all-step attribution.',
                'E1 matched comparison provides saved endpoint captions and compact convergence metrics, not same-state counterfactual replay.'])
        results[label]=result;proof.append(dict(group=label,rows=6000,pairs=20,all_finite=True,source_sha_match=True))
    OUT.mkdir(parents=True,exist_ok=True)
    output=dict(schema='fresh-raw-log-audit-e11-e12-v1',total_rows=18000,total_pair_runs=60,all_records_scanned=True,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),groups=results,scan_proof=proof,
        exclusions='No600-step arms, invalid geometry runs or n2 pilots read by this audit.')
    (OUT/'group_e11_e12.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:{f:v[f]for f in('raw_rows','sha_source_checks','raw_negative_GO_fraction','actual_dot_observed_steps','actual_dot_harm_union','raw_negative_but_applied_descent_for_both_observed_count','finite_probe_increase_gt_1e_minus5')}for k,v in results.items()},indent=2))


if __name__=='__main__':main()
