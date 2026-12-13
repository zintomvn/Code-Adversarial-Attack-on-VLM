"""Reproducible CPU-only aggregation; no pretrained imports or experiment runs."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import statistics as st


def mean(xs):
    xs=[x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def pearson(xs,ys):
    if len(xs)<3:return None
    a=[x-mean(xs) for x in xs];b=[y-mean(ys) for y in ys];den=(sum(x*x for x in a)*sum(y*y for y in b))**.5
    return sum(x*y for x,y in zip(a,b))/den if den else None


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,default=Path('C:/Users/Mario/Documents/ResearchReports'));ap.add_argument('--output',type=Path,default=Path('reports/cross_experiment_eda_20261202'));args=ap.parse_args()
    base=args.base;out=args.output;out.mkdir(parents=True,exist_ok=True);used={};evaluations={};records=[];curves={};coverage={}
    def read(p):
        used[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        return json.loads(p.read_text(encoding='utf-8-sig'))
    eval_roots=[('E1',base/'osrt_ablation_20261201/raw_evaluation_audit/E1'),('E2',base/'osrt_ablation_20261201/raw_evaluation_audit/E2'),('E3',base/'osrt_exp3_6_20261201/exp3_deep_analysis/raw/evaluation/E3_OSRT_text_centroid'),('E7_E41',base/'osrt_exp7_exp41_20261202/raw_results/evaluation'),('E8_E11',base/'osrt_exp8_onward_20261202/raw_results/evaluation'),('E4R_n2',base/'osrt_exp4_random_crop_20261202/downloaded_results/evaluation')]
    # Only per-model rows avoid duplicate top-level aggregate rows.
    for label,root in eval_roots:
        if not root.exists():continue
        for path in sorted(root.rglob('rows.json')):
            if path.parent.name not in ('qwen3_vl','internvl','gpt5'):continue
            rows=read(path);scorepath=path.parent/'scores.json';scores=read(scorepath) if scorepath.exists() else {}
            for row in rows:
                key=(label,row['config_id'],row['model'],int(row['pair_id']))
                identity=scores.get(row.get('score_key'),{}).get('identity',{})
                item=dict(dataset=label,arm=row['config_id'],model=row['model'],pair_id=int(row['pair_id']),score=row['score'],reference_key=row.get('reference'),reference_caption=identity.get('reference_caption'),candidate_caption=identity.get('candidate_caption'),judge_identity=identity)
                if key in evaluations and evaluations[key]!=item:raise ValueError('Contradictory evaluation identity')
                evaluations[key]=item
    by_arm={}
    for x in evaluations.values():by_arm.setdefault((x['dataset'],x['arm']),[]).append(x)
    summaries=[]
    for (dataset,arm),xs in sorted(by_arm.items()):
        for model in ('qwen3_vl','internvl','gpt5','pooled'):
            ys=[x for x in xs if model=='pooled' or x['model']==model]
            if ys:summaries.append(dict(dataset=dataset,arm=arm,model=model,n=len(ys),n_pairs=len({x['pair_id'] for x in ys}),mean_score=mean([x['score'] for x in ys]),asr_ge_05=mean([float(x['score']>=.5) for x in ys]),small_sample=len({x['pair_id'] for x in ys})<20,invalid_user_geometry=arm=='E7_OSRT_full_frame_gradient'))
    legacy_summary=base/'osrt_exp3_6_20261201/exp3_6_results_check.json'
    if legacy_summary.exists():
        for arm,value in read(legacy_summary)['summaries'].items():
            if arm not in ('E4_OSRT_multi_resolution','E5_OSRT_identity','E6_OSRT_uniform_coverage'):continue
            for g in value['groups']:
                if g['config_id']==arm:summaries.append(dict(dataset='E3_6_archived_summary',arm=arm,model=g['model'],n=g['n'],n_pairs=g['n'],mean_score=g['mean_score'],asr_ge_05=g['asr_ge_0.5'],small_sample=False,invalid_user_geometry=False,data_scope='summary_only_no_raw_caption_pairs'))
            pooled=[g for g in value.get('pooled_across_vlms',[]) if g['config_id']==arm]
            for g in pooled:summaries.append(dict(dataset='E3_6_archived_summary',arm=arm,model='pooled',n=g['n_pair_vlm_scores'],n_pairs=20,mean_score=g['mean_score'],asr_ge_05=g['asr_ge_0.5'],small_sample=False,invalid_user_geometry=False,data_scope='summary_only_no_raw_caption_pairs'))
    finite_probes=[]
    roots=[base/'osrt_exp7_exp41_20261202/raw_results/production',base/'osrt_exp8_onward_20261202/raw_results/production',base/'osrt_exp4_random_crop_20261202/downloaded_results/attack']
    for root in roots:
        for path in sorted(root.rglob('trajectory.jsonl')):
            used[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            arm=rows[0]['config_id'];pair=rows[0]['pair_id']
            if [r['step'] for r in rows]!=list(range(1,len(rows)+1)):raise ValueError('Non-contiguous trajectory')
            coverage.setdefault(arm,{'full_pairs':0,'full_rows':0,'selected_mean_steps':[]});coverage[arm]['full_pairs']+=1;coverage[arm]['full_rows']+=len(rows)
            ds=[r['fixed_distance_after'] for r in rows];last=rows[-1];item=dict(arm=arm,pair_id=pair,steps=len(rows),D1=ds[0],D_final=ds[-1],D_best=min(ds),best_step=ds.index(min(ds))+1,endpoint_regret=ds[-1]-min(ds),delta_bound_final=last.get('delta_bound_fraction'),late50_std=st.pstdev(ds[-50:]))
            for phase,a,b in [('early',1,25),('middle',26,150),('late',151,300)]:
                rs=[r for r in rows if a<=r['step']<=b]
                if not rs:continue
                for comp in ('G','O','T'):
                    item[phase+'_loss_'+comp]=mean([r['raw_losses'].get(comp) for r in rs]);item[phase+'_norm_'+comp]=mean([r['gradient_raw_l2'].get(comp) for r in rs])
                item[phase+'_GO_cos']=mean([r.get('gradient_G_O_cosine') for r in rs])
                for component in ('G','O'):
                    actual=[r['actual_step_diagnostics']['applied'][component]['cosine'] for r in rs if 'actual_step_diagnostics' in r]
                    baseline=[r['actual_step_diagnostics']['baseline'][component]['cosine'] for r in rs if 'actual_step_diagnostics' in r]
                    item[phase+'_actual_harm_'+component]=mean([float(x>1e-6) for x in actual if x is not None]);item[phase+'_baseline_harm_'+component]=mean([float(x>1e-6) for x in baseline if x is not None])
                for key in ('actual_changed_fraction','outward_blocked_fraction','image_out_of_range_fraction_before'):
                    item[phase+'_'+key]=mean([r.get('coordinate_diagnostics',{}).get(key) for r in rs])
            probes=[r for r in rows if r.get('finite_step_probe')]
            item['finite_probe_n']=len(probes)
            for r in probes:finite_probes.append(dict(arm=arm,pair_id=pair,step=r['step'],change=r['finite_step_probe']['change'],actual_dots=r['actual_step_diagnostics']['applied']))
            item['actual_harm_union_all']=mean([float(any(v['cosine'] is not None and v['cosine']>1e-6 for v in r['actual_step_diagnostics']['applied'].values())) for r in rows if 'actual_step_diagnostics' in r])
            for k in ('G','O'):
                changes=[r['finite_step_probe']['change'][k] for r in probes];item['probe_mean_change_'+k]=mean(changes);item['probe_increase_fraction_'+k]=mean([float(x>1e-5) for x in changes])
            records.append(item);curves.setdefault(arm,[]).append(ds)
    # Archived E1/E2 compact metrics have full provenance but not locally recovered raw vectors.
    p=base/'osrt_ablation_20261201/convergence_analysis/convergence_metrics.json'
    if p.exists():
        j=read(p)
        for x in j['pair_results']:
            records.append(dict(arm=x['arm'],pair_id=x['pair_id'],steps=x['steps'],D1=x['distance_step1'],D_final=x['distance_final'],D_best=x['best_distance'],best_step=x['best_step'],endpoint_regret=x['endpoint_regret'],delta_bound_final=x['delta_bound_final'],late50_std=x['late50_std'],data_scope='archived_compact_full_trajectory_metrics'))
        for arm in {x['arm'] for x in j['pair_results']}:coverage[arm]=dict(full_pairs=0,full_rows=0,archived_compact_pairs=20,archived_rows_analyzed=6000,selected_mean_steps=[1,50,100,200,300])
    p=base/'osrt_exp3_6_20261201/logic_audit_exp4_6.json'
    selected={}
    if p.exists():
        for arm,data in read(p)['arms'].items():
            selected[arm]=data['step_means'];coverage[arm]=dict(full_pairs=0,full_rows=0,selected_mean_steps=sorted(map(int,data['step_means'])),archived_compact_pairs=len(data['pairs']))
            for x in data['pairs']:records.append(dict(arm=arm,pair_id=x['pair'],steps=x.get('steps',300),D1=x['D1'],D_final=x['D300'],D_best=x['bestD'],endpoint_regret=x['D300']-x['bestD'],data_scope='selected_checkpoint_audit_only'))
    # Join same arm scores; preserve dataset provenance and do not pool E2 baseline realization.
    for r in records:
        xs=[x for x in evaluations.values() if x['arm']==r['arm'] and x['pair_id']==r['pair_id']]
        r['score_mean']=mean([x['score'] for x in xs]);r.update({'score_'+x['model']:x['score'] for x in xs})
    e1_pairs={r['pair_id']:r for r in records if r['arm']=='E1_OSRT_no_OT'}
    for r in records:
        control=e1_pairs.get(r['pair_id'])
        if control and r['score_mean'] is not None and control['score_mean'] is not None:
            r['score_change_vs_E1']=r['score_mean']-control['score_mean'];r['D_final_change_vs_E1']=r['D_final']-control['D_final']
    correlations=[]
    for arm in sorted({r['arm'] for r in records}):
        rs=[r for r in records if r['arm']==arm and r.get('score_change_vs_E1') is not None]
        correlations.append(dict(arm=arm,n_pairs=len(rs),pearson_deltaD_vs_deltaScore=pearson([r['D_final_change_vs_E1'] for r in rs],[r['score_change_vs_E1'] for r in rs]),unit='image pair; exploratory, no causal or significance claim'))
    e1={(x['model'],x['pair_id']):x for x in evaluations.values() if x['arm']=='E1_OSRT_no_OT'}
    comparisons=[]
    for (dataset,arm),xs in by_arm.items():
        if arm in ('E1_OSRT_no_OT','LocalOT_historical'):continue
        for comparator in ('E1_OSRT_no_OT','LocalOT_historical'):
            candidates=e1 if comparator=='E1_OSRT_no_OT' else {(x['model'],x['pair_id']):x for x in evaluations.values() if x['dataset']==dataset and x['arm']==comparator}
            matched=[];mismatch=0
            for x in xs:
                y=candidates.get((x['model'],x['pair_id']))
                if y is None:continue
                if not x['reference_key'] or x['reference_key']!=y['reference_key'] or not x['reference_caption'] or x['reference_caption']!=y['reference_caption']:mismatch+=1;continue
                matched.append(x['score']-y['score'])
            comparisons.append(dict(dataset=dataset,arm=arm,comparator=comparator,matched=len(matched),reference_mismatches=mismatch,mean_gain=mean(matched),wins=sum(d>1e-9 for d in matched),losses=sum(d< -1e-9 for d in matched),ties=sum(abs(d)<=1e-9 for d in matched)))
    baseline_realizations=[]
    fixed={(x['model'],x['pair_id']):x for x in evaluations.values() if x['dataset']=='E1' and x['arm']=='LocalOT_historical'}
    for dataset in sorted({x['dataset'] for x in evaluations.values()}):
        xs=[x for x in evaluations.values() if x['dataset']==dataset and x['arm']=='LocalOT_historical'];counts=dict(shared=0,reference_identical=0,candidate_identical=0,judge_identity_identical=0,score_identical=0)
        for x in xs:
            y=fixed.get((x['model'],x['pair_id']))
            if y is None:continue
            counts['shared']+=1
            counts['reference_identical']+=int(x['reference_key']==y['reference_key'] and x['reference_caption']==y['reference_caption'])
            counts['candidate_identical']+=int(x['candidate_caption']==y['candidate_caption'])
            counts['judge_identity_identical']+=int(x['judge_identity']==y['judge_identity'])
            counts['score_identical']+=int(x['score']==y['score'])
        baseline_realizations.append(dict(dataset=dataset,**counts))
    phase_summary=[]
    for arm in sorted({r['arm'] for r in records}):
        rs=[r for r in records if r['arm']==arm];keys=sorted(set().union(*(r.keys() for r in rs)))
        phase_summary.append(dict(arm=arm,n_pairs=len(rs),**{k:mean([r.get(k) for r in rs]) for k in keys if k not in ('arm','pair_id','data_scope') and any(isinstance(r.get(k),(int,float)) for r in rs)}))
    pilotpath=base/'osrt_exp8_onward_20261202/raw_results/pilot_decision.json';pilot=read(pilotpath) if pilotpath.exists() else None
    result=dict(summary=summaries,per_pair=records,phase_summary=phase_summary,pair_correlations=correlations,finite_probes=finite_probes,baseline_comparability=baseline_realizations,coverage=coverage,selected_checkpoint_means=selected,comparisons=comparisons,pilot_decision=pilot,skipped_arms={'E9':'pilot gate rejected; no scores','E10':'pilot gate rejected; no scores'},limitations=['Pre-update losses/gradients and post-update fixed distance are temporally distinct.','E7 removed ADV crop and is invalid for user crop-preserving requirement.','N=2 arms are diagnostic, not comparable 20-pair benchmark claims.','E2 baseline/reference realization can differ; only exact reference matches enter paired gains.','No hidden embeddings or causal component ablations inferred.'],input_sha256=used)
    (out/'captions_scores.json').write_text(json.dumps(list(evaluations.values()),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for filename,rows in [('experiment_summary.csv',summaries),('per_pair.csv',records)]:
        with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
    def svg_bars():
        rows=[r for r in summaries if r['model']=='pooled' and r['arm']!='LocalOT_historical'];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="'+str(45*len(rows)+35)+'">']
        for i,r in enumerate(rows):
            y=20+45*i;parts.append(f'<text x="5" y="{y+15}" font-size="12">{html.escape(r["arm"])} (n={r["n_pairs"]})</text><rect x="340" y="{y}" width="{500*r["mean_score"]}" height="24" fill="{"#b91c1c" if r["invalid_user_geometry"] else "#2563eb"}"/><text x="{350+500*r["mean_score"]}" y="{y+16}">{r["mean_score"]:.3f}</text>')
        return ''.join(parts)+'</svg>'
    (out/'scores.svg').write_text(svg_bars(),encoding='utf-8')
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 430"><rect width="1000" height="430" fill="white"/>'];colors=['#2563eb','#dc2626','#16a34a','#7c3aed','#b45309']
    for (arm,xs),color in zip(curves.items(),colors):
        length=min(map(len,xs));ys=[mean([x[i] for x in xs]) for i in range(length)];points=' '.join(f'{40+i*900/299:.2f},{380-v*450:.2f}' for i,v in enumerate(ys));parts.append(f'<polyline points="{points}" fill="none" stroke="{color}"/><text x="50" y="{20+20*list(curves).index(arm)}" fill="{color}">{html.escape(arm)}</text>')
    parts.append('</svg>');(out/'distance_curves.svg').write_text(''.join(parts),encoding='utf-8')
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><title>Cross-experiment EDA</title><style>body{max-width:1100px;margin:30px auto;font:16px/1.6 system-ui}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:6px}img{max-width:100%}</style><h1>Tổng hợp EDA thí nghiệm</h1><p>Chỉ đọc dữ liệu cũ. E7 sai yêu cầu giữ crop; n=2 ghi riêng. Không tạo phép đo model mới.</p><img src="scores.svg"><h2>Distance sau update từ trajectory đầy đủ</h2><img src="distance_curves.svg"><h2>Paired comparisons: chỉ reference khớp</h2><pre>'+html.escape(json.dumps(comparisons,indent=2))+'</pre><p><a href="metrics.json">Metrics</a> | <a href="experiment_summary.csv">Summary CSV</a> | <a href="per_pair.csv">Per-pair CSV</a></p></html>'
    narrative=out/'REPORT_vi.md'
    if narrative.exists():page=page.replace('</html>','<h2>Phân tích và đề xuất</h2><pre style="white-space:pre-wrap">'+html.escape(narrative.read_text(encoding='utf-8'))+'</pre></html>')
    (out/'REPORT_vi.html').write_text(page,encoding='utf-8')
    print(json.dumps(dict(summary_rows=len(summaries),pair_rows=len(records),raw_trajectory_rows=sum(x.get('full_rows',0) for x in coverage.values()),inputs=len(used),output=str(out))))


if __name__=='__main__':main()
