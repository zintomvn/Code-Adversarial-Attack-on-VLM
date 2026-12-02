"""Offline Exp3 diagnostics from complete existing trajectories; standard library only."""
import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import statistics as st

ARM = 'E3_OSRT_text_centroid'
PHASES = {'early': (1, 25), 'middle': (26, 150), 'late': (151, 300)}


def mean(values):
    values = [x for x in values if x is not None]
    return st.mean(values) if values else None


def ratio(a, b):
    return a / b if b > 1e-30 else None


def derive(row):
    c = row['coordinate_diagnostics']; n = c['norms']; p = c['pairs']
    go, gt, ot = [p[k]['dot'] for k in ('G_O', 'G_T', 'O_T')]
    b = math.sqrt(max(0., n['G']**2 + n['O']**2 + 2*go))
    bt = gt + ot
    v = row['views']
    out = dict(G=row['raw_losses']['G'], O=row['raw_losses']['O'], T=row['raw_losses']['T'],
               norm_G=n['G'], norm_O=n['O'], norm_T=n['T'], norm_B=b,
               T_over_G=ratio(n['T'], n['G']), T_over_B=ratio(n['T'], b),
               cos_G_T=p['G_T']['cosine'], cos_O_T=p['O_T']['cosine'],
               cos_B_T=ratio(bt, b*n['T']),
               pre_text_cos=1-row['raw_losses']['T'], post_fused_cos=1-row['fixed_distance_after'],
               post_distance=row['fixed_distance_after'],
               blocked=c['outward_blocked_fraction'], bound=c['bound_fraction_before'],
               actual_changed=c['actual_changed_fraction'],
               T_leave_actual_changed=c['leave_one_out']['T']['actual_update_changed_fraction'],
               T_leave_sign_changed=c['leave_one_out']['T']['sign_changed_fraction'],
               T_leave_update_l1=c['leave_one_out']['T']['actual_update_difference_l1_mean'],
               coverage_zero=row['geometric_coverage']['zero_fraction'],
               view_target_cos=mean([mean(x['target_cosines']) for x in v]),
               view_weighted_target_cos=mean([sum(w*s for w,s in zip(x['gradient_weights'],x['target_cosines']))/3 for x in v]))
    for k in ('G_T', 'O_T', 'G_O'):
        out[k+'_opposite_all']=p[k]['opposite_sign_fraction_all']
        out[k+'_opposite_active']=p[k]['opposite_sign_fraction_both_nonzero']
        out[k+'_l1_cancellation']=p[k]['l1_cancellation_fraction']
    for k in ('G', 'O', 'T'):
        # Positive dot => -g_total is a local descent direction for this component
        # under infinitesimal plain GD; NOT the actual sign/clipped movement.
        out['plain_GD_dot_total_'+k]=c['leave_one_out'][k]['total_gradient_dot_component']
    out['plain_GD_dot_total_B']=out['plain_GD_dot_total_G']+out['plain_GD_dot_total_O']
    return out


def aggregate(rows):
    out={k:mean([r[k] for r in rows]) for k in rows[0]}
    for k in ('cos_G_T', 'cos_O_T', 'cos_B_T', 'plain_GD_dot_total_G', 'plain_GD_dot_total_O', 'plain_GD_dot_total_T', 'plain_GD_dot_total_B'):
        xs=[r[k] for r in rows if r[k] is not None]
        out[k+'_negative_fraction']=mean([float(x<0) for x in xs])
    return out


def pearson(x,y):
    if len(x)<3:return None
    mx,my=mean(x),mean(y);a=[v-mx for v in x];b=[v-my for v in y]
    return ratio(sum(u*v for u,v in zip(a,b)), math.sqrt(sum(u*u for u in a)*sum(v*v for v in b)))


def svg_curve(curves):
    colors=['#2563eb','#dc2626','#16a34a'];parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 290"><rect width="900" height="290" fill="white"/>']
    for (name,values),color in zip(curves.items(),colors):
        points=' '.join(f'{40+i*820/299:.2f},{245-v*195:.2f}' for i,v in enumerate(values))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
        parts.append(f'<text x="50" y="{20+list(curves).index(name)*18}" fill="{color}">{html.escape(name)}</text>')
    parts.append('<text x="40" y="280">Step 1</text><text x="795" y="280">Step 300</text></svg>')
    return ''.join(parts)


def render_report(output, pairs):
    path=output/'REPORT_vi.md'
    if not path.exists():return
    blocks=[]
    for block in path.read_text(encoding='utf-8').split('\n\n'):
        if block.startswith('# '):blocks.append('<h1>'+html.escape(block[2:])+'</h1>')
        elif block.startswith('## '):blocks.append('<h2>'+html.escape(block[3:])+'</h2>')
        else:blocks.append('<p>'+html.escape(block).replace('\n','<br>')+'</p>')
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [f"{p['pair_id']:04d}",f"{p['D300']:.5f}",f"{p['bestD']:.5f}",f"{p['caption_score_mean']:.3f}" if p['caption_score_mean'] is not None else 'missing',f"{p['baseline_score_mean']:.3f}" if p['baseline_score_mean'] is not None else 'missing'])+'</tr>' for p in pairs)
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Exp3 diagnostics</title><style>body{max-width:1080px;margin:35px auto;padding:0 24px;font:16px/1.65 system-ui;color:#17233b;background:#fafbfd}h1,h2{color:#163966}table{border-collapse:collapse;width:100%;background:white}td,th{padding:7px 12px;border:1px solid #cbd5e1;text-align:right}a{color:#165cc5}</style>'+''.join(blocks)+'<h2>20-pair comparison</h2><table><tr><th>Pair</th><th>D300</th><th>bestD</th><th>Exp3 score</th><th>Baseline</th></tr>'+rows+'</table><p><a href="metrics_partial.json">Metrics</a> | <a href="per_pair.csv">Per-pair CSV</a> | <a href="captions_scores.csv">Caption CSV</a> | <a href="input_manifest.json">Provenance</a></p></html>'
    (output/'REPORT_vi.html').write_text(page,encoding='utf-8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--partial',action='store_true');ap.add_argument('--audit-root',type=Path);args=ap.parse_args()
    trajectories={};used=[]
    for path in sorted(args.raw.rglob('trajectory.jsonl')):
        rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows or rows[0].get('config_id')!=ARM:continue
        pair=rows[0]['pair_id']
        if pair in trajectories:raise ValueError(f'Duplicate pair {pair}')
        if len(rows)!=300 or [r['step'] for r in rows]!=list(range(1,301)):raise ValueError(f'Incomplete pair {pair}')
        if any(r['pair_id']!=pair or r['config_id']!=ARM for r in rows):raise ValueError('Mixed identity')
        trajectories[pair]=rows;used.append(path)
    if set(trajectories)!=set(range(20)):
        if args.partial and args.audit_root:
            partial_report(args, trajectories, used)
            return
        raise ValueError(f'Require exact pairs 0..19; found {sorted(trajectories)}')
    scores={};captions=[]
    for path in sorted(args.raw.rglob('scores.json')):
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict):continue
        for saved in value.values():
            identity=saved.get('identity',{});model=identity.get('caption_model') or identity.get('model') or path.parent.name
            if identity.get('config_id')==ARM and 'pair_id' in identity:
                key=(int(identity['pair_id']),model)
                item=dict(pair_id=key[0],model=model,score=saved['score'],reference_caption=identity.get('reference_caption'),candidate_caption=identity.get('candidate_caption'))
                if key in scores and scores[key]!=item:raise ValueError('Contradictory caption score')
                scores[key]=item
        used.append(path)
    # rows.json can provide score identity when cache schema stores it elsewhere.
    for path in sorted(args.raw.rglob('rows.json')):
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,list):continue
        for row in value:
            if row.get('config_id')==ARM and 'model' in row and 'score' in row:
                key=(int(row['pair_id']),row['model'])
                if key in scores and scores[key]['score']!=row['score']:raise ValueError('Contradictory row score')
                scores.setdefault(key,dict(pair_id=key[0],model=key[1],score=row['score']))
        used.append(path)
    pairs=[];step_metrics={pair:[derive(r) for r in rows] for pair,rows in trajectories.items()}
    for pair,rows in sorted(trajectories.items()):
        metrics=step_metrics[pair];dist=[r['post_distance'] for r in metrics];best=min(dist);idx=dist.index(best)+1
        item=dict(pair_id=pair,first_distance=dist[0],final_distance=dist[-1],best_distance=best,best_step=idx,
                  final_minus_best=dist[-1]-best,last50_distance_std=st.pstdev(dist[-50:]),
                  last50_step_abs_change=mean([abs(b-a) for a,b in zip(dist[-50:-1],dist[-49:])]),
                  last50_worsening_fraction=mean([float(b>a) for a,b in zip(dist[-50:-1],dist[-49:])]))
        # Step k=2..299: text row k+1 minus k and distance row k minus k-1
        # both describe the same actual update delta(k-1) -> delta(k).
        aligned=[(metrics[k]['pre_text_cos']-metrics[k-1]['pre_text_cos'],
                  dist[k-1]-dist[k-2]) for k in range(2,300)]
        item['aligned_updates_n']=len(aligned)
        item['aligned_text_improves_distance_worsens_fraction']=mean([float(t>0 and d>0) for t,d in aligned])
        item['aligned_text_improves_fraction']=mean([float(t>0) for t,d in aligned])
        item['aligned_text_improves_distance_worsens_conditional']=mean([float(d>0) for t,d in aligned if t>0])
        item['aligned_delta_text_vs_delta_distance_pearson']=pearson([t for t,d in aligned],[d for t,d in aligned])
        for phase,(a,b) in PHASES.items():
            item.update({phase+'_'+k:v for k,v in aggregate(metrics[a-1:b]).items()})
        own=[v for (p,_),v in scores.items() if p==pair]
        item['caption_score_mean']=mean([v['score'] for v in own])
        for v in own:item['score_'+v['model']]=v['score']
        pairs.append(item)
    correlations={}
    for key in ('late_cos_B_T','late_T_over_B','late_T_leave_actual_changed','late_blocked','final_distance','final_minus_best','late_pre_text_cos','late_post_fused_cos'):
        valid=[p for p in pairs if p.get(key) is not None and p['caption_score_mean'] is not None]
        correlations[key]=dict(n_pairs=len(valid),pearson=pearson([p[key] for p in valid],[p['caption_score_mean'] for p in valid]),unit='pair; exploratory association, not causal')
    curves={k:[mean([step_metrics[p][i][k] for p in range(20)]) for i in range(300)] for k in step_metrics[0][0]}
    result=dict(arm=ARM,n_pairs=20,n_rows=6000,phases=PHASES,phase_summary={phase:{k:mean([p[phase+'_'+k] for p in pairs]) for k in aggregate(step_metrics[0][:25])} for phase in PHASES},pairs=pairs,curves=curves,caption_scores=list(scores.values()),correlations=correlations,
                alignment='Losses, text cosine, views and gradients: pre-update delta(step-1). Fixed distance/fused cosine: post-update delta(step).',
                limitations=['No raw gradient vectors, VLM hidden embeddings, or new model measurements.','Plain-GD dot sign is not actual sign/projected update attribution.','Scalar log cannot prove embedding collapse, anisotropy, semantic loss or local minimum.','20 image pairs are independent units; 6000 steps are not independent samples.'])
    args.output.mkdir(parents=True,exist_ok=True)
    def write(name,value): (args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write('metrics.json',result)
    write('input_manifest.json',dict(files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(set(used))],trajectory_pairs=20,trajectory_rows=6000,analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    with (args.output/'per_pair.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=sorted(set().union(*(p.keys() for p in pairs)));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(pairs)
    with (args.output/'captions_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=sorted(set().union(*(p.keys() for p in scores.values()))) if scores else ['pair_id','model','score'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(scores.values())
    (args.output/'curves.svg').write_text(svg_curve({k:curves[k] for k in ('pre_text_cos','post_fused_cos','view_target_cos')}),encoding='utf-8')
    # The interpreted report is authored after inspecting these exact computed outputs.
    print(json.dumps(dict(status='complete',pairs=20,rows=6000,caption_scores=len(scores),output=str(args.output))))


def partial_report(args, trajectories, used):
    """Audit-selected observations never become invented phase/full-trajectory data."""
    root=args.audit_root
    audit_path=root/'logic_audit_exp4_6.json';endpoint_path=root/'first_production_endpoint_audit.json'
    observation_path=root/'checkpoint_session_observation.json';result_path=root/'exp3_6_results_check.json'
    audit=json.loads(audit_path.read_text(encoding='utf-8'))['arms'][ARM]
    endpoint=json.loads(endpoint_path.read_text(encoding='utf-8'))['last_row']
    observation=json.loads(observation_path.read_text(encoding='utf-8'))
    active=[x for x in observation['progress']['active'] if x['arm']==ARM]
    selected=audit['step_means'];points=[]
    for step,row in sorted(selected.items(),key=lambda x:int(x[0])):
        n=row['gradnorm'];points.append(dict(step=int(step),distance_post=row['distance'],text_cos_pre=1-row['losses']['T'],
            fused_cos_post=1-row['distance'],G=row['losses']['G'],O=row['losses']['O'],T=row['losses']['T'],
            norm_G=n['G'],norm_O=n['O'],norm_T=n['T'],ratio_of_mean_norms_T_G=ratio(n['T'],n['G']),
            cos_G_O=row['G_O_cos'],blocked=row['blocked'],bound=row['bound'],view_target_cos=row['target_cos']))
    scores={}
    for p in sorted(args.raw.rglob('scores.json')):
        value=json.loads(p.read_text(encoding='utf-8'))
        if not isinstance(value,dict):continue
        for v in value.values():
            i=v.get('identity',{});model=i.get('caption_model') or i.get('model') or p.parent.name
            if i.get('config_id')==ARM and 'pair_id' in i:
                key=(int(i['pair_id']),model)
                item=dict(pair_id=key[0],model=model,score=v['score'],reference_caption=i.get('reference_caption'),candidate_caption=i.get('candidate_caption'))
                if key in scores and item!=scores[key]:raise ValueError('Contradictory score')
                scores[key]=item
        used.append(p)
    baseline_scores={}
    for p in sorted(args.raw.rglob('rows.json')):
        value=json.loads(p.read_text(encoding='utf-8'))
        cache_path=p.parent/'scores.json'
        cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
        if isinstance(value,list):
            for v in value:
                if v.get('config_id')==ARM and 'model' in v and 'score' in v:
                    key=(int(v['pair_id']),v['model']);saved=cache.get(v.get('score_key'),{});identity=saved.get('identity',{})
                    if saved and saved['score']!=v['score']:raise ValueError('Score cache mismatch')
                    if key not in scores or identity.get('reference_caption'):
                        scores[key]=dict(pair_id=key[0],model=key[1],score=v['score'],reference_caption=identity.get('reference_caption'),candidate_caption=identity.get('candidate_caption'))
                elif v.get('config_id')=='LocalOT_historical':
                    baseline_scores[(int(v['pair_id']),v['model'])]=v['score']
        used.append(p)
    endpoint_metrics=derive(endpoint)
    pairs=[]
    for p in audit['pairs']:
        pair=int(p['pair']);own=[v for (k,_),v in scores.items() if k==pair]
        item=dict(pair_id=pair,D1=p['D1'],D300=p['D300'],bestD=p['bestD'],final_minus_best=p['D300']-p['bestD'],
                  D_reduction=p['D1']-p['D300'],pixel_l1=p['pixel_l1'],pixel_rmse=p['pixel_rmse'],caption_score_mean=mean([x['score'] for x in own]))
        item.update({'score_'+x['model']:x['score'] for x in own});pairs.append(item)
        baseline=[s for (k,_),s in baseline_scores.items() if k==pair]
        item['baseline_score_mean']=mean(baseline)
        item['score_delta_vs_baseline']=item['caption_score_mean']-item['baseline_score_mean'] if own and baseline else None
    correlations={}
    for key in ('D1','D300','bestD','final_minus_best','D_reduction','pixel_l1','pixel_rmse'):
        valid=[p for p in pairs if p['caption_score_mean'] is not None]
        correlations[key]=dict(n_pairs=len(valid),pearson=pearson([p[key] for p in valid],[p['caption_score_mean'] for p in valid]),unit='image pair; exploratory, not causal')
    snapshot=[]
    for x in active:
        c=x['coordinate_diagnostics'];n=c['norms'];p=c['pairs'];b=math.sqrt(max(0,n['G']**2+n['O']**2+2*p['G_O']['dot']))
        snapshot.append(dict(pair_id=int(x['pair']),step=x['step'],cos_G_T=p['G_T']['cosine'],cos_O_T=p['O_T']['cosine'],cos_B_T=ratio(p['G_T']['dot']+p['O_T']['dot'],b*n['T']),T_over_G=ratio(n['T'],n['G']),T_over_B=ratio(n['T'],b),T_leave_actual_changed=c['leave_one_out']['T']['actual_update_changed_fraction'],blocked=c['outward_blocked_fraction']))
    out=dict(status='partial_existing_audit_only',arm=ARM,coverage=dict(full_trajectories_recovered=sorted(trajectories),expected_full_rows=6000,full_rows_recovered=sum(map(len,trajectories.values())),selected_mean_steps=[x['step'] for x in points],selected_mean_n_pairs=20,endpoint_full_row={'pair':0,'step':300},historical_active_snapshots=[{'pair':x['pair_id'],'step':x['step']} for x in snapshot]),selected_means=points,pairs=pairs,correlations=correlations,endpoint_pair0_step300=endpoint_metrics,active_snapshots=snapshot,caption_scores=list(scores.values()),evaluation_summary=json.loads(result_path.read_text(encoding='utf-8'))['summaries'][ARM],
        unavailable=['Early/middle/late per-pair phase averages','Fractions of negative G-T / O-T / B-T across steps','Best-step/oscillation across full trajectories','Aligned tradeoff frequency and gradient-phase correlations'],
        alignment='All losses/text cos/gradients are pre-update; distance/fused cos are post-update. Same row does not represent the same image.',
        limitations=['Selected cross-pair means do not reconstruct individual trajectories.','Ratio of mean norms is not mean of per-pair norm ratios.','Two exact snapshots do not represent all 20 pairs or convergence.','No new model measurements; no raw vectors/embedding covariance; cannot prove collapse, anisotropy, local minimum or causal effect.'])
    args.output.mkdir(parents=True,exist_ok=True)
    def write(name,value):(args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write('metrics_partial.json',out)
    used+= [audit_path,endpoint_path,observation_path,result_path]
    bank_path=Path(__file__).resolve().parents[3]/'outputs/v5/S2PA_OSRT10_fixed_alignment_audit_n50/foa_n50_fixed_alignment_results/caption_bank.json'
    if bank_path.exists():
        bank_sha=hashlib.sha256(bank_path.read_bytes()).hexdigest()
        if bank_sha!='77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa':raise ValueError('Five-caption bank pin mismatch')
        used.append(bank_path)
    write('input_manifest.json',dict(coverage=out['coverage'],files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(set(used))],analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for filename,records in [('selected_step_means.csv',points),('per_pair.csv',pairs),('captions_scores.csv',list(scores.values()))]:
        fields=sorted(set().union(*(r.keys() for r in records))) if records else ['pair_id','model','score']
        with (args.output/filename).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    render_report(args.output,pairs)
    print(json.dumps(dict(status=out['status'],caption_scores=len(scores),coverage=out['coverage'])))


if __name__=='__main__':main()
