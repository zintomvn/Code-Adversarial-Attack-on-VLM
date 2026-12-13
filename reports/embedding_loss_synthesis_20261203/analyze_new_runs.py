"""CPU-only saved-scalar analysis; no model execution or optimizer changes."""
from pathlib import Path
import hashlib
import json
import math
import statistics as st
import numpy as np

BASE=Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203')
OUT=Path(__file__).resolve().parent


def avg(xs):
    xs=[float(x) for x in xs if x is not None]
    return st.mean(xs) if xs else None


def correlation(xs,ys):
    return float(np.corrcoef(xs,ys)[0,1]) if len(xs)>2 and np.std(xs)>0 and np.std(ys)>0 else None


def main():
    pairs=[];sources=[];arms={};cases=[]
    for folder in sorted(p for p in (BASE/'raw_attack_complete/production').iterdir() if p.is_dir()):
        arm=folder.name
        ep=BASE/'raw_evaluation_complete/evaluation'/arm/'rows.json'
        scores=json.loads(ep.read_bytes());sources.append(dict(path=str(ep),sha256=hashlib.sha256(ep.read_bytes()).hexdigest()))
        for path in sorted(folder.rglob('trajectory.jsonl')):
            raw=path.read_bytes();rows=[json.loads(x)for x in raw.splitlines()];sources.append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows)))
            assert len(rows)==300 and[r['step']for r in rows]==list(range(1,301))
            pair=rows[0]['pair_id'];ss=[r for r in scores if r['config_id']==arm and r['pair_id']==pair]
            assert len(ss)==3
            ds=[r['fixed_distance_after']for r in rows];late=rows[-50:];support=[r['support_diagnostics']for r in rows]
            dots=[r['support_diagnostics']['actual_component_dots']for r in rows]
            item=dict(arm=arm,pair_id=pair,n_steps=300,score_mean=avg(r['score']for r in ss),scores={r['model']:r['score']for r in ss},
                distance_checkpoints={str(k):ds[k-1]for k in(1,10,50,100,150,200,250,300)},D_final=ds[-1],D_best=min(ds),best_step=ds.index(min(ds))+1,
                endpoint_regret=ds[-1]-min(ds),late50_std=st.pstdev(ds[-50:]),last50_gain=ds[249]-ds[-1],
                G_final=rows[-1]['raw_losses']['G'],O_final=rows[-1]['raw_losses']['O'],
                G_norm_late=avg(r['gradient_raw_l2']['G']for r in late),O_norm_late=avg(r['gradient_raw_l2']['O']for r in late),
                O_G_norm_ratio_late=avg(r['gradient_raw_l2']['O']/r['gradient_raw_l2']['G']for r in late),
                G_O_cos_late=avg(r['gradient_G_O_cosine']for r in late),
                actual_harm_G_count=sum(d['G']['cosine'] is not None and d['G']['cosine']>1e-6 for d in dots),
                actual_harm_O_count=sum(d['O']['cosine'] is not None and d['O']['cosine']>1e-6 for d in dots),
                actual_harm_union_count=sum(any(d[k]['cosine'] is not None and d[k]['cosine']>1e-6 for k in('G','O'))for d in dots),
                raw_delta_bound_final=rows[-1]['delta_bound_fraction'],actual_changed_late=avg(r['coordinate_diagnostics']['actual_changed_fraction']for r in late),
                blocked_outward_late=avg(r['coordinate_diagnostics']['outward_blocked_fraction']for r in late),
                hidden_out_of_range_late=avg(r['support_diagnostics']['valid_input_out_of_range_fraction_after']for r in late),
                visible_changed_late=avg(r['support_diagnostics']['visible_update_changed_fraction']for r in late),
                visible_update_l1_late=avg(r['support_diagnostics']['visible_update_l1']for r in late),
                gradient_nonzero_late=avg(r['support_diagnostics']['gradient_nonzero_fraction']for r in late),
                gradient_outside_union_max=max(s['gradient_nonzero_outside_union_fraction']for s in support),
                union_coverage=avg(s['geometric_coverage']['union_fraction']for s in support),
                remove_O_changed_late=avg(r['coordinate_diagnostics']['leave_one_out']['O']['actual_update_changed_fraction']for r in late),
                remove_G_changed_late=avg(r['coordinate_diagnostics']['leave_one_out']['G']['actual_update_changed_fraction']for r in late),
                opposite_sign_late=avg(r['coordinate_diagnostics']['pairs']['G_O']['opposite_sign_fraction_all']for r in late),
                regions={region:{k:avg(r['support_diagnostics']['regions'][region][k]for r in late)for k in late[0]['support_diagnostics']['regions'][region]}for region in('center112','border16','corners16')},
                photo_views=[dict(index=i,scale=rows[0]['views'][i]['scale'],
                    gradient_norm_late=avg(r['support_diagnostics']['per_view_gradient_norms'][i]for r in late),
                    gradient_nonzero_late=avg(r['support_diagnostics']['per_view_gradient_nonzero_fractions'][i]for r in late),
                    remove_view_update_changed_late=avg(r['support_diagnostics']['view_leave_one_out_update_changed_fraction'][i]for r in late),
                    adv_clipped_late=avg(r['support_diagnostics']['photo_clipping'][i]['adv_clipped_fraction']for r in late),
                    clean_clipped_late=avg(r['support_diagnostics']['photo_clipping'][i]['clean_clipped_fraction']for r in late),
                    fused_crop_cos_late=avg(avg(r['views'][i]['crop_cosines'])for r in late))for i in range(5)],
                pair_view_gradient_cos_late=avg(avg(r['support_diagnostics']['per_view_gradient_cosines'].values())for r in late))
            for k in('actual_harm_G_count','actual_harm_O_count','actual_harm_union_count'):item[k.replace('count','fraction')]=item[k]/300
            pairs.append(item)
        pp=[p for p in pairs if p['arm']==arm]
        keys=[k for k,v in pp[0].items()if isinstance(v,(int,float)) and k not in('pair_id',)]
        arms[arm]=dict(n_pairs=len(pp),means={k:avg(p[k]for p in pp)for k in keys},
            D_checkpoints={k:avg(p['distance_checkpoints'][k]for p in pp)for k in pp[0]['distance_checkpoints']},
            regions={region:{k:avg(p['regions'][region][k]for p in pp)for k in pp[0]['regions'][region]}for region in pp[0]['regions']},
            photo_views=[{k:avg(p['photo_views'][i][k]for p in pp)for k in pp[0]['photo_views'][i]}for i in range(5)],
            pair_correlations={k:correlation([p[k]for p in pp],[p['score_mean']for p in pp])for k in('D_final','raw_delta_bound_final','blocked_outward_late','hidden_out_of_range_late','actual_harm_union_fraction','G_O_cos_late','visible_changed_late','remove_O_changed_late')})
        for model in('qwen3_vl','internvl','gpt5'):
            cache=json.loads((ep.parent/model/'scores.json').read_bytes())
            for r in scores:
                if r['config_id']!=arm or r['model']!=model or r['score']>=.5:continue
                identity=cache[r['score_key']]['identity'];cases.append(dict(arm=arm,model=model,pair_id=r['pair_id'],score=r['score'],reference_caption=identity.get('reference_caption'),candidate_caption=identity.get('candidate_caption')))
    output=dict(schema='new-support-arms-scalar-eda-v1',rows=sum(p['n_steps']for p in pairs),pair_runs=len(pairs),arms=arms,pairs=pairs,failed_score_lt_point5_cases=cases,sources=sources,
        limitations=['All fractions concern pixel-channel elements unless named geometric coverage.',
            'Actual component dots are first-order surrogate directional derivatives, not measured finite-step loss changes.',
            'E16 outward blocking includes image-validity box as well as epsilon16; it is not epsilon-bound occupancy.',
            'Per-view gradients are already divided by five; view leave-one-out compares updates at one state, not independent attack outcomes.',
            'Only original fused target cosines are logged; image/text vectors and separate image/text cosines are not available.',
            'N20 paired correlations are descriptive, unadjusted and not causal; no held-out judge enters optimizer.'])
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'new_run_metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps({arm:{k:v['means'][k]for k in('D_final','score_mean','G_O_cos_late','actual_harm_union_fraction','raw_delta_bound_final','blocked_outward_late','hidden_out_of_range_late','gradient_nonzero_late','remove_O_changed_late')}for arm,v in arms.items()},indent=2))


if __name__=='__main__':main()
