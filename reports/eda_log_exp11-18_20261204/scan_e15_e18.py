"""Read every saved E15/E16/E18 row; no models, optimization or rendering."""
from pathlib import Path
import hashlib
import json
import math
import statistics as st

OUT=Path(__file__).resolve().parent
REPORTS=OUT.parent/'per_experiment_diagnostics_20261204'
CAPTIONS=OUT.parent/'embedding_loss_synthesis_20261203/caption_comparison.json'


def avg(xs):
    xs=[x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def corr(xs,ys):
    if len(xs)<3 or not st.pvariance(xs) or not st.pvariance(ys): return None
    return sum((x-st.mean(xs))*(y-st.mean(ys)) for x,y in zip(xs,ys))/math.sqrt(sum((x-st.mean(xs))**2 for x in xs)*sum((y-st.mean(ys))**2 for y in ys))


def rank(xs):
    return [1+sum(v<x for v in xs)+(sum(v==x for v in xs)-1)/2 for x in xs]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    result={'scope':'Every original row read; raw scalars only; no model/API/optimizer execution',
            'source_files':[],'arms':{},'invalid_numeric_fields':[], 'numeric_null_counts':{},
            'limitations':['Scalar norms cannot establish temporal gradient direction or anisotropy.',
                'LOO changes the next update at the current state; it does not measure attack-level causal benefit.',
                'No finite same-view loss probe: g dot actual delta is a first-order derivative.',
                'Comparisons use final300 images, 20 paired image clusters; no judge feedback in optimization.']}
    caption=json.loads(CAPTIONS.read_text(encoding='utf8'))
    result['caption_source_sha256']=hashlib.sha256(CAPTIONS.read_bytes()).hexdigest()
    def check(value,path):
        if isinstance(value,float) and not math.isfinite(value):result['invalid_numeric_fields'].append(path)
        elif value is None:result['numeric_null_counts'][path.split(':',1)[-1]]=result['numeric_null_counts'].get(path.split(':',1)[-1],0)+1
        elif isinstance(value,dict):
            for k,v in value.items():check(v,path+'.'+k)
        elif isinstance(value,list):
            for i,v in enumerate(value):check(v,path+f'[{i}]')
    for short in ('E15','E16','E18'):
        meta_path=REPORTS/f'{short}_metrics.json';meta=json.loads(meta_path.read_text(encoding='utf8'))
        rows=[];sources=[];pairs=[]
        for p in meta['pairs']:
            path=Path(p['source']);raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
            assert meta['sources'][str(path)]==sha
            rr=[json.loads(x) for x in raw.splitlines()]
            assert len(rr)==300 and [r['step'] for r in rr]==list(range(1,301))
            assert all(r['pair_id']==p['pair_id'] and r['arm']==meta['arm'] for r in rr)
            for r in rr:check(r,f'{short}/{p["pair_id"]}/{r["step"]}:row')
            src={'path':str(path),'sha256':sha,'rows':len(rr)};sources.append(src);result['source_files'].append(src)
            rows.extend(rr)
            pairs.append({'pair_id':p['pair_id'],'D_final':p['series']['D']['last'],
                'full_fused_cos_final':1-p['series']['D']['last'],'score_mean':p['score_mean'],
                'scores':p['scores'],'regret':p['series']['D']['endpoint_regret'],
                'late_visible_L1':p['phases']['last50']['visible_update_l1'],
                'late_blocked':p['phases']['last50']['blocked'],
                'late_hidden_out_of_range':p['phases']['last50']['out_of_range_after']})
        assert len(rows)==6000 and len({p['pair_id'] for p in pairs})==20
        s=[r['support_diagnostics'] for r in rows];coord=[r['coordinate_diagnostics'] for r in rows]
        comparisons=[c for c in caption['comparisons'] if c['arm']==meta['arm']]
        a={'arm':meta['arm'],'rows_scanned':len(rows),'unique_pairs':20,
           'source_digest_sha256':hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(),
           'protocol_violations':{'beta_not1':sum(r['beta']!=1 for r in rows),
                'local_OT_enabled':sum(r['local_ot'] for r in rows),
                'not5gradientviews':sum(r['gradient_view_count']!=5 for r in rows),
                'delta_linf_gt16':sum(r['linf_pixel']>16.00001 for r in rows),
                'gradient_outside_union_positive':sum(x['gradient_nonzero_outside_union_fraction']>0 for x in s)},
           'all6000_means':{'union':avg(x['geometric_coverage']['union_fraction'] for x in s),
                'gradient_nonzero':avg(x['gradient_nonzero_fraction'] for x in s),
                'visible_L1':avg(x['visible_update_l1'] for x in s),
                'delta_changed':avg(x['actual_changed_fraction'] for x in coord),
                'visible_changed':avg(x['visible_update_changed_fraction'] for x in s),
                'hidden_out_of_range':avg(x['valid_input_out_of_range_fraction_after'] for x in s),
                'blocked':avg(x['outward_blocked_fraction'] for x in coord),
                'G_actual_ascent_fraction':avg((x['actual_component_dots']['G']['cosine'] or 0)>1e-6 for x in s),
                'O_actual_ascent_fraction':avg((x['actual_component_dots']['O']['cosine'] or 0)>1e-6 for x in s),
                'view_pair_negative_fraction_defined':avg(v<0 for x in s for v in x['per_view_gradient_cosines'].values() if v is not None),
                'view_LOO_update_changed':[avg(x['view_leave_one_out_update_changed_fraction'][i] for x in s) for i in range(5)],
                'view_norm':[avg(x['per_view_gradient_norms'][i] for x in s) for i in range(5)],
                'photo_clip':[avg(x['photo_clipping'][i]['adv_clipped_fraction'] for x in s) for i in range(5)]},
           'D_curve_summary':{k:v for k,v in meta.items() if k.startswith('mean_') or k=='final_worse_than_best_count'},
           'pair_level_correlations_n20':{},'pairs':pairs,'comparisons':comparisons}
        for field in ('full_fused_cos_final','regret','late_visible_L1','late_blocked','late_hidden_out_of_range'):
            x=[p[field] for p in pairs];y=[p['score_mean'] for p in pairs]
            a['pair_level_correlations_n20'][field]={'pearson':corr(x,y),'spearman':corr(rank(x),rank(y))}
        a['top_proxy_pairs']=sorted(pairs,key=lambda p:p['full_fused_cos_final'],reverse=True)[:5]
        a['lowest_score_pairs']=sorted(pairs,key=lambda p:p['score_mean'])[:5]
        a['model_regressions']={c['comparator']:{m:sorted(v['rows'],key=lambda x:x['difference'])[:4] for m,v in c['models'].items()} for c in comparisons}
        result['arms'][short]=a
    assert len(result['source_files'])==60 and not result['invalid_numeric_fields']
    result['rows_scanned']=sum(a['rows_scanned'] for a in result['arms'].values())
    result['source_manifest_digest_sha256']=hashlib.sha256(json.dumps(result['source_files'],sort_keys=True).encode()).hexdigest()
    (OUT/'group_e15_e18.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name,a in result['arms'].items():print(name,json.dumps({'all6000':a['all6000_means'],'correlations':a['pair_level_correlations_n20'],'low_pairs':[(p['pair_id'],p['score_mean'],p['full_fused_cos_final']) for p in a['lowest_score_pairs']]}))


if __name__=='__main__':main()
