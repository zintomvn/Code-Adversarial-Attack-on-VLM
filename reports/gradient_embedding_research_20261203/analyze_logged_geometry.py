"""CPU-only EDA of saved scalars and PNGs. Does not import attack/model code."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics as st
import numpy as np
from PIL import Image

RAW = Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/raw_results')
OUT = Path(__file__).resolve().parent


def avg(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return st.mean(values) if values else None


def slope(values):
    y = np.asarray(values, float)
    x = np.arange(len(y), dtype=float)
    return float(np.dot(x-x.mean(), y-y.mean()) / np.dot(x-x.mean(), x-x.mean()))


def corr(xs, ys):
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None


def ranks(values):
    vals = sorted(set(values))
    return [avg(i+1 for i, v in enumerate(sorted(values)) if v == x) for x in values]


def scalar_summary(rows, scores, path):
    ds = [r['fixed_distance_after'] for r in rows]
    late = rows[-50:]
    coords = [r['coordinate_diagnostics'] for r in rows]
    pair = rows[0]['pair_id']
    checkpoints = {str(k): ds[k-1] for k in (1,50,100,150,200,250,300,400,500,600) if k <= len(rows)}
    metric = dict(arm=rows[0]['arm'], pair_id=pair, steps=len(rows), score_mean=avg(scores.values()),
                  score_by_model=scores, distance_checkpoints=checkpoints, distance_final=ds[-1],
                  distance_best=min(ds), best_step=ds.index(min(ds))+1, endpoint_regret=ds[-1]-min(ds),
                  late50_distance_std=st.pstdev(ds[-50:]), late50_slope=slope(ds[-50:]),
                  last50_distance_gain=ds[-51]-ds[-1],
                  target_image_final=avg(rows[-1]['post_full_image_target_cosines']),
                  target_text_final=avg(rows[-1]['post_full_image_text_cosines']),
                  source_image_final=avg(rows[-1]['post_full_image_source_cosines']),
                  bound_final=rows[-1]['delta_bound_fraction'], cutoff_final=rows[-1]['cutoff_fraction'],
                  actual_update_l1_mean=avg(c['actual_update_l1_mean'] for c in coords),
                  actual_changed_mean=avg(c['actual_changed_fraction'] for c in coords),
                  blocked_outward_mean=avg(c['outward_blocked_fraction'] for c in coords),
                  blocked_outward_late50=avg(r['coordinate_diagnostics']['outward_blocked_fraction'] for r in late),
                  nonzero_requested_mean=avg(c['nonzero_requested_fraction'] for c in coords),
                  image_out_of_range_late50=avg(r['coordinate_diagnostics']['image_out_of_range_fraction_before'] for r in late),
                  gradient_go_cos_late50=avg(r['gradient_G_O_cosine'] for r in late),
                  opposite_sign_late50=avg(r['coordinate_diagnostics']['pairs']['G_O']['opposite_sign_fraction_all'] for r in late),
                  cancellation_late50=avg(r['coordinate_diagnostics']['pairs']['G_O']['l1_cancellation_fraction'] for r in late),
                  remove_O_changed_late50=avg(r['coordinate_diagnostics']['leave_one_out']['O']['actual_update_changed_fraction'] for r in late),
                  remove_G_changed_late50=avg(r['coordinate_diagnostics']['leave_one_out']['G']['actual_update_changed_fraction'] for r in late),
                  norm_O_over_G_late50=avg(r['gradient_raw_l2']['O']/r['gradient_raw_l2']['G'] for r in late if r['gradient_raw_l2']['G']>0),
                  cutoff_late50=avg(r['cutoff_fraction'] for r in late))
    dots = [r['shadow_calibration']['actual_dots'] for r in rows if r['shadow_calibration']]
    metric['actual_dot_observed_steps'] = len(dots)
    metric['actual_dot_G_or_O_harm_count'] = sum(any(d[k]['cosine'] is not None and d[k]['cosine']>1e-6 for k in ('G','O')) for d in dots)
    metric['actual_dot_harm_scope'] = 'all steps' if len(dots)==len(rows) else 'five sparse probes only'
    coverage = np.zeros((224,224), np.int32)
    for r in rows:
        boxes = [v['source_box'] for v in r['views']]
        assert all(b == boxes[0] for b in boxes)
        _, y, x, h, w = boxes[0]
        coverage[y:y+h,x:x+w] += 1
    center = np.zeros((224,224), bool); center[56:168,56:168] = True
    border = np.ones((224,224), bool); border[16:-16,16:-16] = False
    corners = np.zeros((224,224), bool)
    for y in (0,208):
        for x in (0,208): corners[y:y+16,x:x+16] = True
    masks = dict(center112=center,border16=border,corners16=corners)
    metric['crop_mean_area_fraction'] = float(coverage.mean()/len(rows))
    metric['crop_never_fraction'] = float((coverage==0).mean())
    metric['crop_coverage_regions'] = {k: float(coverage[m].mean()/len(rows)) for k,m in masks.items()}
    armroot = path.parents[2]
    clean = np.asarray(Image.open(armroot/'clean/source'/f'{pair:04d}.png').convert('RGB'),dtype=np.int16)
    adv = np.asarray(Image.open(path.parent/'adv.png').convert('RGB'),dtype=np.int16)
    perturb = np.abs(adv-clean)
    metric['saved_png_abs_delta_mean'] = float(perturb.mean())
    metric['saved_png_delta16_fraction'] = float((perturb==16).mean())
    metric['saved_png_regions'] = {k: dict(abs_delta_mean=float(perturb[m].mean()),delta16_fraction=float((perturb[m]==16).mean())) for k,m in masks.items()}
    metric['spatial_coverage_abs_delta_pixel_correlation'] = corr(coverage.ravel(),perturb.mean(axis=2).ravel())
    # Clean-image counterfactual support only. This is not the unlogged ADV clamp mask.
    clean_aug = {}
    histograms = [np.bincount(clean[:,:,channel].ravel(), minlength=256) for channel in range(3)]
    tails = [np.cumsum(hist[::-1])[::-1] for hist in histograms]
    for index, scale in enumerate((.25,.5,1.,2.,4.)):
        vals=[]
        for r in rows:
            gains=r['views'][index]['gains']
            thresholds=[int(math.ceil(255/(scale*gain))) for gain in gains]
            vals.append(sum(int(tails[c][threshold]) if threshold<=255 else 0 for c,threshold in enumerate(thresholds))/(224*224*3))
        clean_aug[str(scale)] = avg(vals)
    metric['clean_photo_saturated_fraction_by_scale_counterfactual'] = clean_aug
    return metric


def main():
    pairs=[]; provenance=[]; scales={}; total=0
    for armroot in sorted(p for p in (RAW/'production').iterdir() if p.is_dir()):
        arm=armroot.name
        evalrows=json.loads((RAW/'evaluation'/arm/'rows.json').read_bytes())
        scores={}
        for r in evalrows:
            if r['config_id']==arm: scores.setdefault(r['pair_id'],{})[r['model']]=r['score']
        for path in sorted(armroot.rglob('trajectory.jsonl')):
            raw=path.read_bytes();rows=[json.loads(x) for x in raw.splitlines()];total+=len(rows)
            provenance.append(dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows)))
            pairs.append(scalar_summary(rows,scores[rows[0]['pair_id']],path))
            for phase, subset in [('first50',rows[:50]),('last50',rows[-50:])]:
                for r in subset:
                    for v in r['views']:
                        bucket=scales.setdefault((arm,phase,v['scale']),[])
                        c=v['calibration'];bucket.append(dict(image=avg(c['image_cosines']),text=avg(c['text_cosines']),rho=avg(c['rho']),margin=avg(c['margins']),cutoff=sum(m>1e-4 for m in c['margins'])/3,fused=avg(v['crop_cosines'])))
    arms={}
    for arm in sorted({p['arm'] for p in pairs}):
        pp=[p for p in pairs if p['arm']==arm]
        scalar_keys=[k for k,v in pp[0].items() if isinstance(v,(float,int)) and k not in ('pair_id',)]
        group=dict(n_pairs=len(pp),means={k:avg(p[k] for p in pp) for k in scalar_keys},
                   distance_checkpoints={k:avg(p['distance_checkpoints'][k] for p in pp) for k in pp[0]['distance_checkpoints']},
                   crop_regions={k:avg(p['crop_coverage_regions'][k] for p in pp) for k in pp[0]['crop_coverage_regions']},
                   saved_png_regions={k:{j:avg(p['saved_png_regions'][k][j] for p in pp) for j in ('abs_delta_mean','delta16_fraction')}for k in pp[0]['saved_png_regions']},
                   clean_photo_saturation={k:avg(p['clean_photo_saturated_fraction_by_scale_counterfactual'][k] for p in pp) for k in pp[0]['clean_photo_saturated_fraction_by_scale_counterfactual']},
                   exploratory_pair_correlations={})
        for key in ('distance_final','target_image_final','target_text_final','source_image_final','bound_final','blocked_outward_late50','opposite_sign_late50','remove_O_changed_late50','crop_mean_area_fraction','saved_png_abs_delta_mean'):
            if len(pp)<10:
                group['correlation_excluded_reason']='N2 pilot: pair correlations intentionally suppressed.'
                continue
            xx=[p[key] for p in pp]; yy=[p['score_mean'] for p in pp]
            group['exploratory_pair_correlations'][key]=dict(pearson=corr(xx,yy),spearman=corr(ranks(xx),ranks(yy)))
        arms[arm]=group
    scale_summary=[dict(arm=arm,phase=phase,scale=scale,n_model_averaged_view_records=len(vv),**{k:avg(v[k]for v in vv)for k in vv[0]})for(arm,phase,scale),vv in scales.items()]
    output=dict(schema='saved-scalar-png-eda-v1',total_rows=total,pair_runs=len(pairs),arms=arms,pairs=pairs,scale_summaries=scale_summary,provenance=provenance,
                limitations=['No embedding vectors, covariance or eigenvalues are logged; anisotropy/dimensional collapse is not measured.',
                             'PNG spatial statistics concern final quantized clamped image differences, not raw delta or per-pixel gradient maps.',
                             'Crop inclusion is geometric support; clipping, encoder Jacobians and loss gradients affect actual support.',
                             'Actual-step component dots are sparse outside E12D; do not extrapolate to all steps.',
                             'Clean photometric saturation is a counterfactual using clean pixels, not actual per-step ADV saturation.',
                             'Pair correlations are exploratory N20, no multiple-testing adjustment or causal identification.'])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logged_geometry_metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(rows=total,pair_runs=len(pairs),arms={a:{k:g['means'][k]for k in ('distance_final','score_mean','bound_final','actual_changed_mean','blocked_outward_late50','opposite_sign_late50','remove_O_changed_late50','target_image_final','target_text_final')}for a,g in arms.items()}),indent=2))


if __name__=='__main__': main()
