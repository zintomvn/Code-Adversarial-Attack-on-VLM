"""Correlations from saved Exp16 artifacts only; no model-backed execution."""
import csv
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'e16_correlation'
OUT.mkdir(exist_ok=True)
source = ROOT / 'E16_metrics.json'
data = json.loads(source.read_text(encoding='utf-8'))
pairs = sorted(data['pairs'], key=lambda p: p['pair_id'])
assert len(pairs) == 20 and data['n_rows'] == 6000
raw = []
for p in pairs:
    path = Path(p['source'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == data['sources'][str(path)]
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert [r['step'] for r in rows] == list(range(1, 301))
    assert rows[-1]['fixed_distance_after'] == p['series']['D']['last']
    raw.append(rows)

MODELS = ('qwen3_vl', 'internvl', 'gpt5')
scores = np.array([[p['scores'][m] for m in MODELS] for p in pairs])
x = np.array([1-p['series']['D']['last'] for p in pairs])
y = scores.mean(axis=1)
rng = np.random.default_rng(20261204)
indices = rng.integers(0, 20, (10000, 20))

def ranks(a):
    a = np.asarray(a)
    return (a[..., :, None] > a[..., None, :]).sum(-1) + .5*((a[..., :, None] == a[..., None, :]).sum(-1)-1)

def correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    aa, bb = a-a.mean(-1, keepdims=True), b-b.mean(-1, keepdims=True)
    den = np.sqrt((aa*aa).sum(-1)*(bb*bb).sum(-1))
    return np.divide((aa*bb).sum(-1), den, out=np.full_like(den, np.nan), where=den > 1e-15)

def stat(a, b):
    result = {}
    for method in ('pearson', 'spearman'):
        aa, bb = (ranks(a), ranks(b)) if method == 'spearman' else (a, b)
        boot_a, boot_b = a[indices], b[indices]
        if method == 'spearman':
            boot_a, boot_b = ranks(boot_a), ranks(boot_b)
        boot = correlation(boot_a, boot_b)
        valid = boot[np.isfinite(boot)]
        _, counts = np.unique(b, return_counts=True)
        sparse_binary = len(counts) == 2 and counts.min() < 5
        result[method] = dict(value=float(correlation(aa, bb)), ci95=None if sparse_binary else np.quantile(valid, [.025, .975]).tolist(), valid_bootstrap=len(valid), total_bootstrap=10000,
                              inference_caution='Sparse binary outcome (<5 minority pairs); CI withheld. Constant-outcome bootstrap samples cannot define correlation.' if sparse_binary else 'Exploratory percentile interval; no multiplicity adjustment.')
    return result

results = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
           'n_pairs': 20, 'n_scores': 60, 'verified_raw_rows': 6000,
           'bootstrap': '10000 pair-cluster resamples, seed20261204; percentile intervals; exploratory/unadjusted',
           'cosine_definition': '1 - fixed_distance_after(step300); mean of three surrogate ADV-to-fixed-fused-target cosines, not image-only cosine',
           'mean_score': stat(x, y), 'models': {}, 'thresholds': {}, 'diagnostics': {}}
for i, m in enumerate(MODELS):
    results['models'][m] = {'score': stat(x, scores[:, i]), 'success_ge_0.5': stat(x, (scores[:, i] >= .5).astype(float))}
for t in (.3, .5, .7):
    success = (scores >= t).mean(1)
    results['thresholds'][str(t)] = {'successes': int((scores >= t).sum()), 'correlation': stat(x, success) if np.ptp(success) else None}
for key, a in {
    'cosine_last50_mean': np.array([1-p['phases']['last50']['D']['mean'] for p in pairs]),
    'cosine_best_observed': np.array([1-p['series']['D']['best'] for p in pairs]),
    'cosine_gain_step1_to300': np.array([p['series']['D']['first']-p['series']['D']['last'] for p in pairs]),
    'D_last50_std': np.array([p['series']['D']['late50_std'] for p in pairs]),
    'D_endpoint_regret': np.array([p['series']['D']['endpoint_regret'] for p in pairs]),
}.items():
    results['diagnostics'][key] = stat(a, y)
results['leave_one_pair_out_pearson_range'] = [float(v) for v in (min(correlation(np.delete(x,i),np.delete(y,i)) for i in range(20)), max(correlation(np.delete(x,i),np.delete(y,i)) for i in range(20)))]
failed = (scores < .5).any(1)
results['failure_group_cosine_means'] = {'any_failure': float(x[failed].mean()), 'all_three_success': float(x[~failed].mean())}
results['jitter'] = {'mean_last50_D_std': float(np.mean([p['series']['D']['late50_std'] for p in pairs])),
                     'mean_endpoint_regret': float(np.mean([p['series']['D']['endpoint_regret'] for p in pairs]))}
flat_x, flat_success = np.repeat(x,3), (scores >= .5).ravel()
results['descriptive_pooled_success_auc'] = float(np.mean((flat_x[flat_success,None] > flat_x[~flat_success][None,:]) + .5*(flat_x[flat_success,None] == flat_x[~flat_success][None,:])))
records=[]
for i,p in enumerate(pairs):
    record=dict(pair_id=p['pair_id'],fused_cosine=x[i],AvgSim=y[i],success_ge_0_5=int((scores[i]>=.5).sum()),D_last50_std=p['series']['D']['late50_std'],D_regret=p['series']['D']['endpoint_regret'])
    for m in MODELS:
        record[m]=p['scores'][m]
        record[m+'_E1']=p['comparisons']['E1_OSRT_no_OT'][m]['comparator_score']
        record[m+'_baseline']=p['comparisons']['LocalOT_historical'][m]['comparator_score']
    records.append(record)
with (OUT/'per_pair.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
(OUT/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'savefig.dpi':220})
fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
for ax, (title,values) in zip(axes.ravel(), [('Mean judge score',y),*[(m,scores[:,i]) for i,m in enumerate(MODELS)]]):
    bad=failed if title=='Mean judge score' else values<.5
    ax.scatter(x,values,c=np.where(bad,'#C24A39','#147D92'),s=36)
    for i,p in enumerate(pairs):
        ax.annotate(f'{p["pair_id"]:02d}',(x[i],values[i]),xytext=(3,4 if i%2 else -10),textcoords='offset points',fontsize=8)
    ax.set(title=f'{title}: Pearson r={float(correlation(x,values)):.3f}',xlabel='Final surrogate fused cosine (1 - D)',ylabel='Judge score',ylim=(.15,1.01))
    ax.axhline(.5,ls='--',lw=.8,color='#777')
fig.suptitle('Exp16: 20 image pairs; labels = pair ID; red = any failure / model failure')
for extension in ('png','svg','pdf'):
    fig.savefig(OUT/f'cosine_vs_scores.{extension}')
plt.close(fig)
print(json.dumps(results,indent=2))
