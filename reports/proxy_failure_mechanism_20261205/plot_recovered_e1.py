"""Read recovered archived traces; do not run models or regenerate attacks."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
RAW = Path('C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201/recovered_e1_20261205/raw/osrt_ablation_20261201/production_worker0/E1_OSRT_no_OT')
files = sorted(RAW.glob('*/trajectory.jsonl'))
assert len(files) == 20
datasets = [[json.loads(line) for line in p.read_text().splitlines()] for p in files]
for rows in datasets:
    assert [r['step'] for r in rows] == list(range(1,301))
    assert all(r['config_id']=='E1_OSRT_no_OT' for r in rows)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.grid':True,'grid.alpha':.15,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
steps=np.arange(1,301)
summary={}
for name,ax in zip(('G','O','D'),axs):
    values=np.array([[r['fixed_distance_after'] if name=='D' else r['raw_losses'][name] for r in rows] for rows in datasets])
    assert np.isfinite(values).all()
    mean=values.mean(0)
    lo,hi=np.quantile(values,[.25,.75],axis=0)
    ax.fill_between(steps,lo,hi,color='#147D92',alpha=.17,label='Between-pair IQR')
    ax.plot(steps,mean,color='#147D92',lw=1.4,label='Mean 20 pairs')
    ax.set(title=name+(' (post-update)' if name=='D' else ' (pre-update)'),xlabel='Step',ylabel='Value')
    ax.legend(fontsize=8)
    summary[name]={'mean_first':float(mean[0]),'mean_last':float(mean[-1]),'mean_step250_minus300':float((values[:,249]-values[:,-1]).mean())}
    fig_each,axes=plt.subplots(5,4,figsize=(13,13),layout='constrained')
    for i,a in enumerate(axes.ravel()):
        a.plot(steps,values[i],lw=.85,color='#147D92')
        a.set(title=f'Pair {datasets[i][0]["pair_id"]:04d}',xlabel='Step',ylabel=name)
    fig_each.suptitle(f'Original E1: all 20 archived 300-step traces ({name})')
    fig_each.savefig(OUT/f'E1_recovered_{name}_all20.svg')
    plt.close(fig_each)
fig.suptitle('Recovered original Exp1 — full traces; shaded IQR is not a confidence interval')
fig.savefig(OUT/'E1_recovered_mean_curves.svg')
fig.savefig(OUT/'E1_recovered_mean_curves.png',dpi=180)
plt.close(fig)
(OUT/'E1_recovered_curve_summary.json').write_text(json.dumps({'rows':6000,'summary':summary,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}},indent=2),encoding='utf-8')
print(json.dumps(summary))
