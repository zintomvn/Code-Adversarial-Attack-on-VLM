from pathlib import Path
import collections
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'outputs/exp32_ablation_ot_mpc_20261219'
REPORT = Path(__file__).parent
EVAL = DATA / 'evaluation'
METHODS = ['A_10V', 'B_10V_OT', 'Ours-ERT', 'MPC-Attack']
MODELS = ['gpt54', 'internvl', 'gemma4_e4b', 'qwen3_vl']

def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

archive = DATA / 'exp32_artifacts_complete_20261219.zip'
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
captions, scores = {}, {}
for model in MODELS:
    for row in read(EVAL / 'out/captions' / f'{model}.jsonl'):
        k = (model, row['pair_id'], row['method'])
        assert k not in captions and row['status'] == 'ok'
        assert sha(EVAL / 'inputs' / row['method'] / f"{row['pair_id']:04d}.png") == row['image_sha256']
        captions[k] = row
    for row in read(EVAL / 'out/judge' / f'{model}.jsonl'):
        ident = row['identity']
        k = (model, ident['pair_id'], ident['method'])
        assert k not in scores and ident['model'] == model
        assert ident['judge'] == 'gpt-4o-mini' and ident['temperature'] == 0
        assert ident['reference_caption'] == captions[(model, k[1], 'clean_target')]['caption']
        assert ident['candidate_caption'] == captions[k]['caption']
        assert 0 <= row['score'] <= 1
        scores[k] = row['score']
assert len(captions) == 2000 and len(scores) == 1600
arr = np.array([[[scores[(v, i, m)] for v in MODELS] for i in range(100)] for m in METHODS])
pair = arr.mean(axis=2)
rng = np.random.default_rng(0)
sample = rng.integers(0, 100, size=(10000, 100))
res = {'archive_sha256': sha(archive), 'captions': len(captions), 'scores': len(scores), 'methods': {}, 'contrasts': {}, 'models': {}, 'subgroups': {}}
for j, m in enumerate(METHODS):
    res['methods'][m] = {'avgsim': float(arr[j].mean()), 'asr05': float((arr[j] >= .5).mean()), 'asr07': float((arr[j] >= .7).mean()), 'all_four_asr05': int((arr[j] >= .5).all(axis=1).sum()), 'none_asr05': int((arr[j] < .5).all(axis=1).sum()), 'score_counts': dict(collections.Counter(str(round(float(x), 3)) for x in arr[j].flatten()))}
    res['models'][m] = {v: {'mean': float(arr[j,:,k].mean()), 'asr05':float((arr[j,:,k] >= .5).mean())} for k,v in enumerate(MODELS)}
    for name, ids in [('00_19', slice(0,20)),('20_59',slice(20,60)),('60_99',slice(60,100))]:
        res['subgroups'].setdefault(name,{})[m]=float(arr[j,ids,:].mean())
for j in [0,1,3]:
    d = pair[2] - pair[j]
    ci = np.quantile(d[sample].mean(axis=1), [.025,.975])
    res['contrasts']['ERT_minus_'+METHODS[j]] = {'mean':float(d.mean()),'ci95':ci.tolist(),'win':int((d>1e-12).sum()),'tie':int((abs(d)<=1e-12).sum()),'lose':int((d< -1e-12).sum()), 'by_model':{v:float((arr[2,:,k]-arr[j,:,k]).mean()) for k,v in enumerate(MODELS)}}
    for name, ids in [('00_19', slice(0,20)),('20_59',slice(20,60)),('60_99',slice(60,100))]:
        res['subgroups'][name]['ERT_minus_'+METHODS[j]]=float(d[ids].mean())
diff = pair[1]-pair[0]
res['contrasts']['OT_minus_A']={'mean':float(diff.mean()),'ci95':np.quantile(diff[sample].mean(axis=1), [.025,.975]).tolist(),'win':int((diff>1e-12).sum()),'tie':int((abs(diff)<=1e-12).sum()),'lose':int((diff< -1e-12).sum())}
image_stats={}
for m in METHODS:
    linf=[]; rms=[]
    for i in range(100):
        adv=np.asarray(Image.open(EVAL/'inputs'/m/f'{i:04d}.png').convert('RGB'),dtype=np.int16)
        src=np.asarray(Image.open(DATA/'clean_source'/f'{i:04d}.png').convert('RGB'),dtype=np.int16)
        assert adv.shape == src.shape == (224,224,3)
        delta=adv-src; linf.append(int(np.abs(delta).max())); rms.append(float(np.sqrt(np.mean(delta.astype(float)**2))))
    image_stats[m]={'linf_max':max(linf),'linf_min':min(linf),'rms_mean':float(np.mean(rms)),'rms_min':min(rms),'rms_max':max(rms)}
    assert max(linf) <= 16
res['image_stats']=image_stats
(REPORT/'eda_metrics.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
labels=['10V','10V + OT','ERT','MPC']
fig, ax=plt.subplots(figsize=(7.2,3.7),layout='constrained')
x=np.arange(4); width=.19
for k,v in enumerate(MODELS): ax.bar(x+(k-1.5)*width,[arr[j,:,k].mean() for j in range(4)],width,label=v)
ax.set_xticks(x,labels); ax.set_ylabel('AvgSim (gpt-4o-mini)'); ax.set_ylim(0,0.85); ax.legend(ncol=2,frameon=False); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
fig.savefig(REPORT/'avgsim_per_vlm.png',dpi=200); plt.close(fig)
print(json.dumps(res,ensure_ascii=False,indent=2))
