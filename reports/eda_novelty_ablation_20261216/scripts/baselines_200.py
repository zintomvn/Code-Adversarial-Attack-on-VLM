import json,numpy as np,collections,itertools
r='outputs/exp31_eval_run/judge/';ms=['qwen3_vl','internvl','gemma4_e4b','gpt54']
S=collections.defaultdict(dict);ref=collections.defaultdict(set);js=set()
for m in ms:
    for l in open(r+m+'.jsonl',encoding='utf-8'):
        d=json.loads(l);i=d['identity'];S[i['method']][(m,i['pair_id'])]=d['score'];ref[(m,i['pair_id'])].add(i['reference_caption']);js.add((i['judge'],i['protocol_sha256'][:8]))
print({k:len(v) for k,v in S.items()},js,'refs consistent',all(len(v)==1 for v in ref.values()))
P=sorted(set.intersection(*[{p for p in {k[1] for k in v} if all((m,p) in v for m in ms)} for v in S.values()]));print(len(P),P[0],P[-1])
A={k:np.array([[v[(m,p)] for m in ms] for p in P]) for k,v in S.items()}
P=np.array(P);E=A['Ours-ERT'];rng=np.random.default_rng(0)
def ci(d):
    ix=rng.integers(0,len(d),(10000,len(d)));b=d[ix].mean(1);return round(d.mean(),4),np.round(np.percentile(b,[2.5,97.5]),4)
for k,a in sorted(A.items(),key=lambda t:-t[1].mean()):
    print(f"{k:18s} avg {a.mean():.4f} asr.3 {(a>=.3).mean():.3f} asr.5 {(a>=.5).mean():.3f} asr.7 {(a>=.7).mean():.3f} all4@.5 {(a>=.5).all(1).mean():.3f}",a.mean(0).round(3),'0-99',a[P<100].mean().round(4),'100-199',a[P>=100].mean().round(4) if (P>=100).any() else None)
for k,a in A.items():
    if k=='Ours-ERT':continue
    d=np.round((E-a).mean(1),6);print('ERT -',k,ci(d),'W/T/L',(d>0).sum(),(d==0).sum(),(d<0).sum(),'new 100-199',ci(d[P>=100]) if (P>=100).any() else '', 'perVLM',(E-a).mean(0).round(3))
