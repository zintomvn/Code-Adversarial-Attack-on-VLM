import json,glob,numpy as np,collections,os
r='outputs/exp31_rho_eval/judge/'
S=collections.defaultdict(dict)
for m in ['qwen3_vl','internvl','gemma4_e4b','gpt54']:
    for l in open(r+m+'.jsonl',encoding='utf-8'):
        d=json.loads(l);i=d['identity'];S[i['method']][(m,i['pair_id'])]=d['score']
ms=['qwen3_vl','internvl','gemma4_e4b','gpt54'];P=sorted({k[1] for k in S['Ours-ERT']})
A={k:np.array([[v[(m,p)] for m in ms] for p in P]) for k,v in S.items()}
rng=np.random.default_rng(0);ix=rng.integers(0,len(P),(10000,len(P)))
def ci(d): b=d[ix].mean(1);return round(d.mean(),4),np.round(np.percentile(b,[2.5,97.5]),4),(d>0).sum(),(d==0).sum(),(d<0).sum()
for k,a in A.items(): print(k,a.shape,round(a.mean(),4),'ASR.5',(a>=.5).mean(),'ASR.7',(a>=.7).mean(),'all4>=.5',(a>=.5).all(1).mean(), 'perVLM',a.mean(0).round(3))
for x,y in [('rho_high','rho_low'),('Ours-ERT','rho_low'),('rho_high','Ours-ERT')]:
    print(x,'-',y,ci(A[x].mean(1)-A[y].mean(1)),'ASR.7',ci((A[x]>=.7).mean(1)-(A[y]>=.7).mean(1)))
    for lo,hi in [(0,20),(20,60),(60,100)]: print('  ',lo,hi,round((A[x]-A[y])[lo:hi].mean(),4))
    print('  per vlm',(A[x]-A[y]).mean(0).round(4))
