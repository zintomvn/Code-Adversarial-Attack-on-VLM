import json,collections,numpy as np,glob,math
ms=['qwen3_vl','internvl','gemma4_e4b','gpt54']
def load(r):
    S=collections.defaultdict(dict)
    for m in ms:
        for l in open(r+m+'.jsonl',encoding='utf-8'):
            d=json.loads(l);i=d['identity'];S[i['method']][(m,i['pair_id'])]=(d['score'],i['candidate_caption'],i['reference_caption'])
    return S
R=load('outputs/exp31_rho_eval/judge/');C=load('outputs/exp31_eval_run/judge/')
k=list(R['Ours-ERT']);a=np.array([R['Ours-ERT'][x][0] for x in k]);b=np.array([C['Ours-ERT'][x][0] for x in k])
same=np.array([R['Ours-ERT'][x][1]==C['Ours-ERT'][x][1] for x in k]);sr=np.array([R['Ours-ERT'][x][2]==C['Ours-ERT'][x][2] for x in k])
print('retest n',len(k),'mean',a.mean(),b.mean(),'same cand caption',same.mean(),'same ref',sr.mean(),'same score',(a==b).mean(),'MAE',abs(a-b).mean())
M=lambda S,n,P:np.array([[S[n][(m,p)][0] for m in ms] for p in P])
P=range(100);E,H,Lo=M(R,'Ours-ERT',P),M(R,'rho_high',P),M(R,'rho_low',P);E2=M(C,'Ours-ERT',P)
print('retest pair-mean diff sd',(E.mean(1)-E2.mean(1)).std(ddof=1))
for n,d in [('H-L',H-Lo),('E-L',E-Lo),('H-E',H-E)]:
    s=d.mean(1).std(ddof=1);print(n,'sd',round(s,4),'n for 80% power at .01/.015/.02:',[math.ceil((2.802*s/x)**2) for x in (.01,.015,.02)],'MDE n=100,200,400',[round(2.802*s/math.sqrt(q),4) for q in (100,200,400)])
g=json.load(open('src/exp/exp28_head2head/graphs.json',encoding='utf-8'))['pairs']
ne=np.array([len(g[str(p)]['entities']) for p in P]);ed=np.array([len(g[str(p)]['edges']) for p in P]);d=(H-Lo).mean(1)
print('entities',collections.Counter(ne.tolist()),'edges',collections.Counter(ed.tolist()))
from scipy.stats import spearmanr
print('H-L vs entities',spearmanr(ne,d),'vs edges',spearmanr(ed,d))
# Exp27 arms
import os
for p in glob.glob('outputs/exp27_ert_transfer_20261212/judge_export/**/*score*',recursive=True): print(p,os.path.getsize(p))
