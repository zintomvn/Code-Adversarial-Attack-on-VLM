import json,collections,numpy as np,glob,math
ms=['qwen3_vl','internvl','gemma4_e4b','gpt54']
def load(files):
    S=collections.defaultdict(dict)
    for f in files:
        for l in open(f,encoding='utf-8'):
            d=json.loads(l);i=d.get('identity',d);m=i.get('method') or i.get('arm');S[m][(i.get('model') or i.get('vlm'),i['pair_id'])]=d['score']
    return S
A=load(glob.glob('outputs/exp28_head2head_20261212/ert_mpc_quantized_audit/run/judge/*.jsonl'))
B=load(glob.glob('outputs/exp31_eval_run/judge/*.jsonl'));C=load(glob.glob('outputs/exp27_ert_transfer_20261212/judge_export/judge/*.jsonl'))
print({k:len(v) for k,v in A.items()},{k:len(v) for k,v in C.items()})
def pm(S,n,P,M): return np.array([[S[n][(m,p)] for m in M] for p in P]).mean(1)
P=range(100)
e28=[k for k in A if 'ERT' in k.upper()][0];m28=[k for k in A if 'MPC' in k.upper()][0]
for a,b in ((e28,'Ours-ERT'),(m28,'MPC-Attack')):
    d=pm(A,a,P,ms)-pm(B,b,P,ms);print(a,'Exp28 vs Exp31: means',pm(A,a,P,ms).mean(),pm(B,b,P,ms).mean(),'pair sd',d.std(ddof=1),'se mean n=100',d.std(ddof=1)/10)
e27=[k for k in C if 'ERT' in k][0];Q=range(20,60);M2=ms[:2]
x=[pm(C,e27,Q,M2),pm(A,e28,Q,M2),pm(B,'Ours-ERT',Q,M2)];print('ERT 20-59 Qwen+InternVL, 3 runs',[round(v.mean(),4) for v in x],'sd of diffs',[(round((x[i]-x[j]).std(ddof=1),4)) for i,j in((0,1),(0,2),(1,2))])
for arm in C:
    v=pm(C,arm,Q,M2);print(arm,round(v.mean(),4))
