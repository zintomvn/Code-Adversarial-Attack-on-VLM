import sys,csv,json,numpy as np
csv31,ext=sys.argv[1],sys.argv[2]
V=["gemma4_e4b","qwen3_vl","internvl","gpt54"]
rows={int(r["pair"]):r for r in csv.DictReader(open(csv31))}
def sc(d,m): return {int(json.loads(l)["filename"].split(".")[0]):float(json.loads(l)["score"]) for l in open(f"{d}/description/scores_{m}.jsonl",encoding="utf8") if l.strip()}
def get(me):
    out={}
    for v in V:
        a1=np.array([float(rows[p][f"{me}|{v}"]) for p in range(200)])
        d=f"{ext}/ert/{v}" if me=="Ours-ERT" else f"{ext}/baselines/baseline_{me}_{v}"
        s=sc(d,v); out[v]=np.concatenate([a1,[s[p] for p in range(200,500)]])
    return out
A={m:get(m) for m in ["Ours-ERT","M-Attack-v2","MPC-Attack"]}
rng=np.random.default_rng(0);B=10000
i1=rng.integers(0,200,(B,200));i2=rng.integers(0,300,(B,300))
for t in (0.5,0.7):
    ok={m:np.all([A[m][v]>=t-1e-9 for v in V],axis=0).astype(float) for m in A}
    for b in ["M-Attack-v2","MPC-Attack"]:
        d=ok["Ours-ERT"]-ok[b]; g1,g2=d[:200],d[200:]
        bm=g2[i2].mean(1)-g1[i1].mean(1)
        print(t,b,"gap0-199 %.3f gap200-499 %.3f did %+.3f [%+.3f,%+.3f]"%(g1.mean(),g2.mean(),g2.mean()-g1.mean(),*np.percentile(bm,[2.5,97.5])))
