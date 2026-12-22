import sys,json,os,numpy as np,math
ext=sys.argv[1]
V=["gemma4_e4b","qwen3_vl","internvl","gpt54"]
def sc(d,m):
    return {int(json.loads(l)["filename"].split(".")[0]):float(json.loads(l)["score"]) for l in open(f"{d}/description/scores_{m}.jsonl",encoding="utf8") if l.strip()}
P=list(range(200,500))
def avg(meth):
    arr=[]
    for v in V:
        d=f"{ext}/ert/{v}" if meth=="ERT" else f"{ext}/baselines/baseline_{meth}_{v}"
        s=sc(d,v); arr.append([s[p] for p in P])
    return np.mean(arr,axis=0)
E,v2,mpc,foa,ma=[avg(m) for m in ["ERT","M-Attack-v2","MPC-Attack","FOA-Attack","M-Attack"]]
ind=(foa+ma)/2   # difficulty proxy independent of ERT, v2, MPC
q=np.quantile(ind,[1/3,2/3])
for n,mask in [("hard",ind<=q[0]),("mid",(ind>q[0])&(ind<=q[1])),("easy",ind>q[1])]:
    print(n,mask.sum(),"ERT %.3f v2 %.3f mpc %.3f | ERT-v2 %+.3f ERT-mpc %+.3f proxy %.3f"%(E[mask].mean(),v2[mask].mean(),mpc[mask].mean(),(E-v2)[mask].mean(),(E-mpc)[mask].mean(),ind[mask].mean()))
print("corr(proxy, ERT-v2)=%.3f corr(proxy, ERT-mpc)=%.3f corr(proxy,ERT)=%.3f"%(np.corrcoef(ind,E-v2)[0,1],np.corrcoef(ind,E-mpc)[0,1],np.corrcoef(ind,E)[0,1]))
# slope of ERT gain on difficulty
for name,b in [("v2",v2),("mpc",mpc)]:
    sl=np.polyfit(ind,E-b,1)[0]; print("slope gain vs proxy",name,round(sl,3))
# cohort shift SE (ERT, per VLM) using Exp31 means (n=200) with unknown sd -> use sd of 200-499 as approx
e31={"gemma4_e4b":0.6555,"qwen3_vl":0.7050,"internvl":0.7175,"gpt54":0.5905,"AVG":0.6671}
for v in V:
    d=f"{ext}/ert/{v}"; s=np.array([sc(d,v)[p] for p in P]); sd=s.std(ddof=1)
    se=sd*math.sqrt(1/300+1/200); print(v,"shift %+.4f se~%.4f z=%.2f"%(s.mean()-e31[v],se,(s.mean()-e31[v])/se))
print("AVG shift %+.4f se~%.4f"%(E.mean()-e31["AVG"], E.std(ddof=1)*math.sqrt(1/300+1/200)))
# dispersion share: pairs where ERT scores differ by >=0.4 across VLMs
arr=np.array([[sc(f"{ext}/ert/{v}",v)[p] for p in P] for v in V])
spread=arr.max(0)-arr.min(0); print("ERT max-min across VLMs: mean %.3f, share>=0.5: %.3f"%(spread.mean(),(spread>=.5).mean()))
# GPT-5.4 specific: pairs where ERT works on all 3 open VLMs (>=0.6) but GPT<0.4
op=arr[:3].mean(0); g=arr[3]
print("open>=0.6 & gpt<0.4:",int(((op>=.6)&(g<.4)).sum()),"of",int((op>=.6).sum()))
for nm,meth in [("v2","M-Attack-v2"),("mpc","MPC-Attack")]:
    a=np.array([[sc(f"{ext}/baselines/baseline_{meth}_{v}",v)[p] for p in P] for v in V]); opb=a[:3].mean(0); gb=a[3]
    print(nm,"open>=0.6 & gpt<0.4:",int(((opb>=.6)&(gb<.4)).sum()),"of",int((opb>=.6).sum()))
