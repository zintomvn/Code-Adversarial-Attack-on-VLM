import json,sys
R=json.load(open(sys.argv[1],encoding='utf8')); out={}
V=["gemma4_e4b","qwen3_vl","internvl","gpt54"]
VN={"gemma4_e4b":"Gemma-4-E4B","qwen3_vl":"Qwen3-VL-8B","internvl":"InternVL3-8B","gpt54":"GPT-5.4","AVG":"AvgSim"}
M=["Ours-ERT","M-Attack-v2","MPC-Attack","FOA-Attack","M-Attack","X-Transfer-Paired","AttackVLM"]
D=R['desc'];B=R['boot']
ci=lambda x:f"{x['mean']:.3f} ± {1.96*x['se']:.3f}"
rows=["| Method | "+" | ".join(VN[v] for v in V+["AVG"])+" |","|---|"+"---:|"*5]
for m in M:
    c=[]
    for v in V+["AVG"]:
        best=max(D[f"{k}|{v}"]['mean'] for k in M); s=ci(D[f"{m}|{v}"]); c.append(f"**{s}**" if D[f"{m}|{v}"]['mean']==best else s)
    rows.append(f"| {m} | "+" | ".join(c)+" |")
out['MAIN']="\n".join(rows)
rows=["| Method | "+" | ".join(f"{VN[v]}" for v in V)+" |","|---|"+"---|"*4]
for m in M:
    rows.append(f"| {m} | "+" | ".join(f"{D[f'{m}|{v}']['asr50']*100:.0f} / {D[f'{m}|{v}']['asr70']*100:.0f} / {D[f'{m}|{v}']['asr90']*100:.0f}" for v in V)+" |")
out['ASR']="\n".join(rows)
for v in V:
    rows=["| Hạng | Method | Mean ± CI95 | Median | ASR@0.5 | ASR@0.7 | ASR@0.9 | Điểm 0 | ERT − method [CI95] | Thắng / hoà / thua của ERT |","|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for i,m in enumerate(sorted(M,key=lambda m:-D[f"{m}|{v}"]['mean']),1):
        d=D[f"{m}|{v}"]
        if m=="Ours-ERT": c="—";w="—"
        else:
            b=B[f"{m}|{v}"]; c=f"{b['diff']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]"; w=f"{b['win']*100:.0f} / {b['tie']*100:.0f} / {b['loss']*100:.0f} %"
        rows.append(f"| {i} | {m} | {ci(d)} | {d['median']:.2f} | {d['asr50']*100:.1f}% | {d['asr70']*100:.1f}% | {d['asr90']*100:.1f}% | {d['zero']*100:.1f}% | {c} | {w} |")
    out['VLM_'+v]="\n".join(rows)
rows=["| ERT − … | "+" | ".join(VN[v] for v in V+["AVG"])+" |","|---|"+"---|"*5]
for m in M[1:]:
    rows.append(f"| {m} | "+" | ".join(f"{B[f'{m}|{v}']['diff']:+.3f} [{B[f'{m}|{v}']['lo']:+.3f}, {B[f'{m}|{v}']['hi']:+.3f}]" for v in V+["AVG"])+" |")
out['BOOT']="\n".join(rows)
rows=["| Khối cặp | "+" | ".join(M[:5])+" | ERT − v2 [CI95] | ERT − MPC [CI95] |","|---|"+"---:|"*5+"---|---|"]
for k,x in R['blocks'].items():
    g1=x['gain_M-Attack-v2'];g2=x['gain_MPC-Attack']
    rows.append(f"| {k} | "+" | ".join(f"{x[m]:.3f}" for m in M[:5])+f" | {g1[0]:+.3f} [{g1[1]:+.3f}, {g1[2]:+.3f}] | {g2[0]:+.3f} [{g2[1]:+.3f}, {g2[2]:+.3f}] |")
out['BLOCKS']="\n".join(rows)
rows=["| ERT − … | "+" | ".join(VN[v] for v in V+["AVG"])+" |","|---|"+"---|"*5]
for m in ["M-Attack-v2","MPC-Attack","FOA-Attack","M-Attack"]:
    rows.append(f"| {m} | "+" | ".join((lambda x:f"{x['g01']:+.3f} → {x['g02']:+.3f} (Δ {x['did']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}])")(R['did'][f'{m}|{v}']) for v in V+["AVG"])+" |")
out['DID']="\n".join(rows)
rows=["| Method | ≥ 0.5 trên cả 4 VLM | (0–199 / 200–499) | ≥ 0.7 trên cả 4 VLM | (0–199 / 200–499) |","|---|---:|---|---:|---|"]
for m in M[:6]:
    a=R['all4'][f"{m}|0.5"];b=R['all4'][f"{m}|0.7"]
    rows.append(f"| {m} | {a['rate']*100:.1f}% ({a['n']}/500) | {a['r01']*100:.1f}% / {a['r02']*100:.1f}% | {b['rate']*100:.1f}% ({b['n']}/500) | {b['r01']*100:.1f}% / {b['r02']*100:.1f}% |")
out['ALL4']="\n".join(rows)
rows=["| Method | 0 VLM | 1 | 2 | 3 | 4 VLM |","|---|---:|---:|---:|---:|---:|"]
for m in M[:6]: rows.append(f"| {m} | "+" | ".join(str(x) for x in R['nvlm_ge50'][m])+" |")
out['NVLM']="\n".join(rows)
rows=["| Method | GPT-5.4 / TB 3 VLM mở (500 cặp) | 0–199 | 200–499 |","|---|---:|---:|---:|"]
for m in M[:5]:
    c=R['gpt_ratio_by_cohort'][m]; rows.append(f"| {m} | {R['gpt_ratio'][m]:.2f} | {c[0]:.2f} | {c[1]:.2f} |")
out['GPT']="\n".join(rows)
t=R['terc']; rows=["| Nhóm | n | ERT | M-Attack-v2 | MPC | ERT − v2 [CI95] | ERT − MPC [CI95] |","|---|---:|---:|---:|---:|---|---|"]
for k,n in [("hard","Khó"),("mid","Trung bình"),("easy","Dễ")]:
    x=t[k]; a=x['gain_v2'];b=x['gain_mpc']
    rows.append(f"| {n} | {x['n']} | {x['ert']:.3f} | {x['v2']:.3f} | {x['mpc']:.3f} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] |")
out['TERC']="\n".join(rows)
rows=["| VLM | M-Attack-v2 | MPC − v2 [CI95] |","|---|---:|---|"]
out['MPCV2']="\n".join(f"| {VN[v]} | {R['mpc_v2'][v]['diff']:+.3f} [{R['mpc_v2'][v]['lo']:+.3f}, {R['mpc_v2'][v]['hi']:+.3f}] |" for v in V+["AVG"])
out['MPCV2']="| VLM | MPC − M-Attack-v2 [CI95] |\n|---|---|\n"+out['MPCV2']
json.dump(out,open('tables500.json','w',encoding='utf8'),ensure_ascii=False)
