import json,sys
R=json.load(open(sys.argv[1],encoding='utf8')); out={}
V=["gemma4_e4b","qwen3_vl","internvl","gpt54"]
VN={"gemma4_e4b":"Gemma-4-E4B","qwen3_vl":"Qwen3-VL-8B","internvl":"InternVL3-8B","gpt54":"GPT-5.4","AVG":"AvgSim"}
M=["Ours-ERT","M-Attack-v2","MPC-Attack","FOA-Attack","M-Attack","X-Transfer-Paired","AttackVLM"]
D=R['desc'];B=R['boot']
def ci(x): return f"{x['mean']:.3f} ± {1.96*x['se']:.3f}"
# main mean table (bold best per column)
rows=["| Method | "+" | ".join(VN[v] for v in V+["AVG"])+" |","|---|"+"---:|"*5]
for m in M:
    cells=[]
    for v in V+["AVG"]:
        best=max(D[f"{k}|{v}"]['mean'] for k in M)
        s=ci(D[f"{m}|{v}"]); cells.append(f"**{s}**" if D[f"{m}|{v}"]['mean']==best else s)
    rows.append(f"| {m} | "+" | ".join(cells)+" |")
out['MAIN']="\n".join(rows)
# ASR table
rows=["| Method | "+" | ".join(f"{VN[v]} @0.5 / @0.7 / @0.9" for v in V)+" |","|---|"+"---|"*4]
for m in M:
    rows.append(f"| {m} | "+" | ".join(f"{D[f'{m}|{v}']['asr50']*100:.0f} / {D[f'{m}|{v}']['asr70']*100:.0f} / {D[f'{m}|{v}']['asr90']*100:.0f}" for v in V)+" |")
out['ASR']="\n".join(rows)
# per VLM
for v in V:
    rows=["| Hạng | Method | Mean ± CI95 | Median | ASR@0.5 | ASR@0.7 | ASR@0.9 | Điểm 0 | ERT − method [CI95 bootstrap] | Thắng / hoà / thua của ERT |","|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    order=sorted(M,key=lambda m:-D[f"{m}|{v}"]['mean'])
    for i,m in enumerate(order,1):
        d=D[f"{m}|{v}"]
        if m=="Ours-ERT": cmp_="—";wtl="—"
        else:
            b=B[f"{m}|{v}"]; cmp_=f"{b['diff']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]"; wtl=f"{b['win']*100:.0f} / {b['tie']*100:.0f} / {b['loss']*100:.0f} %"
        rows.append(f"| {i} | {m} | {ci(d)} | {d['median']:.2f} | {d['asr50']*100:.1f}% | {d['asr70']*100:.1f}% | {d['asr90']*100:.1f}% | {d['zero']*100:.1f}% | {cmp_} | {wtl} |")
    out['VLM_'+v]="\n".join(rows)
# per baseline table across VLMs
rows=["| ERT − … | "+" | ".join(VN[v] for v in V+["AVG"])+" |","|---|"+"---|"*5]
for m in M[1:]:
    rows.append(f"| {m} | "+" | ".join(f"{B[f'{m}|{v}']['diff']:+.3f} [{B[f'{m}|{v}']['lo']:+.3f}, {B[f'{m}|{v}']['hi']:+.3f}]" for v in V+["AVG"])+" |")
out['BOOT']="\n".join(rows)
# rank table
rows=["| VLM | Hạng 1 → 7 |","|---|---|"]
for v in V: rows.append(f"| {VN[v]} | "+" > ".join(R['rank'][v])+" |")
out['RANK']="\n".join(rows)
# terciles blocks etc
t=R['blocks']
rows=["| Khối cặp | "+" | ".join(M[:5])+" |","|---|"+"---:|"*5]
for k,x in t.items(): rows.append(f"| {k} | "+" | ".join(f"{x[m]:.3f}" for m in M[:5])+" |")
out['BLOCKS']="\n".join(rows)
# gpt ratio + disagreement + dup captions
rows=["| Method | GPT-5.4 / TB 3 VLM mở | Chênh lệch tuyệt đối TB giữa các VLM trên cùng ảnh | Điểm 0 trên GPT-5.4 |","|---|---:|---:|---:|"]
for m in M[:6]: rows.append(f"| {m} | {R['gpt_ratio'][m]:.2f} | {R['inter_vlm_absdiff'][m]:.3f} | {D[f'{m}|gpt54']['zero']*100:.1f}% |")
out['TRANSFER']="\n".join(rows)
# cohort
e31={"Ours-ERT":(0.6671,{"gemma4_e4b":0.6555,"qwen3_vl":0.7050,"internvl":0.7175,"gpt54":0.5905}),
"M-Attack-v2":(0.5783,{"gemma4_e4b":0.5500,"qwen3_vl":0.6505,"internvl":0.6615,"gpt54":0.4510}),
"MPC-Attack":(0.5701,{"gemma4_e4b":0.5305,"qwen3_vl":0.6515,"internvl":0.7045,"gpt54":0.3940}),
"FOA-Attack":(0.4763,{"gemma4_e4b":0.4330,"qwen3_vl":0.5515,"internvl":0.5815,"gpt54":0.3390}),
"M-Attack":(0.4306,{"gemma4_e4b":0.3980,"qwen3_vl":0.5220,"internvl":0.5385,"gpt54":0.2640})}
rows=["| Method | AvgSim 0–199 | AvgSim 200–499 | Δ AvgSim | Δ Gemma | Δ Qwen | Δ InternVL | Δ GPT-5.4 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
for m,(a,pv) in e31.items():
    n=D[f"{m}|AVG"]['mean']; dv=[D[f"{m}|{v}"]['mean']-pv[v] for v in V]
    rows.append(f"| {m} | {a:.4f} | {n:.4f} | {n-a:+.4f} | "+" | ".join(f"{x:+.3f}" for x in dv)+" |")
out['COHORT']="\n".join(rows)
json.dump(out,open('tables.json','w',encoding='utf8'),ensure_ascii=False)
print(out['VLM_gpt54']); print(out['TRANSFER']); print(out['COHORT'])
