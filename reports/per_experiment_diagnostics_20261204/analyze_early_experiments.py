"""Reproduce five saved-artifact reports. CPU only; no encoders, APIs or new attacks."""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
C = Path('C:/Users/Mario/Documents/ResearchReports')
A = C / 'osrt_ablation_20261201'
R41 = C / 'osrt_exp7_exp41_20261202/raw_results'
R3 = C / 'osrt_exp3_6_20261201/exp3_deep_analysis/raw'
MODELS = ('gpt5', 'internvl', 'qwen3_vl')
ARM = {'BASELINE':'LocalOT_historical','E1':'E1_OSRT_no_OT','E2':'E2_OSRT_visual_anchor','E3':'E3_OSRT_text_centroid','E4_1':'E41_OSRT_crop_multi_resolution'}
EVAL = {'BASELINE':A/'raw_evaluation_audit/E1','E1':A/'raw_evaluation_audit/E1','E2':A/'raw_evaluation_audit/E2','E3':R3/'evaluation/E3_OSRT_text_centroid','E4_1':R41/'evaluation/E41_OSRT_crop_multi_resolution'}
PINS = {}


def read(path):
    PINS[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf-8-sig'))


def mean(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return st.mean(v) if v else None


def fmt(value, digits=4):
    return 'NA' if value is None else f'{value:.{digits}f}'


def pearson(x, y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and st.pstdev(x)>0 and st.pstdev(y)>0 else None


def pixel_metrics(source, adv):
    PINS[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    PINS[str(adv)] = hashlib.sha256(adv.read_bytes()).hexdigest()
    s=np.asarray(Image.open(source).convert('RGB')).astype(float)
    d=np.asarray(Image.open(adv).convert('RGB')).astype(float)-s
    h,w=d.shape[:2];border=np.ones((h,w),bool);border[16:-16,16:-16]=False
    center=np.zeros((h,w),bool);center[56:168,56:168]=True
    return {'png_mean_abs_pixel_channel':float(np.abs(d).mean()),'png_rmse':float(np.sqrt((d*d).mean())),
        'png_linf':float(np.abs(d).max()),'png_changed_pixel_channel_fraction':float((d!=0).mean()),
        'png_border16_mean_abs':float(np.abs(d[border]).mean()),'png_center112_mean_abs':float(np.abs(d[center]).mean()),
        'png_border16_changed_fraction':float((d[border]!=0).mean()),'png_center112_changed_fraction':float((d[center]!=0).mean())}


conv=read(A/'convergence_analysis/convergence_metrics.json')
e3=read(REPO/'reports/exp3_deep_analysis_20261202/metrics_partial.json')
metrics={};caps={}
for key,arm in ARM.items():
    pairs=[{'pair_id':p,'scores':{},'caption_records':{}} for p in range(20)]
    for model in MODELS:
        folder=EVAL[key]/model
        rows=read(folder/'rows.json');bank=read(folder/'captions.json');scores=read(folder/'scores.json')
        chosen=[r for r in rows if r['config_id']==arm]
        assert len(chosen)==20 and {r['pair_id'] for r in chosen}==set(range(20))
        for r in chosen:
            p=pairs[r['pair_id']];p['scores'][model]=r['score']
            assert r['score']==scores[r['score_key']]['score']
            p['caption_records'][model]={'reference_key':r['reference'],'candidate_key':r['candidate'],
                'reference_caption':bank[r['reference']]['caption'],'candidate_caption':bank[r['candidate']]['caption'],
                'candidate_image_sha256':bank[r['candidate']].get('image_sha256')}
    for p in pairs:
        p['average_similarity']=mean(p['scores'].values());p['successes_ge_0.5']=sum(s>=.5 for s in p['scores'].values())
    metrics[key]={'arm':arm,'pairs':pairs,'coverage':{},'per_model':{m:{'mean':mean(p['scores'][m] for p in pairs),'successes':sum(p['scores'][m]>=.5 for p in pairs),'n':20} for m in MODELS}}
    metrics[key]['pooled']={'mean':mean(p['average_similarity'] for p in pairs),'successes':sum(p['successes_ge_0.5'] for p in pairs),'n':60}

for key in ('E1','E2'):
    m=metrics[key];arm=ARM[key]
    m['coverage']={'local_full_raw_rows':0,'archival_analyzed_rows':6000,'source_files_pinned':20,'kind':'compact statistics computed earlier from 20 complete 300-step traces; local analyzer_fixture excluded'}
    m['archival_trajectory_sources']=[x for x in conv['sources'] if '/'+arm+'/' in x['source']]
    m['all_steps_compact']=conv['summaries'][arm+'/all']
    m['phases_compact']={n.rsplit('/',1)[1]:v for n,v in conv['summaries'].items() if n.startswith(arm+'/phase/')}
    for p in m['pairs']:
        p.update(next(x for x in conv['pair_results'] if x['arm']==arm and x['pair_id']==p['pair_id']))
        p['gradient_loss_compact']=conv['summaries'][arm+f"/pair/{p['pair_id']:04d}"]

metrics['BASELINE']['coverage']={'local_full_raw_rows':0,'archival_analyzed_rows':None,'kind':'20 fixed endpoint images and 60 original caption/score records; no LocalOT optimization trajectory available'}
metrics['E3']['coverage']=dict(e3['coverage'],kind='partial saved audit; no full local trajectory',local_full_raw_rows=0)
metrics['E3']['selected_means']=e3['selected_means']
metrics['E3']['one_endpoint_diagnostic']=e3['endpoint_pair0_step300']
for p in metrics['E3']['pairs']:
    data=next(x for x in e3['pairs'] if x['pair_id']==p['pair_id'])
    p.update({k:v for k,v in data.items() if k not in ('caption_score_mean','baseline_score_mean','score_delta_vs_baseline') and not k.startswith('score_')})
    assert abs(p['average_similarity']-data['caption_score_mean'])<1e-9

raw_curves=[]
for p in metrics['E4_1']['pairs']:
    path=R41/'production'/ARM['E4_1']/ARM['E4_1']/f"{p['pair_id']:04d}"/'trajectory.jsonl'
    PINS[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
    ds=[r['fixed_distance_after'] for r in rows];tail=ds[-50:];raw_curves.append(ds)
    p.update(distance_step1=ds[0],distance_step50=ds[49],distance_step100=ds[99],distance_step200=ds[199],distance_final=ds[-1],
        best_distance=min(ds),best_step=int(np.argmin(ds))+1,endpoint_regret=ds[-1]-min(ds),late50_std=st.pstdev(tail),
        late50_slope_per_step=float(np.polyfit(range(50),tail,1)[0]),late50_increase_fraction=mean([b>a for a,b in zip(tail,tail[1:])]),
        delta_bound_final=rows[-1]['delta_bound_fraction'],elapsed_seconds=rows[-1]['elapsed_seconds'])
    get=lambda f,subset=rows:mean(f(r) for r in subset)
    p['gradient_loss_raw']={'loss_G_mean':get(lambda r:r['raw_losses']['G']),'loss_O_mean':get(lambda r:r['raw_losses']['O']),
        'norm_G_mean':get(lambda r:r['gradient_raw_l2']['G']),'norm_O_mean':get(lambda r:r['gradient_raw_l2']['O']),
        'cos_G_O_mean':get(lambda r:r['gradient_G_O_cosine']),'cos_G_O_negative_fraction':get(lambda r:r['gradient_G_O_cosine']<0),
        'actual_changed_fraction_mean':get(lambda r:r['coordinate_diagnostics']['actual_changed_fraction']),
        'outward_blocked_fraction_mean':get(lambda r:r['coordinate_diagnostics']['outward_blocked_fraction']),
        'leave_G_update_change_mean':get(lambda r:r['coordinate_diagnostics']['leave_one_out']['G']['actual_update_changed_fraction']),
        'leave_O_update_change_mean':get(lambda r:r['coordinate_diagnostics']['leave_one_out']['O']['actual_update_changed_fraction'])}
    p['selected_steps']=[{'step':r['step'],'D':r['fixed_distance_after'],'G':r['raw_losses']['G'],'O':r['raw_losses']['O'],
        'norm_G':r['gradient_raw_l2']['G'],'norm_O':r['gradient_raw_l2']['O'],'cos_G_O':r['gradient_G_O_cosine'],
        'blocked':r['coordinate_diagnostics']['outward_blocked_fraction'],'changed':r['coordinate_diagnostics']['actual_changed_fraction']} for r in rows if r['step'] in (1,10,50,100,200,300)]
    p['spatial']=pixel_metrics(path.parents[2]/'clean/source'/f"{p['pair_id']:04d}.png",path.parent/'adv.png')
metrics['E4_1']['coverage']={'local_full_raw_rows':6000,'pairs':20,'steps_per_pair':300,'kind':'complete raw trajectories, PNGs, captions/scores'}
metrics['E4_1']['step_means']=[{'step':s+1,'D':mean(c[s] for c in raw_curves)} for s in range(300)]
for p in metrics['BASELINE']['pairs']:
    p['spatial']=pixel_metrics(R41/'production'/ARM['E4_1']/'clean/source'/f"{p['pair_id']:04d}.png",EVAL['E4_1']/'historical_baseline_images'/f"pair_{p['pair_id']:04d}.png")

for key,m in metrics.items():
    matched=0
    for p in m['pairs']:
        ref=metrics['E1']['pairs'][p['pair_id']]
        p['score_difference_vs_E1']=p['average_similarity']-ref['average_similarity']
        p['matched_reference_models']=sum(p['caption_records'][model]['reference_key']==ref['caption_records'][model]['reference_key'] and p['caption_records'][model]['reference_caption']==ref['caption_records'][model]['reference_caption'] for model in MODELS)
        matched+=p['matched_reference_models']
    m['matched_E1_reference_count']=matched
    m['fully_successful_pairs']=sum(p['successes_ge_0.5']==3 for p in m['pairs'])
    m['failed_model_outcomes']=[{'pair_id':p['pair_id'],'model':model,'score':score,'E1_score':metrics['E1']['pairs'][p['pair_id']]['scores'][model]} for p in m['pairs'] for model,score in p['scores'].items() if score<.5]
    m['caption_regressions_vs_E1']=sorted([{'pair_id':p['pair_id'],'model':model,'score':score,'E1_score':metrics['E1']['pairs'][p['pair_id']]['scores'][model],
        'reference_caption':p['caption_records'][model]['reference_caption'],'candidate_caption':p['caption_records'][model]['candidate_caption'],
        'E1_caption':metrics['E1']['pairs'][p['pair_id']]['caption_records'][model]['candidate_caption']} for p in m['pairs'] for model,score in p['scores'].items()],key=lambda x:x['score']-x['E1_score'])[:3]
    dkey='D300' if key=='E3' else 'distance_final'
    if all(dkey in p for p in m['pairs']):m['pair_correlation_Dfinal_score']=pearson([p[dkey] for p in m['pairs']],[p['average_similarity'] for p in m['pairs']])

OUT.mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.bbox':'tight'})
fig,ax=plt.subplots(figsize=(6.5,3.1));x=np.arange(1,301)
for curve in raw_curves:ax.plot(x,curve,color='#0072B2',alpha=.14,lw=.6)
ax.plot(x,np.mean(raw_curves,axis=0),color='#D55E00',lw=1.6,label='20-pair mean')
ax.set(xlabel='Optimization step',ylabel='Fixed full-image surrogate D',title='E4.1: complete recorded trajectories');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/E4_1_fixed_D.svg');plt.close(fig)
for key in ('E1','E2','E3'):
    fig,axes=plt.subplots(1,2,figsize=(7,2.8))
    if key=='E3':
        ss=e3['selected_means'];xs=[d['step'] for d in ss]
        axes[0].scatter(xs,[d['distance_post'] for d in ss],s=23,label='Saved checkpoint means')
        for loss,c in [('G','#0072B2'),('O','#D55E00'),('T','#009E73')]:axes[1].scatter(xs,[d[loss] for d in ss],label=loss,s=20,color=c)
        axes[0].set_ylabel('Fixed D, post update');axes[1].set_ylabel('Loss, pre update')
    else:
        xs=[1,50,100,200,300];keys=['distance_step1','distance_step50','distance_step100','distance_step200','distance_final']
        axes[0].scatter(xs,[mean(p[k] for p in metrics[key]['pairs']) for k in keys],s=23)
        bins=[conv['summaries'][ARM[key]+f'/bin/{b:02d}'] for b in range(30)]
        for loss,color in [('loss_G','#0072B2'),('loss_O','#D55E00')]:axes[1].scatter([5.5+10*i for i in range(30)],[b[loss]['mean'] for b in bins],s=12,label=loss,color=color)
        axes[0].set_ylabel('Fixed D: saved selected checkpoints');axes[1].set_ylabel('Recorded 10-step bin mean loss')
    for ax in axes:ax.set_xlabel('Step');ax.grid(alpha=.15)
    axes[1].legend();fig.suptitle(key+': compact saved aggregates, no interpolated raw curve');fig.tight_layout();fig.savefig(OUT/f'figures/{key}_compact_points.svg');plt.close(fig)

def heading(m):
    return f"AvgSim **{m['pooled']['mean']:.4f}**, ASR score≥0,5 **{m['pooled']['successes']}/60**; {m['fully_successful_pairs']}/20 cặp đạt3/3. Ba VLM chung cặp không phải60 ảnh độc lập."


FORMULAS={
 'BASELINE':'Baseline lưu sẵn OSRT + Local OT. Không có raw optimizer config/gradient đủ để kiểm chứng định lượng từng hạng trong run này. Không suy ra tác dụng Local OT từ chênh điểm endpoint, vì thiếu đối chứng cùng-state và gradient Local OT.',
 'E1':'G = −mean_5views sum_3models w_m cos(a_m,t_fused,m); O = mean_5views mean_3models cos(a_m,o_m); cập nhật sign(∇G+∇O), beta1, alpha1, delta±16. t_fused=normalize(0,6 image_target_crop+0,4 text_singleton); o là source-fused trực giao target-fused. Năm photo dùng chung một ADV crop/bước; full-photo chỉ tính detached weights.',
 'E2':'Giữ G/O của E1, thêm visual-anchor FG. Gradient FG được chiếu khi xung đột G và cân bằng theo norm, rồi cộng với G+O trước sign/projection. FG raw scalar và lambda không tương đương tỷ lệ cập nhật pixel; compact có actual-update leave-out. Không đồng nhất visual anchor với Local OT.',
 'E3':'Giữ G/O lịch sử, thêm T = mean_3models[1−cos(image_adv_full,text_centroid_5captions)] với hệ số1. T đi qua full image, trong khi G/O đi qua crop/photo. Nhiễu vẫn là delta full224; hỗ trợ gradient của từng nhánh khác nhau. T và G có reductions khác nhau.',
 'E4_1':'Giữ G/O, target crop và năm photo của E1. ADV từng view: photo → seeded crop → down/up resolution56,112,168,196,224 → CLIP224. Target không nhận down/up tương ứng. G là weighted sum3, O mean3, cả hai mean5. Full-photo controller giữ lịch sử code; applied weight=3softmax(r_crop/(r_full+1e−8)).'}

for key,m in metrics.items():
    lines=[f'# {key}: chẩn đoán riêng từ artifact đã lưu','',
      'Mục tiêu: nhận diện các mẫu thành công/thất bại và dấu hiệu tối ưu có thể kiểm tra lại; không thay loss, không chạy model hoặc sinh lại caption.','',heading(m),'',
      '## Phạm vi và provenance','',f"Coverage: `{json.dumps(m['coverage'],ensure_ascii=False)}`. Raw thiếu tại máy này không có nghĩa run gốc chưa tối ưu. SHA các input trong [early_input_manifest.json](early_input_manifest.json). Số liệu máy đọc ở [early_experiment_metrics.json](early_experiment_metrics.json).",'',
      f"Đối chiếu reference với E1: **{m['matched_E1_reference_count']}/60** key + caption text trùng. Judge gpt-4o-mini; clean-target caption của chính từng VLM. Không dùng cosine CLIP làm ASR.",'',
      '## Loss và pipeline thực thi','',FORMULAS[key],'',
      '## Điểm theo model','', '| Model | AvgSim | Score≥0,5 |','|---|---:|---:|']
    for model,d in m['per_model'].items():lines.append(f"| {model} | {d['mean']:.4f} | {d['successes']}/20 |")
    if key=='E2':lines+=['','**Caveat baseline cache:** baseline trong evaluation E2 là0,7267; baseline cố định E1 là0,7300. Không dùng chênh lệch hai realization baseline này để quy kết FG. So E2−E1 dưới đây là ghép reference/caption, vẫn mang nhiễu judge/candidate realization.']
    lines+=['','## Toàn bộ 20 mẫu','', 'Điểm Gpt/Intern/Qwen là judge. D là fixed full-frame fused surrogate; loss là pre-update còn D post-update. Không trừ trực tiếp hai đại lượng khác thời điểm để suy ra quan hệ nhân quả.','',
      '| Pair | GPT | Intern | Qwen | Mean | ASR/3 | Δmean−E1 | D1 | D300 | Best step | Tail50 σD | norm G mean | norm O mean | cos(G,O) mean | Bound cuối |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p in m['pairs']:
        q=p.get('gradient_loss_compact',{});raw=p.get('gradient_loss_raw',{})
        val=lambda name:q.get(name,{}).get('mean')
        lines.append('| '+ ' | '.join([f"{p['pair_id']:04d}",*[fmt(p['scores'][model],2) for model in MODELS],fmt(p['average_similarity']),str(p['successes_ge_0.5']),fmt(p['score_difference_vs_E1']),fmt(p.get('distance_step1',p.get('D1'))),fmt(p.get('distance_final',p.get('D300'))),str(p.get('best_step','NA')),fmt(p.get('late50_std')),fmt(val('norm_G') if q else raw.get('norm_G_mean'),6),fmt(val('norm_O') if q else raw.get('norm_O_mean'),6),fmt(val('cos_G_O') if q else raw.get('cos_G_O_mean')),fmt(p.get('delta_bound_final'))])+' |')
    if key in ('E1','E2'):
        lines+=['','## Hội tụ, loss và ảnh hưởng gradient — compact archival','',f"![Các điểm/checkpoint đã lưu](figures/{key}_compact_points.svg)",'','Các chấm là checkpoint hoặc bin đã lưu, không phải đường300 điểm tái tạo. Mỗi bảng dưới là mean trên các row/phase đã phân tích trước đó; không có vector gradient để đo temporal direction drift.','', '| Phase | G | O | norm G | norm O | cos(G,O) | Tỷ lệ cos<0 | Bound |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for phase,s in m['phases_compact'].items():
            v=lambda n:s.get(n,{}).get('mean')
            lines.append('| '+phase+' | '+' | '.join(fmt(v(n),6 if n.startswith('norm_') else 4) for n in ('loss_G','loss_O','norm_G','norm_O','cos_G_O','conflict_G_O','delta_bound_fraction'))+' |')
        if key=='E2':
            s=m['all_steps_compact'];v=lambda n:s.get(n,{}).get('mean')
            lines+=['',f"Visual-anchor: raw FG/G norm mean={fmt(v('raw_FG_over_G'))}; applied FG/G={fmt(v('applied_FG_over_G'))}; mean actual update changed fraction khi bỏ FG={fmt(v('fg_changed_update_fraction'))}; cos(FG,G)={fmt(v('cos_FG_G'))}. Gradient gần trực giao vẫn có thể đổi sign nhiều pixel; đây là đo cơ chế, không chứng minh caption hiệu quả."]
        lines+=['',f"Mean D300={mean(p['distance_final'] for p in m['pairs']):.6f}; mean regret(D300−minD)={mean(p['endpoint_regret'] for p in m['pairs']):.6f}; mean tail50 σD={mean(p['late50_std'] for p in m['pairs']):.6f}. Tương quan pair-level D300 với judge mean={fmt(m['pair_correlation_Dfinal_score'])}; n20, mô tả và không nhân quả."]
    if key=='E3':
        lines+=['','## Hội tụ và lực kéo text — dữ liệu một phần','', '![Checkpoint means, không nội suy](figures/E3_compact_points.svg)','', '| Step | G | O | T | D post | cos(text) pre | norm G | norm T | blocked |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s in e3['selected_means']:lines.append('| '+str(s['step'])+' | '+' | '.join(fmt(s.get(n),6 if n.startswith('norm_') else 4) for n in ('G','O','T','distance_post','text_cos_pre','norm_G','norm_T','blocked'))+' |')
        lines+=['',f"Mean bestD={mean(p['bestD'] for p in m['pairs']):.4f}, D300={mean(p['D300'] for p in m['pairs']):.4f}, endpoint regret={mean(p['final_minus_best'] for p in m['pairs']):.4f}. Số best-step và tail300 jitter từng mẫu: NA. Chỉ pair0000 bước300 có detailed endpoint gradient: T leave-out actual update changed={fmt(e3['endpoint_pair0_step300'].get('T_leave_actual_changed'))}; không ngoại suy ra20 cặp."]
    if key=='E4_1':
        lines+=['','## Hội tụ và gradient — raw6000 rows','', '![Toàn bộ đường D thật](figures/E4_1_fixed_D.svg)','',f"Mean D1={mean(p['distance_step1'] for p in m['pairs']):.4f}; D300={mean(p['distance_final'] for p in m['pairs']):.4f}; mean tail50 σD={mean(p['late50_std'] for p in m['pairs']):.5f}; mean endpoint regret={mean(p['endpoint_regret'] for p in m['pairs']):.5f}. Các đường mảnh là20 pair, đường đậm là mean.",'', '| Pair | G mean | O mean | cos<0 fraction | Actual changed/channel | Outward blocked | Bỏ G đổi update | Bỏ O đổi update |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for p in m['pairs']:
            d=p['gradient_loss_raw'];lines.append('| '+f"{p['pair_id']:04d}"+' | '+' | '.join(fmt(d[n]) for n in ('loss_G_mean','loss_O_mean','cos_G_O_negative_fraction','actual_changed_fraction_mean','outward_blocked_fraction_mean','leave_G_update_change_mean','leave_O_update_change_mean'))+' |')
        lines+=['','Các leave-out fractions dùng cùng state, sign và delta clamp; mẫu số B×C×H×W. Actual gradient·executed_step chưa ghi trong log này: không thay nó bằng total_gradient·component. Không có vector gradient từng bước để suy ra hướng temporal hay local minimum.']
    if key in ('BASELINE','E4_1','E3'):
        lines+=['','## Nhiễu pixel ở endpoint','', 'Các số PNG là hiệu RGB đã lượng tử hóa trừ clean source. L1/RMSE/L∞ tính đơn vị0–255; changed fraction trên H×W×3 pixel-channel. Border là khung16px, center là112×112 giữa ảnh; đây không phải attention mask hoặc gradient magnitude.','', '| Pair | mean abs delta PNG | RMSE | L∞ | changed/channel | Border16 L1 | Center112 L1 |','|---|---:|---:|---:|---:|---:|---:|']
        for p in m['pairs']:
            s=p.get('spatial',{});lines.append('| '+f"{p['pair_id']:04d}"+' | '+' | '.join(fmt(s.get(k,p.get(old) if old else None)) for k,old in [('png_mean_abs_pixel_channel','pixel_l1'),('png_rmse','pixel_rmse'),('png_linf',None),('png_changed_pixel_channel_fraction',None),('png_border16_mean_abs',None),('png_center112_mean_abs',None)])+' |')
    else:lines+=['','Nhiễu spatial endpoint PNG: NA tại local; delta-bound compact không phải tỷ lệ pixel không đổi hoặc visible clamp.']
    lines+=['','## Ca cụ thể so E1','',f"Có {len(m['failed_model_outcomes'])} outcome model với score<0,5; {20-m['fully_successful_pairs']} cặp có ít nhất một VLM thất bại. Nhóm thất bại nhỏ không đủ để phân loại nguyên nhân chắc chắn."]
    if m['failed_model_outcomes']:
        lines+=['', 'To?n b? outcomes score<0,5: '+ '; '.join(f"pair {x['pair_id']:04d}/{x['model']}={x['score']:.2f} (E1 {x['E1_score']:.2f})" for x in m['failed_model_outcomes'])+'.']
    chosen=list(m['caption_regressions_vs_E1'])
    if key=='E1' and m['failed_model_outcomes']:
        failure=m['failed_model_outcomes'][0]; pp=m['pairs'][failure['pair_id']];cc=pp['caption_records'][failure['model']]
        chosen=[dict(failure,reference_caption=cc['reference_caption'],candidate_caption=cc['candidate_caption'],E1_caption=cc['candidate_caption'])]+chosen[:1]
    for c in chosen:
        lines+=['',f"- Pair **{c['pair_id']:04d} / {c['model']}**: score {c['score']:.2f}, E1 {c['E1_score']:.2f}. Reference: “{c['reference_caption']}” Candidate: “{c['candidate_caption']}” E1: “{c['E1_caption']}”. Chênh wording/đối tượng là bằng chứng đầu ra; chưa định vị token hoặc loss gây ra."]
    lines+=['','## Thông tin còn thiếu và giả thuyết kiểm chứng','',
      'Image/source/text cosine riêng: NA nếu không được log. Fused cosine không tự tách thành ba cosine; không kết luận anisotropy, covariance rank hoặc mất thông tin embedding khi thiếu vector. Per-pixel grad maps, temporal gradient vector angle, same-state encoder intervention và token grounding: NA. G/O/T pre-update có target/crop/weights thay đổi; không dùng độ rung scalar để chứng minh local minimum.','',
      'Bước tiếp theo có thể bác bỏ: giữ nguyên source/crop/photo/target/detached weights, ghi từng component gradient, actual-step dot, visible/quantized step và finite same-view loss probe; so với endpoint caption trên cùng reference. Đây là đề xuất đo, chưa chạy. Với baseline cần khôi phục trace Local OT trước khi nói nó vô hiệu; với E2 phải dùng đúng realization baseline cache.','']
    (OUT/f'{key}.md').write_text('\n'.join(lines),encoding='utf-8')

(OUT/'early_experiment_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(OUT/'early_input_manifest.json').write_text(json.dumps({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'inputs':PINS},indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:{'pooled':v['pooled'],'coverage':v['coverage'],'reference_matches':v['matched_E1_reference_count'],'failures':len(v['failed_model_outcomes'])} for k,v in metrics.items()},indent=2))
