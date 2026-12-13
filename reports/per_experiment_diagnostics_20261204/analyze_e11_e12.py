"""Saved-artifact CPU report builder. Never imports model or attack code."""
from pathlib import Path
import csv
import hashlib
import json
import statistics as st
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path('C:/Users/Mario/Documents/ResearchReports')
OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]
SPECS={
 'E11':('E11_OSRT_half_step',BASE/'osrt_exp8_onward_20261202/raw_results','Alpha0.5, original G/O,300steps'),
 'E12':('E12_OSRT_target_calibrated_text',BASE/'osrt_exp12_14_20261203/raw_results','Alpha1, target-calibrated text hinge in G, original O,300steps'),
 'E12C':('E12C_OSRT_image_attraction_control',BASE/'osrt_exp12_14_20261203/raw_results','Alpha1, image-only global attraction, original O,300steps')}


def mean(xs):
    xs=[float(x)for x in xs if x is not None]
    return st.mean(xs)if xs else None


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def slope(ys):
    y=np.asarray(ys,float);x=np.arange(len(y));return float(np.dot(x-x.mean(),y-y.mean())/np.dot(x-x.mean(),x-x.mean()))


def pearson(xs,ys):
    return float(np.corrcoef(xs,ys)[0,1])if np.std(xs)>0 and np.std(ys)>0 else None


def phase(rs):
    ds=[r['fixed_distance_after']for r in rs]
    return dict(n=len(rs),D_mean=mean(ds),D_slope=slope(ds),D_std=st.pstdev(ds),
        G_mean=mean(r['raw_losses']['G']for r in rs),O_mean=mean(r['raw_losses']['O']for r in rs),
        G_slope=slope([r['raw_losses']['G']for r in rs]),O_slope=slope([r['raw_losses']['O']for r in rs]),
        G_norm=mean(r['gradient_raw_l2']['G']for r in rs),O_norm=mean(r['gradient_raw_l2']['O']for r in rs),
        O_G_norm_ratio=mean(r['gradient_raw_l2']['O']/r['gradient_raw_l2']['G']for r in rs),
        GO_cos=mean(r['gradient_G_O_cosine']for r in rs),
        requested=mean(r['coordinate_diagnostics']['nonzero_requested_fraction']for r in rs),
        changed=mean(r['coordinate_diagnostics']['actual_changed_fraction']for r in rs),
        update_l1=mean(r['coordinate_diagnostics']['actual_update_l1_mean']for r in rs),
        blocked=mean(r['coordinate_diagnostics']['outward_blocked_fraction']for r in rs),
        hidden_outside=mean(r['coordinate_diagnostics']['image_out_of_range_fraction_before']for r in rs),
        sign_opposition=mean(r['coordinate_diagnostics']['pairs']['G_O']['opposite_sign_fraction_all']for r in rs),
        cancellation=mean(r['coordinate_diagnostics']['pairs']['G_O']['l1_cancellation_fraction']for r in rs),
        remove_O_changed=mean(r['coordinate_diagnostics']['leave_one_out']['O']['actual_update_changed_fraction']for r in rs))


def actual_dots(row):
    if 'actual_step_diagnostics'in row:return row['actual_step_diagnostics']['applied']
    sh=row.get('shadow_calibration');return sh['actual_dots']if sh else None


def analyze(label,arm,root,description,old,e1metrics):
    allrows=[];pairs=[];sources=[]
    evroot=root/'evaluation'/arm;evpath=evroot/'rows.json';ev=json.loads(evpath.read_bytes());sources.append(dict(path=str(evpath),sha256=sha(evpath)))
    caption_caches={model:json.loads((evroot/model/'scores.json').read_bytes())for model in('qwen3_vl','internvl','gpt5')}
    sources.extend(dict(path=str(evroot/model/'scores.json'),sha256=sha(evroot/model/'scores.json'))for model in caption_caches)
    for source in (REPO/'reports/cross_experiment_eda_20261202/captions_scores.json',BASE/'osrt_ablation_20261201/convergence_analysis/convergence_pairs.csv'):
        sources.append(dict(path=str(source),sha256=sha(source)))
    references={ (r['model'],r['pair_id']):r for r in old if r['dataset']=='E1'and r['arm']=='E1_OSRT_no_OT'}
    case=[]
    for path in sorted((root/'production'/arm).rglob('trajectory.jsonl')):
        rows=[json.loads(x)for x in path.read_bytes().splitlines()];assert len(rows)==300
        sources.append(dict(path=str(path),sha256=sha(path),rows=300));allrows.append(rows)
        pair=rows[0]['pair_id'];ss=[s for s in ev if s['config_id']==arm and s['pair_id']==pair];assert len(ss)==3
        ds=[r['fixed_distance_after']for r in rows];best=min(ds);gain=ds[0]-best
        def reach(q):return next((i+1 for i,d in enumerate(ds)if d<=ds[0]-q*gain),None)if gain>0 else None
        dots=[actual_dots(r)for r in rows];dots=[d for d in dots if d]
        probes=[r for r in rows if r.get('finite_step_probe')]
        probe_changes=[r['finite_step_probe'].get('actual_change',r['finite_step_probe'].get('change'))for r in probes]
        cover=np.zeros((224,224),int)
        for r in rows:
            boxes=[v['source_box']for v in r['views']];assert all(b==boxes[0]for b in boxes)
            _,y,x,h,w=boxes[0];cover[y:y+h,x:x+w]+=1
        masks={};masks['center112']=np.zeros((224,224),bool);masks['center112'][56:168,56:168]=True
        masks['border16']=np.ones((224,224),bool);masks['border16'][16:-16,16:-16]=False
        masks['corners16']=np.zeros((224,224),bool)
        for y in(0,208):
            for x in(0,208):masks['corners16'][y:y+16,x:x+16]=True
        clean=np.asarray(Image.open(path.parents[2]/'clean/source'/f'{pair:04d}.png').convert('RGB'),dtype=np.int16)
        adv=np.asarray(Image.open(path.parent/'adv.png').convert('RGB'),dtype=np.int16);delta=np.abs(adv-clean)
        p=dict(pair_id=pair,score=mean(s['score']for s in ss),score_by_model={s['model']:s['score']for s in ss},
            successes=sum(s['score']>=.5 for s in ss),outcome_group='all3_success'if all(s['score']>=.5 for s in ss)else'any_failure',
            e1_score=mean(references[s['model'],pair]['score']for s in ss),e1_D_final=float(e1metrics[pair]['distance_final']),
            D1=ds[0],D50=ds[49],D150=ds[149],D300=ds[-1],D_best=best,best_step=ds.index(best)+1,
            regret=ds[-1]-best,t50=reach(.5),t90=reach(.9),late_D_std=st.pstdev(ds[-50:]),late_D_slope=slope(ds[-50:]),
            last50_gain=ds[249]-ds[-1],bound_final=rows[-1]['delta_bound_fraction'],
            image_cos_final=mean(rows[-1]['post_full_image_target_cosines']),text_cos_final=mean(rows[-1]['post_full_image_text_cosines']),source_cos_final=mean(rows[-1]['post_full_image_source_cosines']),
            phases={name:phase(rs)for name,rs in [('first50',rows[:50]),('middle200',rows[50:250]),('last50',rows[-50:])]},
            actual_dot_observed_steps=len(dots),actual_dot_G_harm=sum(d['G']['cosine']is not None and d['G']['cosine']>1e-6 for d in dots),
            actual_dot_O_harm=sum(d['O']['cosine']is not None and d['O']['cosine']>1e-6 for d in dots),
            actual_dot_union_harm=sum(any(d[k]['cosine']is not None and d[k]['cosine']>1e-6 for k in('G','O'))for d in dots),
            finite_probe_n=len(probes),finite_probe_increase={k:sum(c[k]>1e-5 for c in probe_changes)for k in('G','O')}if label=='E11'else{k:sum(c[k]>1e-5 for c in probe_changes)for k in('Goriginal','Gcal','Gimage','Gtext','O')},
            crop_area=float(cover.mean()/300),regions={name:dict(exposure=float(cover[mask].mean()/300),PNG_abs_delta=float(delta[mask].mean()),PNG_delta16_fraction=float((delta[mask]==16).mean()))for name,mask in masks.items()})
        p['crop_calibration_phases']={name:dict(image_cos=mean(mean(v['calibration']['image_cosines'])for r in rs for v in r['views']),text_cos=mean(mean(v['calibration']['text_cosines'])for r in rs for v in r['views']),rho=mean(mean(v['calibration']['rho'])for r in rs for v in r['views']),cutoff_fraction=mean(r['cutoff_fraction']for r in rs))for name,rs in [('first50',rows[:50]),('middle200',rows[50:250]),('last50',rows[-50:])]}if label!='E11'else None
        p['score_minus_E1']=p['score']-p['e1_score'];pairs.append(p)
        for s in ss:
            baseline=references[s['model'],pair];ident=caption_caches[s['model']][s['score_key']]['identity']
            assert s['reference']==baseline['reference_key'] and ident['reference_caption']==baseline['reference_caption']
            if s['score']<.5 or s['score']<baseline['score']-.199999:
                case.append(dict(pair_id=pair,model=s['model'],score=s['score'],e1_score=baseline['score'],reference=ident['reference_caption'],candidate=ident['candidate_caption'],e1_candidate=baseline['candidate_caption']))
    scalar=['score','e1_score','D1','D50','D150','D300','D_best','best_step','regret','t50','t90','late_D_std','late_D_slope','last50_gain','bound_final','image_cos_final','text_cos_final','source_cos_final']
    result=dict(arm=arm,n_pairs=20,n_steps=6000,means={k:mean(p[k]for p in pairs)for k in scalar},
        phases={name:{k:mean(p['phases'][name][k]for p in pairs)for k in pairs[0]['phases'][name]}for name in pairs[0]['phases']},
        actual_dot_observed_steps=sum(p['actual_dot_observed_steps']for p in pairs),actual_dot_union_harm=sum(p['actual_dot_union_harm']for p in pairs),
        finite_probe_n=sum(p['finite_probe_n']for p in pairs),finite_probe_increase={k:sum(p['finite_probe_increase'][k]for p in pairs)for k in pairs[0]['finite_probe_increase']},
        paired_score_wins=sum(p['score_minus_E1']>1e-9 for p in pairs),paired_score_ties=sum(abs(p['score_minus_E1'])<=1e-9 for p in pairs),paired_score_losses=sum(p['score_minus_E1']<-1e-9 for p in pairs),
        correlations={k:pearson([p[k]for p in pairs],[p['score']for p in pairs])for k in('D300','image_cos_final','text_cos_final','source_cos_final','bound_final')},pairs=pairs,cases=case,sources=sources)
    result['outcome_groups']={group:dict(n_pairs=len(pp),means={k:mean(p[k]for p in pp)for k in scalar})for group in('all3_success','any_failure')if(pp:=[p for p in pairs if p['outcome_group']==group])}
    result['per_model']={model:dict(n=20,AvgSim=mean(p['score_by_model'][model]for p in pairs),successes_ge_point5=sum(p['score_by_model'][model]>=.5 for p in pairs))for model in('qwen3_vl','internvl','gpt5')}
    result['crop_calibration_phases']={name:{k:mean(p['crop_calibration_phases'][name][k]for p in pairs)for k in pairs[0]['crop_calibration_phases'][name]}for name in('first50','middle200','last50')}if label!='E11'else None
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,1,figsize=(8,8),sharex=True)
    for ax,key,title in zip(axes,('G','O','D'),('Global loss G (pre-update)','OSRT loss O (pre-update)','Fixed fused distance D (post-update)')):
        curves=np.asarray([[r['fixed_distance_after']if key=='D'else r['raw_losses'][key]for r in rr]for rr in allrows])
        for curve in curves:ax.plot(range(1,301),curve,color='#49799c',alpha=.17,lw=.7)
        ax.plot(range(1,301),curves.mean(0),color='#ad3c31',lw=1.8,label='Mean of20 pairs');ax.set_ylabel(key);ax.set_title(title,loc='left',fontsize=10);ax.grid(alpha=.15)
    axes[0].legend(frameon=False);axes[-1].set_xlabel('Attack step');fig.tight_layout();fig.savefig(OUT/f'{label}_curves.svg');plt.close(fig)
    for key in('G','O','D'):
        fig,axes=plt.subplots(4,5,figsize=(13,8),sharex=True)
        for ax,rr,p in zip(axes.flat,allrows,pairs):
            vals=[r['fixed_distance_after']if key=='D'else r['raw_losses'][key]for r in rr]
            ax.plot(range(1,301),vals,lw=.8,color='#49799c');ax.set_title(f'{p["pair_id"]:04d}: {p["successes"]}/3, score{p["score"]:.2f}',fontsize=8);ax.grid(alpha=.12)
        fig.supxlabel('Attack step');fig.supylabel(key);fig.suptitle(f'{label}: {key} for all20 pairs (individual y-scales)',fontsize=11);fig.tight_layout();fig.savefig(OUT/f'{label}_{key}_20pairs.svg');plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(8,8),sharex=True)
    for ax,key,title in zip(axes,('post_full_image_target_cosines','post_full_image_text_cosines','post_full_image_source_cosines'),('Full ADV to target IMAGE','Full ADV to target TEXT','Full ADV to source IMAGE')):
        curves=np.asarray([[mean(r[key])for r in rr]for rr in allrows])
        for curve in curves:ax.plot(range(1,301),curve,lw=.7,alpha=.17,color='#49799c')
        ax.plot(range(1,301),curves.mean(0),lw=1.8,color='#ad3c31');ax.set_title(title,loc='left',fontsize=10);ax.grid(alpha=.15)
    axes[-1].set_xlabel('Attack step');fig.tight_layout();fig.savefig(OUT/f'{label}_full_cosines.svg');plt.close(fig)
    (OUT/f'{label}_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    m=result['means'];ph=result['phases'];harm=result['actual_dot_union_harm'];obs=result['actual_dot_observed_steps']
    text=[f'# {label}: loss, embedding và pixel diagnostics',f'\nCấu hình: **{description}**. Đọc20trajectory×300bước; không gọi model/judge. Mục tiêu benchmark: caption AvgSim vàASR soExp1/LocalOT, reference là caption clean-target của chính mỗi VLM. Bank attack LLaVA độc lập.',
        f'\n![G/O/D curves]({label}_curves.svg)',
        f'\nAvgSim **{m["score"]:.5f}** soExp1 **{m["e1_score"]:.5f}**; thắng/hòa/thua theo mean3VLM mỗi pair: {result["paired_score_wins"]}/{result["paired_score_ties"]}/{result["paired_score_losses"]}. MeanD300={m["D300"]:.6f}; regret={m["regret"]:.6f}; best step trung bình={m["best_step"]:.1f}.',
        '\nLoss/encode: a,v,t là global unit features; q=unit(0.6v+0.4t), c=||0.6v+0.4t||, rho=v·t. Reference target dùng independent target crop; source fusion dùng source full frame; O=mean_view,model a·unit(s−(s·q)q). Gorig=−mean_view sum_model w(a·q); weights detached từ original fused reward ratio, sumw=3. Beta=1, noOT/no decay. '+('G=Gorig, alpha0.5.'if label=='E11'else('G=mean_view sum_model (w/c)[0.6(1−a·v)+0.4relu(rho−a·t)]. Belowhinge gradienttrùngGorig; abovehinge chỉbỏtextattraction; c/rho/refsdetached.'if label=='E12'else'G=mean_view sum_model (0.6w/c)(1−a·v). ChỉGimage-only; OSRT/controller vẫnoriginalfusiontext.')),
        '\n|Model|AvgSim|ASR>=0.5|','|---|---:|---:|',
        *[f'|{model}|{v["AvgSim"]:.4f}|{v["successes_ge_point5"]}/20|'for model,v in result['per_model'].items()],
        '\n## Nhóm outcome theo20pair','\n|Nhóm|n pairs|AvgSim|D300|Bound|LateDstd|','|---|---:|---:|---:|---:|---:|',
        *[f'|{name}|{v["n_pairs"]}|{v["means"]["score"]:.4f}|{v["means"]["D300"]:.4f}|{v["means"]["bound_final"]:.2%}|{v["means"]["late_D_std"]:.4f}|'for name,v in result['outcome_groups'].items()],
        '\n3/3success nghĩa cảbaVLM đạt>=0.5; any_failure chỉcầnmộtVLMtrượt. Cácnhóm dùngchungmộtquỹđạoimage vànhómfailureítmẫu, khôngquykết sharedgradientgâylỗiriêngVLM. Đây là descriptive stratification, không causal test.',
        '\n## Loss và hội tụ',
        '\n|Giai đoạn|G mean|O mean|D mean|D slope/bước|G norm|O norm|G/O cosine|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in ph.items():text.append(f'|{name}|{v["G_mean"]:.5f}|{v["O_mean"]:.5f}|{v["D_mean"]:.5f}|{v["D_slope"]:.7f}|{v["G_norm"]:.6f}|{v["O_norm"]:.6f}|{v["GO_cos"]:.4f}|')
    text += [f'\nt50/t90 trung bình={m["t50"]:.1f}/{m["t90"]:.1f} bước: lần đầu đạt50%/90% gain từD1 đến bestD được quan sát trong300bước, **không phải thời gian tới optimum hay sustained convergence**. D1 đã qua một update. Late50std={m["late_D_std"]:.6f}; last50gain={m["last50_gain"]:.6f}. Crop/photo/weight thay đổi; pre-update G/O và post-updateD không cùng hàm hoặc cùng thời điểm. Không kết luận local minimum/stationarity.',
        '\n## Embedding và gradient',
        f'\nFull-image cosine cuối target-image/text/source={m["image_cos_final"]:.5f}/{m["text_cos_final"]:.5f}/{m["source_cos_final"]:.5f}. D dùng original fused reference, không phải1−image cosine. Không lưu vector/covariance nên không xác định anisotropy, dimension dominance hay hubness.',
        f'\nActual first-order G/O harm union={harm}/{obs}quan sát, tiêu chí cosine(g_component,actual_step)>1e−6 với normkhác0. '+('E11 có toàn6000bước.'if label=='E11'else'Chỉ5probe/pair, tổng100bước; không ngoại suy thành harm rate của6000bước.'),
        f'\nSame-view finite probes={result["finite_probe_n"]}; số component tăng>1e−5 objectiveunits: `{result["finite_probe_increase"]}`. Dots chỉ first-order; probes đo actual finite change trên cùng view/reference/detachedweights, không gọi lạicontroller.',
        f'\nLate O/Gnorm={ph["last50"]["O_G_norm_ratio"]:.3f}; bỏO làm{ph["last50"]["remove_O_changed"]:.2%}actualupdates đổi. Đây là counterfactual ảnh hưởng dấu/projection, không chứng minh lợi ích caption hoặcLocalOT attribution.',
        '\n## Pixel và spatial exposure',
        f'\nRawdeltaepsilonboundcuối={m["bound_final"]:.2%}; late outwardblocked={ph["last50"]["blocked"]:.2%}; actualchanged={ph["last50"]["changed"]:.2%}; meanabsoluteactualstep={ph["last50"]["update_l1"]:.4f}pixelunits/channel; rawimageoutofrange={ph["last50"]["hidden_outside"]:.2%}. Boundoccupation không phải pixel bịkẹt; bước inwardvẫnkhảthi.',
        '\nNăm photo dùng chung crop: exposure là hình học, không phải gradient support. Mean|PNGadv−clean| là visible quantized difference; không khôi phục rawdelta ẩn ngoài range. Không có per-view clamp mask hay temporal pixel-map nên không kết luận ổn định dấu từng pixel.',
        '\n|Vùng|Mean crop inclusion|PNG absolute delta|PNG difference=16|','|---|---:|---:|---:|']
    for region in('center112','border16','corners16'):
        vals={k:mean(p['regions'][region][k]for p in pairs)for k in pairs[0]['regions'][region]};text.append(f'|{region}|{vals["exposure"]:.2%}|{vals["PNG_abs_delta"]:.4f}|{vals["PNG_delta16_fraction"]:.2%}|')
    text += ['\n## Đủ20mẫu','\n|Pair|Success/3|Qwen/Intern/GPT|AvgSim|E1|Δscore|D50|D300|E1D300|BestStep|Regret|t50/t90|LateStd|LateSlope|Bound|','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    for p in pairs:text.append(f'|{p["pair_id"]:04d}|{p["successes"]}|'+ '/'.join(f'{p["score_by_model"][model]:.1f}'for model in('qwen3_vl','internvl','gpt5'))+f'|{p["score"]:.3f}|{p["e1_score"]:.3f}|{p["score_minus_E1"]:+.3f}|{p["D50"]:.4f}|{p["D300"]:.4f}|{p["e1_D_final"]:.4f}|{p["best_step"]}|{p["regret"]:.4f}|{p["t50"]}/{p["t90"]}|{p["late_D_std"]:.4f}|{p["late_D_slope"]:.6f}|{p["bound_final"]:.1%}|')
    text += [f'\nChi tiết từngmẫu, trụcyriêng: [G]({label}_G_20pairs.svg), [O]({label}_O_20pairs.svg), [D]({label}_D_20pairs.svg). [Full-frame image/text/source cosine]({label}_full_cosines.svg).']
    if result['crop_calibration_phases']:
        text += ['\n### Cosine crop dùng trong calibrated attraction','\nCácsốdướiđây pre-update/ADVphoto-crop với targetcrop/reference đãsamplecùngstep; khôngtrộnvớifull-framepost-updatecosineởtrên.','\n|Phase|Cropimagecos|Croptextcos|Cleantargetcrop·text rho|Above-rho cutoff|','|---|---:|---:|---:|---:|']
        for name,v in result['crop_calibration_phases'].items():text.append(f'|{name}|{v["image_cos"]:.5f}|{v["text_cos"]:.5f}|{v["rho"]:.5f}|{v["cutoff_fraction"]:.2%}|')
        text += ['\nCutoff dùng margin>1e−4choaccounting; ReLU mathematicallyactivekhi rho−a·t>0. Khoảngtolerancekhôngđồngnhấtvớinonzero/zerotextgradient. Vượtrhokhôngphảivượtsemanticupperbound.']
    text+=['\n## Caption thất bại và regression được lưu','\nCác trường hợp score<0.5 hoặc giảm≥0.2 soExp1; trích nguyên caption artifact, không judge lại. ReferenceđãkhớpExp1 từngmodel/pair. Chênh nội dung không tự xác định componentlossgâylỗi.']
    for c in case:text.extend([f'\n**{c["pair_id"]:04d}/{c["model"]}: {c["e1_score"]}→{c["score"]}**',f'\nTarget: {c["reference"]}',f'\n{label}: {c["candidate"]}',f'\nExp1: {c["e1_candidate"]}'])
    text += ['\n## Giới hạn và provenance',f'\nTương quan theo20pair (exploratory, không causal/multiple-test correction): `{result["correlations"]}`. Không gán hiệu quả cho whitening/negative-loss/localpatch khi chưa đo. [JSONđủphases/20samples/sourceSHA]({label}_metrics.json). [Script](analyze_e11_e12.py). Giữ model optimizing vàheld-out measuring táchbiệt. Không tái dụng caption của checkpoint300/600 chưa được chấm.']
    (OUT/f'{label}.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=label,means=m,harm=f'{harm}/{obs}',probes=result['finite_probe_increase'])),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    oldpath=REPO/'reports/cross_experiment_eda_20261202/captions_scores.json';old=json.loads(oldpath.read_bytes())
    e1path=BASE/'osrt_ablation_20261201/convergence_analysis/convergence_pairs.csv';e1={int(r['pair_id']):r for r in csv.DictReader(e1path.open())if r['arm']=='E1_OSRT_no_OT'}
    for label,(arm,root,description)in SPECS.items():analyze(label,arm,root,description,old,e1)


if __name__=='__main__':main()
