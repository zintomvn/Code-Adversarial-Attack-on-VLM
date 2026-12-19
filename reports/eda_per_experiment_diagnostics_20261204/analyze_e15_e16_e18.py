"""CPU saved-artifact diagnostics. No model imports, API calls, or attack execution."""
from pathlib import Path
import hashlib
import html
import json
import statistics as st
import math

ROOT = Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203')
OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / 'embedding_loss_synthesis_20261203'
ARMS = {'E15': 'E15_OSRT_five_large_crops', 'E16': 'E16_OSRT_feasible_pixels', 'E18': 'E18_OSRT_mild_photos'}
MODEL_NAMES = ('qwen3_vl', 'internvl', 'gpt5')


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def slope(xs):
    n = len(xs)
    return sum((i - (n-1)/2) * x for i, x in enumerate(xs)) / sum((i-(n-1)/2)**2 for i in range(n))


def dist(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {'n': 0, 'mean': None, 'std': None, 'min': None, 'p10': None, 'median': None, 'p90': None, 'max': None}
    def q(f):
        p = f * (len(xs)-1)
        i = int(p)
        return xs[i] + (xs[min(i+1, len(xs)-1)]-xs[i])*(p-i)
    return {'n': len(xs), 'mean': mean(xs), 'std': st.pstdev(xs), 'min': xs[0], 'p10': q(.1), 'median': q(.5), 'p90': q(.9), 'max': xs[-1]}


def series_metric(xs):
    first, last, best = xs[0], xs[-1], min(xs)
    gain = first-best
    times = {str(p): next((i+1 for i, x in enumerate(xs) if x <= first-p*gain), None)
             if gain > 1e-12 else None for p in (.5, .9)}
    return {'first': first, 'last': last, 'best': best, 'best_step': xs.index(best)+1,
            'endpoint_regret': last-best, 'first_passage_to_fraction_of_observed_best_gain': times,
            'late50_std': st.pstdev(xs[-50:]), 'late50_slope': slope(xs[-50:]),
            'late50_mean_absolute_step_change': mean(abs(b-a) for a,b in zip(xs[-50:-1],xs[-49:])),
            'positive_step_fraction': mean(b>a for a,b in zip(xs[:-1],xs[1:]))}


def phase(rows):
    viewcos = [v for r in rows for v in r['support_diagnostics']['per_view_gradient_cosines'].values() if v is not None]
    return {'n': len(rows), 'G': dist(r['raw_losses']['G'] for r in rows), 'O': dist(r['raw_losses']['O'] for r in rows),
            'D': dist(r['fixed_distance_after'] for r in rows),
            'G_norm': dist(r['gradient_raw_l2']['G'] for r in rows),
            'O_norm': dist(r['gradient_raw_l2']['O'] for r in rows),
            'G_O_cos': dist(r['gradient_G_O_cosine'] for r in rows),
            'G_O_negative_fraction': mean(r['gradient_G_O_cosine']<0 for r in rows),
            'actual_step_G_ascent_fraction': mean((r['support_diagnostics']['actual_component_dots']['G']['cosine'] or 0)>1e-6 for r in rows),
            'actual_step_O_ascent_fraction': mean((r['support_diagnostics']['actual_component_dots']['O']['cosine'] or 0)>1e-6 for r in rows),
            'view_pair_cos': dist(viewcos), 'view_pair_negative_fraction': mean(x<0 for x in viewcos),
            'view_gradient_norms': [mean(r['support_diagnostics']['per_view_gradient_norms'][i] for r in rows) for i in range(5)],
            'view_leave_one_out_update_fraction': [mean(r['support_diagnostics']['view_leave_one_out_update_changed_fraction'][i] for r in rows) for i in range(5)],
            'view_photo_clip': [mean(r['support_diagnostics']['photo_clipping'][i]['adv_clipped_fraction'] for r in rows) for i in range(5)],
            'view_crop_fused_cos': [dist(c for r in rows for c in r['views'][i]['crop_cosines']) for i in range(5)],
            'view_full_photo_fused_cos': [dist(c for r in rows for c in r['views'][i]['full_cosines']) for i in range(5)],
            'view_osrt_cos': [dist(c for r in rows for c in r['views'][i]['crop_osrt_cosines']) for i in range(5)],
            'geometric_union': mean(r['support_diagnostics']['geometric_coverage']['union_fraction'] for r in rows),
            'gradient_nonzero': mean(r['support_diagnostics']['gradient_nonzero_fraction'] for r in rows),
            'delta_changed': mean(r['coordinate_diagnostics']['actual_changed_fraction'] for r in rows),
            'visible_changed': mean(r['support_diagnostics']['visible_update_changed_fraction'] for r in rows),
            'quantized_visible_changed': mean(r['support_diagnostics']['quantized_visible_update_changed_fraction'] for r in rows),
            'visible_update_l1': mean(r['support_diagnostics']['visible_update_l1'] for r in rows),
            'blocked': mean(r['coordinate_diagnostics']['outward_blocked_fraction'] for r in rows),
            'out_of_range_after': mean(r['support_diagnostics']['valid_input_out_of_range_fraction_after'] for r in rows),
            'epsilon_bound_after': mean(r['delta_bound_fraction'] for r in rows),
            'regions': {region: {k: mean(r['support_diagnostics']['regions'][region][k] for r in rows)
                                for k in rows[0]['support_diagnostics']['regions'][region]}
                        for region in ('center112', 'border16', 'corners16')}}


def panel(xs, x, y, w, h, label, color):
    lo, hi = min(xs), max(xs)
    if hi-lo < 1e-12: hi = lo+1e-9
    points = ' '.join(f'{x+i*w/(len(xs)-1):.1f},{y+h-(v-lo)*h/(hi-lo):.1f}' for i,v in enumerate(xs))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="white" stroke="#ddd"/><polyline points="{points}" fill="none" stroke="{color}" stroke-width="1"/><text x="{x}" y="{y-5}" font-size="11">{html.escape(label)} [{lo:.3f},{hi:.3f}]</text>'


def svg(short, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(20, 3, figsize=(12, 30), sharex=True, constrained_layout=True)
    for i, p in enumerate(curves):
        for j, (key, color) in enumerate((('G', '#a32121'), ('O', '#1b793e'), ('D', '#2152a3'))):
            ax=axes[i,j]
            ax.plot(range(1,301),p[key],color=color,linewidth=.7)
            ax.set_title(f'Pair {p["pair_id"]:02} / {key}',fontsize=9)
            ax.grid(alpha=.2)
            ax.tick_params(labelsize=7)
            if i==19: ax.set_xlabel('Step')
    fig.suptitle(f'{short}: G/O before update; fixed D after update. Independent y scales.')
    fig.savefig(OUT/f'{short}_all20_curves.svg')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,2.8),constrained_layout=True)
    for ax,(key,color) in zip(axes,(('G','#a32121'),('O','#1b793e'),('D','#2152a3'))):
        ax.plot(range(1,301),[mean(p[key][i] for p in curves) for i in range(300)],color=color)
        ax.set(title=short+' mean '+key,xlabel='Step',ylabel=key)
        ax.grid(alpha=.2)
    fig.savefig(OUT/f'{short}_mean_curves.svg')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    captions = json.loads((PREVIOUS/'caption_comparison.json').read_text(encoding='utf8'))
    sources = {str(PREVIOUS/'caption_comparison.json'): hashlib.sha256((PREVIOUS/'caption_comparison.json').read_bytes()).hexdigest()}
    for short, arm in ARMS.items():
        pairs, curves, allrows = [], [], []
        for path in sorted((ROOT/'raw_attack_complete/production'/arm).rglob('trajectory.jsonl')):
            raw = path.read_bytes()
            sources[str(path)] = hashlib.sha256(raw).hexdigest()
            rows = [json.loads(x) for x in raw.splitlines()]
            assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
            p = rows[0]['pair_id']
            evaluations = {c['comparator']: {m: next(r for r in c['models'][m]['rows'] if r['pair_id']==p)
                           for m in MODEL_NAMES} for c in captions['comparisons'] if c['arm']==arm}
            assert len(evaluations)==2
            curve = {'pair_id': p, 'G': [r['raw_losses']['G'] for r in rows],
                     'O': [r['raw_losses']['O'] for r in rows], 'D': [r['fixed_distance_after'] for r in rows]}
            metrics = {'pair_id': p, 'source': str(path), 'rows': 300,
                       'series': {k: series_metric(curve[k]) for k in ('G','O','D')},
                       'phases': {'early1_25': phase(rows[:25]), 'middle26_150': phase(rows[25:150]),
                                  'late151_300': phase(rows[150:]), 'last50': phase(rows[-50:])},
                       'cosines_all_steps': {'crop_fused': dist(c for r in rows for v in r['views'] for c in v['crop_cosines']),
                                             'full_photo_fused': dist(c for r in rows for v in r['views'] for c in v['full_cosines']),
                                             'osrt_direction': dist(c for r in rows for v in r['views'] for c in v['crop_osrt_cosines'])},
                       'norm_temporal': {k: {'mean_absolute_successive_norm_change': mean(abs(b-a) for a,b in zip(
                              [r['gradient_raw_l2'][k] for r in rows[:-1]], [r['gradient_raw_l2'][k] for r in rows[1:]])),
                              'last50_norm_slope': slope([r['gradient_raw_l2'][k] for r in rows[-50:]])} for k in ('G','O')},
                       'scores': {m: evaluations['LocalOT_historical'][m]['score'] for m in MODEL_NAMES},
                       'score_mean': mean(evaluations['LocalOT_historical'][m]['score'] for m in MODEL_NAMES),
                       'success_count': sum(evaluations['LocalOT_historical'][m]['score']>=.5 for m in MODEL_NAMES),
                       'comparisons': evaluations}
            pairs.append(metrics);curves.append(curve);allrows.extend(rows)
        assert len(pairs)==20
        summary = {'arm': arm, 'pairs': pairs, 'n_rows': len(allrows), 'phases': {
            name: phase([r for r in allrows if a<=r['step']<=b]) for name,a,b in
            [('early1_25',1,25),('middle26_150',26,150),('late151_300',151,300),('last50',251,300)]},
            'mean_D_first': mean(p['series']['D']['first'] for p in pairs),
            'mean_D_last': mean(p['series']['D']['last'] for p in pairs),
            'mean_regret': mean(p['series']['D']['endpoint_regret'] for p in pairs),
            'mean_D_t50': mean(p['series']['D']['first_passage_to_fraction_of_observed_best_gain']['0.5'] for p in pairs),
            'mean_D_t90': mean(p['series']['D']['first_passage_to_fraction_of_observed_best_gain']['0.9'] for p in pairs),
            'mean_last50_D_std': mean(p['series']['D']['late50_std'] for p in pairs),
            'mean_last50_D_slope': mean(p['series']['D']['late50_slope'] for p in pairs),
            'final_worse_than_best_count': sum(p['series']['D']['endpoint_regret']>1e-9 for p in pairs),
            'gradient_nonzero_outside_union_max': max(r['support_diagnostics']['gradient_nonzero_outside_union_fraction'] for r in allrows),
            'sources': {k:v for k,v in sources.items() if k.endswith('caption_comparison.json') or arm in k}}
        (OUT/f'{short}_metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        svg(short,curves)
        write_report(short, summary, captions)
        print(short, json.dumps({k:v for k,v in summary.items() if k.startswith('mean_')}))


def write_report(short, s, captions):
    arm=s['arm'];late=s['phases']['last50'];p=s['pairs']
    comparisons=[c for c in captions['comparisons'] if c['arm']==arm]
    description={'E15':'Năm crop lớn: cùng kích thước crop baseline, năm vị trí bốn góc và tâm, xoay gán photometric theo step; target crop giữ nguyên.',
                 'E16':'Chỉ đổi phép chiếu delta vào giao [-16,16] và [-source,255-source]; crop/photo/loss/controller giữ baseline.',
                 'E18':'Chỉ đổi năm mức sáng thành .5,.75,1,1.25,1.5; giữ RGB gains và random ADV/target crop.'}[short]
    text=f'''# {short}: loss, gradient, pixel và kết quả từng mẫu

**Mục tiêu:** kiểm định thay đổi hỗ trợ không gian/phép chiếu/photometric có cải thiện caption transfer so với E1 và baseline OSRT + Local OT. {description}

Nguồn: **20 mẫu × 300 bước = 6.000 dòng** trajectory đã lưu; 60 điểm VLM mới, cùng reference/key/identity với comparator. Chỉ phân tích CPU; không chạy attack/model/judge mới. Xem [{short}_metrics.json]({short}_metrics.json) để có số liệu từng pha, từng view, từng mẫu và SHA-256 nguồn; script [analyze_e15_e16_e18.py](analyze_e15_e16_e18.py) tái lập cả ba báo cáo.

## Định nghĩa và giới hạn đo

`G = mean_5views[-sum_3CLIPs(w_m cos(a_m, fused_target_m))]`; `O = mean_5views[mean_3CLIPs cos(a_m, orthogonal_source_m)]`; beta=1. Fused target là normalize(.6 image + .4 text singleton). G âm và có reduction khác O; không dùng độ lớn scalar để suy tỷ trọng gradient. G/O/cosine/gradient ở **trước update**, `fixed_distance_after` (D) ở **sau update**, dùng full ảnh không photometric và reference cố định; `1-D` là fixed fused cosine. Cosine crop/full-photo trong log đều đối với target fusion, không phải image-only hay text-only.

Random crop, photometric, target crop và controller thay theo bước nên G/O là chuỗi objective không dừng. Đường giảm hoặc slope không chứng minh hội tụ stationary. `t50/t90` dưới đây là **bước đầu đạt 50%/90% mức giảm từ D bước1 tới min D đã quan sát trong 300 bước**, không phải thời gian tới optimum thật. Best step dùng chẩn đoán; ảnh được chấm vẫn là bước300.

Không lưu vector gradient theo thời gian, raw image/text embedding, covariance hoặc pixel maps. Vì vậy chỉ đo thay đổi **norm** theo thời gian, không có cos(g_t,g_t−1), không chứng minh anisotropy/collapse/local minimum. Không có separate full-text/full-image cosine. Gradient giữa G/O và giữa các view tại cùng bước có cosine thực tế. Actual-dot >0 là dự báo tăng objective bậc nhất trên bước delta thật, không phải finite loss increase đã đo. Không dùng điểm judge vào tối ưu.

## Đường tối ưu và số liệu tổng hợp

![Mean G O D, các trục riêng]({short}_mean_curves.svg)

[Xem đủ 20 mẫu × ba đường G/O/D, trục y riêng từng panel]({short}_all20_curves.svg). Các đường vẽ từ đủ 300 điểm/mẫu, không nội suy dữ liệu thiếu.

- D trung bình bước1 → bước300: **{s['mean_D_first']:.5f} → {s['mean_D_last']:.5f}**; mean endpoint regret so với min đã thấy **{s['mean_regret']:.5f}**; {s['final_worse_than_best_count']}/20 endpoint cao hơn best.
- Mean t50 **{s['mean_D_t50']:.1f}**, t90 **{s['mean_D_t90']:.1f}** bước; last50 std D **{s['mean_last50_D_std']:.5f}**, slope D **{s['mean_last50_D_slope']:+.6f}/bước**. Có jitter/drift không đồng nghĩa local minimum.

| Pha | mean G | mean O | mean D post | norm G | norm O | cos(G,O) | G/O âm | view-pair âm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
    for name,ph in s['phases'].items():
        text+=f"| {name} | {ph['G']['mean']:.4f} | {ph['O']['mean']:.4f} | {ph['D']['mean']:.4f} | {ph['G_norm']['mean']:.6f} | {ph['O_norm']['mean']:.6f} | {ph['G_O_cos']['mean']:.4f} | {ph['G_O_negative_fraction']:.1%} | {ph['view_pair_negative_fraction']:.1%} |\n"
    text+=f'''
Last50: actual step ascent bậc nhất cho G **{late['actual_step_G_ascent_fraction']:.2%}**, O **{late['actual_step_O_ascent_fraction']:.2%}** (cos(g,d)>1e−6). Gradient có conflict giữa view không tự động có nghĩa bước tổng làm hại loss: cần phân biệt view-pair cosine với actual g·d.

## Gradient theo view và pixel ở last50

| View index | norm gradient | leave-one-out: phần tử bước thay đổi | photo clipped | crop fused cosine mean | full-photo fused cosine mean | OSRT cosine mean |
|---|---:|---:|---:|---:|---:|---:|
'''
    for i in range(5):
        text+=f"| {i} | {late['view_gradient_norms'][i]:.6f} | {late['view_leave_one_out_update_fraction'][i]:.2%} | {late['view_photo_clip'][i]:.2%} | {late['view_crop_fused_cos'][i]['mean']:.4f} | {late['view_full_photo_fused_cos'][i]['mean']:.4f} | {late['view_osrt_cos'][i]['mean']:.4f} |\n"
    text+=f'''
Norm mỗi view đã chia5; LOO so sánh hai update tại cùng delta bằng đúng projection arm, không phải tắt view rồi chạy lại cả attack. Phân phối min/p10/median/p90/max cosine và norm có trong JSON.

- Geometric union **{late['geometric_union']:.2%}**, gradient nonzero **{late['gradient_nonzero']:.2%}**; gradient ngoài union lớn nhất cả run **{s['gradient_nonzero_outside_union_max']:.6f}**. Hỗ trợ hình học khác hỗ trợ gradient vì photometric clamp có thể làm gradient0.
- Delta update changed **{late['delta_changed']:.2%}**; continuous visible update changed **{late['visible_changed']:.2%}**; quantized visible changed **{late['quantized_visible_changed']:.2%}**; mean |visible update| **{late['visible_update_l1']:.4f} đơn vị pixel**.
- Outward-blocked **{late['blocked']:.2%}**, raw epsilon-bound occupancy **{late['epsilon_bound_after']:.2%}**, source+delta out-of-[0,255] sau update **{late['out_of_range_after']:.2%}**. Với E16 blocked bao gồm cả valid-image box; với E15/E18 delta-only projection có thể tạo phần perturbation bị save/forward clamp che đi. Không gộp blocked với epsilon-bound occupancy.

| Vùng | delta changed | visible changed | mean absolute visible update (pixel) | geometric exposure |
|---|---:|---:|---:|---:|
'''
    for region,rv in late['regions'].items():
        text+=f"| {region} | {rv['delta_changed_fraction']:.2%} | {rv['visible_changed_fraction']:.2%} | {rv['visible_update_l1']:.4f} | {rv['geometric_exposure']:.2%} |\n"
    text+='\nFractions cập nhật đếm **pixel-channel elements B×C×H×W**, không phải số pixel RGB riêng biệt. Vùng center112/border16/corners16 là các mask định sẵn; không có semantic foreground/background mask, không kết luận nền được cập nhật nhiều hơn vật thể.\n\n## Kết quả 20 mẫu\n\n`Q/I/GPT`: điểm của ba VLM; `success` đếm model ≥.5. Các mean cùng nhóm chỉ mô tả tập này.\n\n| Pair | D1→D300 | minD @step | regret | t50/t90 | G1→G300 | O1→O300 | Q/I/GPT | mean; success |\n|---|---|---|---:|---|---|---|---|---|\n'
    for x in p:
        d,g,o=[x['series'][k] for k in ('D','G','O')]
        t=d['first_passage_to_fraction_of_observed_best_gain'];scores=x['scores']
        text+=f"| {x['pair_id']:02} | {d['first']:.3f}→{d['last']:.3f} | {d['best']:.3f} @{d['best_step']} | {d['endpoint_regret']:.3f} | {t['0.5']}/{t['0.9']} | {g['first']:.3f}→{g['last']:.3f} | {o['first']:.3f}→{o['last']:.3f} | {scores['qwen3_vl']:.1f}/{scores['internvl']:.1f}/{scores['gpt5']:.1f} | {x['score_mean']:.3f}; {x['success_count']}/3 |\n"
    text+='\n### Nhóm theo số VLM thành công\n\n| Số thành công trên3 | n pair | mean score | mean D300 | mean regret | mean last50 std D |\n|---|---:|---:|---:|---:|---:|\n'
    for count in range(4):
        group=[x for x in p if x['success_count']==count]
        if not group:
            text+=f'| {count}/3 | 0 | — | — | — | — |\n'
        else:
            text+=f"| {count}/3 | {len(group)} | {mean(x['score_mean'] for x in group):.3f} | {mean(x['series']['D']['last'] for x in group):.4f} | {mean(x['series']['D']['endpoint_regret'] for x in group):.4f} | {mean(x['series']['D']['late50_std'] for x in group):.4f} |\n"
    text+='\nNhóm được xác định sau đánh giá, mẫu nhỏ và không độc lập quaVLM; bảng không là kiểm định nhân quả.\n\n## Đối chiếu đúng E1 và Local OT\n\n| Model | New AvgSim / ASR | E1 AvgSim / ASR | Local OT AvgSim / ASR |\n|---|---|---|---|\n'
    c1=next(c for c in comparisons if c['comparator']=='E1_OSRT_no_OT')
    cb=next(c for c in comparisons if c['comparator']=='LocalOT_historical')
    for m in MODEL_NAMES:
        a,b=c1['models'][m],cb['models'][m]
        text+=f"| {m} | {a['mean_score']:.3f} / {sum(r['score']>=.5 for r in a['rows'])}/20 | {a['comparator_mean']:.3f} / {sum(r['comparator_score']>=.5 for r in a['rows'])}/20 | {b['comparator_mean']:.3f} / {sum(r['comparator_score']>=.5 for r in b['rows'])}/20 |\n"
    text+='\n| Comparator | Qwen Δmean, W/T/L | InternVL Δmean, W/T/L | GPT-5 Δmean, W/T/L | pooled Δmean [cluster bootstrap CI95%] |\n|---|---|---|---|---|\n'
    for c in comparisons:
        cells=[]
        for m in MODEL_NAMES:
            z=c['models'][m];cells.append(f"{z['mean_difference']:+.3f}, {z['wins']}/{z['ties']}/{z['losses']}")
        ci=c['paired_cluster_bootstrap_95_ci']
        text+=f"| {c['comparator']} | "+' | '.join(cells)+f" | {c['pooled_mean_difference']:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}] |\n"
    text+='\nW/T/L đếm điểm cao hơn/bằng/thấp hơn theo20pair/model. Bootstrap resample20pair ID, giữ3model cùng pair,10.000 lần seed20261203, chưa sửa nhiều so sánh. CI có0 nên không khẳng định thắng ngoài tập này. E1 đã có kết quả, không rerun.\n\n| Comparator / model | gain ASR IDs | regression ASR IDs |\n|---|---|---|\n'
    for c in comparisons:
        for m,z in c['models'].items():
            text+=f"| {c['comparator']} / {m} | {z['asr_gains'] or '—'} | {z['asr_regressions'] or '—'} |\n"
    text+='\n## Mẫu cụ thể: caption và đường tối ưu\n\n'
    selected={'E15':[0,7,11,16], 'E16':[0,7,10,11,16,19], 'E18':[7,9,13,16]}[short]
    for pid in selected:
        x=next(x for x in p if x['pair_id']==pid);d=x['series']['D'];ph=x['phases']['last50']
        text+=f"### Pair {pid:02}\n\nD {d['first']:.4f}→{d['last']:.4f}; best {d['best']:.4f}@{d['best_step']}; regret {d['endpoint_regret']:.4f}; last50 std {d['late50_std']:.4f}, slope {d['late50_slope']:+.6f}; late cos(G,O) {ph['G_O_cos']['mean']:.3f}, visible update L1 {ph['visible_update_l1']:.3f}. Mean score {x['score_mean']:.3f}, {x['success_count']}/3 thành công.\n\n"
        for m in MODEL_NAMES:
            a=x['comparisons']['E1_OSRT_no_OT'][m];b=x['comparisons']['LocalOT_historical'][m]
            text+=f"- **{m}:** {a['score']:.1f} (E1 {a['comparator_score']:.1f}; Local OT {b['comparator_score']:.1f}). Reference: “{a['target_caption']}” New: “{a['candidate_caption']}” E1: “{a['comparator_caption']}”\n"
        text+='\nCaption là đầu ra model và benchmark reference, không phải annotation độc lập. So sánh loss với điểm ở đây là quan sát; không gán nguyên nhân cho component khi không có ablation tại cùng trạng thái.\n\n'
    text+='## Đọc semantic các trường hợp trên\n\n'
    text+= {'E15':'Pair0 InternVL .9(E1)→.4: reference và E1 nói chó cắn tay người, còn E15 chuyển sang đồ chơi. Vẫn giữ dog/biting nhưng đổi đối tượng hành động, cho thấy object class chung không đủ bảo toàn quan hệ. Pair7/16 có gain so với LocalOT trong InternVL nhưng không có gain ASR so với E1; cần comparator đúng, không gộp hai baseline.\n',
            'E16':'Pair16 InternVL là thất bại sát ngưỡng .5(E1)→.4: cả hai nói wire baskets/oranges, đều thiếu blue woven basket/lemon của reference; khác biệt cloth/reflective surface nhỏ nên không diễn giải score−.1 thành mất semantic lớn chắc chắn. Pair10 GPT .7→.4 giữ boats nhưng thay lakeside/shore/trees bằng crowded marina. Pair19 InternVL phục hồi holding-scissors; pair11 phục hồi rocky-pass thay tunnel. Cùng pair7 Qwen phục hồi clock-tower nhưng InternVL vẫn dưới ngưỡng: transfer khác nhau theo model.\n',
            'E18':'Pair9 InternVL .9(E1)→.4 đổi two dogs/snow/wrestling thành one dog/foam/wooden-floor; pair13 GPT .6→.3 giữ cake/cut nhưng đổi bundt/glass thành wrapped loaf/scissors. Đây là mất số lượng, quan hệ và bối cảnh trong caption đối với reference, không phải chỉ đổi tên object.\n'}[short]
    text+='\n## Kết luận có thể kiểm chứng\n\n'
    text+= {'E15':'Các crop khác nhau mở rộng union nhưng vẫn có view-gradient gần trực giao/xung đột và vùng photometric bị clip. Tăng phủ không tự động tăng transfer: pooled điểm thấp hơn cả E1 và Local OT; đọc caption các pair0/11 để thấy mất quan hệ hoặc bối cảnh. Không kết luận crop ensemble gây lỗi ở từng mẫu chỉ bằng đường loss.\n',
            'E16':'Valid-pixel projection loại bỏ hidden out-of-range perturbation theo thiết kế và dữ liệu. AvgSim cao hơn Local OT chủ yếu từ InternVL; so với E1 mức tăng pooled chỉ .005, trong khi InternVL7/16 và GPT10 rớtASR. Điều này phân biệt thay đổi hỗ trợ pixel có tác dụng thật với tuyên bố thắng transfer đồng đều chưa được chứng minh.\n',
            'E18':'Photometric nhẹ giảm clipping của view sáng nhưng không bảo đảm semantic transfer; AvgSim thấp hơn E1/Local OT dù ASR pooled so với Local OT tăng1. Các pair9/13 cho thấy object chính có thể còn trong caption mà số lượng, bối cảnh, quan hệ hoặc dụng cụ đã lệch. Cần giữ cả điểm liên tục và ngưỡng, không chọn một chỉ số thuận lợi.\n'}[short]
    text+='\nMọi log là300bước; không có đo600bước, held-out embedding hoặc finite same-view probes bổ sung ở audit này. Tập metadata/SHA gắn đúng artifact; không suy gradient temporal direction từ norm.\n'
    (OUT/f'{short}.md').write_text(text,encoding='utf8')


if __name__=='__main__':
    main()
