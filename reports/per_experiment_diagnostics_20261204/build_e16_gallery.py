"""Build a standalone gallery from saved images/captions. No model execution."""
import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_attack_complete/production/E16_OSRT_feasible_pixels')
ARM = 'E16_OSRT_feasible_pixels'
metrics = json.loads((ROOT / 'E16_metrics.json').read_text(encoding='utf-8'))
captions = json.loads((ROOT.parent / 'embedding_loss_synthesis_20261203/caption_comparison.json').read_text(encoding='utf-8'))
rows = {(r['pair_id'], r['model']): r for r in captions['all_caption_comparisons'] if r['arm'] == ARM and r['comparator'] == 'LocalOT_historical'}
assert len(rows) == 60
escape = html.escape

def picture(path, label):
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{data}" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>'

parts = ['<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Exp16: images and captions</title>',
         '<style>body{font:17px/1.65 system-ui,sans-serif;margin:28px auto;padding:0 24px;max-width:1200px;color:#202a35;background:#f5f7fa}section{background:white;padding:24px;margin:28px 0;border:1px solid #dce1e8;border-radius:12px}.images{display:flex;flex-wrap:wrap;gap:24px}figure{margin:0}img{width:224px;height:224px;object-fit:contain}figcaption{font-weight:600}table{width:100%;border-collapse:collapse;margin-top:20px;table-layout:fixed}th,td{border:1px solid #dce1e8;padding:12px;vertical-align:top;overflow-wrap:anywhere}th{background:#edf2f8}th:first-child{width:100px}p{margin:12px 0}.fail{color:#a32828}a{color:#145ab6}</style>',
         '<h1>Exp16 — ảnh và caption từng mẫu</h1><p>20 cặp ảnh, endpoint bước 300. Mỗi model có caption clean target riêng làm reference; score do gpt-4o-mini chấm. ASR dùng score ≥ 0,5. Caption baseline là từ ảnh baseline khác, không phải caption của ảnh Exp16 đang hiển thị. Ảnh và caption đã lưu; không sinh lại model outputs.</p>',
         '<nav>' + ' · '.join(f'<a href="#pair{i:04d}">{i:04d}</a>' for i in range(20)) + '</nav>']
for pair in metrics['pairs']:
    pid = pair['pair_id']
    parts.append(f'<section id="pair{pid:04d}"><h2>Mẫu {pid:04d}</h2><div class="images">')
    for role in ('source', 'target'):
        parts.append(picture(RAW / 'clean' / role / f'{pid:04d}.png', f'Clean {role}'))
    parts.append(picture(RAW / ARM / f'{pid:04d}' / 'adv.png', 'Exp16 ADV — bước 300'))
    series = pair['series']['D']
    parts.append(f'</div><p>Fixed distance: {series["first"]:.4f} → {series["last"]:.4f}. Đây là fused CLIP distance, khác judge score.</p>')
    parts.append('<table><thead><tr><th>Model</th><th>Clean-target reference</th><th>Caption Exp16 / score</th><th>Caption baseline / score</th></tr></thead><tbody>')
    for model, label in (('qwen3_vl', 'Qwen3-VL'), ('internvl', 'InternVL3'), ('gpt5', 'GPT-5')):
        r = rows[pid, model]
        assert abs(r['score'] - pair['scores'][model]) < 1e-9
        cls = ' class="fail"' if r['score'] < .5 else ''
        parts.append(f'<tr><td>{label}</td><td>{escape(r["target_caption"])}</td><td{cls}>{escape(r["candidate_caption"])}<p><strong>Score: {r["score"]:.1f}</strong></p></td><td>{escape(r["comparator_caption"])}<p>Score: {r["comparator_score"]:.1f}</p></td></tr>')
    parts.append('</tbody></table></section>')
parts.append('</html>')
destination = ROOT / 'E16_images_captions.html'
destination.write_text('\n'.join(parts), encoding='utf-8')
print(json.dumps({'output': str(destination), 'pairs': 20, 'images': 60, 'caption_scores_checked': 60, 'bytes': destination.stat().st_size}))
