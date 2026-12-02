import marimo as exp36_ui
exp36_refresh=exp36_ui.ui.refresh(options=[10,30,60],default_interval=10,label='Exp3-6 progress')


def exp36_live_progress(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone
    import json,html,re
    root=Path('/marimo/osrt_exp3_6_20261201')
    arms=('E3_OSRT_text_centroid','E4_OSRT_multi_resolution','E5_OSRT_identity','E6_OSRT_uniform_coverage')
    def read(path):
        try:return json.loads(path.read_text())
        except (OSError,ValueError):return {}
    counts={arm:0 for arm in arms};active=[]
    for receipt_path in sorted((root/'production').glob('**/receipt.json')):
        receipt=read(receipt_path);arm=receipt_path.parent.parent.name
        if arm not in counts:continue
        if receipt.get('status')=='complete':counts[arm]+=1;continue
        trace=receipt_path.parent/'trajectory.jsonl';row={}
        if trace.is_file():
            with trace.open(errors='replace') as stream:
                for line in deque(stream,maxlen=2):
                    try:row=json.loads(line)
                    except ValueError:pass
        active.append(dict(arm=arm,pair=receipt_path.parent.name,status=receipt.get('status'),step=row.get('step',0),
            elapsed=row.get('elapsed_seconds'),losses=row.get('raw_losses'),gradient_norms=row.get('gradient_raw_l2'),
            cosine_G_O=row.get('gradient_G_O_cosine'),linf=row.get('linf_pixel'),
            bound_fraction=row.get('delta_bound_fraction'),actual_forward_views=row.get('forward_view_count'),
            text_forward_views=row.get('text_full_view_count'),text_coefficient=row.get('text_coefficient'),
            coordinate_diagnostics=row.get('coordinate_diagnostics'),distance=row.get('fixed_distance_after')))
    captions={};scores={}
    for path in (root/'evaluation').glob('**/captions.json'):
        data=read(path);captions[str(path.relative_to(root))]=sum(v.get('status')=='ok' for v in data.values())
    for path in (root/'evaluation').glob('**/scores.json'):
        scores[str(path.relative_to(root))]=len(read(path))
    status=dict(checked_utc=datetime.now(timezone.utc).isoformat(),completed=counts,expected_per_arm=20,
        active=active,pipeline=read(root/'pipeline_status.json'),persistence=read(root/'persistence_status.json'),
        benchmark=read(root/'throughput_benchmark.json'),captions=captions,scores=scores)
    tail=''
    pipeline=read(root/'pipeline_status.json');current=pipeline.get('arm')
    paths=[root/'pipeline.log']
    if current in arms:
        paths+=sorted((root/'production'/current).glob('worker*.log'))
        paths+=sorted((root/'smoke').glob(current+'.log'))
        paths+=sorted((root/'evaluation'/current).glob('evaluation.log'))
    for path in paths:
        if path.is_file():
            with path.open(errors='replace') as stream:tail+='\n'+path.name+'\n'+''.join(deque(stream,maxlen=15))
    def safe(value):
        return re.sub(r'sk-[A-Za-z0-9_-]+','[redacted]',value)
    return exp36_ui.vstack([exp36_ui.md('## Exp3-Exp6 independent OSRT ablations\n20 pairs x 300 steps each; OSRT beta=1; fixed baseline captions/scores'),
        exp36_refresh,exp36_ui.Html('<pre style="max-height:500px;overflow:auto">'+html.escape(safe(json.dumps(status,indent=2)))+'</pre>'),
        exp36_ui.Html('<pre style="max-height:400px;overflow:auto">'+html.escape(safe(tail))+'</pre>')])


