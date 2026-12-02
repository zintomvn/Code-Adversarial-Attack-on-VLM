import marimo as ablation_ui
ablation_refresh=ablation_ui.ui.refresh(options=[10,30,60],default_interval=10,label='OSRT ablation progress')


def ablation_live_progress(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone
    import json,html,re
    root=Path('/marimo/osrt_ablation_20261201')
    def read(path):
        try:return json.loads(path.read_text())
        except (OSError,ValueError):return {}
    complete=[];active=[]
    for receipt in sorted(root.glob('**/E*_OSRT*/*/receipt.json')):
        value=read(receipt)
        if '/smoke' in str(receipt) or '/benchmark' in str(receipt):continue
        if value.get('status')=='complete':complete.append({'arm':value.get('config_id'),'pair':value.get('pair_id')})
        else:
            row={};trace=receipt.parent/'trajectory.jsonl'
            if trace.exists():
                for line in deque(trace.open(),maxlen=2):
                    try:row=json.loads(line)
                    except ValueError:pass
            active.append({'arm':value.get('config_id'),'pair':value.get('pair_id'),'step':row.get('step',0),
                'losses':row.get('raw_losses'),'gradient_norms':row.get('gradient_raw_l2'),
                'distance':row.get('fixed_distance_after'),'linf':row.get('linf_pixel'),'error':value.get('error')})
    state={'checked_utc':datetime.now(timezone.utc).isoformat(),'completed':complete,'active':active,
           'pipeline':read(root/'pipeline_status.json'),'exp2_queue':read(root/'exp2_queue_status.json'),'persistence_E1_and_historical_errors':read(root/'persistence_status.json'),'persistence_E2_current':read(root/'e2_persistence_status.json')}
    logs=''
    for p in sorted(root.glob('*.log')):
        logs+=p.name+'\n'+''.join(deque(p.open(errors='replace'),maxlen=12))+'\n'
    logs=re.sub(r'sk-[A-Za-z0-9_-]+','[redacted]',logs)
    return ablation_ui.vstack([ablation_ui.md('## OSRT local-loss ablations\n300 steps · beta OSRT=1'),
        ablation_refresh,ablation_ui.Html('<pre>'+html.escape(json.dumps(state,indent=2))+'</pre>'),
        ablation_ui.Html('<pre style="max-height:450px;overflow:auto">'+html.escape(logs)+'</pre>')])
