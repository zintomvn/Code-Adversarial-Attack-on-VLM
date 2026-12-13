"""Paste after notebook_support.py into the notebook's top cell."""
def e22_progress(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone,timedelta
    import json,html
    root=Path('/marimo/osrt_exp22_slcg_20261204')
    arms=('E22A2_OSRT_projected_euclidean','E22C_OSRT_projected_profile','E22D_OSRT_slcg_audit','E22Z_OSRT_lambda_zero')
    def read(p):
        try:return json.loads(p.read_bytes())
        except (OSError,ValueError):return {}
    state=read(root/'pipeline_status.json');persistence=read(root/'persistence_status.json')
    gate=read(root/'production_release.json');attempt=read(root/'active_attempt.json').get('attempt_id','')
    rows=[]
    for arm in arms:
        run=root/'production'/arm
        completed=sum(read(p).get('status')=='complete' for p in run.glob('*/*/receipt.json'))
        trajectories=list(run.glob('*/*/trajectory.jsonl'))
        if state.get('stage')=='smoke':trajectories=list((root/'attempts'/attempt/'smoke'/arm).glob('*/*/trajectory.jsonl'))
        active={};checkpoint='-';when='-'
        if trajectories:
            trace=max(trajectories,key=lambda p:p.stat().st_mtime)
            for line in reversed(deque(trace.open(),maxlen=3)):
                try:active=json.loads(line);break
                except ValueError:pass
            cp=trace.parent/'checkpoint.pt'
            if cp.is_file():
                checkpoint=str(cp)
                when=datetime.fromtimestamp(cp.stat().st_mtime,timezone(timedelta(hours=7))).strftime('%H:%M:%S')
        expected=20 if arm in arms[:2] else 0
        label='Diagnostic only' if not expected else ('Complete' if completed==20 else 'Queued')
        if state.get('arm')==arm and state.get('status')=='running':label='Running'
        if gate and arm in arms[:2] and arm not in gate.get('allowed_configs',[]):label='Inactive: materiality gate'
        loss=active.get('raw_losses',{})
        rows.append(dict(arm=arm.split('_OSRT')[0],state=label,completed=f'{completed}/{expected}',pair=active.get('pair_id','-'),step=active.get('step','-'),G=loss.get('G'),O=loss.get('O'),local=loss.get('L_C',loss.get('L_A2')),fixed_D=active.get('fixed_distance_after'),checkpoint=checkpoint,checkpoint_time=when))
    paths=list(root.glob('*.log'))+list((root/'production').glob('*.log'))+list((root/'evaluation').glob('*.log'))+list((root/'attempts'/attempt/'smoke').glob('*.log'))
    logs='\n'.join(p.name+'\n'+''.join(deque(p.open(errors='replace'),maxlen=5)) for p in sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True)[:3])
    now=datetime.now(timezone(timedelta(hours=7))).strftime('%Y-%m-%d %H:%M:%S UTC+7')
    return e22_ui.vstack([e22_ui.md('# Exp22 SLCG: local metric ablation\nUpdated '+now+' · refresh 10 seconds\n\nStage: **'+str(state.get('stage','preparing'))+'** · PID '+str(state.get('pid','-'))+'\n\nDurable completed pairs: '+str(persistence.get('production_pairs_disk_verified',0))+' · errors '+str(len(persistence.get('errors',[])))+'\n\nCheckpoint: delta/history and frozen panel every 10 steps; no model weights. Unit price and session quota are not displayed by the compute UI.'),e22_refresh,e22_ui.ui.table(rows,selection=None,pagination=False),e22_ui.Html('<pre style="max-height:350px;overflow:auto">'+html.escape(logs)+'</pre>')])

e22_progress(e22_refresh.value)
