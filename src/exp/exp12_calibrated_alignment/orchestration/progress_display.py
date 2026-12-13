def e12_progress(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone,timedelta
    import json,html
    root=Path("/marimo/osrt_exp12_14_20261203")
    arms=("E12_OSRT_target_calibrated_text","E12C_OSRT_image_attraction_control","E13_OSRT_half_step_600","E14_OSRT_unit_step_600","E12D_OSRT_calibration_audit")
    def read(p):
        try:return json.loads(p.read_text())
        except (OSError,ValueError):return {}
    def last(p):
        if not p.is_file():return {}
        for line in reversed(deque(p.open(),maxlen=3)):
            try:return json.loads(line)
            except ValueError:pass
        return {}
    state=read(root/"pipeline_status.json")
    persistence=read(root/"persistence_status.json")
    decision=read(root/"pilot_decision.json")
    rows=[]
    for arm in arms:
        folder=root/"production"/arm
        completed=0;active={}
        for receipt in folder.glob("*/*/receipt.json"):
            r=read(receipt)
            if r.get("status")=="complete":completed+=1
            else:active=last(receipt.parent/"trajectory.jsonl")
        if state.get("stage")=="production" and state.get("arm")==arm:
            pending=[p for p in folder.glob("*/*/trajectory.jsonl") if read(p.parent/"receipt.json").get("status")!="complete"]
            if pending:active=last(max(pending,key=lambda p:p.stat().st_mtime))
        if state.get("stage")=="smoke" and state.get("arm")==arm:
            attempt=read(root/"active_attempt.json").get("attempt_id","")
            found=list((root/"attempts"/attempt/"smoke"/arm).glob("*/*/trajectory.jsonl"))
            if found:active=last(found[-1])
        expected=2 if arm==arms[4] else 20
        status="Complete" if completed==expected else ("Running" if active else "Queued")
        if decision and arm not in [arms[4]]+decision.get("selected_arms",[]):status="Skipped by pilot gate"
        g=active.get("shadow_calibration",{}) or {}
        def f(x):return "-" if x is None else f"{x:.5f}"
        rows.append(dict(arm=arm.split("_OSRT")[0],state=status,complete=f"{completed}/{expected}",
            pair=active.get("pair_id","-"),step=active.get("step","-"),distance=f(active.get("fixed_distance_after")),
            G=f(active.get("raw_losses",{}).get("G")),O=f(active.get("raw_losses",{}).get("O")),
            cutoff=f(active.get("cutoff_fraction")),shadow_changed=f(g.get("update_changed_fraction")),endpoint=600 if arm in arms[2:4] else 300))
    logs=""
    paths=list((root/"production").glob("*.log"))+list((root/"evaluation").glob("*.log"))
    attempt=read(root/"active_attempt.json").get("attempt_id","")
    paths+=list((root/"attempts"/attempt/"smoke").glob("*.log"))
    for path in sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True)[:3]:
        logs+=path.name+"\n"+"".join(deque(path.open(errors="replace"),maxlen=5))+"\n"
    now=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S UTC+7")
    return e12_ui.vstack([e12_ui.md("# Exp12-14: calibrated alignment and optimization horizon\nUpdated "+now+" · refresh 10s\n\nStage: **"+str(state.get("stage","preparing"))+"** · PID "+str(state.get("pid","-"))+"\n\nCompleted checkpoints restored: **"+str(persistence.get("production_pairs_disk_verified",0))+"** · errors: "+str(len(persistence.get("errors",[])))+"\n\nPilot text cutoff fraction: "+str(decision.get("cutoff_fraction","pending"))+" · gate: "+str(decision.get("passed","pending"))),
        e12_refresh,e12_ui.ui.table(rows,selection=None,pagination=False),
        e12_ui.md("### Latest attack / evaluation logs"),
        e12_ui.Html("<pre style='max-height:350px;overflow:auto'>"+html.escape(logs)+"</pre>"),
        e12_ui.accordion({"Pilot and persistence details":e12_ui.Html("<pre>"+html.escape(json.dumps(dict(pilot=decision,persistence=persistence),indent=2))+"</pre>")})])
e12_progress(e12_refresh.value)

