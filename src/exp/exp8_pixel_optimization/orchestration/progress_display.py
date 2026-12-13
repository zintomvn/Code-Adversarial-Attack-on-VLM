def e8_progress(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone,timedelta
    import json,html
    root=Path("/marimo/osrt_exp8_onward_20261202")
    arms=("E8_OSRT_actual_step_audit","E9_OSRT_feasible_step_projection","E10_OSRT_PCGrad_sign","E11_OSRT_half_step")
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
        if state.get("stage")=="smoke" and state.get("arm")==arm:
            attempt=read(root/"active_attempt.json").get("attempt_id","")
            found=list((root/"attempts"/attempt/"smoke"/arm).glob("*/*/trajectory.jsonl"))
            if found:active=last(found[-1])
        expected=2 if arm==arms[0] else 20
        status="Complete" if completed==expected else ("Running" if active else "Queued")
        if decision and arm not in [arms[0]]+decision.get("selected_arms",[]):status="Skipped by pilot gate"
        g=active.get("actual_step_diagnostics",{}).get("baseline",{})
        def f(x):return "-" if x is None else f"{x:.5f}"
        rows.append(dict(arm=arm.split("_OSRT")[0],state=status,complete=f"{completed}/{expected}",
            pair=active.get("pair_id","-"),step=active.get("step","-"),distance=f(active.get("fixed_distance_after")),
            G=f(active.get("raw_losses",{}).get("G")),O=f(active.get("raw_losses",{}).get("O")),
            step_dot_G=f(g.get("G",{}).get("cosine")),step_dot_O=f(g.get("O",{}).get("cosine"))))
    logs=""
    paths=list((root/"production").glob("*.log"))+list((root/"evaluation").glob("*.log"))
    attempt=read(root/"active_attempt.json").get("attempt_id","")
    paths+=list((root/"attempts"/attempt/"smoke").glob("*.log"))
    for path in sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True)[:3]:
        logs+=path.name+"\n"+"".join(deque(path.open(errors="replace"),maxlen=5))+"\n"
    now=datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S UTC+7")
    return e8_ui.vstack([e8_ui.md("# E8–E11: actual pixel-step optimization\nUpdated "+now+" · refresh 10s\n\nStage: **"+str(state.get("stage","preparing"))+"** · PID "+str(state.get("pid","-"))+"\n\nCompleted checkpoints restored: **"+str(persistence.get("production_pairs_disk_verified",0))+"** · errors: "+str(len(persistence.get("errors",[])))+"\n\nPilot union-harm fraction: "+str(decision.get("union_harm_fraction","pending"))+" · gate: "+str(decision.get("passed","pending"))),
        e8_refresh,e8_ui.ui.table(rows,selection=None,pagination=False),
        e8_ui.md("### Latest attack / evaluation logs"),
        e8_ui.Html("<pre style='max-height:350px;overflow:auto'>"+html.escape(logs)+"</pre>"),
        e8_ui.accordion({"Pilot and persistence details":e8_ui.Html("<pre>"+html.escape(json.dumps(dict(pilot=decision,persistence=persistence),indent=2))+"</pre>")})])
e8_progress(e8_refresh.value)

