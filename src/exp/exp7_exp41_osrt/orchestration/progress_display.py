def e741_compact_progress(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone,timedelta
    import json,statistics,html
    root=Path("/marimo/osrt_exp7_exp41_n20_20261202")
    arms=("E7_OSRT_full_frame_gradient","E41_OSRT_crop_multi_resolution")
    def read(path):
        try:return json.loads(path.read_text())
        except (OSError,ValueError):return {}
    def lastrow(path):
        row={}
        if path.is_file():
            with path.open() as stream:
                for line in deque(stream,maxlen=2):
                    try:row=json.loads(line)
                    except ValueError:pass
        return row
    def fmt(x,n=4):return "-" if x is None else f"{x:.{n}f}"
    pipeline=read(root/"pipeline_status.json");persist=read(root/"persistence_status.json")
    completed={a:[] for a in arms};active=[];rows=[]
    for path in (root/"production").glob("*/*/*/receipt.json"):
        receipt=read(path);arm=receipt.get("config_id")
        if arm not in completed:continue
        if receipt.get("status")=="complete":completed[arm].append(receipt)
        else:
            r=lastrow(path.parent/"trajectory.jsonl")
            if r:active.append(dict(arm=arm,pair=receipt["pair_id"],row=r))
    now=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=7)))
    for arm in arms:
        selected=next((a for a in active if a["arm"]==arm),None)
        r=selected["row"] if selected else {};loss=r.get("raw_losses",{});norm=r.get("gradient_raw_l2",{})
        state="Running" if selected else ("Complete" if len(completed[arm])==20 else "Queued")
        row=[arm.split("_")[0],state,f"{len(completed[arm])}/20",f"{selected['pair']:04d}" if selected else "-",f"{r.get('step',0)}/300" if selected else "-",fmt(r.get("fixed_distance_after")),fmt(loss.get("G")),fmt(loss.get("O")),fmt(norm.get("G"),6),fmt(norm.get("O"),6)]
        rows.append("| "+" | ".join(row)+" |")
    table="| Arm | State | Complete | Pair | Step | Distance | Loss G | Loss O | Grad G | Grad O |\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|\n"+"\n".join(rows)
    elapsed_pairs=[r["elapsed_seconds"] for values in completed.values() for r in values]
    remaining_steps=sum((20-len(completed[a]))*300 for a in arms)-sum(a["row"]["step"] for a in active)
    rate=statistics.fmean(elapsed_pairs)/300 if elapsed_pairs else (active[0]["row"]["elapsed_seconds"]/active[0]["row"]["step"] if active else None)
    eta=f"Attack estimate remaining: {remaining_steps*rate/3600:.1f} hours at {rate:.3f} s/step; caption/judge follows." if rate else "ETA waiting for measured steps."
    pid=pipeline.get("pid");workers=pipeline.get("worker_pids",{})
    checkpoint=f"Checkpoints restored from disk: **{persist.get('production_pairs_disk_verified',0)}/40**; cache errors: **{len(persist.get('errors',[]))}**."
    logs=""
    for path in sorted((root/"production").glob("*.log"))+sorted((root/"evaluation").glob("*.log")):
        if path.is_file():
            with path.open(errors="replace") as stream:logs+="\n"+path.name+"\n"+"".join(deque(stream,maxlen=8))
    detail={}
    for a in active:
        r=a["row"];c=r.get("coordinate_diagnostics",{})
        detail[a["arm"]]=dict(pair=a["pair"],step=r["step"],elapsed_seconds=r["elapsed_seconds"],gradient_cosine=r.get("gradient_G_O_cosine"),actual_changed_fraction=c.get("actual_changed_fraction"),outward_blocked_fraction=c.get("outward_blocked_fraction"),coverage=r.get("geometric_coverage"),model_weights=[v.get("crop_weights") for v in r.get("views",[])])
    evaluation={}
    for path in (root/"evaluation").glob("*/*/captions.json"):
        evaluation[str(path.relative_to(root))]=dict(captions=len(read(path)),scores=len(read(path.parent/"scores.json")))
    detail["evaluation"]=evaluation;detail["persistence"]=persist
    header=f"# E7 / E41 live progress\nUpdated **{now.strftime('%Y-%m-%d %H:%M:%S')} UTC+7** - refresh every 10 seconds\n\nPipeline **{pipeline.get('stage','waiting')}** - PID **{pid}** - workers **{workers}**\n\n{checkpoint}\n\n{eta}"
    return e741_ui.vstack([e741_ui.md(header),e741_refresh,e741_ui.md(table),
        e741_ui.md("### Latest attack / evaluation logs"),
        e741_ui.Html("<pre style='max-height:320px;overflow:auto;background:#101b25;color:#dbeafe;padding:12px;border-radius:8px'>"+html.escape(logs or "Waiting for the first log line.")+"</pre>"),
        e741_ui.accordion({"Gradient, weights and checkpoint details":e741_ui.Html("<pre style='max-height:380px;overflow:auto'>"+html.escape(json.dumps(detail,indent=2))+"</pre>")})])
e741_compact_progress(e741_refresh.value)

