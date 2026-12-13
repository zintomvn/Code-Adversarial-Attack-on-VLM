def e8_export_progress():
    from pathlib import Path
    from datetime import datetime,timezone,timedelta
    from zipfile import ZipFile,ZIP_DEFLATED
    from io import BytesIO
    import json,hashlib,subprocess
    root=Path("/marimo/osrt_exp8_onward_20261202")
    def read(p):
        try:return json.loads(p.read_text())
        except (OSError,ValueError):return {}
    result=dict(checked=datetime.now(timezone(timedelta(hours=7))).isoformat(),
        pipeline=read(root/"pipeline_status.json"),persistence=read(root/"persistence_status.json"),
        pilot=read(root/"pilot_decision.json"),production=[],verifiers={},
        gpu=subprocess.run(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True).stdout.strip())
    files=set()
    for p in (root/"production").glob("*/*/*/trajectory.jsonl"):
        rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        receipt=read(p.parent/"receipt.json")
        result["production"].append(dict(arm=receipt.get("config_id"),pair=receipt.get("pair_id"),
            status=receipt.get("status"),rows=len(rows),first=rows[0],last=rows[-1],
            shadow_probes=[dict(pair=r["pair_id"],step=r["step"],diagnostics=r.get("shadow_E9")) for r in rows if r.get("shadow_E9")],
            finite_probes=[dict(pair=r["pair_id"],step=r["step"],actual_step=r["actual_step_diagnostics"],probe=r["finite_step_probe"]) for r in rows if r.get("finite_step_probe")]))
        files.update(q for q in p.parent.rglob("*") if q.is_file() and q.suffix in (".png",".json",".jsonl"))
    for p in (root/"production").rglob("*"):
        if p.is_file() and p.name in ("protocol.json","attack_index.json") or p.is_file() and "clean" in p.parts and p.suffix==".png":files.add(p)
    for p in (root/"production").glob("*_verification.json"):
        result["verifiers"][p.name]=read(p);files.add(p)
    for name in ("pilot_decision.json","pilot_review_release.json","pipeline_status.json","persistence_status.json","pair_exports.json","prepare_receipt.json","launch_receipt.json"):
        p=root/name
        if p.is_file():files.add(p)
    files.add(root/"code/BUNDLE_SHA256.json")
    snap=root/"progress_check.json";snap.write_text(json.dumps(result,indent=2));files.add(snap)
    stream=BytesIO();manifest={}
    with ZipFile(stream,"w",ZIP_DEFLATED) as z:
        for p in sorted(files):
            raw=p.read_bytes();name=p.relative_to(root).as_posix()
            manifest[name]=hashlib.sha256(raw).hexdigest();z.writestr(name,raw)
        z.writestr("MANIFEST.json",json.dumps(manifest,indent=2))
    blob=stream.getvalue();output=root/"e8_pilot_progress.zip";output.write_bytes(blob)
    compact={k:v for k,v in result.items() if k!="production"}
    compact["production"]=[{k:v for k,v in r.items() if k not in ("first","last","shadow_probes","finite_probes")} | dict(step=r["last"]["step"],distance=r["last"]["fixed_distance_after"]) for r in result["production"]]
    compact["download"]=dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),path=str(output),members=len(manifest))
    return compact,blob
e8_export_result,e8_export_blob=e8_export_progress()
e8_ui.vstack([e8_ui.download(e8_export_blob,filename="e8_pilot_progress.zip",label="Download E8 pilot logs and checkpoint"),
    e8_ui.Html("<pre style='max-height:500px;overflow:auto'>"+__import__("html").escape(__import__("json").dumps(e8_export_result,indent=2))+"</pre>")])

