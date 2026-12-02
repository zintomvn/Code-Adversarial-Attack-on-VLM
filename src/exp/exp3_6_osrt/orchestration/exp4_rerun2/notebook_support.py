import marimo as exp4r_cache_ui
@exp4r_cache_ui.persistent_cache
def exp4r_pair_cache(pair_id,receipt_sha):
    from pathlib import Path
    from zipfile import ZipFile,ZIP_DEFLATED
    from io import BytesIO
    import json,hashlib
    root=Path("/marimo/osrt_exp4_rerun2_20261202");arm="E4_OSRT_multi_resolution"
    if pair_id not in (0,1):raise ValueError("Unexpected pair")
    pair=root/"attack"/arm/f"{pair_id:04d}";raw=(pair/"receipt.json").read_bytes();r=json.loads(raw)
    sha=lambda b:hashlib.sha256(b).hexdigest()
    if sha(raw)!=receipt_sha or r.get("status")!="complete" or r.get("steps")!=300:raise ValueError("Incomplete checkpoint")
    if sha((pair/"adv.png").read_bytes())!=r["adv_sha256"]:raise ValueError("PNG checksum mismatch")
    files=list(pair.rglob("*"))+[root/"attack/protocol.json",root/"attack/attack_index.json"]+[root/"attack/clean"/role/f"{pair_id:04d}.png" for role in ("source","target")]
    stream=BytesIO();manifest={}
    with ZipFile(stream,"w",ZIP_DEFLATED) as archive:
        for p in sorted(set(files)):
            if not p.is_file():continue
            if not p.resolve().is_relative_to(root.resolve()):raise ValueError("Escaped rerun root")
            data=p.read_bytes();name=str(p.relative_to(root));manifest[name]=sha(data);archive.writestr(name,data)
        archive.writestr("MANIFEST.json",json.dumps(manifest))
    blob=stream.getvalue()
    return dict(pair=pair_id,receipt_sha256=receipt_sha,zip_sha256=sha(blob),zip=blob)
@exp4r_cache_ui.persistent_cache
def exp4r_eval_cache(digest,payload):
    import hashlib
    if hashlib.sha256(payload).hexdigest()!=digest:raise ValueError("Evaluation checksum mismatch")
    return dict(zip_sha256=digest,zip=payload)
def exp4r_start_cache(pair_cache,eval_cache):
    from pathlib import Path
    from io import BytesIO
    from zipfile import ZipFile,ZIP_DEFLATED
    from datetime import datetime,timezone
    import builtins,json,hashlib,threading,time
    root=Path("/marimo/osrt_exp4_rerun2_20261202")
    def watch():
        seen={};errors=[];previous=None;snapshots=0
        while True:
            for p in (root/"attack/E4_OSRT_multi_resolution").glob("*/receipt.json"):
                try:
                    raw=p.read_bytes();r=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
                    if r.get("status")=="complete" and seen.get(str(p))!=digest:
                        pair_cache(int(p.parent.name),digest);seen[str(p)]=digest
                except Exception as e:errors.append(type(e).__name__+": "+str(e)[:200])
            try:
                paths=sorted(p for p in (root/"evaluation").rglob("*") if p.is_file() and p.suffix in (".json",".jsonl"))
                manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
                identity=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
                if paths and identity!=previous:
                    stream=BytesIO()
                    with ZipFile(stream,"w",ZIP_DEFLATED) as archive:
                        for p in paths:archive.writestr(str(p.relative_to(root)),p.read_bytes())
                        archive.writestr("MANIFEST.json",json.dumps(manifest))
                    payload=stream.getvalue();digest=hashlib.sha256(payload).hexdigest()
                    eval_cache(digest,payload);previous=identity;snapshots+=1
            except Exception as e:errors.append(type(e).__name__+": "+str(e)[:200])
            state=dict(checked_utc=datetime.now(timezone.utc).isoformat(),completed_cached=len(seen),expected=2,evaluation_snapshots=snapshots,errors=errors[-10:])
            t=root/"persistence_status.tmp";t.write_text(json.dumps(state));t.replace(root/"persistence_status.json")
            try:
                done=json.loads((root/"pipeline_status.json").read_text()).get("status")=="complete"
                if done and len(seen)==2 and snapshots>0:return
            except (ValueError,OSError):pass
            time.sleep(10)
    previous=getattr(builtins,"_exp4r_cache_thread",None)
    if previous is None or not previous.is_alive():
        previous=threading.Thread(target=watch,daemon=True,name="exp4_rerun2_checkpoints");builtins._exp4r_cache_thread=previous;previous.start()
    return dict(watcher_alive=previous.is_alive(),expected=2)
exp4r_cache_status=exp4r_start_cache(exp4r_pair_cache,exp4r_eval_cache)
exp4r_refresh=exp4r_cache_ui.ui.refresh(options=[10,30],default_interval=10,label="Exp4 rerun 2 progress")
def exp4r_live(tick):
    from pathlib import Path
    from collections import deque
    from datetime import datetime,timezone
    import json,html
    root=Path("/marimo/osrt_exp4_rerun2_20261202")
    def read(p):
        try:return json.loads(p.read_text())
        except (OSError,ValueError):return {}
    out=dict(checked_utc=datetime.now(timezone.utc).isoformat(),pipeline=read(root/"pipeline_status.json"),persistence=read(root/"persistence_status.json"),pairs={})
    for pair in (0,1):
        folder=root/"attack/E4_OSRT_multi_resolution"/f"{pair:04d}";rows=[]
        p=folder/"trajectory.jsonl"
        if p.is_file():
            for line in p.read_text().splitlines():
                try:rows.append(json.loads(line))
                except ValueError:pass
        out["pairs"][f"{pair:04d}"]=dict(receipt=read(folder/"receipt.json").get("status"),step=rows[-1]["step"] if rows else 0,initial=[{k:r[k] for k in ("step","fixed_distance_after","raw_losses","gradient_raw_l2","gradient_G_O_cosine","coordinate_diagnostics","geometric_coverage","views")} for r in rows if r["step"] in (1,5,10)],last={k:rows[-1][k] for k in ("step","fixed_distance_after","raw_losses","gradient_raw_l2")} if rows else {})
    out["verification"]=read(root/"attack_verification.json");out["repeatability"]=read(root/"repeatability.json");out["evaluation"]=read(root/"evaluation/summary.json")
    logs=""
    for name in ("pipeline.log","attack.log","evaluation.log"):
        p=root/name
        if p.is_file():
            with p.open(errors="replace") as stream:logs+=name+"\n"+"".join(deque(stream,maxlen=6))
    return exp4r_cache_ui.vstack([exp4r_cache_ui.md("## Exp4 rerun: pairs 0000-0001 x 300 steps"),exp4r_refresh,exp4r_cache_ui.Html("<pre style='max-height:650px;overflow:auto'>"+html.escape(json.dumps(out,indent=2))+"</pre>"),exp4r_cache_ui.Html("<pre style='max-height:300px;overflow:auto'>"+html.escape(logs)+"</pre>")])

