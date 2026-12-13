def e741_final_results():
    from pathlib import Path
    from datetime import datetime,timezone,timedelta
    from zipfile import ZipFile,ZIP_DEFLATED
    from io import BytesIO
    import hashlib,json,subprocess
    root=Path("/marimo/osrt_exp7_exp41_n20_20261202")
    arms=("E7_OSRT_full_frame_gradient","E41_OSRT_crop_multi_resolution")
    def read(p):return json.loads(p.read_text())
    sha=lambda b:hashlib.sha256(b).hexdigest()
    now=datetime.now(timezone.utc)
    result=dict(checked_utc=now.isoformat(),checked_bangkok=now.astimezone(timezone(timedelta(hours=7))).isoformat(),pipeline=read(root/"pipeline_status.json"),persistence=read(root/"persistence_status.json"),arms={},checkpoint_archive_audit={},runtime={})
    if result["pipeline"]["status"]!="complete":raise RuntimeError("Pipeline not complete; read logs before export")
    records=read(root/"pair_exports.json")["records"]
    prod=[r for r in records if r["stage"]=="production"]
    if len(prod)!=40 or {(r["arm"],r["pair"]) for r in prod}!={(a,p) for a in arms for p in range(20)}:raise ValueError("Incomplete production archive identities")
    for record in prod:
        p=Path(record["export_path"]);blob=p.read_bytes()
        if sha(blob)!=record["zip_sha256"]:raise ValueError("Production ZIP differs")
        with ZipFile(BytesIO(blob)) as z:
            if z.testzip() is not None:raise ValueError("Production ZIP CRC")
            manifest=read(root/"code/BUNDLE_SHA256.json")
            inner=json.loads(z.read("MANIFEST.json"))
            if any(sha(z.read(n))!=d for n,d in inner.items()):raise ValueError("Production member SHA")
        result["checkpoint_archive_audit"][record["arm"]+f"/{record['pair']:04d}"]=dict(zip_sha256=record["zip_sha256"],bytes=len(blob),crc_and_member_sha_passed=True,disk_restore_verified=record["disk_restore_verified"])
    for arm in arms:
        folder=root/"evaluation"/arm
        summary=read(folder/"summary.json");verify=read(root/"production"/(arm+"_verification.json"))
        if summary.get("status") not in ("complete","complete_requested_subset") or not verify.get("passed"):raise ValueError("Incomplete evaluation/verifier")
        detail=dict(summary=summary,verification=verify,protocol=read(folder/"evaluation_protocol.json"),models={},pairs=[])
        index=read(root/"production"/arm/"attack_index.json")
        for run in index["runs"]:
            p=Path(run["receipt_path"]);receipt=read(p);raw=(p.parent/"trajectory.jsonl").read_text().splitlines();rows=[json.loads(x) for x in raw if x.strip()]
            if len(rows)!=300 or sha(Path(run["adversarial_path"]).read_bytes())!=receipt["adv_sha256"]:raise ValueError("Endpoint trace/image identity")
            detail["pairs"].append(dict(pair=run["pair_id"],steps=len(rows),receipt_sha256=sha(p.read_bytes()),adv_sha256=receipt["adv_sha256"],elapsed_seconds=receipt["elapsed_seconds"],initial_distance=rows[0]["fixed_distance_after"],final_distance=rows[-1]["fixed_distance_after"],final_losses=rows[-1]["raw_losses"]))
        for model in ("qwen3_vl","internvl","gpt5"):
            p=folder/model;caps=read(p/"captions.json");scores=read(p/"scores.json");rows=read(p/"rows.json")
            fixedcaps=read(root/"fixed_e1_evaluation_cache"/model/"captions.json");fixedscores=read(root/"fixed_e1_evaluation_cache"/model/"scores.json")
            newrows=[];mismatches=[]
            for r in rows:
                candidate=caps[r["candidate"]];reference=caps[r["reference"]]
                if reference["caption"]!=fixedcaps[r["reference"]]["caption"]:raise ValueError("Fixed reference realization changed")
                if r["config_id"]=="LocalOT_historical" and scores[r["score_key"]]!=fixedscores[r["score_key"]]:raise ValueError("Fixed baseline realization changed")
                if r["config_id"]==arm:
                    pair=next(x for x in detail["pairs"] if x["pair"]==r["pair_id"])
                    if candidate["image_sha256"]!=pair["adv_sha256"]:raise ValueError("Wrong caption image")
                newrows.append(dict(pair=r["pair_id"],config=r["config_id"],score=r["score"],reference=reference["caption"],candidate=candidate["caption"],candidate_image_sha256=candidate["image_sha256"],candidate_key=r["candidate"],score_key=r["score_key"]))
            detail["models"][model]=dict(captions=len(caps),scores=len(scores),rows=newrows,fixed_import=read(p/"fixed_baseline_import.json"),exact_reference_and_baseline_match=True)
        result["arms"][arm]=detail
    result["runtime"]["gpu"]=subprocess.run(["nvidia-smi","--query-gpu=name,memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
    result["artifact_sha256"]={p.relative_to(root).as_posix():sha(p.read_bytes()) for p in (root/"evaluation").rglob("*.json")}
    (root/"final_results_check.json").write_text(json.dumps(result,indent=2))
    files=sorted(p for folder in ("production","evaluation","code","recovery") for p in (root/folder).rglob("*") if p.is_file() and p.suffix in (".json",".jsonl",".log",".png",".py",".md"))
    files += [p for p in (root/"launch.json",root/"pipeline_status.json",root/"persistence_status.json",root/"throughput_benchmark.json",root/"pair_exports.json",root/"final_results_check.json",root/"pipeline.py",root/"notebook_support.py") if p.is_file()]
    manifest={};stream=BytesIO()
    with ZipFile(stream,"w",ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            if not p.resolve().is_relative_to(root.resolve()):raise ValueError("Export escaped run")
            data=p.read_bytes();name=p.relative_to(root).as_posix();manifest[name]=sha(data);z.writestr(name,data)
        z.writestr("MANIFEST.json",json.dumps(manifest,indent=2))
    payload=stream.getvalue();path=root/"osrt_exp7_exp41_n20_results.zip";path.write_bytes(payload)
    meta=dict(zip_path=str(path),zip_sha256=sha(payload),bytes=len(payload),manifest_members=len(manifest),production_pairs=40,trajectory_rows=12000,no_weights=True)
    (root/"download_manifest.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(dict(result=result,download=meta),indent=2))
    return e741_ui.download(payload,filename=path.name,label="Download all E7 and E41 results")
e741_final_results()

