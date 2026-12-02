import marimo as ablation_e2_cache_ui


@ablation_e2_cache_ui.persistent_cache
def ablation_persist_pair_e2_v2(run_root, arm, pair_id, receipt_sha):
    from pathlib import Path
    from io import BytesIO
    from zipfile import ZipFile, ZIP_DEFLATED
    import hashlib, json
    root = Path(run_root)
    if not root.resolve().is_relative_to(Path('/marimo/osrt_ablation_20261201')):
        raise ValueError('Unexpected experiment root')
    if arm not in ('E1_OSRT_no_OT', 'E2_OSRT_visual_anchor') or pair_id not in range(20):
        raise ValueError('Unexpected arm/pair')
    pair = root / arm / f'{pair_id:04d}'
    receipt = pair / 'receipt.json'
    sha = lambda data: hashlib.sha256(data).hexdigest()
    raw = receipt.read_bytes()
    value = json.loads(raw)
    if sha(raw) != receipt_sha or value.get('status') != 'complete' or value.get('steps') != 300:
        raise ValueError('Incomplete or changed pair receipt')
    if sha((pair/'adv.png').read_bytes()) != value['adv_sha256']:
        raise ValueError('Image checksum mismatch')
    files = [p for p in pair.rglob('*') if p.is_file()]
    files += [root/'protocol.json',root/'attack_index.json']
    files += [root/'clean'/role/f'{pair_id:04d}.png' for role in ('source','target')]
    payload = BytesIO(); manifest = {}
    with ZipFile(payload,'w',ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if not path.resolve().is_relative_to(Path('/marimo/osrt_ablation_20261201')):
                raise ValueError('Checkpoint path outside experiment')
            name = str(path.relative_to('/marimo')); data = path.read_bytes()
            manifest[name] = sha(data); archive.writestr(name,data)
        archive.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    data = payload.getvalue()
    return {'schema':'osrt-ablation-completed-pair-v1','run_root':run_root,'arm':arm,
            'pair_id':pair_id,'receipt_sha256':receipt_sha,'zip_sha256':sha(data),'zip':data,'files':manifest}


def ablation_start_e2_cache_watch(cache_function):
    from pathlib import Path
    from datetime import datetime,timezone
    import builtins,threading,time,json,hashlib
    root=Path("/marimo/osrt_ablation_20261201")
    def watch():
        seen={};errors=[]
        while True:
            for receipt in sorted((root/"exp2/production").glob("E2_OSRT_visual_anchor/*/receipt.json")):
                try:
                    raw=receipt.read_bytes();value=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
                    if value.get("status")!="complete" or value.get("steps")!=300 or seen.get(str(receipt))==digest:continue
                    cache_function(str(receipt.parents[2]),"E2_OSRT_visual_anchor",int(receipt.parent.name),digest)
                    seen[str(receipt)]=digest
                except Exception as error:errors.append(str(error)[:240])
            value={"checked_utc":datetime.now(timezone.utc).isoformat(),"completed_cached":len(seen),"errors":errors[-10:],"schema":"e2-correct-arm-cache-v2"}
            temp=root/"e2_persistence_status.tmp";temp.write_text(json.dumps(value,indent=2));temp.replace(root/"e2_persistence_status.json")
            time.sleep(20)
    previous=getattr(builtins,"_ablation_e2_cache_thread_v2",None)
    if previous is None or not previous.is_alive():
        previous=threading.Thread(target=watch,daemon=True,name="ablation_e2_checkpoint_watch_v2")
        builtins._ablation_e2_cache_thread_v2=previous;previous.start()
    return {"watcher_alive":previous.is_alive()}
ablation_e2_cache_status=ablation_start_e2_cache_watch(ablation_persist_pair_e2_v2)

