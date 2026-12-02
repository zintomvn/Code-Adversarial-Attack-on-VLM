import marimo as ablation_cache_ui


@ablation_cache_ui.persistent_cache
def ablation_persist_pair_v1(run_root, arm, pair_id, receipt_sha):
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


@ablation_cache_ui.persistent_cache
def ablation_persist_eval_v1(snapshot_sha):
    from pathlib import Path
    import hashlib
    path=Path('/marimo/osrt_ablation_20261201/evaluation_snapshot.zip')
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=snapshot_sha:
        raise ValueError('Evaluation snapshot changed')
    return {'schema':'osrt-ablation-evaluation-v1','zip_sha256':snapshot_sha,'zip':data}


def ablation_start_cache_watch(pair_cache,eval_cache):
    from pathlib import Path
    from datetime import datetime,timezone
    from io import BytesIO
    from zipfile import ZipFile,ZIP_DEFLATED
    import builtins,threading,time,json,hashlib
    root=Path('/marimo/osrt_ablation_20261201');root.mkdir(exist_ok=True)
    def watch():
        seen={};errors=[];eval_sha=None;eval_count=0
        while True:
            for receipt in root.glob('**/E*_OSRT*/*/receipt.json'):
                try:
                    raw=receipt.read_bytes();value=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
                    if value.get('status')!='complete' or value.get('steps')!=300 or seen.get(str(receipt))==digest:
                        continue
                    pair_cache(str(receipt.parents[2]),receipt.parent.parent.name,int(receipt.parent.name),digest)
                    seen[str(receipt)]=digest
                except Exception as error:errors.append(str(error)[:240])
            try:
                files=sorted(p for p in root.glob('**/evaluation/**/*') if p.is_file() and p.suffix in ('.json','.jsonl'))
                if files:
                    stream=BytesIO();manifest={}
                    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
                        for path in files:
                            data=path.read_bytes();name=str(path.relative_to(root));manifest[name]=hashlib.sha256(data).hexdigest();archive.writestr(name,data)
                        archive.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
                    payload=stream.getvalue();digest=hashlib.sha256(payload).hexdigest()
                    if digest!=eval_sha:
                        (root/'evaluation_snapshot.zip').write_bytes(payload);eval_cache(digest);eval_sha=digest;eval_count+=1
            except Exception as error:errors.append(str(error)[:240])
            value={'checked_utc':datetime.now(timezone.utc).isoformat(),'completed_cached':len(seen),
                   'eval_snapshots':eval_count,'errors':errors[-10:]}
            temp=root/'persistence_status.tmp';temp.write_text(json.dumps(value,indent=2));temp.replace(root/'persistence_status.json')
            time.sleep(20)
    previous=getattr(builtins,'_ablation_cache_thread_v1',None)
    if previous is None or not previous.is_alive():
        previous=threading.Thread(target=watch,daemon=True,name='ablation_checkpoint_watch')
        builtins._ablation_cache_thread_v1=previous;previous.start()
    return {'watcher_alive':previous.is_alive()}


ablation_cache_status=ablation_start_cache_watch(ablation_persist_pair_v1,ablation_persist_eval_v1)
