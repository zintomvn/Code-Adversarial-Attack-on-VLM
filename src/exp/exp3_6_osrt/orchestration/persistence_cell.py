"""MoLab notebook cell: durable Exp3-6 pair and evaluation snapshots."""
import marimo as exp36_cache_ui


@exp36_cache_ui.persistent_cache
def exp36_persist_pair_v1(run_root, arm, pair_id, receipt_sha):
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    from io import BytesIO
    import json, hashlib
    base=Path('/marimo/osrt_exp3_6_20261201')
    root=Path(run_root)
    allowed=('E3_OSRT_text_centroid','E4_OSRT_multi_resolution','E5_OSRT_identity','E6_OSRT_uniform_coverage')
    if arm not in allowed or pair_id not in range(20) or not root.resolve().is_relative_to((base/'production').resolve()):
        raise ValueError('Unexpected production checkpoint')
    pair=root/arm/f'{pair_id:04d}'
    raw=(pair/'receipt.json').read_bytes();receipt=json.loads(raw)
    sha=lambda value:hashlib.sha256(value).hexdigest()
    if sha(raw)!=receipt_sha or receipt.get('status')!='complete' or receipt.get('steps')!=300:
        raise ValueError('Changed or incomplete production receipt')
    if sha((pair/'adv.png').read_bytes())!=receipt['adv_sha256']:
        raise ValueError('Saved image SHA mismatch')
    files=[p for p in pair.rglob('*') if p.is_file()]
    files += [root/'protocol.json',root/'attack_index.json']
    files += [root/'clean'/role/f'{pair_id:04d}.png' for role in ('source','target')]
    files += [base/'code/BUNDLE_SHA256.json']
    stream=BytesIO();manifest={}
    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            if not path.is_file() or not path.resolve().is_relative_to(base.resolve()):
                raise ValueError('Checkpoint missing or escaped root')
            name=str(path.relative_to('/marimo'));data=path.read_bytes()
            manifest[name]=sha(data);archive.writestr(name,data)
        archive.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    data=stream.getvalue()
    return dict(schema='osrt-exp3-6-pair-v1',run_root=run_root,arm=arm,pair_id=pair_id,
                receipt_sha256=receipt_sha,zip_sha256=sha(data),zip=data,files=manifest)


@exp36_cache_ui.persistent_cache
def exp36_persist_eval_v1(snapshot_sha):
    from pathlib import Path
    import hashlib
    data=Path('/marimo/osrt_exp3_6_20261201/evaluation_snapshot.zip').read_bytes()
    if hashlib.sha256(data).hexdigest()!=snapshot_sha:raise ValueError('Changed evaluation snapshot')
    return dict(schema='osrt-exp3-6-eval-v1',zip_sha256=snapshot_sha,zip=data)


def exp36_start_watchers(pair_cache, eval_cache):
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED
    from io import BytesIO
    from datetime import datetime,timezone
    import builtins, threading, time, json, hashlib
    base=Path('/marimo/osrt_exp3_6_20261201');base.mkdir(exist_ok=True)
    def watch():
        seen={};errors=[];last_eval=None;eval_count=0
        while not getattr(builtins,'_exp36_cache_stop',False):
            for path in sorted((base/'production').glob('**/receipt.json')):
                try:
                    raw=path.read_bytes();value=json.loads(raw);digest=hashlib.sha256(raw).hexdigest()
                    if value.get('status')!='complete' or value.get('steps')!=300 or seen.get(str(path))==digest:continue
                    arm=path.parent.parent.name;pair_id=int(path.parent.name);root=path.parents[2]
                    pair_cache(str(root),arm,pair_id,digest);seen[str(path)]=digest
                except Exception as error:errors.append(type(error).__name__+': '+str(error)[:240])
            try:
                files=sorted(p for p in (base/'evaluation').glob('**/*') if p.is_file() and p.suffix in ('.json','.jsonl'))
                if files:
                    stream=BytesIO();manifest={}
                    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
                        for path in files:
                            name=str(path.relative_to(base));data=path.read_bytes()
                            manifest[name]=hashlib.sha256(data).hexdigest();archive.writestr(name,data)
                        archive.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
                    data=stream.getvalue();digest=hashlib.sha256(data).hexdigest()
                    if digest!=last_eval:
                        (base/'evaluation_snapshot.zip').write_bytes(data);eval_cache(digest);last_eval=digest;eval_count+=1
            except Exception as error:errors.append(type(error).__name__+': '+str(error)[:240])
            status=dict(checked_utc=datetime.now(timezone.utc).isoformat(),completed_cached=len(seen),expected=80,
                        evaluation_snapshots=eval_count,errors=errors[-10:])
            temp=base/'persistence_status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(base/'persistence_status.json')
            time.sleep(20)
    previous=getattr(builtins,'_exp36_cache_thread',None)
    if previous is None or not previous.is_alive():
        builtins._exp36_cache_stop=False
        previous=threading.Thread(target=watch,name='exp36_checkpoint_watch',daemon=True)
        builtins._exp36_cache_thread=previous;previous.start()
    return dict(watcher_alive=previous.is_alive(),expected_production_pair_runs=80)


exp36_cache_status=exp36_start_watchers(exp36_persist_pair_v1,exp36_persist_eval_v1)
