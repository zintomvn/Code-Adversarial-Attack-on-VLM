"""Direct private Drive artifact shards using the repository's existing OAuth/cache loader.

No credentials are embedded, printed, archived, or sent to the local machine.
The caller must connect Drive using the standard private notebook auth flow.
"""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path,PurePosixPath
import re
from zipfile import ZipFile,ZIP_DEFLATED

TOP={'attacks','evaluation','jobs','smoke','provisional','logs','scope_transitions','cohort'}
ROOT_FILES={'RUN_MANIFEST.json','SESSION_BUDGET.json','release_identity.json','fresh_source_review.json',
            'external_storage_receipt.json','queue_status.json','progressive_status.json','comparison.json',
            'COMPARISON.md','throughput_decision.json','STORAGE_ADAPTER.json','DRIVE_BACKUP_CONFIG.json','PROVIDER_SESSION.json'}
SUFFIX={'.json','.jsonl','.md','.csv','.txt','.png','.jpg','.jpeg'}
DELTA=re.compile(r'(?:attacks/cg1_a/CG1_A|smoke/cg1_a/CG1_A|smoke/cg1_b/CG1_B|smoke/cg1_z/CG1_Z)/\d{4}/checkpoint\.pt\Z')
MAX_SHARD=64*1024*1024


def sha(data):return hashlib.sha256(data).hexdigest()


def allowed_member(name,size):
    path=PurePosixPath(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name or path.as_posix()!=name:
        return False
    if len(path.parts)==1:
        if name not in ROOT_FILES:return False
    elif path.parts[0] not in TOP:return False
    if any(p.startswith('.') or p.lower().startswith(('hf_cache','models--','huggingface','weights')) for p in path.parts):return False
    return bool(DELTA.fullmatch(name)) and size<=2*1024*1024 if path.suffix=='.pt' else path.suffix.lower() in SUFFIX


def select(root):
    """Only research artifacts; never model caches, secrets, auth, or arbitrary binaries."""
    root=root.resolve();selected={}
    for path in root.rglob('*'):
        if not path.is_file() or path.is_symlink():continue
        name=path.relative_to(root).as_posix();parts=name.split('/')
        if len(parts)==1:
            if name not in ROOT_FILES:continue
        elif parts[0] not in TOP:continue
        if any(p.startswith('.') or p.lower().startswith(('hf_cache','models--','huggingface','weights')) for p in parts):continue
        if path.suffix=='.pt':
            if not DELTA.fullmatch(name) or path.stat().st_size>2*1024*1024:raise ValueError('Unknown checkpoint is not a permitted artifact')
        elif path.suffix.lower() not in SUFFIX:continue
        if path.stat().st_size>MAX_SHARD//2:raise ValueError('Raw artifact requires a smaller shard: '+name)
        data=path.read_bytes();selected[name]=data
    return selected


def restore_from_state(root,drive,file_id,expected_sha):
    """Explicit new-session restoration; checksum/allowlist checks precede every write."""
    backup=root/'backup';backup.mkdir(parents=True,exist_ok=True)
    index=backup/'restore_state.json';drive.download(file_id,index)
    if sha(index.read_bytes())!=expected_sha:raise ValueError('Drive restore state SHA differs from the reviewed handoff')
    state=json.loads(index.read_text());cache={};restored=0
    if state.get('run_id')!='mpc200_scope5_recovery_20261206_r2':raise ValueError('Cannot mix restored experiment generations')
    for name,record in state['files'].items():
        if not allowed_member(name,record['bytes']):raise ValueError('Restore index contains a forbidden artifact')
        digest=record['shard_sha256']
        if not re.fullmatch(r'[0-9a-f]{64}',digest):raise ValueError('Invalid restore shard digest')
        if digest not in cache:
            member=state['shards'][digest];local=backup/(digest+'.restore.zip');drive.download(member['file_id'],local)
            raw=local.read_bytes()
            if len(raw)>MAX_SHARD or sha(raw)!=digest:raise ValueError('Drive restore shard SHA mismatch')
            cache[digest]=raw
        with ZipFile(io.BytesIO(cache[digest])) as archive:data=archive.read(name)
        if len(data)!=record['bytes'] or sha(data)!=record['sha256']:raise ValueError('Drive restored artifact SHA mismatch')
        destination=root/PurePosixPath(name)
        if not destination.resolve().is_relative_to(root.resolve()):raise ValueError('Restore target escapes through an existing link')
        if destination.exists() and destination.read_bytes()!=data:
            raise ValueError('Restore conflicts with an existing generation artifact: '+name)
        destination.parent.mkdir(parents=True,exist_ok=True);temp=destination.with_suffix(destination.suffix+'.restore.tmp')
        temp.write_bytes(data);temp.replace(destination);restored+=1
    (backup/'drive_state.json').write_bytes(index.read_bytes())
    return dict(status='verified',run_id=state['run_id'],restored_files=restored,state_sha256=expected_sha)


def shards(changed):
    groups=[];current={};size=0
    for name,data in sorted(changed.items()):
        if current and size+len(data)>MAX_SHARD//2:groups.append(current);current={};size=0
        current[name]=data;size+=len(data)
    if current:groups.append(current)
    result=[]
    for group in groups:
        stream=io.BytesIO()
        with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
            for name,data in group.items():archive.writestr(name,data)
        raw=stream.getvalue()
        if len(raw)>MAX_SHARD:raise ValueError('Compressed artifact shard exceeds the bound')
        result.append((raw,group))
    return result


def publish(root,drive,request_id,reason):
    """Upload changed immutable shards, then publish/restore-verify their cumulative index."""
    backup=root/'backup';backup.mkdir(exist_ok=True)
    state_path=backup/'drive_state.json'
    previous=json.loads(state_path.read_text()) if state_path.exists() else dict(files={},shards={})
    selected=select(root);changed={n:b for n,b in selected.items() if previous['files'].get(n,{}).get('sha256')!=sha(b)}
    state=json.loads(json.dumps(previous))
    for raw,members in shards(changed):
        digest=sha(raw);local=backup/(digest+'.zip');local.write_bytes(raw)
        file_id=drive.put(local,'shards/'+digest+'.zip')
        restored=backup/(digest+'.readback.zip');drive.download(file_id,restored)
        if sha(restored.read_bytes())!=digest:raise RuntimeError('Drive artifact shard readback SHA mismatch')
        state['shards'][digest]=dict(file_id=file_id,bytes=len(raw))
        for name,data in members.items():state['files'][name]=dict(sha256=sha(data),shard_sha256=digest,bytes=len(data))
    state.update(request_id=request_id,reason=reason,run_id=json.loads((root/'RUN_MANIFEST.json').read_text())['run_id'])
    encoded=json.dumps(state,sort_keys=True,indent=2).encode();local=backup/'drive_state.pending.json';local.write_bytes(encoded)
    digest=sha(encoded)
    immutable_id=drive.put(local,'state/'+digest+'.json')
    restored=backup/'drive_state.readback.json';drive.download(immutable_id,restored)
    if sha(restored.read_bytes())!=sha(encoded):raise RuntimeError('Drive state readback SHA mismatch')
    file_id=drive.put(local,'state/latest.json')
    drive.download(file_id,restored)
    if sha(restored.read_bytes())!=digest:raise RuntimeError('Drive latest pointer readback SHA mismatch')
    local.replace(state_path)
    return dict(status='verified',request_id=request_id,provider='google_drive_private_folder',
                provider_session_independent=True,archive_sha256=sha(encoded),readback_archive_sha256=sha(restored.read_bytes()),
                state_file_id=immutable_id,latest_file_id=file_id,changed_files=len(changed),
                tracked_files=len(state['files']),shards=len(state['shards']))


def main():
    p=argparse.ArgumentParser()
    for name in ('root','reason','request-id','receipt-path'):p.add_argument('--'+name,required=True)
    a=p.parse_args();root=Path(a.root).resolve();config=json.loads((root/'DRIVE_BACKUP_CONFIG.json').read_text())
    helper=Path(config['baseline_runtime']).resolve()
    if sha(helper.read_bytes())!=config['baseline_runtime_sha256']:raise ValueError('Existing Drive/OAuth helper changed')
    spec=importlib.util.spec_from_file_location('fresh_existing_drive',helper);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    drive=module.Drive(config['private_folder_id'])
    receipt=publish(root,drive,a.request_id,a.reason)
    path=Path(a.receipt_path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(receipt,indent=2));temp.replace(path)
    print(json.dumps(dict(status=receipt['status'],changed_files=receipt['changed_files'],tracked_files=receipt['tracked_files'])),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        # API/auth diagnostics can contain private request details; expose only the class.
        print(json.dumps(dict(status='failed',error_type=type(error).__name__,
                              message='Private Drive backup failed; no artifact commit acknowledged')),flush=True)
        raise SystemExit(1)
