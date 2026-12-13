"""Notebook utility: whitelist diagnostics and committed states, never model weights/secrets."""
def e22_export_progress():
    from pathlib import Path
    from zipfile import ZipFile,ZIP_DEFLATED
    import json,hashlib,datetime
    root=Path('/marimo/osrt_exp22_slcg_20261204')
    allowed=('production_release.json','pipeline_status.json','persistence_status.json','pair_exports.json','active_attempt.json','build_receipt.json','preflight_status.json','data_restore_status.json','surrogate_cache_verified.json')
    paths=[root/n for n in allowed if (root/n).is_file()]
    paths+=list((root/'attempts').rglob('*'))
    paths=[p for p in paths if p.is_file() and (p.suffix in ('.json','.jsonl','.png','.log') or p.name=='checkpoint.pt')]
    paths+=list((root/'code').rglob('*.py'))+[root/'code/BUNDLE_SHA256.json']
    paths=sorted(set(paths));manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    out=root/'exports/actual_pilot_evidence.zip';out.parent.mkdir(exist_ok=True)
    with ZipFile(out,'w',ZIP_DEFLATED) as z:
        for path in paths:z.write(path,path.relative_to(root).as_posix())
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    result=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),path=str(out),members=len(manifest)+1)
    return result,e22_ui.download(out.read_bytes(),filename=out.name,label='Download Exp22 actual pilot evidence')

e22_export_meta,e22_export_download=e22_export_progress()
e22_ui.vstack([e22_ui.json(e22_export_meta),e22_export_download])
