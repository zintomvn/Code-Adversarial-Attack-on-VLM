"""MoLab only: exact cached surrogates and evaluation dependencies; never attack."""
from pathlib import Path
from datetime import datetime, timezone
from zipfile import ZipFile
import hashlib
import importlib.metadata
import json
import subprocess
import sys

ROOT = Path('/marimo/osrt_exp4_random_adv_crop_n2_20261202')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('Pretrained checkpoint operations only in MoLab')
    ROOT.mkdir(exist_ok=True)
    original = {p: importlib.metadata.version(p) for p in ('torch', 'torchvision')}
    source = ROOT/'fixed_e1_evaluation_cache.zip'
    if sha(source) != 'a667be2d3ee38d66a3c67af3a2824648e10cdc147f8675bc4b8e4bb18580d2fa':
        raise ValueError('Fixed evaluation cache ZIP mismatch')
    fixed = ROOT/'fixed_e1_evaluation_cache'
    with ZipFile(source) as archive:
        if archive.testzip() is not None:
            raise ValueError('Cache CRC failed')
        manifest = json.loads(archive.read('MANIFEST.json'))
        for name, digest in manifest.items():
            target = fixed/name
            if not target.resolve().is_relative_to(fixed.resolve()):
                raise ValueError('Unsafe cache member')
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('Cache member SHA failed')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    print(json.dumps({'event': 'fixed_baseline_cache_prepared', 'files': len(manifest), 'root': str(fixed)}), flush=True)
    missing = []
    for package, spec in [('accelerate', 'accelerate==1.16.0'), ('bitsandbytes', 'bitsandbytes==0.50.2'), ('psutil', 'psutil')]:
        try:
            importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append(spec)
    if missing:
        subprocess.run(['uv','pip','install','--python',sys.executable,'--no-deps',*missing], check=True)
    subprocess.run([sys.executable,'-c','import accelerate,bitsandbytes,psutil,torch,torchvision; assert torch.cuda.is_available(); print("Evaluation dependency imports passed")'], check=True)
    from huggingface_hub import snapshot_download
    inventory = json.loads((ROOT/'surrogate_inventory.json').read_text())
    for repo, (revision, files) in inventory.items():
        try:
            snapshot = snapshot_download(repo, revision=revision, local_files_only=True, allow_patterns=list(files))
        except Exception:
            snapshot = snapshot_download(repo, revision=revision, allow_patterns=list(files))
        for filename, digest in files.items():
            if sha(Path(snapshot)/filename) != digest:
                raise ValueError('Pinned surrogate file SHA failed: '+repo+'/'+filename)
        print(json.dumps({'event':'surrogate_cached_and_verified','repo':repo,'revision':revision}), flush=True)
    if original != {p: importlib.metadata.version(p) for p in original}:
        raise ValueError('Torch/torchvision installation changed')
    result = {'status':'passed','checked_utc':datetime.now(timezone.utc).isoformat(), 'torch_preserved':original,
              'fixed_evaluation_cache':str(fixed), 'surrogate_files_verified':True, 'attack_started':False}
    (ROOT/'preflight_result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()

