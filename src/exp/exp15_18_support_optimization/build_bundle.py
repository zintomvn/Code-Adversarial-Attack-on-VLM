"""Code-only reproducible bundle; no model execution or weights included."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=root.parents[2]/'outputs/exp15_18_20261203/osrt_exp15_18_code.zip')
args=parser.parse_args()
files=sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.md','.json'))
manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
manifest_bytes=json.dumps(manifest,indent=2).encode()
args.output.parent.mkdir(parents=True,exist_ok=True)
with ZipFile(args.output,'w',ZIP_DEFLATED) as archive:
    for p in files:archive.write(p,p.relative_to(root).as_posix())
    archive.writestr('BUNDLE_SHA256.json',manifest_bytes)
with ZipFile(args.output) as archive:
    assert archive.testzip() is None
    assert all(hashlib.sha256(archive.read(n)).hexdigest()==d for n,d in manifest.items())
receipt=dict(bundle_path=str(args.output.resolve()),bundle_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),code_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),files=len(files),bytes=args.output.stat().st_size)
(args.output.parent/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt))
