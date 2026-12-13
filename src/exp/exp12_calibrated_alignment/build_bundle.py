"""Build code-only bundle; default artifact destination is ignored outputs/."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=root.parents[2]/'outputs/exp12_calibrated_20261203/osrt_exp12_code.zip')
args=parser.parse_args()
files=[p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'orchestration' not in p.parts and p.suffix in ('.py','.md','.json')]
manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
args.output.parent.mkdir(parents=True,exist_ok=True)
with ZipFile(args.output,'w',ZIP_DEFLATED) as z:
    for p in sorted(files):z.write(p,p.relative_to(root).as_posix())
    z.writestr('BUNDLE_SHA256.json',json.dumps(manifest,indent=2))
with ZipFile(args.output) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(name)).hexdigest()==digest for name,digest in manifest.items())
print(json.dumps(dict(path=str(args.output),sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),files=len(files),bytes=args.output.stat().st_size)))
