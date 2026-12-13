"""Portable builder: source only; no weights/results/ZIP inside source tree."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=root.parents[2]/'outputs/exp22_slcg_20261204')
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                 and p.suffix in ('.py','.md','.json') and p.name!='code_manifest.json')
    manifest={str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    body=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    (out/'BUNDLE_SHA256.json').write_bytes(body)
    archive=out/'osrt_exp22_slcg_code.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(root)))
        z.writestr('BUNDLE_SHA256.json',body)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,record in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==record
    receipt={'bundle_path':str(archive),'bundle_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
             'code_manifest_sha256':hashlib.sha256(body).hexdigest(),'files':len(files),'bytes':archive.stat().st_size}
    (out/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
