"""Build a source-only MoLab patch, preserving exact pinned FOA LF bytes."""
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED


def build(repo,destination):
    spec=importlib.util.spec_from_file_location('packaging_ladder_inventory',repo/'src/exp/exp1_osrt_no_ot/vendor/ladder.py')
    ladder=importlib.util.module_from_spec(spec);spec.loader.exec_module(ladder)
    receipt={}
    with ZipFile(destination,'w',ZIP_DEFLATED) as archive:
        for group in ('mpc200_comparison','exp1_osrt_no_ot','exp15_18_support_optimization','exp25_cg1'):
            root=repo/'src/exp'/group
            for path in root.rglob('*.py'):
                if '__pycache__' not in path.parts:
                    archive.write(path,'code/'+group+'/'+path.relative_to(root).as_posix())
        root=repo/'src/baseline-OSRT/S2PA_OSRT10_attack_source'
        foa=root/'foa_ladder_src_v1/foa'
        paths=set(root.rglob('*.py'))|{foa/name for name in ladder.FOA_SOURCE_SHA256}
        for path in sorted(paths):
            if '__pycache__' in path.parts:continue
            raw=path.read_bytes();data=raw
            if path.is_relative_to(foa):
                relative=path.relative_to(foa).as_posix()
                if relative in ladder.FOA_SOURCE_SHA256:
                    data=raw.replace(b'\r\n',b'\n')
                    digest=hashlib.sha256(data).hexdigest()
                    if digest!=ladder.FOA_SOURCE_SHA256[relative]:
                        raise ValueError('FOA packaging cannot reproduce frozen pin: '+relative)
                    receipt[relative]=dict(source_sha256=hashlib.sha256(raw).hexdigest(),
                                           packaged_sha256=digest,transformation='CRLF to LF')
            archive.writestr('code/baseline_osrt/'+path.relative_to(root).as_posix(),data)
        archive.writestr('code/FOA_PACKAGING_RECEIPT.json',json.dumps(receipt,indent=2))
    with ZipFile(destination) as archive:
        for name,pin in ladder.FOA_SOURCE_SHA256.items():
            data=archive.read('code/baseline_osrt/foa_ladder_src_v1/foa/'+name)
            if hashlib.sha256(data).hexdigest()!=pin:raise ValueError('FOA archive readback failed')
    return receipt


if __name__=='__main__':
    repo=Path(__file__).resolve().parents[3]
    destination=repo/'outputs/mpc200_comparison_20261206/progressive_source_patch.zip'
    result=build(repo,destination)
    print(destination,destination.stat().st_size,hashlib.sha256(destination.read_bytes()).hexdigest(),
          'verified_FOA_pins='+str(len(result)))
