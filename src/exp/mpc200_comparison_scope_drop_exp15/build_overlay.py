"""Package scheduling changes outside the immutable 548b scientific code tree."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

BASE_SHA='548b1e7e6d7d43a01ab21ed5f401fe4bf498dfdf3832da66bbe917336f5dd36d'


def main():
    overlay=Path(__file__).resolve().parent;repo=overlay.parents[2]
    base=repo/'outputs/mpc200_comparison_20261206/progressive_source_patch.zip'
    if hashlib.sha256(base.read_bytes()).hexdigest()!=BASE_SHA:
        raise ValueError('Original immutable scientific source archive changed')
    with ZipFile(base) as archive:
        for name in archive.namelist():
            if name.startswith('code/mpc200_comparison/') and name.endswith('.py'):
                path=repo/'src/exp'/name.removeprefix('code/')
                if path.read_bytes()!=archive.read(name):
                    raise ValueError('Original LocalOT identity tree was edited: '+name)
    manifest=dict(schema='mpc200-five-method-overlay-v1',
                  frozen_base_source_archive_sha256=BASE_SHA,
                  old_release_identity_sha256='299e375c24d892ba380083730a41dd0ab9d6414ae38b5f0c374df0fba1c0aeb2',
                  install_path='scheduling_scope_drop_exp15',
                  methods=['mpc','local_ot','exp1','exp16','cg1_a'],removed_methods=['exp15'],
                  expected_scores=3000,scientific_code_and_protocol_changes=[],
                  overlay_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in overlay.glob('*.py')})
    (overlay/'SCOPE_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    output=repo/'outputs/mpc200_comparison_20261206/scope_drop_exp15_overlay.zip'
    with ZipFile(output,'w',ZIP_DEFLATED) as archive:
        for path in overlay.iterdir():
            if path.is_file() and path.suffix in ('.py','.json','.md'):
                archive.write(path,'scheduling_scope_drop_exp15/'+path.name)
    print(output,output.stat().st_size,hashlib.sha256(output.read_bytes()).hexdigest())


if __name__=='__main__':main()
