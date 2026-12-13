"""CPU-only fresh cohort + pinned scientific source packaging; no pretrained imports."""
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

BASE_SHA='548b1e7e6d7d43a01ab21ed5f401fe4bf498dfdf3832da66bbe917336f5dd36d'


def main():
    folder=Path(__file__).resolve().parent;repo=folder.parents[2]
    import sys
    sys.path.insert(0,str(folder))
    from prepare_generation import prepare_cohort,RUN_ID
    output=repo/'outputs'/RUN_ID
    prepare_cohort(repo/'outputs/mpc200_comparison_20261206/cohort',output)
    base=repo/'outputs/mpc200_comparison_20261206/progressive_source_patch.zip'
    if hashlib.sha256(base.read_bytes()).hexdigest()!=BASE_SHA:raise ValueError('Original scientific source archive changed')
    target=output/'fresh_source.zip'
    with ZipFile(target,'w',ZIP_DEFLATED) as archive,ZipFile(base) as original:
        for name in original.namelist():archive.writestr(name,original.read(name))
        evaluator=repo/'notebooks/evaluation/exp22_fixed_cache_recovery.py'
        archive.write(evaluator,'code/exp22_fixed_cache_recovery.py')
        # The tiny fresh scheduling adapter is outside the immutable LocalOT identity tree.
        oldscope=repo/'src/exp/mpc200_comparison_scope_drop_exp15'
        for name in ('attack_pipeline.py','comparison.py'):
            archive.write(oldscope/name,'fresh_scope/'+name)
        archive.write(folder/'progressive.py','fresh_scope/progressive.py')
        for path in folder.glob('*.py'):
            if path.name!='progressive.py':archive.write(path,'fresh_controller/'+path.name)
        archive.write(repo/'notebooks/attacks/baseline/baseline_runtime.py','fresh_controller/baseline_drive_runtime.py')
        archive.write(folder/'README.md','fresh_controller/README.md')
        # No old receipts, scores, bank, checkpoint or budget ledger enter the fresh package.
        for path in (output/'cohort').rglob('*'):
            if path.is_file():archive.write(path,'cohort/'+path.relative_to(output/'cohort').as_posix())
        archive.write(output/'RUN_MANIFEST.json','RUN_MANIFEST.json')
    receipt=dict(run_id=RUN_ID,status='prepared_not_executed',archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                 bytes=target.stat().st_size,base_scientific_archive_sha256=BASE_SHA,
                 controller_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.py') if p.name!='progressive.py'})
    (output/'SOURCE_PACKAGE.json').write_text(json.dumps(receipt,indent=2))
    print(target,receipt['bytes'],receipt['archive_sha256'])


if __name__=='__main__':main()
