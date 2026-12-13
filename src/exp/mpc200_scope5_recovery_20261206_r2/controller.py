"""Fresh five-method generation; model phases require real storage and new review gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_generation import RUN_ID,METHODS,make_run_manifest
from session_budget import session_budget,OperationalWinddown
from runtime import atomic,flush,run_job


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def release(root):
    return {p.relative_to(root).as_posix():sha(p) for directory in ('code','staged','fresh_scope','fresh_controller')
            for p in (root/directory).rglob('*.py') if '__pycache__' not in p.parts}


def declared_sources(root):
    return {p.relative_to(root).as_posix():sha(p) for directory in ('code','fresh_scope','fresh_controller')
            for p in (root/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and
            p.relative_to(root).as_posix()!='code/caption_eval.py'}


def validate_admission(root):
    manifest=json.loads((root/'RUN_MANIFEST.json').read_text())
    if manifest['run_id']!=RUN_ID or manifest['methods']!=METHODS or manifest['prior_generation']['cg1_spent_seconds']!='UNKNOWN':
        raise ValueError('Not the declared distinct replacement generation')
    cohort=json.loads((root/'cohort/manifest.json').read_text())
    if (cohort.get('generation_id')!=RUN_ID or sha(root/'cohort/inputs.zip')!=cohort.get('input_zip_sha256') or
            manifest!=make_run_manifest(cohort['input_zip_sha256'],cohort['source_archive_sha256'])):
        raise ValueError('Replacement run/cohort input identity changed before model execution')
    external=dict(cohort);external.pop('input_zip_sha256',None)
    with ZipFile(root/'cohort/inputs.zip') as archive:
        if json.loads(archive.read('manifest.json'))!=external:
            raise ValueError('External cohort manifest differs from pinned input archive')
    if [row['pair_id'] for row in cohort['rows']]!=list(range(200)):
        raise ValueError('Replacement cohort order changed')
    for row in cohort['rows']:
        for role in ('source','target'):
            member=Path(row['images'][role]['member'])
            if member.is_absolute() or '..' in member.parts or '\\' in row['images'][role]['member']:raise ValueError('Unsafe cohort path')
            if sha(root/'cohort'/member)!=row['images'][role]['sha256']:raise ValueError('Replacement image changed')
        if sha(root/'cohort/mpc'/f'{row["pair_id"]:04d}.png')!=row['mpc']['sha256']:
            raise ValueError('Reused MPC adversarial bytes changed')
    storage=json.loads((root/'external_storage_receipt.json').read_text())
    if (storage.get('status')!='verified' or storage.get('provider_session_independent') is not True or
            storage.get('new_sandbox_restore_verified') is not True or not storage.get('archive_sha256') or
            storage['archive_sha256']!=storage.get('restored_archive_sha256')):
        raise ValueError('Actual independent-storage restore in a different sandbox is required')
    source_archive=storage.get('immutable_source_archive',{})
    if (source_archive.get('status')!='verified' or not source_archive.get('file_id') or
            not source_archive.get('sha256') or source_archive['sha256']!=source_archive.get('readback_sha256')):
        raise ValueError('The immutable fresh source/cohort ZIP must be independently uploaded and read back before compute')
    plan=json.loads((root/'fresh_source_review.json').read_text())
    if (plan.get('passed') is not True or plan.get('run_id')!=RUN_ID or
            plan.get('run_manifest_sha256')!=sha(root/'RUN_MANIFEST.json') or
            plan.get('declared_sources')!=declared_sources(root)):
        raise ValueError('Fresh source/run declaration review missing or changed')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--phase',choices=('initial','prepare','smoke','production'),required=True)
    p.add_argument('--session-start-unix',type=float,required=True);a=p.parse_args();root=a.root.resolve()
    if sys.platform!='linux' or not Path('/marimo').is_dir():raise RuntimeError('Model-backed phases run only in MoLab')
    import fcntl
    lock=(root/'fresh_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    validate_admission(root)
    provider=json.loads((root/'PROVIDER_SESSION.json').read_text())
    if provider.get('verified') is not True or provider.get('started_unix')!=a.session_start_unix or not provider.get('sandbox_id'):
        raise ValueError('Actual provider session ID/start receipt must match; phases cannot reset the deadline')
    atomic(root/'SESSION_BUDGET.json',session_budget(a.session_start_unix))
    sys.path[:0]=[str(root/'fresh_scope'),str(root/'fresh_controller'),str(root/'code/mpc200_comparison')]
    import attack_pipeline as pipeline
    pipeline.run_job=run_job
    code=root/'code';protocol=code/'exp1_osrt_no_ot/vendor/eval_protocol_v32.py'
    try:
        if a.phase=='initial':
            from launch import private_env
            private_env()
            run_job(root,'prepare_mpc_evaluator',[sys.executable,'-u',str(code/'mpc200_comparison/evaluation_adapter.py'),
                '--source',str(code/'exp22_fixed_cache_recovery.py'),'--destination',str(code/'caption_eval.py'),
                '--cohort',str(root/'cohort')])
            jobs={
                'fresh_independent_bank':[sys.executable,'-u',str(code/'mpc200_comparison/caption_bank.py'),
                    '--cohort',str(root/'cohort'),'--evaluator',str(code/'caption_eval.py'),'--protocol',str(protocol)],
                'fresh_mpc_caption_judge':[sys.executable,'-u',str(code/'caption_eval.py'),'--molab','--allow-downloads',
                    '--attack-index',str(root/'cohort/mpc_attack_index.json'),'--output-dir',str(root/'evaluation/mpc'),
                    '--protocol',str(protocol),'--expected-pairs','200','--expected-steps','300',
                    '--config-ids','MPC_original_n200','--skip-clean-controls','--batch-size','2'],
            }
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(run_job,root,name,command) for name,command in jobs.items()]
                for future in futures:future.result()
        elif a.phase=='prepare':
            run_job(root,'fresh_prepare_surrogates',[sys.executable,'-u',str(code/'mpc200_comparison/prepare_models.py'),'--root',str(root)])
            run_job(root,'fresh_stage_cohort',[sys.executable,'-u',str(code/'mpc200_comparison/stage_sources.py'),
                '--source',str(code),'--destination',str(root/'staged'),'--inputs',str(root/'cohort/inputs.zip'),
                '--bank',str(root/'cohort/llava_bank.json')])
            atomic(root/'release_identity.json',release(root))
        else:
            if json.loads((root/'release_identity.json').read_text())!=release(root):raise ValueError('Fresh scientific/controller sources changed')
            if a.phase=='smoke':
                for method in ('exp1','exp16','local_ot','cg1_a','cg1_b','cg1_z'):
                    run_job(root,'smoke_'+method,pipeline.command(root,method,[0],True),300)
                images=[root/'smoke'/m/c/'0000/adv.png' for m,c in [('exp1','E1_OSRT_no_OT'),('cg1_b','CG1_B'),('cg1_z','CG1_Z')]]
                if len({sha(path) for path in images})!=1:raise ValueError('Fresh Exp1/CG1 B/Z parity failed')
                atomic(root/'smoke/execution_complete.json',dict(status='waiting_independent_review',run_id=RUN_ID,methods=6,steps=3))
            else:
                review=json.loads((root/'smoke/independent_review.json').read_text())
                if (review.get('passed') is not True or review.get('run_id')!=RUN_ID or
                        review.get('release_identity_sha256')!=sha(root/'release_identity.json') or
                        review.get('cohort_adapter_sha256')!=sha(root/'staged/COHORT_ADAPTER.json') or
                        review.get('storage_receipt_sha256')!=sha(root/'external_storage_receipt.json')):
                    raise ValueError('New generation six-arm GPU/checkpoint/storage review is required')
                import progressive
                progressive.run(root,workers=1)
        flush(root,'phase_'+a.phase+'_complete')
    except OperationalWinddown:
        atomic(root/'queue_status.json',dict(stage='waiting_session_restart',run_id=RUN_ID,
             phase=a.phase,updated_unix=time.time(),reason='operational deadline; no unfinished endpoint labeled complete'))
        flush(root,'operational_winddown');return


if __name__=='__main__':main()
