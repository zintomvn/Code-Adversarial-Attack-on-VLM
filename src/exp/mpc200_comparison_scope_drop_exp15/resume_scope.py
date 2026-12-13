"""Resume the five-method comparison without restaging or resetting scientific runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    p.add_argument('--prepare-cache',action='store_true')
    a=p.parse_args();root=a.root.resolve();overlay=Path(__file__).resolve().parent
    if sys.platform!='linux' or not Path('/marimo').is_dir():raise RuntimeError('Resume only inside MoLab')
    import fcntl
    lock=(root/'scope_resume.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(overlay))
    from scope_transition import validate
    receipt=validate(root,overlay)[-1]
    saved=json.loads((root/'scope_transition_receipt.json').read_text())
    if saved!=receipt:raise ValueError('Audited scope-only transition has not been applied')
    if hashlib.sha256((root/'release_identity.json').read_bytes()).hexdigest()!=receipt['new_release_identity_sha256']:
        raise ValueError('Active release is not bound to five-method scheduling')
    storage=json.loads((root/'external_storage_receipt.json').read_text())
    if (storage.get('status')!='verified' or storage.get('provider_session_independent') is not True or
            storage.get('roundtrip_restore_verified') is not True or
            not storage.get('archive_sha256') or storage.get('archive_sha256')!=storage.get('restored_archive_sha256')):
        raise ValueError('Long resume requires independently restorable external backup, verified after the reclaim incident')
    env=dict(os.environ)
    env['PYTHONPATH']=os.pathsep.join([str(overlay),str(root/'code/mpc200_comparison'),env.get('PYTHONPATH','')])
    def status(stage):
        path=root/'queue_status.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(stage=stage,updated_unix=time.time(),methods=receipt['methods'],
                                        target_judge_scores=3000)))
        temp.replace(path);print(stage,flush=True)
    if a.prepare_cache:
        status('restoring_pinned_surrogate_cache_on_molab')
        subprocess.run([sys.executable,'-u',str(root/'code/mpc200_comparison/prepare_models.py'),
                        '--root',str(root)],check=True,env=env)
    status('five_method_production_attacks_and_progressive_evaluation')
    subprocess.run([sys.executable,'-u',str(overlay/'attack_pipeline.py'),'--root',str(root),
                    '--phase','production','--workers',str(a.workers)],check=True,env=env)
    subprocess.run([sys.executable,'-u',str(overlay/'comparison.py'),'--root',str(root)],check=True,env=env)
    final=json.loads((root/'provisional/n200/comparison.json').read_text())
    status('complete_requested_five_methods' if final['status']=='complete' else 'incomplete_methods_reported')


if __name__=='__main__':main()
