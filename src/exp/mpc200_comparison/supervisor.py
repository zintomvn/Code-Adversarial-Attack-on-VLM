"""Automatic post-bank queue; GPU production waits for independent smoke review."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=1)
    a=p.parse_args();root=a.root
    if sys.platform!='linux' or not Path('/marimo').exists():
        raise RuntimeError('Supervisor only runs in MoLab')
    import fcntl
    lock=(root/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code=root/'code/mpc200_comparison'
    def status(stage):
        tmp=root/'queue_status.tmp';tmp.write_text(json.dumps(dict(stage=stage,updated_unix=time.time())))
        tmp.replace(root/'queue_status.json');print(stage,flush=True)
    def call(script,*options):
        import os
        env=dict(os.environ)
        env['PYTHONPATH']=os.pathsep.join([str(code),env.get('PYTHONPATH','')])
        subprocess.run([sys.executable,'-u',str(code/script),'--root',str(root),*options],check=True,env=env)
    status('waiting_independent_llava400')
    while True:
        bank=root/'cohort/llava_bank.json'
        if bank.exists() and len(json.loads(bank.read_text())['rows'])==400:break
        time.sleep(10)
    status('prepare_pinned_surrogates_and_cohort_adapter')
    call('attack_pipeline.py','--phase','prepare')
    status('waiting_local_caption_gpu_jobs')
    while not all((root/'evaluation/mpc'/m/'summary.json').exists() for m in ('qwen3_vl','internvl')):
        time.sleep(10)
    status('gpu_smoke_all_methods_and_parity_controls')
    call('attack_pipeline.py','--phase','smoke')
    status('waiting_independent_gpu_smoke_review')
    while not (root/'smoke/independent_review.json').exists():time.sleep(10)
    status('production_attacks')
    call('attack_pipeline.py','--phase','production','--workers',str(a.workers))
    status('all_progressive_milestones_finished')
    call('comparison.py')
    final=json.loads((root/'provisional/n200/comparison.json').read_text())
    partial=[r for r in final['methods'] if r['status']!='complete']
    (root/'evaluation/partial_methods.json').write_text(json.dumps(partial,indent=2))
    status('complete_requested_methods' if not partial else 'incomplete_methods_reported')


if __name__=='__main__':
    main()
