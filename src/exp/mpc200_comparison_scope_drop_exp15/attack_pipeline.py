"""Release reviewed MPC200 attack stages after independent smoke verification.

All steps remain 300, eps16/alpha1 and historical sampler2023/runseed0. GPU
captioning finishes before timing construction. CG1 A runs exclusively under
a 300s/image including startup timeout. No automatic fallback changes a method.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def release(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in (root/'code',root/'staged',root/'scheduling_scope_drop_exp15') for p in directory.rglob('*.py')
            if '__pycache__' not in p.parts}


def run_job(root, name, command, timeout=None):
    state_path = root/'jobs'/f'{name}.json'
    env = dict(os.environ, HF_HUB_CACHE=str(root/'hf_cache'), OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1')
    script_parent = str(Path(command[2]).resolve().parent)
    env['PYTHONPATH'] = os.pathsep.join([script_parent, str(root/'staged/exp1_osrt_no_ot'),
                                       env.get('PYTHONPATH','')])
    log = root/'logs'/f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    state = dict(status='running', started_unix=started, command=command, log=str(log))
    write(state_path, state)
    with log.open('a') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = -9
    state.update(status='complete' if code == 0 else 'failed', returncode=code,
                 elapsed_seconds=time.time()-started)
    write(state_path, state)
    if code:
        raise RuntimeError('Attack stage failed; see '+str(log))
    return state


def command(root, method, pairs, smoke=False):
    if method not in ('exp1','exp16','local_ot','cg1_a','cg1_b','cg1_z'):
        raise ValueError('Method excluded from the active five-method comparison: '+method)
    code, cohort = root/'staged', root/'cohort'
    steps = 3 if smoke else 300
    output = root/('smoke' if smoke else 'attacks')/method
    common = ['--molab', '--input-zip', str(cohort/'inputs.zip'), '--caption-bank', str(cohort/'llava_bank.json'),
              '--output-dir', str(output), '--steps', str(steps), '--pairs', *map(str,pairs)]
    if method == 'exp16':
        arm = 'E16_OSRT_feasible_pixels'
        return [sys.executable,'-u',str(code/'exp15_18_support_optimization/attack.py'), '--config-id',arm,*common]
    if method == 'exp1':
        return [sys.executable,'-u',str(code/'exp1_osrt_no_ot/attack.py'),*common]
    if method in ('cg1_a','cg1_b','cg1_z'):
        return [sys.executable,'-u',str(code/'exp25_cg1/attack.py'),'--arm',method[-1].upper(),'--max-runtime-seconds','300',
                '--persistent-root',str(root),*common]
    return [sys.executable,'-u',str(root/'code/mpc200_comparison/local_ot.py'),
            '--root',str(root),'--steps',str(steps),'--pairs',*map(str,pairs)]


def main():
    # MoLab inherits PYTHONSAFEPATH=1; sibling imports need an explicit root.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--phase', choices=('prepare','smoke','production'),required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=1)
    a = p.parse_args()
    root = a.root.resolve()
    if sys.platform != 'linux' or not Path('/marimo').exists():
        raise RuntimeError('Attack pipeline only runs in MoLab')
    import fcntl
    lock = (root/'attack_pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest = json.loads((root/'cohort/manifest.json').read_text())
    if len(manifest['rows']) != 200:
        raise ValueError('Require exactly MPC200 cohort')
    if a.phase == 'prepare':
        subprocess.run([sys.executable,str(root/'code/mpc200_comparison/prepare_models.py'),
                        '--root',str(root)],check=True)
        subprocess.run([sys.executable,str(root/'code/mpc200_comparison/stage_sources.py'),
                        '--source',str(root/'code'),'--destination',str(root/'staged'),
                        '--inputs',str(root/'cohort/inputs.zip'),'--bank',str(root/'cohort/llava_bank.json')],check=True)
        write(root/'release_identity.json',release(root))
        return
    if json.loads((root/'release_identity.json').read_text()) != release(root):
        raise ValueError('Scientific/orchestration source changed since preparation')
    if a.phase == 'smoke':
        for method in ('exp1','exp16','local_ot','cg1_a','cg1_b','cg1_z'):
            run_job(root,'smoke_'+method,command(root,method,[0],True),300)
        images = [root/'smoke'/m/c/'0000/adv.png' for m,c in
                  [('exp1','E1_OSRT_no_OT'),('cg1_b','CG1_B'),('cg1_z','CG1_Z')]]
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in images]
        if len(set(hashes)) != 1:
            raise ValueError('Historical Exp1/CG1 B/Z PNG parity smoke failed')
        write(root/'smoke/execution_complete.json',dict(status='awaiting_independent_review',methods=6,
                                                       exp1_b_z_parity_sha256=hashes[0]))
        return
    review = json.loads((root/'smoke/independent_review.json').read_text())
    adapter_sha = hashlib.sha256((root/'staged/COHORT_ADAPTER.json').read_bytes()).hexdigest()
    release_sha = hashlib.sha256((root/'release_identity.json').read_bytes()).hexdigest()
    if (review.get('passed') is not True or review.get('cohort_adapter_sha256') != adapter_sha or
            review.get('release_identity_sha256') != release_sha):
        raise ValueError('Independent GPU smoke review missing or wrong source identity')
    from progressive import run
    run(root,a.workers)


if __name__ == '__main__':
    main()
