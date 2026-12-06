"""MoLab entry point: concurrent MPC caption/judge and independent LLaVA bank.

Two distinct NF4 VLMs fit the observed 98GB GPU. Historical attack production is
released separately after bank completion and independent smoke verification.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def private_env():
    for path in (Path('/marimo/.env'), Path('/marimo/.env_1')):
        if path.exists():
            for line in path.read_text().splitlines():
                if '=' in line and not line.strip().startswith('#'):
                    key, value = line.removeprefix('export ').split('=', 1)
                    if key.strip() in ('OPENAI_API_KEY', 'OPEN_API_KEY', 'OPENAI_BASE_URL', 'OPEN_API_BASE'):
                        os.environ.setdefault(key.strip(), value.strip().strip('\"').strip("'"))
    for old, new in [('OPEN_API_KEY', 'OPENAI_API_KEY'), ('OPEN_API_BASE', 'OPENAI_BASE_URL')]:
        if old in os.environ and new not in os.environ:
            os.environ[new] = os.environ[old]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    if sys.platform != 'linux' or not Path('/marimo').exists():
        raise RuntimeError('This entry point runs only in MoLab')
    import fcntl
    a.root.mkdir(parents=True, exist_ok=True)
    lock = (a.root / 'launch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    private_env()
    if not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('MoLab private API credentials unavailable')
    code = a.root / 'code'
    cohort = a.root / 'cohort'
    subprocess.run([sys.executable, str(code / 'mpc200_comparison/evaluation_adapter.py'),
                    '--source', str(code / 'exp22_fixed_cache_recovery.py'),
                    '--destination', str(code / 'caption_eval.py'), '--cohort', str(cohort)], check=True)
    protocol = code / 'exp1_osrt_no_ot/vendor/eval_protocol_v32.py'
    commands = {
        'independent_llava_bank': [sys.executable, '-u', str(code / 'mpc200_comparison/caption_bank.py'),
             '--cohort', str(cohort), '--evaluator', str(code / 'caption_eval.py'), '--protocol', str(protocol)],
        'mpc_caption_judge': [sys.executable, '-u', str(code / 'caption_eval.py'), '--molab', '--allow-downloads',
             '--attack-index', str(cohort / 'mpc_attack_index.json'), '--output-dir', str(a.root / 'evaluation/mpc'),
             '--protocol', str(protocol), '--expected-pairs', '200', '--expected-steps', '300',
             '--config-ids', 'MPC_original_n200', '--skip-clean-controls', '--batch-size', '2'],
    }
    processes = {}
    logs = a.root / 'logs'
    logs.mkdir(exist_ok=True)
    for name, command in commands.items():
        stream = (logs / (name + '.log')).open('a')
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        processes[name] = (child, stream)
    while True:
        state = dict(updated_unix=time.time(), stage='parallel_mpc_evaluation_and_llava_bank',
                     processes={name: dict(pid=proc.pid, returncode=proc.poll(), log=str(logs/(name+'.log')))
                                for name, (proc, _) in processes.items()},
                     production_attacks='pending independent bank and GPU smoke review')
        temp = a.root / 'status.tmp'
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(a.root / 'status.json')
        print(json.dumps(state), flush=True)
        if all(proc.poll() is not None for proc, _ in processes.values()):
            return int(any(proc.returncode for proc, _ in processes.values()))
        time.sleep(10)


if __name__ == '__main__':
    raise SystemExit(main())
