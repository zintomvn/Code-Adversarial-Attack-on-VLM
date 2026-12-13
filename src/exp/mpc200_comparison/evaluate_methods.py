"""Evaluate completed methods with the MPC realization's shared target references."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args(); root=a.root
    if sys.platform!='linux' or not Path('/marimo').exists():
        raise RuntimeError('Evaluation runs only in MoLab')
    sys.path.insert(0,str(root/'code/mpc200_comparison'))
    from launch import private_env
    private_env()
    skipped=[]
    for method in ('exp1','exp15','exp16','local_ot','cg1_a'):
        index=root/'attacks'/method/'attack_index.json'
        rows=json.loads(index.read_text())['runs'] if index.exists() else []
        if len(rows)!=200 or {r['pair_id'] for r in rows}!=set(range(200)):
            skipped.append(dict(method=method,status='incomplete_attack',completed=len(rows),expected=200))
            continue
        subprocess.run([sys.executable,'-u',str(root/'code/caption_eval.py'),
            '--molab','--allow-downloads','--attack-index',str(index),
            '--output-dir',str(root/'evaluation'/method),
            '--reference-cache-root',str(root/'evaluation/mpc'),
            '--protocol',str(root/'code/exp1_osrt_no_ot/vendor/eval_protocol_v32.py'),
            '--expected-pairs','200','--expected-steps','300','--config-ids',rows[0]['config_id'],
            '--skip-clean-controls','--batch-size','2'],check=True)
    (root/'evaluation/partial_methods.json').write_text(json.dumps(skipped,indent=2))


if __name__=='__main__':
    main()
