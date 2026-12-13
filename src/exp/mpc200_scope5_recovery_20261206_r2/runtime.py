"""Bounded subprocesses and mandatory external artifact flushes for the fresh run."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from session_budget import OperationalWinddown,current_timeout

SYNC_LOCK=threading.Lock()


def terminate(process):
    if process.poll() is not None:return
    try:
        if os.name=='nt':process.kill()  # CPU subprocess contracts on the agent machine only.
        else:os.killpg(process.pid,signal.SIGKILL)
    except ProcessLookupError:pass


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def flush(root,reason):
    """The adapter must actually publish and verify an external archive, never just cache."""
    config=json.loads((root/'STORAGE_ADAPTER.json').read_text())
    adapter=Path(config['script']).resolve()
    if hashlib.sha256(adapter.read_bytes()).hexdigest()!=config['script_sha256']:
        raise ValueError('Reviewed storage adapter changed')
    receipt=root/'backup/last_flush.json'
    with SYNC_LOCK:
        receipt.parent.mkdir(exist_ok=True);nonce=str(time.time_ns())
        budget=json.loads((root/'SESSION_BUDGET.json').read_text())
        remaining=budget['handoff_deadline_unix']-time.time()
        if remaining<=0:raise OperationalWinddown('Operational handoff deadline reached before external flush')
        subprocess.run([sys.executable,'-u',str(adapter),'--root',str(root),'--reason',reason,
                        '--request-id',nonce,'--receipt-path',str(receipt)],check=True,timeout=min(120,remaining))
        result=json.loads(receipt.read_text())
        if (result.get('request_id')!=nonce or result.get('status')!='verified' or
                result.get('provider_session_independent') is not True or
                not result.get('archive_sha256') or result.get('archive_sha256')!=result.get('readback_archive_sha256')):
            raise RuntimeError('External storage did not acknowledge this artifact flush')


def run_job(root,name,command,timeout=None):
    bound,operational=current_timeout(root,timeout)
    job=root/'jobs'/f'{name}.json';log=root/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
    state=dict(status='running',command=command,started_unix=time.time(),log=str(log),
               timeout_seconds=bound,operational_deadline_bound=operational)
    atomic(job,state)
    # CG1 reservations are acknowledged outside the session before construction starts.
    flush(root,'reservation_before_'+name)
    bound,operational=current_timeout(root,timeout)
    env=dict(os.environ,HF_HUB_CACHE=str(root/'hf_cache'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             TOKENIZERS_PARALLELISM='false',PYTHONPATH=os.pathsep.join([str(Path(command[2]).parent),
             str(root/'staged/exp1_osrt_no_ot'),str(root/'fresh_scope'),str(root/'code/mpc200_comparison')]))
    with log.open('a') as output:
        process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        deadline=time.monotonic()+bound;code=None;failure=None;last_flush=time.monotonic()
        def enforce_deadline():
            terminate(process)
        watchdog=threading.Timer(bound,enforce_deadline);watchdog.daemon=True;watchdog.start()
        try:
            while process.poll() is None:
                if time.monotonic()>=deadline:
                    terminate(process);process.wait();code=-9;break
                if time.monotonic()-last_flush>=60:
                    flush(root,'periodic_'+name);last_flush=time.monotonic()
                time.sleep(min(2,max(.01,deadline-time.monotonic())))
            if code is None:code=process.wait()
        except BaseException as error:
            failure=error
            if process.poll() is None:terminate(process);process.wait()
            code=process.returncode
        finally:
            watchdog.cancel()
    state.update(status='complete' if code==0 else ('operational_winddown' if operational and code==-9 else 'failed'),
                 returncode=code,elapsed_seconds=time.time()-state['started_unix'])
    atomic(job,state);flush(root,'finished_'+name)
    if failure is not None:raise failure
    if state['status']=='operational_winddown':raise OperationalWinddown('OPERATIONAL_WINDDOWN: completed pairs retained; unfinished endpoint is not complete300')
    if code:raise RuntimeError('Fresh run subprocess failed; see '+str(log))
    return state
