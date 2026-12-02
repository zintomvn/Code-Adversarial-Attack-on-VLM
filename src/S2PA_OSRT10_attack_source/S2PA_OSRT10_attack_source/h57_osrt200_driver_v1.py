"""S2PA_OSRT10 fixed200 block driver v1 (admission h57_osrt200_admission_v1), run detached on the MoLab sandbox.

Copy of h57_osr_gen_driver_v2.py with the same lane mechanics (N_LANES lanes on MPS, one worker process per lane, lane
receipts checked, one sha-stamped export zip per block, STATE log, STOP file). Only the schedule changes.

Scope: one arm, S2PA_OSRT10 (beta 1.0, seed 0, 300 steps), worker h57_osr_worker_v4.py, on the 120 NEW pairs:
  ids 0-19 (dev100 inputs), then the 100 remaining100 IDs in combined-manifest order (rows[100:]).
Twelve blocks of 10 pairs. Block k holds pairs[10k:10k+10]; each lane takes pairs[j::N_LANES] of its block.
The 20-99 pairs are NOT run here (their S2PA_OSRT10 scores are reused from earlier judged stages).

Each block: launch lanes (MPS), wait, check every lane receipt, export one sha-stamped zip containing every run's
adversarial.png, trace.json and run_receipt.json, record the export in STATE. Blocks finish in order, so a block's
export exists as soon as its lanes complete. /marimo/osrt200_STOP halts the driver before the next block.
Nothing here calls a victim, a judge or an LLM.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import time
import zipfile

M = pathlib.Path('/marimo')
PY = '/tmp/uv-venv/bin/python'
WORKER = M / 'h57_osr_worker_v4.py'
WORKER_SHA = '3405caff5a3b3e68d9389b5a5158fa69838abf417055b88199af3a709dd53f7e'
LADDER = M / 'h57_foa_harness_ladder_worker_v1.py'
LADDER_SHA = 'aab6b01d1c3f2133a4f03915720fde573a4de7b29ba968ae3bf8471115ff57c0'
FOA_ROOT = M / 'foa_ladder_src_v1' / 'foa'
INPUTS = M / 'dev100_clean_inputs.zip'
INPUTS_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
BANK = M / 'eda_h57_llava_dev100_caption_bank.json'
BANK_SHA = '37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e'
# remaining100 pins (the same values the worker checks; the driver refuses before launching anything)
PAIR_MANIFEST = M / 'evaluation200_dev100_plus_remaining100_manifest.json'
PAIR_MANIFEST_SHA = 'afc63a1645244784f9a6b4c96890aee65260e7131b73937c329d7b8459a38268'
REM_INPUTS = M / 'eda_b01_expansion150_image_only_inputs.zip'
REM_INPUTS_SHA = 'a04bad965c6ef6bb8e19deccfe273220014a046e0c0db1be4f62911b1b0d10c5'
REM_BANK = M / 'eda_h57_llava_remaining100_caption_bank.json'
REM_BANK_SHA = 'a262bf4050b3ddb1686c8fc10dc3e34afd56e5ed4e10f4c0e27c2b04628e79e9'
REM_INPUT_MANIFEST = M / 'eda_h57_llava_remaining100_caption_manifest.json'
REM_INPUT_MANIFEST_SHA = 'ba3ac58ed45ecda498710154d4a94bd362901d29042e6bdde6add6b598e490a6'
FULL1000 = M / 'full1000_clean_manifest.json'
FULL1000_SHA = '23d57ef472e0ecb069f059c24228257f86a7d7b5665dbd76fc928d00854a6a5a'
CACHE_HF = '/tmp/h57_foa_ladder_hf'
OUT = M / 'osrt200_out'
STATE = M / 'osrt200_state_v1.json'
STOP = M / 'osrt200_STOP'
MPS_PIPE, MPS_LOG = '/tmp/mps_pipe', '/tmp/mps_log'
N_LANES = 4
BLOCK = 10
ARM, BETA = 'S2PA_OSRT10', 1.0


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def log(event, **fields):
    entry = {'utc': utc(), 'event': event, **fields}
    print(json.dumps(entry), flush=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {'events': [], 'exports': {}}
    state['events'].append(entry)
    STATE.write_text(json.dumps(state, indent=1) + '\n')


def mps_env():
    return dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=MPS_PIPE, CUDA_MPS_LOG_DIRECTORY=MPS_LOG)


def mps_start():
    for d in (MPS_PIPE, MPS_LOG):
        pathlib.Path(d).mkdir(parents=True, exist_ok=True)
    r = subprocess.run(f'echo get_server_list | CUDA_MPS_PIPE_DIRECTORY={MPS_PIPE} nvidia-cuda-mps-control',
                       shell=True, capture_output=True, text=True)
    if r.returncode == 0:
        return
    r = subprocess.run(['nvidia-cuda-mps-control', '-d'], env=mps_env(), capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit('MPS daemon failed to start: ' + r.stderr.strip())


def lane_complete(out, arm, pairs):
    receipt = out / 'receipt.json'
    if not receipt.exists():
        return False
    runs = json.loads(receipt.read_text()).get('runs', {})
    return all(runs.get(f'{p:04d}/{arm}', {}).get('status') == 'complete' for p in pairs)


def launch_lane(tag, j, arm, beta, pairs):
    out = OUT / tag / f'lane{j}'
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, '-B', str(WORKER), '--arms', arm, '--osr-beta', str(beta), '--seed', '0',
           '--ladder-worker', str(LADDER), '--foa-root', str(FOA_ROOT), '--inputs', str(INPUTS),
           '--captions', str(BANK), '--cache', CACHE_HF, '--out', str(out),
           '--inputs-remaining', str(REM_INPUTS), '--captions-remaining', str(REM_BANK),
           '--remaining-input-manifest', str(REM_INPUT_MANIFEST), '--full1000-manifest', str(FULL1000),
           '--pair-manifest', str(PAIR_MANIFEST),
           '--pairs', *[str(p) for p in pairs], '--zip', str(OUT / tag / f'lane{j}.zip')]
    with open(OUT / tag / f'lane{j}.log', 'a') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=mps_env(), start_new_session=True, cwd='/tmp')
    (OUT / tag / f'lane{j}.pid').write_text(str(proc.pid))
    log('lane_launched', tag=tag, lane=j, arm=arm, beta=beta, pairs=pairs, pid=proc.pid)
    return proc


def run_plan(tag, plan):
    """plan: list of (lane index, arm, beta, pairs). Launches only lanes whose receipts are not complete, waits, checks."""
    todo = [lane for lane in plan if not lane_complete(OUT / tag / f'lane{lane[0]}', lane[1], lane[3])]
    if todo:
        mps_start()
        procs = [launch_lane(tag, *lane) for lane in todo]
        for proc in procs:
            proc.wait()
    bad = [(j, arm) for j, arm, beta, lp in plan if not lane_complete(OUT / tag / f'lane{j}', arm, lp)]
    if bad:
        log('block_incomplete', tag=tag, lanes=bad)
        raise SystemExit(f'refused: {tag} incomplete {bad}')


def export_zip(name, tag, plan):
    """Worker layout: lane{j}/runs/<pppp>/<arm>/{adversarial.png, trace.json}; the run receipt is the lane receipt entry.
    Export layout: lane{j}/receipt.json and pairs/<pppp>_<arm>/{adversarial.png, trace.json, run_receipt.json}."""
    path = M / name
    tmp = M / (name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for j, arm, beta, lp in plan:
            out = OUT / tag / f'lane{j}'
            receipt = json.loads((out / 'receipt.json').read_text())
            z.write(out / 'receipt.json', f'lane{j}/receipt.json')
            for p in lp:
                key = f'{p:04d}/{arm}'
                entry = receipt['runs'][key]
                if entry.get('status') != 'complete':
                    raise SystemExit(f'refused: {tag} run {key} not complete')
                run_dir = out / 'runs' / f'{p:04d}' / arm
                png = (run_dir / 'adversarial.png').read_bytes()
                if hashlib.sha256(png).hexdigest() != entry['png_sha256']:
                    raise SystemExit(f'refused: {tag} run {key} png sha does not match its receipt')
                dst = f'pairs/{p:04d}_{arm}'
                z.writestr(f'{dst}/adversarial.png', png)
                z.write(run_dir / 'trace.json', f'{dst}/trace.json')
                z.writestr(f'{dst}/run_receipt.json', json.dumps(entry, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)
    digest = sha(path)
    log('export_done', tag=tag, file=name, sha256=digest, bytes=path.stat().st_size,
        runs=sum(len(lp) for _, _, _, lp in plan))
    state = json.loads(STATE.read_text())
    state['exports'][tag] = {'file': name, 'sha256': digest}
    STATE.write_text(json.dumps(state, indent=1) + '\n')


def new_pairs():
    """The 120 new pairs in run order: ids 0-19, then the remaining100 IDs in combined-manifest order."""
    if sha(PAIR_MANIFEST) != PAIR_MANIFEST_SHA:
        raise SystemExit('refused: combined pair manifest does not match its pin')
    rows = json.loads(PAIR_MANIFEST.read_text())['rows']
    remaining = [r['pair_id'] for r in rows[100:]]
    if len(remaining) != 100 or len(set(remaining)) != 100 or min(remaining) < 100:
        raise SystemExit('refused: remaining100 rows are not 100 distinct IDs >= 100')
    return list(range(20)) + remaining


def block(k, pairs):
    tag = f'OSRT10_blk{k:02d}_{pairs[0]:04d}-{pairs[-1]:04d}'
    plan = [(j, ARM, BETA, pairs[j::N_LANES]) for j in range(N_LANES)]
    name = f'h57_osrt200_export_v1_{tag}.zip'
    if tag in json.loads(STATE.read_text()).get('exports', {}):
        return
    run_plan(tag, plan)
    export_zip(name, tag, plan)


def main():
    log('driver_v1_start', pid=os.getpid(), worker_sha=sha(WORKER))
    if sha(WORKER) != WORKER_SHA or sha(LADDER) != LADDER_SHA or sha(BANK) != BANK_SHA:
        raise SystemExit('refused: a pinned input does not match')
    if sha(INPUTS) != INPUTS_SHA:
        raise SystemExit('refused: dev100 zip does not match its pin')
    for path, pinned in ((REM_INPUTS, REM_INPUTS_SHA), (REM_BANK, REM_BANK_SHA),
                         (REM_INPUT_MANIFEST, REM_INPUT_MANIFEST_SHA), (FULL1000, FULL1000_SHA)):
        if sha(path) != pinned:
            raise SystemExit(f'refused: {path.name} does not match its pin')
    pairs = new_pairs()
    if len(pairs) != 120 or len(set(pairs)) != 120:
        raise SystemExit('refused: the new pair list is not 120 distinct IDs')
    log('pins_ok', pairs=len(pairs))
    for k in range(0, len(pairs), BLOCK):
        if STOP.exists():
            log('stop_file_seen', before=f'block_{k // BLOCK:02d}')
            return
        block(k // BLOCK, pairs[k:k + BLOCK])
    log('all_blocks_done')


if __name__ == '__main__':
    main()
