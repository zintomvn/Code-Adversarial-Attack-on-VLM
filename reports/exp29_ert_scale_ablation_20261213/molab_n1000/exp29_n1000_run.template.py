# /// script
# [tool.marimo]
# name = "Exp29 N1000 ERT 500-999"
# version = "0.1.0"
# ///
import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium", app_title="Exp29 N1000 ERT 500-999")


# ---------------------------------------------------------------------------------------------------------- intro
@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(r'''# Exp29 N1000: Full ERT on the FOA pairs 500..999 (MoLab)

**Research objective.** Measure how well the ERT attack (arm `E27C_10V_ERT`, parameters frozen on pairs 0..199) transfers to 500 new FOA pairs, 500..999,
continuing the 0..199 cohort of Exp27/28/31 and the 200..499 cohort of Exp29 N500. The surrogate CLIPs (B16, B32, Laion g-14) only optimise. Four held-out VLMs measure: each VLM captions the clean target
as its OWN reference, the judge gpt-4o-mini (rubric eval_protocol_v32, as for 0..199) compares that reference with the same VLM's caption of the adversarial image.
The LLaVA caption bank is an attack anchor only.

**Flow.** N1 environment, N2 Google Drive gate (G1), N3 code (pinned commit, 24 sha256), N4 input images (from Drive), N5 G3+G4 test (3 steps, checkpoint round trip),
N6 start the attack (detached supervisor, a checkpoint to Drive after every 25 pairs), N7 progress, N8 evaluation (captions of Qwen3-VL, InternVL3, Gemma-4, GPT-5.4, judge).

**What only you can do:** sign in to Drive when MoLab asks, put `OPENAI_API_KEY=...` into the notebook `.env` (this notebook never prints it), press the Start buttons.
Nothing here uses `ERT_ALLOW_NON_MOLAB`, and no other notebook is touched.''')
    return (mo,)


# ---------------------------------------------------------------------------------------------------------- setup
@app.cell(hide_code=True)
def _(mo):
    import hashlib, importlib, json, os, shutil, subprocess, sys, time, zipfile
    from pathlib import Path

    CORE_SRC = __CORE_SRC__
    RUN_SRC = __RUN_SRC__
    BASE = '/marimo'
    CODE_DIR = Path(BASE) / 'exp29' / 'code_n1000'
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    (CODE_DIR / 'exp29_core.py').write_text(CORE_SRC, encoding='utf-8')
    (CODE_DIR / 'exp29_run.py').write_text(RUN_SRC, encoding='utf-8')
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    for _name in ('exp29_core', 'exp29_run'):
        sys.modules.pop(_name, None)
    C = importlib.import_module('exp29_core')
    R = importlib.import_module('exp29_run')
    lane_pick = mo.ui.dropdown(['A', 'B', 'C', 'D', 'SINGLE'], value='A', label='LANE (A = pairs 500..624, B = 625..749, C = 750..874, D = 875..999, SINGLE = 500..999)')
    mo.vstack([mo.md('## Lane\n\nUp to four notebooks can run in parallel, one per lane, each in its own sandbox with its own GPU. Choose the lane BEFORE pressing anything below.'), lane_pick])
    return BASE, C, R, hashlib, json, lane_pick, os, shutil, subprocess, sys, time, zipfile, Path


@app.cell(hide_code=True)
def _(BASE, C, lane_pick, mo):
    cfg = C.make_cfg(BASE, lane_pick.value)
    mo.md(f'Lane `{cfg.lane}`: pairs `{cfg.pair_start}..{cfg.pair_end - 1}`, work directory `{cfg.lane_dir}`, Drive folder `{C.attack_drive_dir(cfg)}`.')
    return (cfg,)


@app.cell(hide_code=True)
def _(cfg, mo):
    refresh = mo.ui.refresh(options=['10s', '30s', '1m', '5m'], default_interval='30s')
    mo.vstack([mo.md('Auto-refresh of the read-only views below (keep this tab open: MoLab shuts down idle sessions after 90 minutes):'), refresh])
    return (refresh,)


# ---------------------------------------------------------------------------------------------------------- N1
@app.cell(hide_code=True)
def _(mo):
    env_btn = mo.ui.run_button(label='N1 - environment report (GPU, disk, packages, sandbox age)')
    mo.vstack([mo.md('## N1 - environment'), env_btn])
    return (env_btn,)


@app.cell(hide_code=True)
def _(C, R, cfg, env_btn, json, mo, subprocess, sys, time):
    mo.stop(not env_btn.value, mo.md('_Press N1._'))

    def _sh(cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            return (p.stdout + p.stderr).strip()
        except Exception as error:
            return f'{type(error).__name__}: {error}'

    _smi = _sh(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,driver_version', '--format=csv,noheader'])
    _disk = _sh(['df', '-h', '/marimo'])
    _t0, _det = C.sandbox_t0()
    _pk = R.pip_freeze(cfg)
    _versions = {k: _pk.get(k) for k in ('torch', 'transformers', 'numpy', 'torchvision', 'pillow', 'tqdm', 'bitsandbytes', 'accelerate', 'sentencepiece', 'openai', 'gdrive-fsspec', 'pydata-google-auth', 'fsspec')}
    _warn = []
    if 'RTX PRO 6000' not in _smi and 'Blackwell' not in _smi:
        _warn.append('GPU is not an RTX PRO 6000: stop and ask (time per pair and numeric noise differ).')
    try:
        _used = int(_smi.split(',')[2].strip().split()[0])
        if _used > 5000:
            _warn.append(f'GPU already uses {_used} MiB: another process is on it. Do NOT kill it; stop and ask.')
    except Exception:
        _warn.append('could not parse nvidia-smi.')
    _report = {'gpu': _smi, 'versions': _versions, 'sandbox_age_h': None if _t0 is None else round((time.time() - _t0) / 3600, 3), 'details': _det,
               'python': sys.version.split()[0], 'resume_mode': any((cfg.lane_dir / 'out' / 'img' / 'nips17').glob('*.png')) if (cfg.lane_dir / 'out').exists() else False}
    C.write_json(cfg, cfg.state / 'env_report.json', _report)
    mo.vstack([mo.md('```json\n' + json.dumps(_report, indent=1) + '\n```\n```\n' + _disk + '\n```'), mo.md('**' + ' '.join(_warn) + '**' if _warn else 'GPU check: OK.')])
    return


# ---------------------------------------------------------------------------------------------------------- N2 Drive
@app.cell(hide_code=True)
def _(mo):
    signin_btn = mo.ui.run_button(label='N2a - Sign in to Google Drive (OAuth 2.0 through gdrive-fsspec, console flow)')
    drive_btn = mo.ui.run_button(label='G1 - Google Drive probe (write, read back, sha256, from this kernel AND from a detached process)')
    mo.vstack([mo.md('''## N2 - Google Drive gate (G1, every session)

**You do this once per session (nobody else can):** press **N2a**. The library `gdrive-fsspec` (OAuth 2.0) prints a Google URL under the button. Open that URL in YOUR browser, sign in with an account that can write to the Drive folder
`1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`, allow access, then copy the code Google shows and paste it into the input box that appears under the button, and press Enter. The credentials are cached inside this sandbox
so the detached supervisor can reuse them. Then press **G1**. If G1 fails the attack must not start (no silent substitute).'''), signin_btn, drive_btn])
    return drive_btn, signin_btn


@app.cell(hide_code=True)
def _(C, R, cfg, json, mo, signin_btn):
    mo.stop(not signin_btn.value, mo.md('_Press N2a to sign in; the URL and the code box appear here._'))
    try:
        _drive = R.open_drive(interactive=True)
        _root = _drive.ls('')
        _ok = True
        _msg = f'Signed in. The Drive root of the shared folder lists {len(_root)} entries (names are not shown).'
    except Exception as error:
        _ok, _msg = False, f'Sign-in FAILED: {type(error).__name__}: {str(error)[:300]}. Tell the operator; do not retry more than twice.'
    C.write_json(cfg, cfg.state / 'gate_signin.json', {'ok': _ok, 'utc': C.utc_now()})
    mo.md(('**' + _msg + '**') + ' Now press G1.' if _ok else '**' + _msg + '**')
    return


@app.cell(hide_code=True)
def _(C, R, cfg, drive_btn, json, mo, subprocess, time):
    mo.stop(not drive_btn.value, mo.md('_Press G1 after the Drive sign-in._'))
    _session = 'g1_' + time.strftime('%Y%m%dT%H%M%S')
    try:
        _kernel = C.drive_probe(R.open_drive(), _session, 'kernel')
    except Exception as error:
        _kernel = {'ok': False, 'error': f'{type(error).__name__}: {str(error)[:200]}'}
    _p = subprocess.run([cfg.python, str(cfg.code_n500 / 'exp29_run.py'), 'probe', '--base', cfg.base.as_posix(), '--session', _session], capture_output=True, text=True, timeout=300, cwd=str(cfg.root))
    try:
        _line = next(l for l in _p.stdout.splitlines() if l.startswith('{"ok"') or l.startswith('{"tag"') or '"steps"' in l)
        _detached = json.loads(_line)
    except Exception:
        _detached = {'ok': False, 'error': (_p.stderr or _p.stdout)[-300:]}
    _mode = 'detached' if _kernel.get('ok') and _detached.get('ok') else ('kernel' if _kernel.get('ok') else 'none')
    C.write_json(cfg, cfg.state / 'gate_drive.json', {'mode': _mode, 'kernel': _kernel, 'detached': _detached, 'utc': C.utc_now()})
    mo.md(f'### G1 result: `DRIVE_OK(mode={_mode})`' if _mode != 'none' else '### G1 FAILED: STORAGE_NOT_DURABLE. Do not start the attack.')
    mo.md(f'kernel: `{json.dumps(_kernel)[:300]}`\n\ndetached: `{json.dumps(_detached)[:300]}`\n\nmode `kernel` means the uploader would have to live in this notebook kernel (tab must stay open): tell the operator.')
    return


# ---------------------------------------------------------------------------------------------------------- N3 code
@app.cell(hide_code=True)
def _(mo):
    code_btn = mo.ui.run_button(label='N3 - git clone (sparse, src/ORERT_Attack) of the pinned commit and verify the sha256 of every file')
    mo.vstack([mo.md('## N3 - code'), code_btn])
    return (code_btn,)


@app.cell(hide_code=True)
def _(C, R, cfg, code_btn, json, mo):
    mo.stop(not code_btn.value, mo.md('_Press N3._'))
    _res = R.stage_code(cfg)
    C.write_json(cfg, cfg.state / 'gate_code.json', {**_res, 'utc': C.utc_now()})
    mo.md(f'### N3 `{"OK" if _res["ok"] else "FAILED"}`\n\n```json\n' + json.dumps(_res, indent=1) + '\n```')
    return


# ---------------------------------------------------------------------------------------------------------- N4 data
@app.cell(hide_code=True)
def _(C, mo):
    data_btn = mo.ui.run_button(label=f'N4 - fetch {C.INPUTS_ZIP_NAME} from Drive (Exp29_N1000/inputs/), verify sha256 and unpack the 500 + 500 images')
    uploader = mo.ui.file(kind='area', multiple=True, label='FALLBACK only: drop exp29_inputs.partNNN and PARTS_MANIFEST.json (each <= 2 MiB)')
    parts_btn = mo.ui.run_button(label='N4b - assemble the uploaded parts instead (fallback)')
    mo.vstack([mo.md('## N4 - input images\n\nThe zip is made locally by `build_n1000.py`; you put it into the Drive folder `Exp29_N1000/inputs/` once. Its sha256 is hard-coded below.'),
               data_btn, mo.md('### Fallback (widget upload)'), uploader, parts_btn])
    return data_btn, parts_btn, uploader


@app.cell(hide_code=True)
def _(C, R, cfg, data_btn, json, mo):
    mo.stop(not data_btn.value, mo.md('_Press N4 after N2 and N3._'))
    try:
        _res = R.stage_data_from_drive(cfg, R.open_drive())
    except Exception as error:
        _res = {'ok': False, 'error': f'{type(error).__name__}: {str(error)[:300]}'}
    _res['inputs'] = R.inputs_ready(cfg)
    C.write_json(cfg, cfg.state / 'gate_data.json', {**_res, 'utc': C.utc_now()})
    mo.md(f'### N4 `{"OK" if _res.get("ok") and _res["inputs"]["ok"] else "FAILED"}`\n\n```json\n' + json.dumps(_res, indent=1) + '\n```')
    return


@app.cell(hide_code=True)
def _(C, R, cfg, json, mo, parts_btn, uploader):
    mo.stop(not parts_btn.value, mo.md('_Fallback not used._'))
    _dir = cfg.root / 'upload'
    _dir.mkdir(parents=True, exist_ok=True)
    _saved = []
    for _f in uploader.value:
        if len(_f.contents) <= 2 * 1024 * 1024 + 1024 and ('/' not in _f.name) and (_f.name.startswith('exp29_inputs.part') or _f.name == 'PARTS_MANIFEST.json'):
            (_dir / _f.name).write_bytes(_f.contents)
            _saved.append(_f.name)
    try:
        _res = R.stage_data_from_parts(cfg, _dir)
    except Exception as error:
        _res = {'ok': False, 'error': f'{type(error).__name__}: {str(error)[:300]}'}
    _res['inputs'] = R.inputs_ready(cfg)
    C.write_json(cfg, cfg.state / 'gate_data.json', {**_res, 'utc': C.utc_now()})
    mo.md(f'### N4b `{"OK" if _res.get("ok") and _res["inputs"]["ok"] else "FAILED"}` saved {len(_saved)} files\n\n```json\n' + json.dumps(_res, indent=1) + '\n```')
    return


# ---------------------------------------------------------------------------------------------------------- N5 G3+G4
@app.cell(hide_code=True)
def _(mo):
    g4_btn = mo.ui.run_button(label='N5 - G3+G4 test (3 steps, pairs 500-503, namespace Exp29_N1000/_g4test): attack, checkpoint to Drive, wipe, restore, resume')
    mo.vstack([mo.md('## N5 - test before the long run\n\nA detached process downloads the three CLIP checkpoints inside MoLab (about 7 GB, first time only), attacks pairs 500..503 with 3 steps, uploads and reads back a checkpoint after every 2 pairs, '
                     'wipes the local output (as a reclaimed sandbox would), restores from Drive and finishes. Takes about 10 to 25 minutes. Needs N2, N3 and N4.'), g4_btn])
    return (g4_btn,)


@app.cell(hide_code=True)
def _(C, R, cfg, g4_btn, mo, time):
    mo.stop(not g4_btn.value, mo.md('_Press N5 after N2, N3 and N4._'))
    _gates = {n: (C.read_json(cfg.state / f'gate_{n}.json') or {}) for n in ('drive', 'code', 'data')}
    mo.stop(not (_gates['drive'].get('mode') in ('detached', 'kernel') and _gates['code'].get('ok') and _gates['data'].get('inputs', {}).get('ok')),
            mo.md('STOP: N2 (Drive), N3 (code) and N4 (data) must all be OK first.'))
    _r = R.launch_detached(cfg, 'g4', ['--poll', '3'], 'g4_' + time.strftime('%Y%m%dT%H%M%S'), 'g4_supervisor.out')
    mo.md(f'G3+G4 launch: `{_r}`. Watch the box below.')
    return


@app.cell(hide_code=True)
def _(C, cfg, json, mo, refresh):
    refresh
    _t = C.make_cfg(cfg.base, cfg.lane, test=True)
    _rep = C.read_json(_t.state / 'g4_report.json')           # g4_main writes the report in the test namespace
    _st = C.read_json(_t.state / 'attack_status.json')
    mo.md('### G3+G4 status\n\n```json\n' + json.dumps({'report': _rep, 'status': {k: (_st or {}).get(k) for k in ('state', 'chunk', 'current_pair', 'current_step', 'pair_d_first', 'pair_d_last', 'restored', 'acked_pairs', 'error')}}, indent=1) + '\n```\n```\n' + C.tail_text(_t.logs / 'g4_supervisor.out', 8) + '\n```')
    return


# ---------------------------------------------------------------------------------------------------------- N6 start attack
@app.cell(hide_code=True)
def _(mo):
    start_attack = mo.ui.run_button(label='N6 - START ATTACK (detached supervisor, 25-pair chunks, checkpoint to Drive after every chunk)')
    mo.vstack([mo.md('## N6 - start the attack\n\nRefuses unless N2, N3, N4 and N5 (G4 report ok) passed in THIS sandbox. The supervisor admits a pair only if it can finish before 10h30 of the sandbox age, stops new chunks at 10h30, stops our attack process at 11h00 and exits at 11h30. '
                     'After that open a NEW session of this notebook, redo N1-N4 and press N6 again: it restores the ACKed pairs from Drive and continues.'), start_attack])
    return (start_attack,)


@app.cell(hide_code=True)
def _(C, R, cfg, mo, start_attack, time):
    mo.stop(not start_attack.value, mo.md('_Press N6 when the gates are green._'))
    _g = {n: (C.read_json(cfg.state / f'gate_{n}.json') or {}) for n in ('drive', 'code', 'data')}
    _g4 = C.read_json(C.make_cfg(cfg.base, cfg.lane, test=True).state / 'g4_report.json') or {}
    mo.stop(not (_g['drive'].get('mode') in ('detached', 'kernel') and _g['code'].get('ok') and _g['data'].get('inputs', {}).get('ok') and _g4.get('ok')),
            mo.md('STOP: a gate is not green (N2, N3, N4 or N5).'))
    mo.stop(_g['drive'].get('mode') == 'kernel', mo.md('STOP: Drive works only from the kernel, not from a detached process. Tell the operator; the uploader would need to run inside this kernel.'))
    _session = 'a' + cfg.key + time.strftime('%Y%m%dT%H%M%S')
    C.write_json(cfg, cfg.state / 'start_attack.json', {'user_clicked_start': True, 'utc': C.utc_now(), 'session': _session})
    _r = R.launch_detached(cfg, 'attack', [], _session)
    mo.md(f'Attack supervisor: `{_r}`. Progress is in N7; you may close this tab.')
    return


# ---------------------------------------------------------------------------------------------------------- N7 progress
@app.cell(hide_code=True)
def _(C, R, cfg, json, mo, refresh, subprocess):
    refresh
    _st = C.read_json(cfg.state / 'attack_status.json') or {}
    _alive = R.supervisor_alive(cfg, 'attack')
    try:
        _smi = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as error:
        _smi = str(error)
    _total = cfg.pair_end - cfg.pair_start
    _up = _st.get('upload', {}) or {}
    _rows = {'supervisor process': 'running (pid %s)' % _alive if _alive else 'NOT running', 'state': _st.get('state'), 'note': _st.get('note'),
             'pairs done (local)': f"{_st.get('done_local', 0)} / {_total}", 'pairs ACKed on Drive': f"{_st.get('acked_pairs', 0)} / {_total}",
             'current pair/step': f"{_st.get('current_pair')} / {_st.get('current_step')}", 'chunk': _st.get('chunk'),
             'D first / last of current pair': f"{_st.get('pair_d_first')} / {_st.get('pair_d_last')}", 's per pair (median of last 5)': _st.get('median_sec_per_pair'),
             'sandbox age h': _st.get('age_h'), 'deadline phase': _st.get('phase'), 'upload queue': _up, 'last alert': _st.get('last_alert'), 'error': _st.get('error'),
             'GPU util % / used MiB / total MiB': _smi, 'updated': _st.get('updated_utc')}
    _log = _st.get('log')
    mo.vstack([mo.md('## N7 - progress (attack)\n\nHealthy: first D about 0.45-0.65, final D about 0.15-0.19, linf 16, about 226 s per pair, about 22 GB of GPU memory.'),
               mo.md('```json\n' + json.dumps(_rows, indent=1, default=str) + '\n```'), mo.md('```\n' + (C.tail_text(_log, 14) if _log else '(no log yet)') + '\n```')])
    return


# ---------------------------------------------------------------------------------------------------------- N8 eval
@app.cell(hide_code=True)
def _(C, cfg, mo, os):
    _cands = [os.path.join(os.getcwd(), '.env'), '/marimo/.env', '/marimo/exp29/.env']
    _key, _src = C.read_env_key(_cands)
    key_present = bool(_key)
    del _key
    mo.md(f'## N8 - evaluation (run in a session AFTER both lanes are ACKed on Drive)\n\n`OPENAI_API_KEY` present: **{"yes" if key_present else "NO"}**' + (f' (source: {_src})' if key_present else ' - add `OPENAI_API_KEY=...` to the notebook `.env` yourself; this notebook never reads it aloud.') +
          '\n\nPress the button only when you agree that the GPT-5.4 captioning sends the 500 clean-target and 500 adversarial images to OpenAI and that the judge (gpt-4o-mini) sends the caption texts. Pressing it sets `ERT_API_CAPTION_APPROVED=1` and `E27_JUDGE_APPROVED=1` for the evaluation process only.')
    return (key_present,)


@app.cell(hide_code=True)
def _(mo):
    eval_pf = mo.ui.run_button(label='G5a - API preflight on the G4 test PNG of pair 500 (gpt54 caption of 2 images + 1 judge call). Needs the key.')
    eval_start = mo.ui.run_button(label='N8 - START EVAL (Qwen3-VL, InternVL3, Gemma-4, GPT-5.4 captions + gpt-4o-mini judge; checkpoints to Drive)')
    mo.vstack([eval_pf, eval_start])
    return eval_pf, eval_start


@app.cell(hide_code=True)
def _(C, R, cfg, eval_pf, key_present, mo, os, time):
    mo.stop(not eval_pf.value, mo.md('_G5a not pressed._'))
    mo.stop(not key_present, mo.md('STOP: no OPENAI_API_KEY in the environment or .env.'))
    _t = C.make_cfg(cfg.base, 'EVAL', test=True)
    _src = C.make_cfg(cfg.base, cfg.lane, test=True).out / 'img' / 'nips17' / '500.png'
    mo.stop(not _src.is_file(), mo.md('STOP: run N5 first (it produces the test PNG of pair 500).'))
    _dst = _t.eval_in / 'img' / 'nips17'
    _dst.mkdir(parents=True, exist_ok=True)
    (_dst / '500.png').write_bytes(_src.read_bytes())
    _appr = _t.state / 'eval_approved_g5a.json'
    C.write_json(_t, _appr, {'user_clicked_start': True, 'scope': 'g5a', 'utc': C.utc_now()})
    _r = R.launch_detached(_t, 'eval', ['--test', '--models', 'gpt54', '--pair_start', '500', '--pair_end', '501', '--skip_restore', '--skip_install', '--test_png',
                                        '--approval_file', str(_appr), '--code_lane', cfg.lane, '--env_files', os.pathsep.join([os.path.join(os.getcwd(), '.env'), '/marimo/.env', '/marimo/exp29/.env'])], 'g5a_' + time.strftime('%Y%m%dT%H%M%S'), 'g5a_supervisor.out')
    mo.md(f'G5a launched: `{_r}`. Result in the box below (status of `state_g4/eval_status.json`).')
    return


@app.cell(hide_code=True)
def _(C, cfg, json, mo, refresh):
    refresh
    _t = C.make_cfg(cfg.base, 'EVAL', test=True)
    _st = C.read_json(_t.state / 'eval_status.json')
    mo.md('### G5a status\n\n```json\n' + json.dumps({k: (_st or {}).get(k) for k in ('state', 'error', 'models', 'summary', 'key_present')}, indent=1, default=str) + '\n```\n```\n' + C.tail_text(_t.logs / 'g5a_supervisor.out', 6) + '\n```')
    return


@app.cell(hide_code=True)
def _(C, R, cfg, eval_start, key_present, mo, os, time):
    mo.stop(not eval_start.value, mo.md('_Eval not started._'))
    mo.stop(not key_present, mo.md('STOP: no OPENAI_API_KEY.'))
    _gc = C.read_json(cfg.state / 'gate_code.json') or {}
    _gd = C.read_json(cfg.state / 'gate_data.json') or {}
    _dr = C.read_json(cfg.state / 'gate_drive.json') or {}
    mo.stop(not (_gc.get('ok') and _gd.get('inputs', {}).get('ok') and _dr.get('mode') == 'detached'), mo.md('STOP: redo N2, N3 and N4 in this sandbox first (eval needs the clean-target images and Drive).'))
    _e = C.make_cfg(cfg.base, 'EVAL')
    _appr = _e.state / 'eval_approved.json'
    C.write_json(_e, _appr, {'user_clicked_start': True, 'scope': 'full', 'utc': C.utc_now()})
    _r = R.launch_detached(_e, 'eval', ['--approval_file', str(_appr), '--code_lane', cfg.lane, '--env_files', os.pathsep.join([os.path.join(os.getcwd(), '.env'), '/marimo/.env', '/marimo/exp29/.env'])], 'e' + time.strftime('%Y%m%dT%H%M%S'), 'eval_supervisor.out')
    mo.md(f'Eval supervisor: `{_r}`. Progress in N9.')
    return


@app.cell(hide_code=True)
def _(C, R, cfg, json, mo, refresh):
    refresh
    _e = C.make_cfg(cfg.base, 'EVAL')
    _st = C.read_json(_e.state / 'eval_status.json') or {}
    mo.vstack([mo.md('## N9 - evaluation progress\n\nExpected at the end: 4 models x 500 captions of the clean target, 4 x 500 captions of the adversarial image, 4 x 500 judge scores; a SUMMARY on Drive under `Exp29_N1000/final/`.'),
               mo.md('```json\n' + json.dumps({k: _st.get(k) for k in ('state', 'error', 'models', 'summary', 'upload', 'phase', 'packages', 'restored_png', 'updated_utc')}, indent=1, default=str) + '\n```'),
               mo.md('```\n' + C.tail_text(_e.logs / 'eval_supervisor.out', 8) + '\n```')])
    return


if __name__ == '__main__':
    app.run()
