# /// script
# [tool.marimo]
# name = "Exp31 rel sweep"
# version = "0.1.0"
# ///
import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium", app_title="Exp31 rel sweep")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(r'''# Exp31: `lambda_rel` and `rel_cost` sweep (ORERT_Attack, FOA pairs 0..99, 300 steps)

| config | lambda_rel | rel_cost |
|---|---|---|
| baseline (rerun) | 0.50 | 0.50 |
| lambda_low / lambda_high | **0.25 / 0.75** | 0.50 |
| rel_cost_low / rel_cost_high | 0.50 | **0.25 / 0.75** |

Lanes split the pairs: **A = 0..49, B = 50..99**. Each lane runs all five configs, pair by pair.

Fixed: rho 0.3, lam 0.6, heat_tau 0.5, entity_mass 0.6, eps 16, 10 views, seed 2023. The surrogate CLIPs only optimise; the four VLMs and the judge only measure.

**Order:** 1. upload the input parts. 2. sign in to Drive (do it before Start on a resumed session). 3. pick the lane and press Start. Gate G0 (smoke) runs first; G1 only logs how the new baseline compares with the stored Exp31 image and gates nothing.''')
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    import base64, io, json, os, subprocess, sys, time, zipfile
    from pathlib import Path

    _CORE = __CORE_SRC__
    _RUN = __RUN_SRC__
    _ASSETS = __ASSETS__
    BASE = '/marimo'
    _bin = Path(BASE) / 'exp31rs' / 'bin'
    _bin.mkdir(parents=True, exist_ok=True)
    (_bin / 'rs_core.py').write_text(_CORE, encoding='utf-8')
    (_bin / 'rs_run.py').write_text(_RUN, encoding='utf-8')
    sys.path.insert(0, str(_bin))
    for _name in ('rs_core', 'rs_run'):
        sys.modules.pop(_name, None)
    import rs_core as C
    import rs_run as R
    cfg = C.make_cfg(BASE)
    with zipfile.ZipFile(io.BytesIO(base64.b85decode(_ASSETS))) as _zf:
        for _n in _zf.namelist():
            C.write_bytes(cfg.assets / _n, _zf.read(_n))

    def launch(mode, extra):
        """Start rs_run.py in its own session: closing the browser does not stop it. One process per mode."""
        _pid_file = cfg.state / f'{mode}_pid.json'
        _row = C.read_json(_pid_file)
        if _row and C.pid_alive(_row['pid']):
            return f'already running (pid {_row["pid"]}, {" ".join(_row["extra"])})'
        cfg.logs.mkdir(parents=True, exist_ok=True)
        _session = f'{mode}{time.strftime("%Y%m%dT%H%M%S")}'
        _drop = ('ERT_ALLOW_NON_MOLAB', 'OPENAI_API_KEY') if mode == 'attack' else ('ERT_ALLOW_NON_MOLAB',)
        _env = {k: v for k, v in os.environ.items() if k not in _drop}          # eval hands the key only to its API children
        _env.update(HF_HOME=str(cfg.cache), PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', TQDM_MININTERVAL='60')
        _name = f'attack_lane{extra[1]}.log' if mode == 'attack' else f'{mode}.log'
        with open(cfg.logs / _name, 'ab') as _log:
            _p = subprocess.Popen([sys.executable, '-u', str(cfg.bin / 'rs_run.py'), mode, '--base', BASE, '--session', _session] + extra,
                                  cwd=str(cfg.root), env=_env, stdout=_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  start_new_session=True)
        C.write_json(_pid_file, {'pid': _p.pid, 'extra': extra, 'session': _session, 'utc': C.utc_now()})
        return f'started (pid {_p.pid})'

    try:
        _code = f'OK, commit `{R.stage_code(cfg)["commit"][:10]}` verified'
    except Exception as _error:
        _code = f'**FAILED**: {type(_error).__name__}: {str(_error)[:300]}'
    _env_info = R.environment()
    mo.md(f'''**GPU:** {_env_info.get("gpu") or "**NO GPU: attach an RTX Pro 6000 and rerun this cell**"}
torch {_env_info.get("torch")}, transformers {_env_info.get("transformers")}. **ORERT_Attack code:** {_code}''')
    return C, Path, R, base64, cfg, io, json, launch, os, subprocess, time, zipfile


@app.cell(hide_code=True)
def _(mo):
    upload = mo.ui.file(kind='area', multiple=True, label='Drop all inputs.partNN files here (<= 2 MiB each)')
    signin_btn = mo.ui.run_button(label='Sign in to Google Drive')
    lane_pick = mo.ui.dropdown(['A', 'B'], value='A', label='Lane (A = pairs 0..49, B = pairs 50..99; one notebook per lane)')
    start_btn = mo.ui.run_button(label='Start / Resume the attack')
    refresh = mo.ui.refresh(options=['10s', '30s', '1m', '5m'], default_interval='30s')
    eval_btn = mo.ui.run_button(label='Start eval (4 VLM captions + gpt-4o-mini judge)')
    export_btn = mo.ui.run_button(label='Build export zip (adversarial PNG, receipts, traces, gates, logs, eval)')
    return eval_btn, export_btn, lane_pick, refresh, signin_btn, start_btn, upload


@app.cell(hide_code=True)
def _(C, cfg, mo, upload):
    _names = set(C.assets_manifest(cfg)['inputs']['parts'])
    for _f in upload.value:
        if _f.name in _names:
            C.write_bytes(cfg.upload / _f.name, _f.contents)
    _have = sorted(n for n in _names if (cfg.upload / n).is_file())
    if C.inputs_ready(cfg)['ok']:
        _msg = 'Inputs **ready** (all 100 pairs).'
    elif len(_have) == len(_names):
        try:
            C.extract_inputs(cfg, cfg.upload)
            _msg = 'Inputs **ready**: parts verified and unpacked.'
        except Exception as _error:
            _msg = f'**FAILED**: {type(_error).__name__}: {str(_error)[:300]}'
    else:
        _msg = f'{len(_have)} / {len(_names)} parts received. Missing: {sorted(_names - set(_have))}'
    mo.vstack([mo.md('## 1. Input images (100 source + 100 target, canonical 224 PNG)'), upload, mo.md(_msg)])
    return


@app.cell(hide_code=True)
def _(mo, signin_btn):
    mo.vstack([mo.md('## 2. Google Drive (you sign in yourself, once per sandbox)\n\nPress the button. The library prints a Google URL under the next cell and an input box appears there: open the URL in your browser, allow access, paste the code into the box and press Enter. Without this nothing is durable.'), signin_btn])
    return


@app.cell(hide_code=True)
def _(C, cfg, mo, signin_btn, time):
    mo.stop(not signin_btn.value, mo.md('Drive: **connected in this sandbox**.' if cfg.drive_flag.is_file() else '**Drive NOT connected.** Press the button above; the URL and the code box appear here.'))
    try:
        _drive = C.open_drive()
        C.drive_put(_drive, f'{C.DRIVE_BASE}/probe', f'probe_{time.strftime("%Y%m%dT%H%M%S")}.txt', C.utc_now().encode())
        C.write_json(cfg.drive_flag, {'ok': True, 'utc': C.utc_now()})
        _out = f'Signed in; write and read-back to `{C.DRIVE_BASE}/probe` **OK**.'
    except Exception as _error:
        _out = f'**Sign-in or write test FAILED**: {type(_error).__name__}: {C.redact(str(_error))[:300]}'
    mo.md(_out)
    return


@app.cell(hide_code=True)
def _(C, cfg, lane_pick, launch, mo, start_btn):
    if not start_btn.value:
        _msg = 'A running supervisor keeps running; see the progress below.'
    elif not C.inputs_ready(cfg)['ok']:
        _msg = '**Upload the input parts first.**'
    else:
        _msg = f'Lane **{lane_pick.value}**: {launch("attack", ["--lane", lane_pick.value])}'
    mo.vstack([mo.md('## 3. Run'), lane_pick, start_btn, mo.md(_msg)])
    return


@app.cell(hide_code=True)
def _(C, cfg, json, lane_pick, mo, refresh, subprocess):
    refresh
    _row = C.read_json(cfg.state / 'attack_pid.json') or {}
    _lane = _row['extra'][1] if _row.get('extra') else lane_pick.value
    _st = C.read_json(cfg.state / f'status_lane{_lane}.json') or {}
    _alive = bool(_row.get('pid')) and C.pid_alive(_row['pid'])
    _drive = _st.get('drive', 'NOT_CONNECTED')
    _banner = ('' if _drive in ('CONNECTED', 'RESTORING') else
               f'# DRIVE: {_drive}\n**A result is durable only after it is verified on Drive (section 2).**')
    _problems = list(_st.get('restore_errors') or []) + [f'{k}: {v}' for k, v in (_st.get('upload_errors') or {}).items()]
    _d = C.d_table(cfg)
    _rows = ['| config | done | on Drive | target | mean I so far (D_base - D) | 95% CI |', '|---|---|---|---|---|---|']
    for _c in C.CONFIGS:
        _done = C.done_pairs(cfg.run, _c)
        _up = sum(C.task_paths(cfg.run, _c, p).ack.is_file() for p in _done)
        _r = _d.get(_c, {})
        _ci = f'[{_r["ci_low"]:+.5f}, {_r["ci_high"]:+.5f}]' if _r.get('n') else ''
        _mi = f'{_r["mean_I"]:+.5f} (n={_r["n"]})' if _r.get('n') else ''
        _rows.append(f'| {_c} | {len(_done)} | {_up} | {len(C.LANES[_lane])} | {_mi} | {_ci} |')
    try:
        _smi = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as _error:
        _smi = type(_error).__name__
    _head = {k: _st.get(k) for k in ('state', 'lane', 'gates', 'g1_report', 'current', 'tasks_done', 'tasks_total', 'sec_per_task', 'eta_h', 'drive', 'error', 'updated_utc')}
    _head['process'] = f'running (pid {_row["pid"]})' if _alive else 'NOT running'
    _head['gpu (util, used, total)'] = _smi
    mo.vstack([mo.md(f'## 4. Progress and live log (lane {_lane})'), refresh, mo.md(_banner),
               mo.md('**Drive problems:**\n\n```\n' + '\n'.join(_problems) + '\n```' if _problems else ''),
               mo.md('```json\n' + json.dumps(_head, indent=1) + '\n```'), mo.md('\n'.join(_rows)),
               mo.md('```\n' + C.tail_text(cfg.logs / f'attack_lane{_lane}.log', 25) + '\n```')])
    return


@app.cell(hide_code=True)
def _(C, cfg, eval_btn, launch, mo, os):
    _note = ''
    if eval_btn.value:
        _envs = [os.path.join(os.getcwd(), '.env'), '/marimo/.env', str(cfg.root / '.env')]
        if not C.read_env_key(_envs)[0]:
            _note = '**No OPENAI_API_KEY** in the environment or `.env`.'
        elif not cfg.drive_flag.is_file():
            _note = '**Sign in to Drive first.**'
        else:
            C.write_json(cfg.state / 'eval_approved.json', {'user_clicked_start': True, 'utc': C.utc_now()})
            _note = f'Eval: {launch("eval", ["--env_files", os.pathsep.join(_envs)])}'
    mo.vstack([mo.md('''## 5. Evaluation (after BOTH lanes are complete on Drive; one notebook only)

Needs: input parts, Drive sign-in, and `OPENAI_API_KEY=...` written by you into the notebook `.env` (never printed). It refuses unless all 500 results are on Drive. Pressing the button approves sending the adversarial images to OpenAI (GPT-5.4 captions) and the caption texts to the judge. Clean-target reference captions are the ones of the rho evaluation.'''), eval_btn, mo.md(_note)])
    return


@app.cell(hide_code=True)
def _(C, cfg, json, mo, refresh):
    refresh
    _st = C.read_json(cfg.state / 'eval_status.json')
    _md = cfg.eval / 'summary.md'
    _logs = sorted(cfg.logs.glob('eval*.log'), key=lambda p: p.stat().st_mtime)
    _parts = [mo.md('_No evaluation yet._')]
    if _st:
        _parts = [mo.md('```json\n' + json.dumps(_st, indent=1) + '\n```'), mo.md('```\n' + (C.tail_text(_logs[-1], 12) if _logs else '') + '\n```')]
    if _md.is_file():
        _parts.append(mo.md(_md.read_text(encoding='utf-8')))
    mo.vstack(_parts)
    return


@app.cell(hide_code=True)
def _(C, cfg, export_btn, io, mo, time, zipfile):
    _items = [mo.md('## 6. Export'), export_btn]
    if export_btn.value:
        _buffer = io.BytesIO()
        with zipfile.ZipFile(_buffer, 'w', zipfile.ZIP_DEFLATED) as _zf:
            for _folder in (cfg.run, cfg.gates, cfg.eval, cfg.state):
                for _p in sorted(_folder.rglob('*')):
                    if _p.is_file() and _p.suffix in ('.png', '.json', '.jsonl', '.txt', '.md', '.csv'):
                        _zf.write(_p, _p.relative_to(cfg.root).as_posix())
            for _p in sorted(cfg.logs.glob('*.log')):
                _zf.writestr(f'logs/{_p.name}', C.redact(_p.read_text(encoding='utf-8', errors='replace')))
        _items.append(mo.download(data=_buffer.getvalue(), filename=f'exp31_rel_sweep_{time.strftime("%Y%m%dT%H%M")}.zip', label=f'Download ({len(_buffer.getvalue()) // 1024} KiB)'))
    mo.vstack(_items)
    return


if __name__ == '__main__':
    app.run()
